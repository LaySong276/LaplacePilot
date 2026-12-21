"""Unit tests for M4: CardPicker damage/rule engine and simulated BattleRunner 5-stage loop."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from backend.config import PROJECT_ROOT
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.driver import DeviceStats
from backend.core.device.mapper import CoordinateMapper
from backend.core.engine import BattleRunner, CardPicker, RunConfig
from backend.core.laplace import LaplaceCompiler, decode_laplace_share
from backend.core.laplace.models import CardSelectionPlan, CardSlotRule
from backend.core.vision import CommandCardInfo, load_image
from tests.test_laplace_and_atlas import SAMPLE_SHARE_URL


def test_card_picker_np_locking_and_avoid_chain() -> None:
    picker = CardPicker()

    # Plan: Card 1 = slot 2 NP, Card 2 & 3 = command cards avoiding same-servant chain
    plan = CardSelectionPlan(
        slots=[
            CardSlotRule(kind="np", servant_slot=2, preferred_color="A", priority_cards=["2NP"]),
            CardSlotRule(kind="command", servant_slot=0, preferred_color="B", priority_cards=["0B", "1B"]),
            CardSlotRule(kind="command", servant_slot=0, preferred_color="B", priority_cards=["0B", "1B"]),
        ],
        fallback_mode="avoid_chain",
        avoid_same_servant_chain=True,
    )
    cards = [
        CommandCardInfo(index=0, color="B", servant_slot=0),
        CommandCardInfo(index=1, color="B", servant_slot=0),
        CommandCardInfo(index=2, color="B", servant_slot=1),
        CommandCardInfo(index=3, color="A", servant_slot=2),
        CommandCardInfo(index=4, color="Q", servant_slot=2),
    ]
    picks = picker.pick_cards(plan, cards, np_gauges=[0, 0, 100])
    assert picks[0].kind == "np" and picks[0].index == 2
    # Card 2 and Card 3 should avoid adjacent same-servant (slot 0 + slot 1 instead of slot 0 + slot 0)
    picked_owners = [cards[p.index].servant_slot for p in picks[1:]]
    assert picked_owners[0] != picked_owners[1]


def test_card_picker_crit_and_sealed_skip() -> None:
    picker = CardPicker()
    plan = CardSelectionPlan(
        slots=[
            CardSlotRule(
                kind="command",
                servant_slot=0,
                preferred_color="B",
                prefer_crit=True,
                min_crit_rate=60,
                priority_cards=["0B", "0A", "1B"],
            ),
            CardSlotRule(kind="command", servant_slot=0, preferred_color="B", priority_cards=["0B"]),
            CardSlotRule(kind="command", servant_slot=0, preferred_color="B", priority_cards=["0B"]),
        ],
        fallback_mode="max_crit_damage",
        is_crit_turn=True,
    )
    cards = [
        CommandCardInfo(index=0, color="B", servant_slot=0, crit_rate=100, sealed=True),  # sealed!
        CommandCardInfo(index=1, color="B", servant_slot=0, crit_rate=90, affinity="weak"),
        CommandCardInfo(index=2, color="A", servant_slot=0, crit_rate=80),
        CommandCardInfo(index=3, color="B", servant_slot=1, crit_rate=70),
        CommandCardInfo(index=4, color="Q", servant_slot=2, crit_rate=10),
    ]
    picks = picker.pick_cards(plan, cards, np_gauges=[0, 0, 0])
    assert all(p.index != 0 for p in picks)  # sealed card skipped
    # Card 1 (0B weak 90% crit) must be chosen and placed in 3rd slot for max 2.1x FGO position mult
    assert any(p.index == 1 for p in picks)
    assert picks[2].index == 1


class _FakeDriver:
    """Deterministic scriptable fake DeviceDriver for testing BattleRunner end-to-end."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
        self._frames = frames
        self._cursor = 0
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []

    def connect(self) -> DeviceStats:
        return DeviceStats(connected=True, serial="fake-0", server="JP", width=1920, height=1080)

    def disconnect(self) -> None:
        pass

    def capture(self) -> np.ndarray:
        idx = min(self._cursor, len(self._frames) - 1)
        return self._frames[idx]

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))
        # Advance simulated screen state on each tap
        if self._cursor < len(self._frames) - 1:
            self._cursor += 1

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        self.swipes.append((x1, y1, x2, y2))

    def check_game_alive(self) -> bool:
        return True

    def restart_game(self) -> None:
        pass

    def stats(self) -> DeviceStats:
        return self.connect()


def _make_screen_with_template(mapper: CoordinateMapper, roi_name: str, tpl_name: str) -> np.ndarray:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / tpl_name)
    assert tpl is not None
    # Match native resolution scaling for 1788x1006 templates
    if tpl_name in ("start_task.png", "start_battle.png", "scrollbar.png"):
        import cv2

        scale = 1920.0 / 1788.0
        tpl = cv2.resize(tpl, (round(tpl.shape[1] * scale), round(tpl.shape[0] * scale)))
    x1, y1, _, _ = mapper.get_roi(roi_name)
    h, w = tpl.shape[:2]
    frame[y1 + 5 : y1 + 5 + h, x1 + 5 : x1 + 5 + w] = tpl
    return frame


def test_battle_runner_full_simulated_run(tmp_path: Path) -> None:
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    # Simulate sequence: Assist -> Team -> Settlement (with Run Again -> completes 1 run & exits!)
    f_assist = _make_screen_with_template(mapper, "list_update_btn", "listupdatebtn.png")
    f_team = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")

    # Settlement frame with battleFinish + run_again
    f_settle = _make_screen_with_template(mapper, "battle_finish", "battleFinish.png")
    again_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "run_again.png")
    assert again_tpl is not None
    ah, aw = again_tpl.shape[:2]
    f_settle[810 : 810 + ah, 1050 : 1050 + aw] = again_tpl

    driver = _FakeDriver([f_assist, f_team, f_settle])
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan.assist.mode = "any"

    events: list[dict] = []
    runner = BattleRunner(driver, cache, logs_dir=tmp_path, on_event=events.append)
    runner.start(plan, RunConfig(target_runs=1, action_delay_sec=0.01))

    deadline = time.monotonic() + 8.0
    while runner.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)

    st = runner.status()
    assert st.state == "finished"
    assert st.runs_completed == 1
    assert len(driver.taps) >= 2
    assert any("完成第 1/1 次周回" in str(e.get("message", "")) for e in events)


COMPLEX_CARD_SHARE_URL = (
    "https://link.chaldea.center/laplace/share?data="
    "GH4sIAAAAAAACCsVX227iMBD9l3n2SrZjF-K3LbvVVurTLvtURSs3McTCuTR2IiGUf1_ZCSlV77SlApGMmeMzc8YzhB0U"
    "ujxvtclAxFGEQNb13owpgttWWQdiB9qvMHLGOT5DUOfSKhAEgSpVsf0lbQ4CyD8ck_k_ntG55DH0CKra6aq0foNCr3O3"
    "XeRSlyBc0yoEmbbyxqifnSodiJU0ViGoK12683a1siDK1hgEVhetkU5915NTYP0tnfpbD149Aqdk4YlKWag9tNhap9NF"
    "lakQwmRdZiCiCCMwqlMGBME-2PJCK5P96ZwFcb0D2znvR-eYMOx9daHdomp9sAyB3WhjLjPvS2ck4hwjOiOMDVfOOE5G"
    "p6vOOxGMwjsJIqsyG5bDanglCFx2x0i8edWBoAhMByLGCKTbXFQtCMIpRpDXg4F9dGlIKmZ4Ph_MKx_ueaPkZq93qvx2"
    "xH-tbltdk7vCjijzAGMGRI_AtnVdNW65rRUIKKtSQY8mlWaY4xdEYgwHcRgjfLjSd4gUCCeN-BgpPRCJhoBGkeh9kWZs"
    "foRIA-r1Iq0arcrsUCZfWvKCThzTyOvD8XCoOGZn7ztM5Hihojg-QqgB9cbThGDdyNL33-DeJwhuZLpp67ElQ09PH0mP"
    "IFNGraXz3d0jkOk4ba534IaNg2SAvPwg8ChhuDsYTbWRW9UsZbNWg1cYLwe2D6sqfAtiBC5vlM0rPyJ95_W-us-z0ROwk"
    "ZPmRk6aGz1pbvSLciPPsNEPYDuNgi_n8nEsn1Qf6ZxMN4DGm-lhIGySyiYL-Wm7_DE9j6SNdjqV5m5BNtkw28g4_Q_Q9B"
    "g02aO_TeTjHH4aHfkR-kUSvSHMR5LEr5comtD0qPIkn9x3938LPqnLny4IPaIg9KGk0eslfQTN3oL-0IIknnnRaLcMfw8"
    "CXf8fZhWvlPYMAAA%3D%3D&questId=94165506&phase=1&enemyHash=1_0918_5d28a59"
)


def test_complex_card_team_compiler_and_card_miss_policies(tmp_path: Path) -> None:
    plan = LaplaceCompiler().compile(decode_laplace_share(COMPLEX_CARD_SHARE_URL), server="JP")
    assert len(plan.turns) == 3

    # Turn 1: [S0 A, S0 A, S1 NP] -> pre-NP Arts cards must be required & NOT avoid_chain!
    t1 = plan.turns[0].cards
    assert t1.avoid_same_servant_chain is False
    assert [r.kind for r in t1.slots] == ["command", "command", "np"]
    assert [r.required for r in t1.slots] == [True, True, True]

    # Turn 2: [S0 NP, S1 Q, S2 A] -> single NP speed clear, trailing cards optional + avoid_chain
    t2 = plan.turns[1].cards
    assert t2.avoid_same_servant_chain is True
    assert [r.required for r in t2.slots] == [True, False, False]

    # Turn 3: [S2 NP, S2 B, S2 B] -> intentional Brave + Buster chain, both B cards required!
    t3 = plan.turns[2].cards
    assert t3.avoid_same_servant_chain is False
    assert [r.kind for r in t3.slots] == ["np", "command", "command"]
    assert [r.required for r in t3.slots] == [True, True, True]

    picker = CardPicker()

    # Case 1: Turn 3 exact hit (2x Slot2 Buster dealt) -> matched_required=True, picks 2NP + 2B + 2B
    dealt_hit = [
        CommandCardInfo(index=0, color="B", servant_slot=2),
        CommandCardInfo(index=1, color="A", servant_slot=0),
        CommandCardInfo(index=2, color="B", servant_slot=2),
        CommandCardInfo(index=3, color="Q", servant_slot=1),
        CommandCardInfo(index=4, color="A", servant_slot=1),
    ]
    res_hit = picker.evaluate_and_pick(t3, dealt_hit, np_gauges=[0, 0, 100])
    assert res_hit.matched_required is True
    assert res_hit.picks[0].kind == "np" and res_hit.picks[0].index == 2
    assert {res_hit.picks[1].index, res_hit.picks[2].index} == {0, 2}

    # Case 2: Turn 3 card miss (only 1x Slot2 Buster dealt!) -> matched_required=False + max-damage fallback
    dealt_miss = [
        CommandCardInfo(index=0, color="B", servant_slot=2, crit_rate=0),
        CommandCardInfo(index=1, color="B", servant_slot=1, crit_rate=80, affinity="weak"),
        CommandCardInfo(index=2, color="Q", servant_slot=0, crit_rate=0),
        CommandCardInfo(index=3, color="A", servant_slot=0, crit_rate=0),
        CommandCardInfo(index=4, color="A", servant_slot=1, crit_rate=0),
    ]
    res_miss = picker.evaluate_and_pick(t3, dealt_miss, np_gauges=[0, 0, 100])
    assert res_miss.matched_required is False
    assert res_miss.used_fallback is True
    assert res_miss.fallback_reason is not None and "3号位红卡(B)" in res_miss.fallback_reason
    # Max-damage fallback should keep 2NP + form Buster Chain (2NP + 1B weak 80% crit + 2B)!
    assert res_miss.picks[0].kind == "np" and res_miss.picks[0].index == 2
    assert {res_miss.picks[1].index, res_miss.picks[2].index} == {0, 1}
    # Higher-value Buster card (index 1: weak + 80% crit) should be placed in 3rd slot (2.1x place mult)
    assert res_miss.picks[2].index == 1

    # Case 3: BattleRunner with on_card_miss="stop_and_alert" stops without tapping & emits popup alert!
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_cards = _make_screen_with_template(mapper, "back_btn", "back.png")
    driver = _FakeDriver([f_cards])
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    events: list[dict] = []
    runner = BattleRunner(driver, cache, logs_dir=tmp_path, on_event=events.append)
    # Turn 1 requires 2x 1号位蓝卡(A); blank synthetic frame has no matching cards -> triggers alert!
    runner.start(plan, RunConfig(target_runs=1, on_card_miss="stop_and_alert", action_delay_sec=0.01))

    deadline = time.monotonic() + 5.0
    while runner.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)

    st = runner.status()
    assert st.state == "paused_alert"
    assert st.alert_title is not None and "未发到目标指令卡" in st.alert_title
    assert st.alert_detail is not None
    assert len(driver.taps) == 0  # MUST NOT click any cards when stopped on alert!
    assert any(e.get("type") == "alert" for e in events)


def test_data_update_popup_pauses_with_alert(tmp_path: Path) -> None:
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    # Simulate "Data Update" modal overlaid ON TOP of Assist List (assist button still visible!)
    frame = _make_screen_with_template(mapper, "list_update_btn", "listupdatebtn.png")
    upd_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "data_update.png")
    assert upd_tpl is not None
    ux1, uy1, _, _ = mapper.get_roi("data_update_dialog")
    frame[uy1 + 30 : uy1 + 30 + upd_tpl.shape[0], ux1 + 80 : ux1 + 80 + upd_tpl.shape[1]] = upd_tpl

    driver = _FakeDriver([frame])
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")

    events: list[dict] = []
    runner = BattleRunner(driver, cache, logs_dir=tmp_path, on_event=events.append)
    runner.start(plan, RunConfig(target_runs=1, action_delay_sec=0.01))

    deadline = time.monotonic() + 5.0
    while runner.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)

    st = runner.status()
    assert st.state == "paused_alert"
    assert st.current_stage == "data_update"
    assert st.alert_title is not None and "数据更新" in st.alert_title
    assert len(driver.taps) == 0
    assert any(e.get("type") == "alert" and e.get("reason") == "data_update" for e in events)


def test_safe_assist_refresh_and_team_support_mismatch_guard(tmp_path: Path) -> None:
    import cv2

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    # 1. Safe assist refresh: if refresh dialog ('listupdate.png') does NOT appear, NEVER tap (1255, 845)!
    f_assist = _make_screen_with_template(mapper, "list_update_btn", "listupdatebtn.png")
    driver = _FakeDriver([f_assist, f_assist])
    plan = LaplaceCompiler().compile(decode_laplace_share(COMPLEX_CARD_SHARE_URL), server="JP")
    runner = BattleRunner(driver, cache, logs_dir=tmp_path)
    runner._assist_scroll_count = 99  # force refresh path
    runner._handle_assist(f_assist, plan, RunConfig(target_runs=1, max_assist_scrolls=1))
    # Should have tapped ONLY the refresh button (~1395, 195), NOT (1255, 845) on a support row!
    assert len(driver.taps) == 1
    assert driver.taps[0][1] < 300

    # 2. Team screen support servant mismatch guard -> pauses with alert BEFORE clicking start_quest_btn
    f_team = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
    # Put a synthetic face for Louhi (705000) in cache, while Team Slot 1 shows a loaded WRONG servant
    rng = np.random.default_rng(123)
    louhi_face = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    wrong_face = rng.integers(20, 240, size=(345, 250, 3), dtype=np.uint8)
    f_team[235:580, 375:625] = wrong_face  # Slot 1 loaded, but completely different portrait!
    fp = cache.asset_file_path("servant", 705000, "faces", "asc_1")
    cv2.imwrite(str(fp), louhi_face)
    cache.upsert_asset("servant", 705000, "faces", "asc_1", "https://local/louhi", fp)

    plan.team_check.check_mystic_code = "never"
    plan.team_check.check_support_servant = "always"
    driver2 = _FakeDriver([f_team])
    events: list[dict] = []
    runner2 = BattleRunner(driver2, cache, logs_dir=tmp_path, on_event=events.append)
    runner2.start(plan, RunConfig(target_runs=1, action_delay_sec=0.01))

    deadline = time.monotonic() + 5.0
    while runner2.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)

    st = runner2.status()
    assert st.state == "paused_alert"
    assert st.alert_title is not None and "助战从者" in st.alert_title
    assert len(driver2.taps) == 0  # MUST NOT click start_quest_btn!
    assert any(e.get("reason") == "support_servant_mismatch" for e in events)


def test_assist_class_tab_switch_and_team_loading_wait(tmp_path: Path) -> None:
    import cv2

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    # 1. Assist screen currently highlighted on 'saber' (index 1, cx=238) while plan needs 'berserker' (index 7, cx=842)
    f_saber = _make_screen_with_template(mapper, "list_update_btn", "listupdatebtn.png")
    # Paint bright cyan glow (BGR: 255, 220, 40 -> HSV H~95, S~215, V=255) on Saber tab (cx=238, cy=190)
    f_saber[155:225, 203:273] = (255, 220, 40)

    plan = LaplaceCompiler().compile(decode_laplace_share(COMPLEX_CARD_SHARE_URL), server="JP")
    plan.assist.class_name = "berserker"
    driver = _FakeDriver([f_saber])
    logs: list[dict] = []
    runner = BattleRunner(driver, cache, logs_dir=tmp_path, on_event=logs.append)
    runner._handle_assist(f_saber, plan, RunConfig(target_runs=1))
    assert len(driver.taps) == 1
    assert abs(driver.taps[0][0] - 842) <= 5  # Tapped Berserker tab!
    assert any("狂阶" in str(e.get("message", "")) for e in logs)

    # 2. Team screen starts with empty/loading Slot 1, then renders Louhi on 2nd capture -> should PASS!
    f_empty = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
    f_loaded = f_empty.copy()
    rng = np.random.default_rng(99)
    louhi_narrow = rng.integers(30, 230, size=(375, 148, 3), dtype=np.uint8)
    np_path = cache.asset_file_path("servant", 705000, "narrow", "asc_1")
    cv2.imwrite(str(np_path), louhi_narrow)
    cache.upsert_asset("servant", 705000, "narrow", "asc_1", "https://local/louhi_narrow", np_path)

    # Place 2.0x scaled narrow bust into Slot 1 (x=350..650, y=210..620)
    crop = louhi_narrow[int(375 * 0.18) : int(375 * 0.65), int(148 * 0.10) : int(148 * 0.90)]
    scaled = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2))
    f_loaded[240 : 240 + scaled.shape[0], 370 : 370 + scaled.shape[1]] = scaled

    class _LoadingDriver(_FakeDriver):
        def __init__(self, seq: list[np.ndarray]) -> None:
            super().__init__(seq)
            self.captures = 0

        def capture(self) -> np.ndarray:
            idx = min(self.captures, len(self._frames) - 1)
            self.captures += 1
            return self._frames[idx]

    plan.team_check.check_mystic_code = "never"
    plan.team_check.check_support_servant = "always"
    ldriver = _LoadingDriver([f_empty, f_loaded])
    lrunner = BattleRunner(ldriver, cache, logs_dir=tmp_path)
    stopped = lrunner._handle_team(f_empty, plan)
    assert stopped is False  # Waited for portrait to load, verified OK, clicked Start!
    assert len(ldriver.taps) == 1




