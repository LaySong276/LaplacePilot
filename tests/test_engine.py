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


def test_own_team_ce_check_toggle_and_policies(tmp_path: Path) -> None:
    import cv2

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    rng = np.random.default_rng(777)

    # Seed equip_face for Slot 0's CE (9408800) and Support Slot 1's CE (9407480)
    ce_slot0 = rng.integers(20, 235, size=(68, 150, 3), dtype=np.uint8)
    p0 = cache.asset_file_path("equip", 9408800, "equip_face", "equip_9408800")
    cv2.imwrite(str(p0), ce_slot0)
    cache.upsert_asset("equip", 9408800, "equip_face", "equip_9408800", "https://local/ce0", p0)

    ce_sup = rng.integers(20, 235, size=(68, 150, 3), dtype=np.uint8)
    p1 = cache.asset_file_path("equip", 9407480, "equip_face", "equip_9407480")
    cv2.imwrite(str(p1), ce_sup)
    cache.upsert_asset("equip", 9407480, "equip_face", "equip_9407480", "https://local/ce1", p1)

    scaled_ok = cv2.resize(
        ce_slot0, (round(150 * 1.65), round(68 * 1.65)), interpolation=cv2.INTER_LINEAR
    )
    sh, sw = scaled_ok.shape[:2]

    f_team_bad = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
    f_team_bad[710 : 710 + sh, 65 : 65 + sw] = rng.integers(20, 235, size=(sh, sw, 3), dtype=np.uint8)

    f_team_ok = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
    f_team_ok[710 : 710 + sh, 65 : 65 + sw] = scaled_ok

    def _base_plan():
        p = LaplaceCompiler().compile(decode_laplace_share(COMPLEX_CARD_SHARE_URL), server="JP")
        p.team_check.check_mystic_code = "never"
        p.team_check.check_support_servant = "never"
        return p

    # Default check_ce must be True on every member
    plan0 = _base_plan()
    assert all(m.check_ce is True for m in plan0.team)

    # 1. check_own_servants="auto" + check_ce=True + wrong CE -> pauses with own_ce_mismatch alert
    plan1 = _base_plan()
    plan1.team_check.check_own_servants = "auto"
    events1: list[dict] = []
    d1 = _FakeDriver([f_team_bad])
    r1 = BattleRunner(d1, cache, logs_dir=tmp_path, on_event=events1.append)
    stopped1 = r1._handle_team(f_team_bad, plan1)
    assert stopped1 is True
    assert r1.status().state == "paused_alert"
    assert len(d1.taps) == 0
    assert any(
        e.get("reason") == "own_ce_mismatch" and e.get("expected_ce_id") == 9408800
        for e in events1
    )

    # 2. Turning off check_ce on Slot 0 -> skips Slot 0 CE check and clicks start_quest_btn!
    plan2 = _base_plan()
    plan2.team_check.check_own_servants = "auto"
    for m in plan2.team:
        if m.slot == 0:
            m.check_ce = False
    d2 = _FakeDriver([f_team_bad])
    r2 = BattleRunner(d2, cache, logs_dir=tmp_path)
    stopped2 = r2._handle_team(f_team_bad, plan2)
    assert stopped2 is False
    assert len(d2.taps) == 1

    # 3. check_own_servants="never" (跳过) -> skips even when check_ce=True!
    plan3 = _base_plan()
    plan3.team_check.check_own_servants = "never"
    d3 = _FakeDriver([f_team_bad])
    r3 = BattleRunner(d3, cache, logs_dir=tmp_path)
    stopped3 = r3._handle_team(f_team_bad, plan3)
    assert stopped3 is False
    assert len(d3.taps) == 1

    # 4. Member with ce_id=None ("无礼装") and check_ce=True -> unrestricted, never blocks!
    plan4 = _base_plan()
    plan4.team_check.check_own_servants = "always"
    for m in plan4.team:
        if m.slot == 0:
            m.ce_id = None
            m.check_ce = True
    d4 = _FakeDriver([f_team_bad])
    r4 = BattleRunner(d4, cache, logs_dir=tmp_path)
    stopped4 = r4._handle_team(f_team_bad, plan4)
    assert stopped4 is False
    assert len(d4.taps) == 1

    # 5. "auto" checks first team visit only, whereas "always" checks EVERY team visit!
    # Notice Support Slot 1's CE (9407480) is NOT drawn on f_team_ok -> confirms support slot is ignored by own check!
    plan_auto = _base_plan()
    plan_auto.team_check.check_own_servants = "auto"
    d_auto = _FakeDriver([f_team_ok, f_team_bad])
    r_auto = BattleRunner(d_auto, cache, logs_dir=tmp_path)
    assert r_auto._handle_team(f_team_ok, plan_auto) is False  # 1st visit passes
    assert r_auto._handle_team(f_team_bad, plan_auto) is False  # 2nd visit skipped in "auto"
    assert len(d_auto.taps) == 2

    plan_always = _base_plan()
    plan_always.team_check.check_own_servants = "always"
    events_always: list[dict] = []
    d_always = _FakeDriver([f_team_ok, f_team_bad])
    r_always = BattleRunner(d_always, cache, logs_dir=tmp_path, on_event=events_always.append)
    assert r_always._handle_team(f_team_ok, plan_always) is False  # 1st visit passes
    assert r_always._handle_team(f_team_bad, plan_always) is True  # 2nd visit still catches mismatch!
    assert len(d_always.taps) == 1
    assert any(e.get("reason") == "own_ce_mismatch" for e in events_always)


def test_grand_duel_stage_confirm_modal_and_grand_verification(tmp_path: Path) -> None:
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    # 1. detect_stage recognizes Storm Pod / Grand Duel 'quest_confirm' (grantrwks.png)
    f_confirm = _make_screen_with_template(mapper, "quest_confirm_btn", "grantrwks.png")
    d_confirm = _FakeDriver([f_confirm])
    r_confirm = BattleRunner(d_confirm, cache, logs_dir=tmp_path)
    st, _ = r_confirm.vision.detect_stage(f_confirm)
    assert st == "quest_confirm"
    r_confirm._handle_quest_confirm(f_confirm)
    assert len(d_confirm.taps) == 1

    # 2. detect_team_modal_close auto-dismisses '編成制限' popup before verifying team
    f_team_modal = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
    dlg_close = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "dialog_close.png")
    assert dlg_close is not None
    dh, dw = dlg_close.shape[:2]
    f_team_modal[866 : 866 + dh, 870 : 870 + dw] = dlg_close

    d_modal = _FakeDriver([f_team_modal])
    r_modal = BattleRunner(d_modal, cache, logs_dir=tmp_path)
    plan_modal = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    stopped_modal = r_modal._handle_team(f_team_modal, plan_modal)
    assert stopped_modal is False
    assert len(d_modal.taps) == 1
    assert 850 <= d_modal.taps[0][0] <= 1070
    assert 850 <= d_modal.taps[0][1] <= 940

    # 3. Self Grand mismatch pauses safely with own_grand_mismatch (without tapping start_quest)
    f_team_plain = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
    plan_grand = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan_grand.team_check.check_mystic_code = "never"
    plan_grand.team_check.check_support_servant = "never"
    plan_grand.team_check.check_own_servants = "auto"
    for m in plan_grand.team:
        m.is_support = False
        m.is_grand = m.slot == 1

    events_g: list[dict] = []
    d_g = _FakeDriver([f_team_plain])
    r_g = BattleRunner(d_g, cache, logs_dir=tmp_path, on_event=events_g.append)
    with patch.object(r_g, "_sleep", return_value=None):
        stopped_g = r_g._handle_team(f_team_plain, plan_grand)
    assert stopped_g is True
    assert r_g.status().state == "paused_alert"
    assert len(d_g.taps) == 0
    assert any(e.get("reason") == "own_grand_mismatch" and e.get("slot") == 1 for e in events_g)

    # 4. Support Grand mismatch pauses safely with support_grand_mismatch
    plan_sup_g = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan_sup_g.team_check.check_mystic_code = "never"
    plan_sup_g.team_check.check_own_servants = "never"
    plan_sup_g.team_check.check_support_servant = "always"
    plan_sup_g.assist.slot = 0
    plan_sup_g.assist.svt_id = plan_sup_g.team[0].svt_id
    plan_sup_g.assist.require_grand = True

    events_sg: list[dict] = []
    d_sg = _FakeDriver([f_team_plain])
    r_sg = BattleRunner(d_sg, cache, logs_dir=tmp_path, on_event=events_sg.append)
    with (
        patch.object(r_sg, "_sleep", return_value=None),
        patch.object(r_sg.vision, "is_team_slot_loaded", return_value=True),
        patch.object(r_sg.vision, "verify_team_servant", return_value=(True, 0.95)),
    ):
        stopped_sg = r_sg._handle_team(f_team_plain, plan_sup_g)
    assert stopped_sg is True
    assert r_sg.status().state == "paused_alert"
    assert len(d_sg.taps) == 0
    assert any(e.get("reason") == "support_grand_mismatch" for e in events_sg)

    # 5. Disabling assist.require_grand skips support Grand check even if support member.is_grand=True
    plan_sup_off = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan_sup_off.team_check.check_mystic_code = "never"
    plan_sup_off.team_check.check_own_servants = "never"
    plan_sup_off.team_check.check_support_servant = "always"
    plan_sup_off.team[0].is_support = True
    plan_sup_off.team[0].is_grand = True
    plan_sup_off.assist.slot = 0
    plan_sup_off.assist.svt_id = plan_sup_off.team[0].svt_id
    plan_sup_off.assist.require_grand = False

    events_so: list[dict] = []
    d_so = _FakeDriver([f_team_plain])
    r_so = BattleRunner(d_so, cache, logs_dir=tmp_path, on_event=events_so.append)
    with (
        patch.object(r_so, "_sleep", return_value=None),
        patch.object(r_so.vision, "is_team_slot_loaded", return_value=True),
        patch.object(r_so.vision, "verify_team_servant", return_value=(True, 0.95)),
    ):
        stopped_so = r_so._handle_team(f_team_plain, plan_sup_off)
    assert stopped_so is False
    assert len(d_so.taps) == 1
    assert not any(e.get("reason") == "support_grand_mismatch" for e in events_so)


def test_self_grand_three_ce_carousel_and_independent_toggles(tmp_path: Path) -> None:
    from unittest.mock import patch

    import cv2

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    rng = np.random.default_rng(4242)

    ce1 = rng.integers(25, 230, size=(68, 150, 3), dtype=np.uint8)
    ce2 = rng.integers(25, 230, size=(68, 150, 3), dtype=np.uint8)
    ce3 = rng.integers(25, 230, size=(68, 150, 3), dtype=np.uint8)
    for cid, img in ((9403990, ce1), (9309100, ce2), (9408800, ce3)):
        p = cache.asset_file_path("equip", cid, "equip_face", f"equip_{cid}")
        cv2.imwrite(str(p), img)
        cache.upsert_asset("equip", cid, "equip_face", f"equip_{cid}", f"https://local/{cid}", p)

    def _frame_with_slot1_ce(ce_img: np.ndarray) -> np.ndarray:
        f = _make_screen_with_template(mapper, "start_task_btn", "start_task.png")
        rz = cv2.resize(ce_img, (round(150 * 1.65), round(68 * 1.65)), interpolation=cv2.INTER_LINEAR)
        rh, rw = rz.shape[:2]
        f[710 : 710 + rh, 365 : 365 + rw] = rz
        return f

    # Simulate Grand 3-CE carousel rotating in swapped order: reward -> bond -> normal
    f_rot = [_frame_with_slot1_ce(ce3), _frame_with_slot1_ce(ce2), _frame_with_slot1_ce(ce1)]

    class _CarouselDriver(_FakeDriver):
        def __init__(self, seq: list[np.ndarray]) -> None:
            super().__init__(seq)
            self.idx = 0

        def capture(self) -> np.ndarray:
            self.idx = (self.idx + 1) % len(self._frames)
            return self._frames[self.idx]

    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan.team_check.check_mystic_code = "never"
    plan.team_check.check_support_servant = "never"
    plan.team_check.check_own_servants = "always"
    for m in plan.team:
        m.is_support = False
        m.check_ce = False
        m.is_grand = False
        if m.slot == 1:
            m.is_grand = True
            m.ce_id = 9403990
            m.ce_name_cn = "名侦探芙尔摩斯"
            m.check_ce = True
            m.bond_ce_id = 9309100
            m.bond_ce_name_cn = "无常果实"
            m.check_bond_ce = True
            m.reward_ce_id = 9408800
            m.reward_ce_name_cn = "异星之神"
            m.check_reward_ce = True

    # 1. All 3 CEs present across carousel rotation (in swapped order) -> PASSES!
    d1 = _CarouselDriver(f_rot)
    r1 = BattleRunner(d1, cache, logs_dir=tmp_path)
    with (
        patch.object(r1, "_sleep", return_value=None),
        patch.object(r1.vision, "verify_team_grand", return_value=(True, 0.91)),
    ):
        assert r1._handle_team(f_rot[0], plan) is False
    assert len(d1.taps) == 1

    # 2. Reward CE missing from carousel with check_reward_ce=True -> PAUSES with own_ce_mismatch!
    f_rot_no_ce3 = [_frame_with_slot1_ce(ce1), _frame_with_slot1_ce(ce2)]
    events2: list[dict] = []
    d2 = _CarouselDriver(f_rot_no_ce3)
    r2 = BattleRunner(d2, cache, logs_dir=tmp_path, on_event=events2.append)
    with (
        patch.object(r2, "_sleep", return_value=None),
        patch.object(r2.vision, "verify_team_grand", return_value=(True, 0.91)),
    ):
        assert r2._handle_team(f_rot_no_ce3[0], plan) is True
    assert len(d2.taps) == 0
    assert any(e.get("reason") == "own_ce_mismatch" and e.get("expected_ce_id") == 9408800 for e in events2)

    # 3. Independently disabling check_reward_ce on Slot 1 -> ce1 + ce2 PASS cleanly!
    for m in plan.team:
        if m.slot == 1:
            m.check_reward_ce = False
    d3 = _CarouselDriver(f_rot_no_ce3)
    r3 = BattleRunner(d3, cache, logs_dir=tmp_path)
    with (
        patch.object(r3, "_sleep", return_value=None),
        patch.object(r3.vision, "verify_team_grand", return_value=(True, 0.91)),
    ):
        assert r3._handle_team(f_rot_no_ce3[0], plan) is False
    assert len(d3.taps) == 1


def test_connecting_reconnect_taps_exact_retry_button_and_resets_watchdog(tmp_path: Path) -> None:
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    f_reconn = _make_screen_with_template(mapper, "reconnect", "reconnect.png")
    drv = _FakeDriver([f_reconn])
    runner = BattleRunner(drv, cache, logs_dir=tmp_path)
    runner._last_change_ts = 0.0

    st, _ = runner.vision.detect_stage(f_reconn)
    assert st == "connecting"
    with patch.object(runner, "_sleep", return_value=None):
        runner._handle_connecting(f_reconn)

    assert len(drv.taps) == 1
    # Must tap the right-side 'やり直す' button (x ~ 1170..1350), NOT dead center (960)!
    assert 1170 <= drv.taps[0][0] <= 1350
    assert 795 <= drv.taps[0][1] <= 895
    assert runner._last_change_ts > 0.0


def test_bond10_ce_popup_top_left_close_button(tmp_path: Path) -> None:
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    f_bond10 = _make_screen_with_template(mapper, "top_left_close", "close.png")
    drv = _FakeDriver([f_bond10])
    runner = BattleRunner(drv, cache, logs_dir=tmp_path)

    st, _ = runner.vision.detect_stage(f_bond10)
    assert st == "unknown"
    pt = runner.vision.detect_top_left_close(f_bond10)
    assert pt is not None
    assert 0 <= pt[0] <= 180 and 0 <= pt[1] <= 160


def test_swallowed_attack_tap_retries_without_skipping_turn(tmp_path: Path) -> None:
    """Reproduces Turn 2 (enemy_target only) where the 1st Attack tap is swallowed on Wave 2."""
    from unittest.mock import patch

    from backend.core.laplace.models import (
        BattlePlan,
        EnemyTargetAction,
        SkillAction,
        TurnPlan,
    )

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")
    f_cards = _make_screen_with_template(mapper, "back_btn", "back.png")

    plan = BattlePlan(
        name="Turn2 Attack Retry Regression",
        turns=[
            TurnPlan(
                turn_index=1,
                expected_wave=1,
                actions=[],
                cards=CardSelectionPlan(
                    slots=[CardSlotRule(kind="np", servant_slot=2, required=True)]
                ),
            ),
            TurnPlan(
                turn_index=2,
                expected_wave=2,
                actions=[EnemyTargetAction(enemy_index=1)],
                cards=CardSelectionPlan(
                    slots=[CardSlotRule(kind="np", servant_slot=0, required=True)]
                ),
            ),
            TurnPlan(
                turn_index=3,
                expected_wave=3,
                actions=[SkillAction(source="servant", slot=1, skill_index=0)],
                cards=CardSelectionPlan(
                    slots=[
                        CardSlotRule(kind="np", servant_slot=1, required=True),
                        CardSlotRule(kind="np", servant_slot=0, required=True),
                    ]
                ),
            ),
        ],
    )

    attack_pt = mapper.get_point("attack_btn")

    class _SwallowAttackDriver(_FakeDriver):
        def __init__(self, swallow_count: int) -> None:
            super().__init__([f_main])
            self.swallow_remaining = swallow_count
            self.attack_taps = 0
            self.in_cards = False

        def capture(self) -> np.ndarray:
            return f_cards if self.in_cards else f_main

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if (x, y) == attack_pt:
                self.attack_taps += 1
                if self.swallow_remaining > 0:
                    self.swallow_remaining -= 1
                else:
                    self.in_cards = True

    # Case 1: 1st Attack tap on Turn 2 is swallowed -> retries Attack inside Turn 2 & enters cards!
    drv1 = _SwallowAttackDriver(swallow_count=1)
    events1: list[dict] = []
    runner1 = BattleRunner(drv1, cache, logs_dir=tmp_path, on_event=events1.append)
    runner1._turn_counter = 1  # Already completed Turn 1
    runner1._last_np_gauges = [0, 20, 20]  # Stale Turn 1 NP gauge must NOT block Turn 2 NP!

    with (
        patch.object(runner1, "_sleep", return_value=None),
        patch.object(
            runner1,
            "_wait_for_stage",
            side_effect=lambda exp, timeout=10.0: drv1.in_cards if exp == "battle_cards" else True,
        ),
    ):
        runner1._handle_battle_main(plan, 2, runner1._last_np_gauges, RunConfig(action_delay_sec=0.01))

    assert runner1._turn_counter == 2  # Never jumped to Turn 3!
    assert drv1.attack_taps == 2  # Retried Attack once and entered battle_cards
    assert drv1.in_cards is True
    # Stale Turn 1 [0, 20, 20] was refreshed to [None, None, None] from post-skill frame
    assert runner1._last_np_gauges == [None, None, None]

    # Case 2: Even if ALL 4 retries miss and main loop re-enters _handle_battle_main on Wave 2,
    # _turn_counter must STAY at 2 (never execute Turn 3 skills on Wave 2)!
    drv2 = _SwallowAttackDriver(swallow_count=4)
    events2: list[dict] = []
    runner2 = BattleRunner(drv2, cache, logs_dir=tmp_path, on_event=events2.append)
    runner2._turn_counter = 1

    with (
        patch.object(runner2, "_sleep", return_value=None),
        patch.object(
            runner2,
            "_wait_for_stage",
            side_effect=lambda exp, timeout=10.0: drv2.in_cards if exp == "battle_cards" else True,
        ),
    ):
        runner2._handle_battle_main(plan, 2, [None, None, None], RunConfig(action_delay_sec=0.01))
        assert runner2._turn_counter == 2
        assert drv2.in_cards is False
        # Re-entering battle_main must retry Attack for Turn 2 instead of advancing to Turn 3!
        runner2._handle_battle_main(plan, 2, [None, None, None], RunConfig(action_delay_sec=0.01))

    assert runner2._turn_counter == 2
    assert drv2.in_cards is True
    assert not any("执行 Turn 3" in str(e.get("message", "")) for e in events2)


def test_battle_cards_retries_missed_np_tap_before_command_fallback(tmp_path: Path) -> None:
    """If the 1st tap on an NP card is swallowed, retry the NP tap instead of dropping to 3 cmds."""
    from unittest.mock import patch

    from backend.core.laplace.models import BattlePlan, TurnPlan

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    f_cards = _make_screen_with_template(mapper, "back_btn", "back.png")
    f_anim = np.zeros((1080, 1920, 3), dtype=np.uint8)
    np0_pt = mapper.get_point("np_cards", 0)

    class _SwallowFirstNpDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_cards])
            self.np0_taps = 0
            self.left_cards = False

        def capture(self) -> np.ndarray:
            return f_anim if self.left_cards else f_cards

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if (x, y) == np0_pt:
                self.np0_taps += 1
                # 1st tap swallowed by animation; 2nd retry tap registers and leaves battle_cards!
                if self.np0_taps >= 2:
                    self.left_cards = True

    plan = BattlePlan(
        name="NP Retry Test",
        turns=[
            TurnPlan(
                turn_index=2,
                expected_wave=2,
                actions=[],
                cards=CardSelectionPlan(
                    slots=[CardSlotRule(kind="np", servant_slot=0, required=True)]
                ),
            )
        ],
    )

    drv = _SwallowFirstNpDriver()
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)
    runner._turn_counter = 2
    runner._turn_actions_done = True

    with patch.object(runner, "_sleep", return_value=None):
        stopped = runner._handle_battle_cards(f_cards, plan, [None, None, None], RunConfig())

    assert stopped is False
    assert drv.np0_taps == 2
    assert drv.left_cards is True
    assert runner._turn_actions_done is False
    assert any("优先补点计划宝具卡" in str(e.get("message", "")) for e in events)
    assert not any("降级重选 3 张指令卡" in str(e.get("message", "")) for e in events)


def test_enemy_target_popup_dismissed_and_granular_progress_emitted(tmp_path: Path) -> None:
    """Reproduces Raid Boss detail modal opening on top of battle_main (Attack still visible)
    and verifies granular skill/card progress events are emitted in real time."""
    from unittest.mock import patch

    from backend.core.laplace.models import (
        BattlePlan,
        EnemyTargetAction,
        SkillAction,
        TeamMember,
        TurnPlan,
    )

    mapper = CoordinateMapper("CN", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    # Build CN battle_main frame + battle_main WITH enemy status popup 'X' overlaid (Attack still visible!)
    ui_cn = PROJECT_ROOT / "backend" / "assets" / "ui" / "cn"
    atk_tpl = load_image(ui_cn / "attack.png")
    back_tpl = load_image(ui_cn / "back.png")
    x_tpl = load_image(ui_cn / "x.png")
    assert atk_tpl is not None and back_tpl is not None and x_tpl is not None

    f_main = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ax1, ay1, _, _ = mapper.get_roi("attack_btn")
    f_main[ay1 + 5 : ay1 + 5 + atk_tpl.shape[0], ax1 + 5 : ax1 + 5 + atk_tpl.shape[1]] = atk_tpl

    f_main_popup = f_main.copy()
    mx1, my1, _, _ = mapper.get_roi("modal_close_x")
    # Stamp X button near empirical (1680, 141) inside modal_close_x ROI
    f_main_popup[my1 + 90 : my1 + 90 + x_tpl.shape[0], mx1 + 180 : mx1 + 180 + x_tpl.shape[1]] = x_tpl

    f_cards = np.zeros((1080, 1920, 3), dtype=np.uint8)
    bx1, by1, _, _ = mapper.get_roi("back_btn")
    f_cards[by1 + 5 : by1 + 5 + back_tpl.shape[0], bx1 + 5 : bx1 + 5 + back_tpl.shape[1]] = back_tpl

    f_anim = np.zeros((1080, 1920, 3), dtype=np.uint8)

    enemy1_pt = mapper.get_point("enemy_targets", 1)
    skill_pt = mapper.get_point("servant_skills", 6)  # slot 2 skill 0
    attack_pt = mapper.get_point("attack_btn")

    class _PopupDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_main])
            self.mapper = mapper
            self.popup_open = False
            self.in_cards = False
            self.cards_left = False
            self.popup_closed_before_skill = False
            self.card_taps = 0

        def capture(self) -> np.ndarray:
            if self.cards_left:
                return f_anim
            if self.in_cards:
                return f_cards
            return f_main_popup if self.popup_open else f_main

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if (x, y) == enemy1_pt:
                # Tapping Raid Boss HP bar pops open "Buff & Debuff" detail modal!
                self.popup_open = True
            elif self.popup_open and mx1 <= x <= mx1 + 320 and my1 <= y <= my1 + 200:
                self.popup_open = False
            elif (x, y) == skill_pt:
                self.popup_closed_before_skill = not self.popup_open
            elif (x, y) == attack_pt and not self.popup_open:
                self.in_cards = True
            elif self.in_cards:
                self.card_taps += 1
                if self.card_taps >= 3:
                    self.cards_left = True

    plan = BattlePlan(
        name="CN Raid Boss Popup Guard",
        server="CN",
        team=[
            TeamMember(slot=2, svt_id=300800, name_cn="恩奇都"),
        ],
        turns=[
            TurnPlan(
                turn_index=1,
                expected_wave=1,
                actions=[
                    EnemyTargetAction(enemy_index=1),
                    SkillAction(source="servant", slot=2, svt_id=300800, skill_index=0),
                ],
                cards=CardSelectionPlan(
                    slots=[CardSlotRule(kind="np", servant_slot=2, required=True)]
                ),
            )
        ],
    )

    drv = _PopupDriver()
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

    with patch.object(runner, "_sleep", return_value=None):
        runner._handle_battle_main(plan, 1, [None, None, None], RunConfig(action_delay_sec=0.01))
        assert drv.popup_closed_before_skill is True
        assert drv.in_cards is True
        runner._handle_battle_cards(f_cards, plan, [None, None, None], RunConfig(action_delay_sec=0.01))

    # Verify popup close was logged and granular progress updates covered both skills and cards
    assert any("详情弹窗" in str(e.get("message", "")) for e in events)
    progress_statuses = [e["status"] for e in events if e.get("type") == "progress"]
    action_labels = [s.get("current_action_label") for s in progress_statuses if s.get("current_action_label")]
    assert any("切集火→敌方2号" in lbl for lbl in action_labels)
    assert any("3号·恩奇都 S1" in lbl for lbl in action_labels)
    assert any("进入选卡" in lbl for lbl in action_labels)
    card_indices = [s.get("current_card_index") for s in progress_statuses if s.get("current_stage") == "battle_cards"]
    assert 1 in card_indices and 2 in card_indices and 3 in card_indices
    action_debug_events = [
        e for e in events if e.get("type") == "debug" and e.get("source") == "engine.action"
    ]
    assert any(
        e.get("detail", {}).get("kind") == "enemy_target"
        and e.get("detail", {}).get("tap") == [enemy1_pt[0], enemy1_pt[1]]
        for e in action_debug_events
    )


def test_enemy_target_coordinates_match_fgo_right_to_left_order() -> None:
    """FGO/Chaldea enemyTarget 0..2 runs front-to-back (right-to-left on screen)."""
    for server in ("JP", "CN"):
        mapper = CoordinateMapper(server, screen_size=(1920, 1080))
        p0 = mapper.get_point("enemy_targets", 0)
        p1 = mapper.get_point("enemy_targets", 1)
        p2 = mapper.get_point("enemy_targets", 2)
        assert p0 == (812, 105)
        assert p1 == (512, 105)
        assert p2 == (212, 105)
        assert p0[0] > p1[0] > p2[0]


def test_loading_and_reconnect_never_restart_game_and_handle_centered_retry(tmp_path: Path) -> None:
    """Prolonged JP loading or disconnect dialogs must wait/click 'やり直す', never force-restart."""
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    class _CountingDriver(_FakeDriver):
        def __init__(self, frames: list[np.ndarray]) -> None:
            super().__init__(frames)
            self.restarts = 0

        def restart_game(self) -> None:
            self.restarts += 1

    # 1. Prolonged 'loading' screen (> stuck_timeout_sec) MUST NOT call restart_game() or pause!
    f_loading = _make_screen_with_template(mapper, "tips_loading", "tips.png")
    drv_load = _CountingDriver([f_loading])
    events_load: list[dict] = []
    runner_load = BattleRunner(drv_load, cache, logs_dir=tmp_path, on_event=events_load.append)
    st, _ = runner_load.vision.detect_stage(f_loading)
    assert st == "loading"

    cfg = RunConfig(stuck_timeout_sec=15.0)
    # Simulate waiting 60s on TIPS/LOADING screen
    assert runner_load._check_stuck_watchdog(f_loading, "loading", cfg) is False
    runner_load._loading_wait_since = time.monotonic() - 60.0
    runner_load._loading_wait_last_log = time.monotonic() - 60.0
    runner_load._last_change_ts = time.monotonic() - 60.0
    assert runner_load._check_stuck_watchdog(f_loading, "loading", cfg) is False
    assert drv_load.restarts == 0
    assert runner_load.status().state != "paused_alert"
    assert any("加载/通信中" in str(e.get("message", "")) for e in events_load)

    # 2. Centered 1-button 'やり直す' dialog (x ~ 960, y ~ 845) matches via reconnect_wide ROI
    f_reconn_center = np.zeros((1080, 1920, 3), dtype=np.uint8)
    reconn_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "reconnect.png")
    assert reconn_tpl is not None
    rh, rw = reconn_tpl.shape[:2]
    f_reconn_center[815 : 815 + rh, 902 : 902 + rw] = reconn_tpl

    drv_rc = _CountingDriver([f_reconn_center])
    runner_rc = BattleRunner(drv_rc, cache, logs_dir=tmp_path)
    st_rc, _ = runner_rc.vision.detect_stage(f_reconn_center)
    assert st_rc == "connecting"
    with patch.object(runner_rc, "_sleep", return_value=None):
        runner_rc._handle_connecting(f_reconn_center)
    assert len(drv_rc.taps) == 1
    assert 900 <= drv_rc.taps[0][0] <= 1020
    assert 815 <= drv_rc.taps[0][1] <= 880
    assert drv_rc.restarts == 0

    # 3. Truly frozen unknown screen with default auto_restart_on_stuck=False pauses safely (no restart!)
    f_unknown = np.zeros((1080, 1920, 3), dtype=np.uint8)
    drv_unk = _CountingDriver([f_unknown])
    events_unk: list[dict] = []
    runner_unk = BattleRunner(drv_unk, cache, logs_dir=tmp_path, on_event=events_unk.append)
    assert runner_unk._check_stuck_watchdog(f_unknown, "unknown", cfg) is False
    runner_unk._last_change_ts = time.monotonic() - 60.0
    paused = runner_unk._check_stuck_watchdog(f_unknown, "unknown", cfg)
    assert paused is True
    assert drv_unk.restarts == 0
    assert runner_unk.status().state == "paused_alert"
    assert any(e.get("type") == "alert" and e.get("reason") == "screen_stuck" for e in events_unk)
    assert list((tmp_path / "stuck").glob("stuck_*.png"))


def test_first_battle_settings_disables_skill_confirm_and_enables_battle_speed(
    tmp_path: Path,
) -> None:
    """First battle entry must turn OFF Skill Confirmation before Turn 1 skills (without an extra
    Attack -> Back round-trip) and piggyback 2x Battle Speed verification on first battle_cards."""
    from unittest.mock import patch

    from backend.core.laplace.models import BattlePlan, SkillAction, TurnPlan

    def _run_for_server(server: str) -> None:
        mapper = CoordinateMapper(server, screen_size=(1920, 1080))  # type: ignore[arg-type]
        cache = AtlasCacheStore(tmp_path / f"index_{server}.sqlite", tmp_path / f"assets_{server}")
        ui_dir = PROJECT_ROOT / "backend" / "assets" / "ui" / server.lower()

        def _stamp(canvas: np.ndarray, tpl_name: str, x: int, y: int) -> None:
            tpl = load_image(ui_dir / tpl_name)
            assert tpl is not None, f"Missing {server}/{tpl_name}"
            h, w = tpl.shape[:2]
            canvas[y : y + h, x : x + w] = tpl

        def _build_main() -> np.ndarray:
            f = np.zeros((1080, 1920, 3), dtype=np.uint8)
            _stamp(f, "attack.png", 1682, 959)
            _stamp(f, "fight_menu_button.png", 1754, 279)
            return f

        def _build_menu(skill_confirm_on: bool) -> np.ndarray:
            f = np.zeros((1080, 1920, 3), dtype=np.uint8)
            _stamp(f, "attack.png", 1682, 959)
            _stamp(f, "fight_menu.png", 1285, 337)
            _stamp(f, "on.png" if skill_confirm_on else "off.png", 1320, 540)
            _stamp(f, "x.png", 1737, 130)
            return f

        def _build_cards(speed_fast: bool) -> np.ndarray:
            f = np.zeros((1080, 1920, 3), dtype=np.uint8)
            _stamp(f, "back.png", 1731, 997)
            _stamp(f, "speed_on.png" if speed_fast else "speed_off.png", 1672, 70)
            return f

        attack_pt = mapper.get_point("attack_btn")
        back_pt = mapper.get_point("back_btn")
        skill0_pt = mapper.get_point("servant_skills", 0)
        f_anim = np.zeros((1080, 1920, 3), dtype=np.uint8)

        class _BattleSettingsDriver(_FakeDriver):
            def __init__(self) -> None:
                super().__init__([_build_main()])
                self.mapper = mapper
                self.menu_open = False
                self.in_cards = False
                self.skill_confirm_on = True
                self.speed_fast = False
                self.skill_tapped_without_confirm = False
                self.menu_open_count = 0
                self.attack_taps = 0
                self.back_taps = 0
                self.speed_taps = 0
                self.card_taps = 0

            def capture(self) -> np.ndarray:
                if self.in_cards:
                    if self.card_taps >= 3:
                        return f_anim
                    return _build_cards(self.speed_fast)
                if self.menu_open:
                    return _build_menu(self.skill_confirm_on)
                return _build_main()

            def tap(self, x: int, y: int) -> None:
                self.taps.append((x, y))
                if not self.in_cards and not self.menu_open:
                    if 1710 <= x <= 1885 and 240 <= y <= 385:
                        self.menu_open = True
                        self.menu_open_count += 1
                    elif (x, y) == attack_pt:
                        self.in_cards = True
                        self.attack_taps += 1
                    elif (x, y) == skill0_pt:
                        self.skill_tapped_without_confirm = not self.skill_confirm_on
                elif self.menu_open:
                    if 1270 <= x <= 1430 and 505 <= y <= 630:
                        self.skill_confirm_on = not self.skill_confirm_on
                    elif 1690 <= x <= 1845 and 95 <= y <= 230:
                        self.menu_open = False
                elif self.in_cards:
                    if 1585 <= x <= 1825 and 50 <= y <= 155:
                        self.speed_fast = not self.speed_fast
                        self.speed_taps += 1
                    elif (x, y) == back_pt:
                        self.in_cards = False
                        self.back_taps += 1
                    else:
                        self.card_taps += 1

        plan = BattlePlan(
            name=f"First Battle Settings {server}",
            server=server,  # type: ignore[arg-type]
            turns=[
                TurnPlan(
                    turn_index=1,
                    expected_wave=1,
                    actions=[SkillAction(source="servant", slot=0, skill_index=0)],
                )
            ],
        )

        drv = _BattleSettingsDriver()
        events: list[dict] = []
        runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)
        cfg = RunConfig(action_delay_sec=0.01)

        with patch.object(runner, "_sleep", return_value=None):
            runner._handle_battle_main(plan, 1, [None, None, None], cfg, frame=_build_main())

        assert drv.skill_confirm_on is False
        assert drv.skill_tapped_without_confirm is True
        assert drv.menu_open_count == 1
        # No extra Attack -> Back round-trip before Turn 1 skills!
        assert drv.attack_taps == 1
        assert drv.back_taps == 0
        assert drv.in_cards is True  # Ended Turn 1 inside battle_cards ready for card selection
        assert any("自动点击关闭" in str(e.get("message", "")) for e in events)

        # Entering battle_cards for Turn 1 piggybacks 2x Battle Speed check
        with patch.object(runner, "_sleep", return_value=None):
            stopped = runner._handle_battle_cards(drv.capture(), plan, [0, 0, 0], cfg)
        assert stopped is False
        assert drv.speed_fast is True
        assert drv.speed_taps == 1
        assert any("倍速快进" in str(e.get("message", "")) for e in events)

        # Second battle run in the same session should skip both first-battle checks completely!
        drv.in_cards = False
        drv.card_taps = 0
        runner._reset_battle_state(plan)
        with patch.object(runner, "_sleep", return_value=None):
            runner._handle_battle_main(plan, 1, [None, None, None], cfg, frame=_build_main())
            runner._handle_battle_cards(drv.capture(), plan, [0, 0, 0], cfg)
        assert drv.menu_open_count == 1
        assert drv.speed_taps == 1

    for srv in ("JP", "CN"):
        _run_for_server(srv)


def test_battle_speed_retries_once_when_first_card_frame_fading_in(tmp_path: Path) -> None:
    """If the top-right BATTLE SPEED badge is still fading in on the initial battle_cards frame,
    `_ensure_battle_speed_fast` retries once on a fresh capture and flips normal -> fast."""
    from unittest.mock import patch

    cache = AtlasCacheStore(tmp_path / "fade.sqlite", tmp_path / "fade_assets")
    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"

    f_blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    f_normal = np.zeros((1080, 1920, 3), dtype=np.uint8)
    f_fast = np.zeros((1080, 1920, 3), dtype=np.uint8)
    sp_off = load_image(ui_jp / "speed_off.png")
    sp_on = load_image(ui_jp / "speed_on.png")
    assert sp_off is not None and sp_on is not None
    f_normal[70 : 70 + sp_off.shape[0], 1672 : 1672 + sp_off.shape[1]] = sp_off
    f_fast[70 : 70 + sp_on.shape[0], 1672 : 1672 + sp_on.shape[1]] = sp_on

    class _FadeSpeedDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_normal])
            self.speed_fast = False

        def capture(self) -> np.ndarray:
            return f_fast if self.speed_fast else f_normal

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if 1585 <= x <= 1825 and 50 <= y <= 155:
                self.speed_fast = True

    drv = _FadeSpeedDriver()
    runner = BattleRunner(drv, cache, logs_dir=tmp_path)
    with patch.object(runner, "_sleep", return_value=None):
        runner._ensure_battle_speed_fast(f_blank)

    assert drv.speed_fast is True
    assert runner._battle_speed_checked is True


def test_vision_fast_stage_probe_and_post_battle_skip() -> None:
    """`is_stage` matches target stages directly and `detect_stage(..., include_post_battle=False)`
    skips expensive post-battle Run Again / Friend Request matching."""
    from backend.core.vision.recognizer import BattleVision

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = BattleVision(mapper)
    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"

    def _stamped(tpl_name: str, x: int, y: int) -> np.ndarray:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        tpl = load_image(ui_jp / tpl_name)
        assert tpl is not None
        f[y : y + tpl.shape[0], x : x + tpl.shape[1]] = tpl
        return f

    f_main = _stamped("attack.png", 1682, 959)
    f_cards = _stamped("back.png", 1731, 997)
    f_run_again = _stamped("run_again.png", 1050, 810)

    assert vision.is_stage(f_main, "battle_main") is True
    assert vision.is_stage(f_main, "battle_cards") is False
    assert vision.is_stage(f_cards, "battle_cards") is True
    assert vision.is_stage(f_cards, "battle_main") is False

    stage_full, _ = vision.detect_stage(f_run_again, include_post_battle=True)
    stage_skip, _ = vision.detect_stage(f_run_again, include_post_battle=False)
    assert stage_full == "settlement"
    assert stage_skip == "unknown"


def test_battle_cards_enables_battle_speed_when_turn1_has_no_skills(tmp_path: Path) -> None:
    """When Turn 1 has no skills (or runner enters directly on battle_cards), battle_cards flips speed."""
    from unittest.mock import patch

    from backend.core.laplace.models import BattlePlan, TurnPlan

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"

    def _cards(fast: bool) -> np.ndarray:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        back = load_image(ui_jp / "back.png")
        sp = load_image(ui_jp / ("speed_on.png" if fast else "speed_off.png"))
        assert back is not None and sp is not None
        f[997 : 997 + back.shape[0], 1731 : 1731 + back.shape[1]] = back
        f[70 : 70 + sp.shape[0], 1672 : 1672 + sp.shape[1]] = sp
        return f

    f_anim = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _CardsSpeedDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([_cards(False)])
            self.speed_fast = False
            self.card_taps = 0

        def capture(self) -> np.ndarray:
            if self.card_taps >= 3:
                return f_anim
            return _cards(self.speed_fast)

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if 1585 <= x <= 1825 and 50 <= y <= 155:
                self.speed_fast = True
            else:
                self.card_taps += 1

    plan = BattlePlan(
        name="No-Skill Turn 1 Speed Check",
        turns=[TurnPlan(turn_index=1, expected_wave=1, actions=[])],
    )
    drv = _CardsSpeedDriver()
    runner = BattleRunner(drv, cache, logs_dir=tmp_path)
    runner._turn_counter = 1
    runner._turn_actions_done = True

    with patch.object(runner, "_sleep", return_value=None):
        stopped = runner._handle_battle_cards(_cards(False), plan, [0, 0, 0], RunConfig())

    assert stopped is False
    assert drv.speed_fast is True
    assert runner._battle_speed_checked is True


def test_settlement_auto_rejects_non_friend_request_and_continues(tmp_path: Path) -> None:
    """When a non-friend support triggers the post-battle Friend Request screen,
    BattleRunner must detect it, tap bottom-left Reject ('終了する / 结束'), and reach Run Again."""
    from unittest.mock import patch

    def _run_for_server(srv: str) -> None:
        mapper = CoordinateMapper(srv, screen_size=(1920, 1080))  # type: ignore[arg-type]
        cache = AtlasCacheStore(tmp_path / f"fr_{srv}.sqlite", tmp_path / f"fr_{srv}_assets")
        ui_dir = PROJECT_ROOT / "backend" / "assets" / "ui" / srv.lower()

        def _stamp(tpl_name: str, x: int, y: int, base: np.ndarray | None = None) -> np.ndarray:
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8) if base is None else base
            tpl = load_image(ui_dir / tpl_name)
            assert tpl is not None, f"Missing {srv}/{tpl_name}"
            h, w = tpl.shape[:2]
            frame[y : y + h, x : x + w] = tpl
            return frame

        # Frame 1: Drops screen with 'next.png'
        f_drops = _stamp("next.png", 1560, 940)
        # Frame 2: Post-battle Friend Request screen ('終了する/结束' left + 'フレンド申請する/申请好友' right)
        f_friend_req = _stamp("friend_apply.png", 408, 896)
        _stamp("friend_apply_1.png", 1250, 890, f_friend_req)
        # Frame 3: Run Again dialog ('連続出撃 / 连续出击')
        f_run_again = _stamp("run_again.png", 1050, 810)

        class _FriendReqDriver(_FakeDriver):
            def __init__(self) -> None:
                super().__init__([f_drops, f_friend_req, f_run_again])
                self.mapper = mapper
                self.phase = 0
                self.rejected_friend_req = False
                self.accidentally_applied = False

            def capture(self) -> np.ndarray:
                return self._frames[self.phase]

            def tap(self, x: int, y: int) -> None:
                self.taps.append((x, y))
                if self.phase == 0 and x >= 1480 and y >= 890:
                    self.phase = 1
                elif self.phase == 1:
                    if 120 <= x <= 880 and 760 <= y <= 1020:
                        self.rejected_friend_req = True
                        self.phase = 2
                    elif x >= 960 and 760 <= y <= 1020:
                        self.accidentally_applied = True

        plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server=srv)  # type: ignore[arg-type]
        drv = _FriendReqDriver()
        events: list[dict] = []
        runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

        with patch.object(runner, "_sleep", return_value=None):
            runner.start(plan, RunConfig(target_runs=1, action_delay_sec=0.01))
            deadline = time.monotonic() + 5.0
            while runner.is_running() and time.monotonic() < deadline:
                time.sleep(0.02)

        st = runner.status()
        assert st.state == "finished"
        assert st.runs_completed == 1
        assert drv.rejected_friend_req is True
        assert drv.accidentally_applied is False
        assert any("好友申请界面" in str(e.get("message", "")) for e in events)

    for srv in ("JP", "CN"):
        _run_for_server(srv)


def test_runner_emits_non_blocking_notice_on_droidcast_degradation_and_keeps_farming(
    tmp_path: Path,
) -> None:
    """When DroidCast fails to auto-recover and degrades to adb_screencap, BattleRunner must
    emit a deduplicated non-blocking `notice` modal event and continue farming to completion."""
    from unittest.mock import patch

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    ui_dir = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"
    tpl = load_image(ui_dir / "run_again.png")
    assert tpl is not None
    f_again = np.zeros((1080, 1920, 3), dtype=np.uint8)
    h, w = tpl.shape[:2]
    f_again[810 : 810 + h, 1050 : 1050 + w] = tpl

    class _DegradedDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_again])
            self.mapper = mapper
            self.prefer_droidcast = True

        def stats(self) -> DeviceStats:
            return DeviceStats(
                connected=True,
                serial="fake:5555",
                server="JP",
                capture_backend="adb_screencap",
                width=3840,
                height=2160,
                last_capture_ms=2150.0,
                degraded_reason="DroidCast HTTP capture error: WinError 10061",
            )

    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    drv = _DegradedDriver()
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

    with patch.object(runner, "_sleep", return_value=None):
        runner.start(plan, RunConfig(target_runs=1, action_delay_sec=0.01))
        deadline = time.monotonic() + 5.0
        while runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.02)

    st = runner.status()
    # Crucially: farming finished normally and was NOT paused or interrupted!
    assert st.state == "finished"
    assert st.runs_completed == 1
    assert st.notice_id == 1
    assert st.notice_reason == "droidcast_degraded"
    assert st.notice_title and "DroidCast" in st.notice_title
    assert st.notice_detail and "重启模拟器" in st.notice_detail

    notices = [e for e in events if e.get("type") == "notice"]
    assert len(notices) == 1
    assert notices[0].get("non_blocking") is True
    assert notices[0].get("reason") == "droidcast_degraded"
    assert not any(e.get("type") == "alert" for e in events)


def test_runner_emits_deduplicated_slow_capture_notice_without_stopping(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "slow.sqlite", tmp_path / "slow_assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    class _SlowDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_blank])
            self.mapper = mapper
            self.prefer_droidcast = True
            self.backend_name = "droidcast"
            self.cap_ms = 1850.0

        def stats(self) -> DeviceStats:
            return DeviceStats(
                connected=True,
                serial="fake:5555",
                server="JP",
                capture_backend=self.backend_name,
                width=1920,
                height=1080,
                last_capture_ms=self.cap_ms,
            )

    drv = _SlowDriver()
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

    for _ in range(12):
        runner._check_runtime_health()

    notices = [e for e in events if e.get("type") == "notice"]
    assert len(notices) == 1
    assert notices[0].get("reason") == "slow_capture_persistent"
    assert notices[0].get("non_blocking") is True
    assert not runner._stop_event.is_set()
    assert not runner._alert_triggered


def test_full_bond_stop_pauses_with_alert(tmp_path: Path) -> None:
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    frame = _make_screen_with_template(mapper, "next_btn", "next.png")
    jb_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "jbMax.png")
    assert jb_tpl is not None
    jh, jw = jb_tpl.shape[:2]
    jx1, jy1, jx2, jy2 = mapper.map_rect((140, 720, 1740, 795), "center")
    px = jx1 + 120
    py = jy1 + max(0, (jy2 - jy1 - jh) // 2)
    assert px + jw <= jx2 and py + jh <= jy2
    frame[py : py + jh, px : px + jw] = jb_tpl

    cache = AtlasCacheStore(tmp_path / "bond.sqlite", tmp_path / "bond_assets")
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")

    # Case 1: stop_on_full_bond=True -> pauses with popup alert (NOT overwritten to finished!)
    driver = _FakeDriver([frame])
    events: list[dict] = []
    runner = BattleRunner(driver, cache, logs_dir=tmp_path, on_event=events.append)
    runner.start(plan, RunConfig(target_runs=5, stop_on_full_bond=True, action_delay_sec=0.01))

    deadline = time.monotonic() + 5.0
    while runner.is_running() and time.monotonic() < deadline:
        time.sleep(0.05)

    st = runner.status()
    assert st.state == "paused_alert"
    assert st.current_stage == "settlement"
    assert st.alert_reason == "full_bond"
    assert st.alert_title is not None and "羁绊已满" in st.alert_title
    assert st.alert_detail is not None and "满羁绊自动停机" in st.alert_detail
    assert len(driver.taps) == 0
    alerts = [e for e in events if e.get("type") == "alert"]
    assert len(alerts) == 1
    assert alerts[0].get("reason") == "full_bond"
    assert alerts[0].get("title") == st.alert_title
    assert alerts[0].get("detail") == st.alert_detail

    # Case 2: stop_on_full_bond=False -> does not trigger alert, taps next to continue settlement
    driver2 = _FakeDriver([frame])
    events2: list[dict] = []
    runner2 = BattleRunner(driver2, cache, logs_dir=tmp_path, on_event=events2.append)
    with patch.object(runner2, "_sleep", return_value=None):
        stopped = runner2._handle_settlement(
            frame, plan, RunConfig(target_runs=5, stop_on_full_bond=False)
        )
    assert stopped is False
    assert len(driver2.taps) == 1
    assert not any(e.get("type") == "alert" for e in events2)


def test_master_skill_waits_for_bar_open_and_retries_target_selector(tmp_path: Path) -> None:
    """Reproduces device lag on Wave 3 Master Skill:
    1) 1st master toggle tap is dropped -> runner retries toggle until skill bar visually opens;
    2) 1st master skill tap is dropped -> runner sees Attack still visible, does NOT blind-tap
       ally_target (which would open the servant's detail popup!), sees bar already open, and
       retries the master skill tap until target selector opens, then taps ally_target cleanly.
    """
    from unittest.mock import patch

    from backend.core.laplace.models import BattlePlan, SkillAction, TurnPlan

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")

    # Frame with Master Skill bar visibly opened (bright icons inside master_skill_bar ROI)
    f_bar_open = f_main.copy()
    bx1, by1, bx2, by2 = mapper.get_roi("master_skill_bar")
    f_bar_open[by1:by2, bx1:bx2] = (180, 210, 240)

    # Frame with target selector modal open (Attack dimmed/absent)
    f_target_modal = np.zeros((1080, 1920, 3), dtype=np.uint8)

    toggle_pt = mapper.get_point("master_skill_toggle")
    ms2_pt = mapper.get_point("master_skills", 1)
    ally0_pt = mapper.get_point("ally_targets", 0)

    class _LaggyMasterSkillDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_main])
            self.mapper = mapper
            self.toggle_taps = 0
            self.skill_taps = 0
            self.bar_open = False
            self.target_modal_open = False
            self.ally_tapped_on_modal = False

        def capture(self) -> np.ndarray:
            if self.target_modal_open:
                return f_target_modal
            if self.bar_open:
                return f_bar_open
            return f_main

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if (x, y) == toggle_pt:
                self.toggle_taps += 1
                # 1st toggle tap dropped under lag; 2nd opens the Master Skill bar
                if self.toggle_taps >= 2:
                    self.bar_open = True
            elif (x, y) == ms2_pt and self.bar_open:
                self.skill_taps += 1
                # 1st skill tap dropped; 2nd opens target selector modal
                if self.skill_taps >= 2:
                    self.target_modal_open = True
            elif (x, y) == ally0_pt:
                assert self.target_modal_open, "Must NEVER tap ally_target while battle_main is active!"
                self.ally_tapped_on_modal = True
                self.target_modal_open = False
                self.bar_open = False

    drv = _LaggyMasterSkillDriver()
    cache = AtlasCacheStore(tmp_path / "ms.sqlite", tmp_path / "ms_assets")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

    clock = [100.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.35
        return clock[0]

    act = SkillAction(source="master", skill_index=1, needs_ally_target=True, ally_target=0)
    plan = BattlePlan(
        name="Master Skill Lag Guard",
        server="JP",
        turns=[TurnPlan(turn_index=1, expected_wave=1, actions=[act])],
    )
    runner._turn_counter = 3

    with (
        patch.object(runner, "_sleep", return_value=None),
        patch("backend.core.engine.runner.time.monotonic", side_effect=_fake_monotonic),
    ):
        runner._execute_action(
            act,
            RunConfig(action_delay_sec=0.01),
            step_index=3,
            total_steps=4,
            action_label="御主S2→1号",
        )

    assert drv.toggle_taps == 2  # Retried toggle once, did NOT close bar on skill retry!
    assert drv.skill_taps == 2  # Retried skill tap after selector failed to open
    assert drv.ally_tapped_on_modal is True
    assert any("御主技能栏未检测到展开" in str(e.get("message", "")) for e in events)
    assert any("未检测到目标选择界面" in str(e.get("message", "")) for e in events)
    assert plan.name == "Master Skill Lag Guard"


def test_targeted_skill_skips_ally_tap_if_selector_never_opens(tmp_path: Path) -> None:
    """If a targeted skill fails to open the target selector even after retry, never tap
    `ally_targets` on `battle_main` (which would open the servant's detail modal)."""
    from unittest.mock import patch

    from backend.core.laplace.models import SkillAction

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")
    ally0_pt = mapper.get_point("ally_targets", 0)

    drv = _FakeDriver([f_main])
    drv.mapper = mapper
    cache = AtlasCacheStore(tmp_path / "skip.sqlite", tmp_path / "skip_assets")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)
    runner._turn_counter = 3

    clock = [200.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.5
        return clock[0]

    act = SkillAction(source="servant", slot=1, skill_index=2, needs_ally_target=True, ally_target=0)
    with (
        patch.object(runner, "_sleep", return_value=None),
        patch("backend.core.engine.runner.time.monotonic", side_effect=_fake_monotonic),
    ):
        runner._execute_action(
            act,
            RunConfig(action_delay_sec=0.01),
            step_index=2,
            total_steps=4,
            action_label="2号 S3→1号",
        )

    assert ally0_pt not in drv.taps
    assert any("跳过目标点击以避免误触详情弹窗" in str(e.get("message", "")) for e in events)


def test_wait_for_stage_dismisses_popup_obscuring_attack(tmp_path: Path) -> None:
    """When a stray detail popup obscures the Attack button, `_wait_for_stage('battle_main')`
    must dismiss it after 1.8s instead of stalling until the 10s timeout."""
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")

    # Popup frame where Attack button is obscured, only modal_close_x 'X' is visible
    x_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "x.png")
    assert x_tpl is not None
    f_obscured_popup = np.zeros((1080, 1920, 3), dtype=np.uint8)
    mx1, my1, _, _ = mapper.get_roi("modal_close_x")
    f_obscured_popup[
        my1 + 60 : my1 + 60 + x_tpl.shape[0], mx1 + 120 : mx1 + 120 + x_tpl.shape[1]
    ] = x_tpl

    class _ObscuredPopupDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_obscured_popup])
            self.mapper = mapper
            self.popup_open = True

        def capture(self) -> np.ndarray:
            return f_obscured_popup if self.popup_open else f_main

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if mx1 <= x <= mx1 + 320 and my1 <= y <= my1 + 200:
                self.popup_open = False

    drv = _ObscuredPopupDriver()
    cache = AtlasCacheStore(tmp_path / "wait.sqlite", tmp_path / "wait_assets")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

    clock = [50.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.7
        return clock[0]

    with (
        patch.object(runner, "_sleep", return_value=None),
        patch("backend.core.engine.runner.time.monotonic", side_effect=_fake_monotonic),
    ):
        ok = runner._wait_for_stage("battle_main", timeout=10.0)

    assert ok is True
    assert drv.popup_open is False
    assert len(drv.taps) == 1
    assert any("等待返回战斗界面时检测到详情弹窗" in str(e.get("message", "")) for e in events)


def test_extra_turn_fallback_auto_casts_ready_nps(tmp_path: Path) -> None:
    """In post-script fallback turns (Turn 4+), any frontline servant with NP >= 100%
    must automatically fire their NP instead of wasting 135%/145% NP on basic command cards."""
    from unittest.mock import patch

    from backend.core.laplace.models import BattlePlan, TurnPlan

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_cards = _make_screen_with_template(mapper, "back_btn", "back.png")
    f_anim = np.zeros((1080, 1920, 3), dtype=np.uint8)

    np0_pt = mapper.get_point("np_cards", 0)
    np1_pt = mapper.get_point("np_cards", 1)

    class _FallbackCardDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_cards])
            self.mapper = mapper
            self.card_taps = 0

        def capture(self) -> np.ndarray:
            return f_anim if self.card_taps >= 3 else f_cards

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            self.card_taps += 1

    # 3-turn script; we are now on Turn 4 (fallback turn) with Slot 0 NP=135%, Slot 1 NP=110%
    plan = BattlePlan(
        name="3T Plan",
        server="JP",
        turns=[TurnPlan(turn_index=i, expected_wave=i) for i in (1, 2, 3)],
        on_card_miss="stop_and_alert",
        extra_turn_fallback="max_damage",
    )
    dealt = [
        CommandCardInfo(index=0, color="B", servant_slot=0, affinity="weak", crit_rate=80),
        CommandCardInfo(index=1, color="A", servant_slot=2, affinity="normal", crit_rate=10),
        CommandCardInfo(index=2, color="Q", servant_slot=2, affinity="normal", crit_rate=0),
        CommandCardInfo(index=3, color="B", servant_slot=1, affinity="normal", crit_rate=0),
        CommandCardInfo(index=4, color="A", servant_slot=0, affinity="weak", crit_rate=50),
    ]

    drv = _FallbackCardDriver()
    cache = AtlasCacheStore(tmp_path / "extra.sqlite", tmp_path / "extra_assets")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)
    runner._turn_counter = 4

    with (
        patch.object(runner, "_sleep", return_value=None),
        patch.object(runner.vision, "recognize_command_cards", return_value=(dealt, [])),
    ):
        stopped = runner._handle_battle_cards(
            f_cards,
            plan,
            [135, 110, 52],
            RunConfig(on_card_miss="stop_and_alert", action_delay_sec=0.01),
        )

    assert stopped is False  # Never triggers card_miss alert on fallback turn
    assert drv.taps[0] == np0_pt  # Slot 0 (135% NP) fired!
    assert drv.taps[1] == np1_pt  # Slot 1 (110% NP) fired!
    assert len(drv.taps) == 3
    assert any("1号宝具 → 2号宝具" in str(e.get("message", "")) for e in events)


def test_battle_defeat_continue_pauses_immediately_with_alert(tmp_path: Path) -> None:
    """Party-wipe 'Continue / 续关' dialog during combat pauses immediately with zero taps."""
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    # Build synthetic defeat continue dialog frame passing geometric gate (dark header + 3 white buttons)
    f_defeat = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for roi_name in ("defeat_retreat_btn", "defeat_cs_btn", "defeat_sq_btn"):
        x1, y1, x2, y2 = mapper.get_roi(roi_name)
        f_defeat[y1:y2, x1:x2] = (238, 238, 238)

    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")

    # Verify BattleVision.detect_battle_defeat_continue directly with mocked OCR
    from backend.core.vision.recognizer import BattleVision

    vis = BattleVision(mapper)
    with (
        patch("backend.core.vision.ocr.LocalOcrEngine.is_available", return_value=True),
        patch(
            "backend.core.vision.ocr.LocalOcrEngine.read_line",
            side_effect=[("撤退する", 0.99), ("令呪を使う", 0.96)],
        ),
    ):
        assert vis.detect_battle_defeat_continue(f_defeat) is True
    assert vis.detect_battle_defeat_continue(f_main) is False

    # End-to-end BattleRunner test: enters battle_main -> switches to defeat modal -> pauses alert!
    class _DefeatDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_defeat])
            self.mapper = mapper

        def capture(self) -> np.ndarray:
            return f_defeat

    drv = _DefeatDriver()
    cache = AtlasCacheStore(tmp_path / "defeat.sqlite", tmp_path / "defeat_assets")
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)

    with (
        patch.object(runner.vision, "detect_battle_defeat_continue", return_value=True),
    ):
        runner.start(plan, RunConfig(target_runs=5, action_delay_sec=0.01))
        deadline = time.monotonic() + 5.0
        while runner.is_running() and time.monotonic() < deadline:
            time.sleep(0.05)

    st = runner.status()
    assert st.state == "paused_alert"
    assert st.alert_reason == "battle_defeat"
    assert st.alert_title is not None and "战斗失败" in st.alert_title
    assert len(drv.taps) == 0  # MUST NOT tap Retreat / Command Spell / Saint Quartz!
    alerts = [e for e in events if e.get("type") == "alert"]
    assert len(alerts) == 1 and alerts[0].get("reason") == "battle_defeat"
    assert list((tmp_path / "stuck").glob("stuck_*.png"))


def test_targeted_skill_detects_selector_when_attack_remains_visible(tmp_path: Path) -> None:
    """Real FGO regression (v0.1.14): the centered 'Select Target' modal sits ABOVE the
    bottom-right Attack button (`attack.png` stays ~0.99 matched!). Runner must detect the
    modal via its diamond 'X' close button, tap `ally_target`, and retry tapping `ally_target`
    if the first target tap is dropped under device lag.
    """
    from unittest.mock import patch

    from backend.core.laplace.models import SkillAction

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")

    f_bar_open = f_main.copy()
    bx1, by1, bx2, by2 = mapper.get_roi("master_skill_bar")
    f_bar_open[by1:by2, bx1:bx2] = (180, 210, 240)

    # Realistic target selector modal: Attack button STILL visible + diamond 'X' at (1617, 193)!
    x_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "x.png")
    assert x_tpl is not None
    f_target_modal = f_main.copy()
    f_target_modal[193 : 193 + x_tpl.shape[0], 1617 : 1617 + x_tpl.shape[1]] = x_tpl

    toggle_pt = mapper.get_point("master_skill_toggle")
    ms3_pt = mapper.get_point("master_skills", 2)
    ally2_pt = mapper.get_point("ally_targets", 2)

    class _RealModalDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_main])
            self.mapper = mapper
            self.bar_open = False
            self.target_modal_open = False
            self.ally_taps = 0

        def capture(self) -> np.ndarray:
            if self.target_modal_open:
                return f_target_modal
            if self.bar_open:
                return f_bar_open
            return f_main

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if (x, y) == toggle_pt:
                self.bar_open = True
            elif (x, y) == ms3_pt and self.bar_open:
                self.target_modal_open = True
            elif (x, y) == ally2_pt and self.target_modal_open:
                self.ally_taps += 1
                # Drop 1st target tap under lag; 2nd tap closes modal and casts skill
                if self.ally_taps >= 2:
                    self.target_modal_open = False
                    self.bar_open = False

    drv = _RealModalDriver()
    cache = AtlasCacheStore(tmp_path / "real_modal.sqlite", tmp_path / "real_modal_assets")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)
    runner._turn_counter = 1

    # Confirm the fixture truly keeps battle_main active while modal is open
    assert runner.vision.is_stage(f_target_modal, "battle_main") is True
    assert runner.vision.detect_target_selector_open(f_target_modal) is True
    assert runner.vision.detect_target_selector_open(f_main) is False

    clock = [300.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.25
        return clock[0]

    act = SkillAction(source="master", skill_index=2, needs_ally_target=True, ally_target=2)
    with (
        patch.object(runner, "_sleep", return_value=None),
        patch("backend.core.engine.runner.time.monotonic", side_effect=_fake_monotonic),
    ):
        runner._execute_action(
            act,
            RunConfig(action_delay_sec=0.01),
            step_index=8,
            total_steps=8,
            action_label="御主S3→3号",
        )

    assert drv.taps.count(ms3_pt) == 1  # Detected selector on 1st attempt without false retry!
    assert drv.ally_taps == 2  # Retried ally_target tap once when modal stayed open
    assert drv.target_modal_open is False
    assert not any("未检测到目标选择界面" in str(e.get("message", "")) for e in events)
    assert any("目标选择界面未关闭，重试点击目标" in str(e.get("message", "")) for e in events)


def test_open_battle_cards_dismisses_lingering_target_selector_modal(tmp_path: Path) -> None:
    """If a target-selector modal is somehow left open when tapping Attack, `modal_close_x`
    (extended to y=310) must detect and close it so Attack enters battle_cards instead of stalling.
    """
    from unittest.mock import patch

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_main = _make_screen_with_template(mapper, "attack_btn", "attack.png")
    f_cards = _make_screen_with_template(mapper, "back_btn", "back.png")

    x_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "x.png")
    assert x_tpl is not None
    f_lingering = f_main.copy()
    f_lingering[193 : 193 + x_tpl.shape[0], 1617 : 1617 + x_tpl.shape[1]] = x_tpl

    attack_pt = mapper.get_point("attack_btn")

    class _LingeringModalDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__([f_lingering])
            self.mapper = mapper
            self.modal_open = True
            self.in_cards = False

        def capture(self) -> np.ndarray:
            if self.in_cards:
                return f_cards
            return f_lingering if self.modal_open else f_main

        def tap(self, x: int, y: int) -> None:
            self.taps.append((x, y))
            if self.modal_open and 1600 <= x <= 1700 and 180 <= y <= 270:
                self.modal_open = False
            elif not self.modal_open and (x, y) == attack_pt:
                self.in_cards = True

    drv = _LingeringModalDriver()
    cache = AtlasCacheStore(tmp_path / "linger.sqlite", tmp_path / "linger_assets")
    events: list[dict] = []
    runner = BattleRunner(drv, cache, logs_dir=tmp_path, on_event=events.append)
    runner._turn_counter = 1

    clock = [400.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.5
        return clock[0]

    with (
        patch.object(runner, "_sleep", return_value=None),
        patch("backend.core.engine.runner.time.monotonic", side_effect=_fake_monotonic),
    ):
        ok = runner._open_battle_cards(RunConfig(action_delay_sec=0.01))

    assert ok is True
    assert drv.modal_open is False
    assert drv.in_cards is True
    assert any("点击 Attack 前检测到意外弹窗" in str(e.get("message", "")) for e in events)
















