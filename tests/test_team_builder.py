"""Unit & simulated end-to-end tests for Auto-Team Formation Builder (JP & CN)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import PROJECT_ROOT, AppSettings, ServerRegion
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.driver import DeviceStats
from backend.core.device.mapper import CoordinateMapper
from backend.core.engine.team_builder import (
    TeamFormationBuilder,
    TeamSyncConfig,
    TeamSyncPlan,
    TeamSyncPrecheckError,
    TeamVision,
    build_team_sync_plan,
    validate_support_slot_precheck,
)
from backend.core.laplace import LaplaceCompiler, decode_laplace_share
from backend.core.laplace.models import BattlePlan, MysticCodePlan, TeamMember
from backend.core.vision.matcher import load_image
from tests.test_laplace_and_atlas import SAMPLE_SHARE_URL


def _make_plan(
    *,
    num_members: int = 3,
    support_slot: int | None = 1,
    with_ce: bool = True,
    with_mc: bool = True,
) -> BattlePlan:
    members: list[TeamMember] = []
    for idx in range(num_members):
        members.append(
            TeamMember(
                slot=idx,
                svt_id=100100 + idx,
                name=f"Servant{idx}",
                name_cn=f"从者{idx + 1}",
                class_name="caster" if idx == 1 else "berserker",
                ce_id=(900100 + idx) if with_ce else None,
                ce_name_cn=f"礼装{idx + 1}" if with_ce else None,
                ce_limit_break=True,
                check_ce=True,
                is_support=(support_slot is not None and idx == support_slot),
                support_type=(
                    "friend" if (support_slot is not None and idx == support_slot) else "none"
                ),
            )
        )
    return BattlePlan(
        plan_id="plan-auto-team",
        name="自动配队测试剧本",
        server="JP",
        team=members,
        mystic_code=(
            MysticCodePlan(mc_id=20, name="Atlas", name_cn="阿特拉斯院制服") if with_mc else None
        ),
    )


def _write_synthetic_patch(
    path: Path, seed: int, size: tuple[int, int] = (128, 128), *, cool_palette: bool = False
) -> Path:
    rng = np.random.default_rng(seed)
    # High-frequency pattern with clear spatial structure for deterministic matching
    if cool_palette:
        # Cool blue/purple palette avoids accidental green/gold noise when testing MLB badges
        base = np.zeros((size[1] // 4, size[0] // 4, 3), dtype=np.uint8)
        base[:, :, 0] = rng.integers(120, 220, size=base.shape[:2], dtype=np.uint8)
        base[:, :, 1] = rng.integers(30, 95, size=base.shape[:2], dtype=np.uint8)
        base[:, :, 2] = rng.integers(60, 150, size=base.shape[:2], dtype=np.uint8)
    else:
        base = rng.integers(50, 210, size=(size[1] // 4, size[0] // 4, 3), dtype=np.uint8)
    img = cv2.resize(base, size, interpolation=cv2.INTER_NEAREST)
    cv2.circle(img, (size[0] // 2, size[1] // 2), size[0] // 4, (220, 120 + (seed % 90), 80), -1)
    cv2.rectangle(img, (18, 18), (size[0] - 18, size[1] - 18), (210, 140, 70), 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def _make_team_frame(mapper: CoordinateMapper, *, support_slot: int | None = None) -> np.ndarray:
    frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    ui_dir = PROJECT_ROOT / "backend" / "assets" / "ui" / mapper.server.lower()
    tpl = load_image(ui_dir / "start_task.png")
    assert tpl is not None
    scale = 1920.0 / 1788.0
    tpl_scaled = cv2.resize(tpl, (round(tpl.shape[1] * scale), round(tpl.shape[0] * scale)))
    x1, y1, _, _ = mapper.get_roi("start_task_btn")
    th, tw = tpl_scaled.shape[:2]
    frame[y1 + 5 : y1 + 5 + th, x1 + 5 : x1 + 5 + tw] = tpl_scaled

    if support_slot is not None:
        sup_tpl = load_image(ui_dir / "assist.png")
        assert sup_tpl is not None
        sx1, sy1, _, _ = mapper.get_roi("team_support_badges", support_slot)
        sh, sw = sup_tpl.shape[:2]
        frame[sy1 + 10 : sy1 + 10 + sh, sx1 + 10 : sx1 + 10 + sw] = sup_tpl
    return frame


class _ScriptedDriver:
    """Scripted DeviceDriver whose screen advances deterministically across Team/Box states."""

    def __init__(self, frames: list[np.ndarray], server: ServerRegion = "JP") -> None:
        self.mapper = CoordinateMapper(server, screen_size=(1920, 1080))
        self._frames = frames
        self._idx = 0
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []

    def connect(self) -> DeviceStats:
        return DeviceStats(
            connected=True,
            serial="sim-1",
            server=self.mapper.server,
            width=1920,
            height=1080,
        )

    def disconnect(self) -> None:
        pass

    def capture(self) -> np.ndarray:
        return self._frames[min(self._idx, len(self._frames) - 1)]

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))
        if self._idx < len(self._frames) - 1:
            self._idx += 1

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        self.swipes.append((x1, y1, x2, y2))
        if self._idx < len(self._frames) - 1:
            self._idx += 1

    def check_game_alive(self) -> bool:
        return True

    def restart_game(self) -> None:
        pass

    def stats(self) -> DeviceStats:
        return self.connect()


# ---------------------------------------------------------------------------
# 1. Dual-Server YAML Layout Integrity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("server", ["JP", "CN"])
def test_dual_server_team_builder_layout_entries(server: ServerRegion) -> None:
    mapper = CoordinateMapper(server, screen_size=(1920, 1080))
    for slot in range(6):
        sx, sy = mapper.get_point("team_servant_slots", slot)
        cx, cy = mapper.get_point("team_ce_slots", slot)
        assert 0 <= sx < 1920 and 0 <= sy < 1080
        assert 0 <= cx < 1920 and sy < cy < 1080
        rx1, ry1, rx2, ry2 = mapper.get_roi("team_support_badges", slot)
        assert rx2 > rx1 and ry2 > ry1

    for pt in (
        "team_mc_btn",
        "team_party_swap_btn",
        "team_party_swap_confirm",
        "box_filter_btn",
        "box_decide_btn",
        "box_remove_btn",
        "box_back_btn",
        "box_filter_reset_btn",
        "box_filter_confirm_btn",
        "mc_select_decide_btn",
        "mc_select_next_arrow",
    ):
        px, py = mapper.get_point(pt)
        assert 0 <= px < 1920 and 0 <= py < 1080

    for cls_key in (
        "saber",
        "archer",
        "lancer",
        "rider",
        "caster",
        "assassin",
        "berserker",
        "shielder",
        "ruler",
        "avenger",
        "mooncancer",
        "alterego",
        "foreigner",
        "pretender",
        "beast",
    ):
        assert mapper.get_group_point("box_filter_classes", cls_key) is not None
    for rar in ("1", "2", "3", "4", "5"):
        assert mapper.get_group_point("box_filter_rarities", rar) is not None


# ---------------------------------------------------------------------------
# 2. Precheck & Diff Planning Pure Logic Tests
# ---------------------------------------------------------------------------


def test_support_precheck_keep_and_self_replace_rules() -> None:
    plan_3 = _make_plan(num_members=3, support_slot=1)

    # Keep mode: matching slot passes, mismatched slot alerts
    assert validate_support_slot_precheck(plan_3, TeamSyncConfig(support_policy="keep"), 1) is None
    err_mismatch = validate_support_slot_precheck(plan_3, TeamSyncConfig(support_policy="keep"), 2)
    assert err_mismatch is not None and err_mismatch.reason == "auto_team_support_slot_mismatch"

    err_missing = validate_support_slot_precheck(
        plan_3, TeamSyncConfig(support_policy="keep"), None
    )
    assert isinstance(err_missing, TeamSyncPrecheckError)
    assert err_missing.reason == "auto_team_support_slot_not_found"

    # Keep mode without plan support slot alerts
    plan_no_sup = _make_plan(num_members=3, support_slot=None)
    err_no_sup = validate_support_slot_precheck(
        plan_no_sup, TeamSyncConfig(support_policy="keep"), 1
    )
    assert isinstance(err_no_sup, TeamSyncPrecheckError)
    assert err_no_sup.reason == "auto_team_no_plan_support"

    # Cancel support (self_replace): support slot placed in empty slot 5 passes
    assert (
        validate_support_slot_precheck(plan_3, TeamSyncConfig(support_policy="self_replace"), 5)
        is None
    )
    # Support slot occupying target slot 1 (which now needs self servant) conflicts
    err_conflict = validate_support_slot_precheck(
        plan_3, TeamSyncConfig(support_policy="self_replace"), 1
    )
    assert err_conflict is not None and err_conflict.reason == "auto_team_support_slot_conflict"

    # 6-member full plan cannot cancel support on pre-battle Team screen
    plan_6 = _make_plan(num_members=6, support_slot=1)
    err_full = validate_support_slot_precheck(
        plan_6, TeamSyncConfig(support_policy="self_replace"), 5
    )
    assert err_full is not None and err_full.reason == "auto_team_support_slot_conflict"


def test_build_team_sync_plan_swaps_removals_and_ce_toggles() -> None:
    plan = _make_plan(num_members=3, support_slot=1)
    plan.team[2].check_ce = False  # slot 2 CE disabled by user

    # Slot 0 target servant (100100) is in slot 4 -> swap (4, 0) instead of Box pick
    # Slot 5 has an unwanted extra servant -> should remove slot 5
    # Slot 2 target servant (100102) is missing -> should pick from Box
    # Default keeps servants in plan-empty slots (bond farming preservation)
    result_keep_bond = build_team_sync_plan(
        plan,
        TeamSyncConfig(
            support_policy="keep",
            sync_ce=True,
            respect_member_ce_toggle=True,
            sync_mystic_code=True,
        ),
        game_support_slot=1,
        current_slots_svt={0: None, 1: None, 2: None, 3: None, 4: 100100, 5: 999999},
        current_slots_loaded={0: False, 1: True, 2: True, 3: False, 4: True, 5: True},
        current_ce_ok={0: False, 1: True, 2: False, 3: False, 4: False, 5: False},
        current_mc_ok=False,
    )
    assert isinstance(result_keep_bond, TeamSyncPlan)
    assert result_keep_bond.party_swaps == [(4, 0)]
    assert result_keep_bond.slots_to_remove == []
    assert [s for s, _ in result_keep_bond.servants_to_pick] == [2]
    # Slot 0 needs CE (swapped), slot 2 has check_ce=False so skipped, slot 1 is support so skipped
    assert [s for s, _ in result_keep_bond.ces_to_pick] == [0]
    assert result_keep_bond.need_mc_sync is True

    # Explicitly disabling keep_empty_slot_servants removes unwanted occupied slot 5
    result_remove = build_team_sync_plan(
        plan,
        TeamSyncConfig(
            support_policy="keep",
            keep_empty_slot_servants=False,
        ),
        game_support_slot=1,
        current_slots_svt={0: None, 1: None, 2: None, 3: None, 4: 100100, 5: 999999},
        current_slots_loaded={0: False, 1: True, 2: True, 3: False, 4: True, 5: True},
        current_ce_ok={0: False, 1: True, 2: False, 3: False, 4: False, 5: False},
        current_mc_ok=False,
    )
    assert isinstance(result_remove, TeamSyncPlan)
    assert result_remove.slots_to_remove == [5]

    # Self-replace mode with support parked at slot 5 picks original support servant (slot 1) too
    result_self = build_team_sync_plan(
        plan,
        TeamSyncConfig(support_policy="self_replace", sync_ce=False, sync_mystic_code=False),
        game_support_slot=5,
        current_slots_svt={0: 100100, 1: None, 2: None, 3: None, 4: None, 5: None},
        current_slots_loaded={0: True, 1: False, 2: False, 3: False, 4: False, 5: True},
        current_ce_ok={},
        current_mc_ok=True,
    )
    assert isinstance(result_self, TeamSyncPlan)
    assert [s for s, _ in result_self.servants_to_pick] == [1, 2]
    assert result_self.ces_to_pick == []
    assert result_self.need_mc_sync is False


# ---------------------------------------------------------------------------
# 3. TeamVision Synthetic Matching Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("server", ["JP", "CN"])
def test_team_vision_detect_support_slot_and_box_matching(
    tmp_path: Path, server: ServerRegion
) -> None:
    mapper = CoordinateMapper(server, screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    vision = TeamVision(mapper, cache)

    # 1) Support slot detection on Team screen
    team_frame = _make_team_frame(mapper, support_slot=2)
    detected_slot, boxes = vision.detect_team_support_slot(team_frame)
    assert detected_slot == 2
    assert len(boxes) == 1

    # 2) Servant face matching in Box grid + dimmed 'in-party' exclusion
    face_path = _write_synthetic_patch(tmp_path / "assets" / "svt_face.png", seed=42)
    cache.upsert_entity(
        "servant", 100100, server, {"id": 100100, "className": "saber", "rarity": 5}
    )
    cache.upsert_asset("servant", 100100, "faces", "asc_4", "http://example/face.png", face_path)

    face_img = load_image(face_path)
    assert face_img is not None
    box_frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    # Place a darkened (in-party) copy at (200, 320) and a bright available copy at (520, 320)
    box_frame[320:448, 200:328] = (face_img.astype(np.float32) * 0.35).astype(np.uint8)
    box_frame[320:448, 520:648] = face_img

    outcome = vision.find_servant_in_box(box_frame, 100100, exclude_in_party=True)
    assert outcome.match is not None
    assert 520 <= outcome.match.click_pos[0] <= 648
    assert outcome.match.is_in_party is False

    # 3) CE matching with MLB golden star distinction
    ce_path = _write_synthetic_patch(
        tmp_path / "assets" / "ce_face.png", seed=99, cool_palette=True
    )
    cache.upsert_entity("equip", 900100, server, {"id": 900100, "rarity": 5})
    cache.upsert_asset("equip", 900100, "equip_face", "equip_1", "http://example/ce.png", ce_path)
    ce_img = load_image(ce_path)
    assert ce_img is not None

    ce_box_non_mlb = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    ce_box_non_mlb[580:708, 300:428] = ce_img
    non_mlb_res = vision.find_ce_in_box(ce_box_non_mlb, 900100, require_mlb=True)
    assert non_mlb_res.match is None
    assert non_mlb_res.found_non_mlb is True

    # Draw golden MLB star badge in bottom-right corner -> should now match MLB requirement
    ce_box_mlb = ce_box_non_mlb.copy()
    cv2.circle(ce_box_mlb, (416, 694), 14, (0, 220, 255), -1)  # bright gold in BGR
    mlb_res = vision.find_ce_in_box(ce_box_mlb, 900100, require_mlb=True)
    assert mlb_res.match is not None
    assert mlb_res.match.is_mlb is True

    # 4) Red TOTAL COST over-limit detection
    normal_team = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    assert vision.is_total_cost_exceeded(normal_team, on_box_screen=False) is False
    over_cost_team = normal_team.copy()
    cv2.rectangle(over_cost_team, (1390, 1020), (1470, 1060), (20, 20, 235), -1)  # bright red BGR
    assert vision.is_total_cost_exceeded(over_cost_team, on_box_screen=False) is True


# ---------------------------------------------------------------------------
# 4. TeamFormationBuilder Simulated End-to-End Flows
# ---------------------------------------------------------------------------


def _run_builder_and_wait(
    builder: TeamFormationBuilder,
    plan: BattlePlan,
    cfg: TeamSyncConfig,
) -> None:
    builder.start(plan, cfg)
    deadline = time.monotonic() + 8.0
    while builder.is_running() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not builder.is_running()


def test_team_builder_alerts_on_wrong_screen_and_support_mismatch(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    plan = _make_plan(num_members=3, support_slot=1)

    # Wrong screen (blank/unknown frame) -> pauses with auto_team_wrong_screen
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    events: list[dict] = []
    builder = TeamFormationBuilder(_ScriptedDriver([blank]), cache, on_event=events.append)
    _run_builder_and_wait(builder, plan, TeamSyncConfig(action_delay_sec=0.01))
    st = builder.status()
    assert st.state == "paused_alert"
    assert st.alert_reason == "auto_team_wrong_screen"
    assert any(e["type"] == "alert" and e["reason"] == "auto_team_wrong_screen" for e in events)

    # Team screen with support at slot 4 instead of slot 1 -> alerts support mismatch
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_team_wrong_sup = _make_team_frame(mapper, support_slot=4)
    builder2 = TeamFormationBuilder(_ScriptedDriver([f_team_wrong_sup]), cache)
    _run_builder_and_wait(
        builder2, plan, TeamSyncConfig(support_policy="keep", action_delay_sec=0.01)
    )
    st2 = builder2.status()
    assert st2.state == "paused_alert"
    assert st2.alert_reason == "auto_team_support_slot_mismatch"


def test_team_builder_alerts_when_servant_not_found_in_box(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))

    # 2-member plan: slot 0 own servant (100100), slot 1 support
    plan = _make_plan(num_members=2, support_slot=1, with_ce=False, with_mc=False)
    face_path = _write_synthetic_patch(tmp_path / "assets" / "svt_0.png", seed=17)
    cache.upsert_entity(
        "servant", 100100, "JP", {"id": 100100, "className": "berserker", "rarity": 5}
    )
    cache.upsert_asset("servant", 100100, "faces", "asc_4", "http://example/svt0.png", face_path)

    # Frame 0: Team screen with support in slot 1 and slot 0 empty
    # Frame 1+: Empty Servant Box (unchanged after first scroll -> triggers bottom-reached alert)
    f_team = _make_team_frame(mapper, support_slot=1)
    f_empty_box = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    driver = _ScriptedDriver([f_team, f_empty_box, f_empty_box])

    events: list[dict] = []
    builder = TeamFormationBuilder(driver, cache, on_event=events.append)
    _run_builder_and_wait(
        builder,
        plan,
        TeamSyncConfig(
            support_policy="keep",
            sync_ce=False,
            sync_mystic_code=False,
            use_box_filter=False,
            max_box_scrolls=3,
            action_delay_sec=0.01,
            screen_wait_timeout_sec=1.0,
        ),
    )
    st = builder.status()
    assert st.state == "paused_alert"
    assert st.alert_reason == "auto_team_servant_not_found"
    assert "从者1" in (st.alert_title or "")
    assert any(
        e["type"] == "alert" and e["reason"] == "auto_team_servant_not_found" for e in events
    )


def test_team_builder_happy_path_picks_servant_and_verifies(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))

    plan = _make_plan(num_members=2, support_slot=1, with_ce=False, with_mc=False)
    face_path = _write_synthetic_patch(tmp_path / "assets" / "svt_ok.png", seed=55)
    cache.upsert_entity(
        "servant", 100100, "JP", {"id": 100100, "className": "berserker", "rarity": 5}
    )
    cache.upsert_asset("servant", 100100, "faces", "asc_4", "http://example/svt_ok.png", face_path)
    face_img = load_image(face_path)
    assert face_img is not None

    # Initial Team screen (slot 0 empty, slot 1 support)
    f_team_before = _make_team_frame(mapper, support_slot=1)
    # Servant Box containing target servant face
    f_box = np.full((1080, 1920, 3), 28, dtype=np.uint8)
    f_box[320:448, 360:488] = face_img
    # Final Team screen with slot 0 now populated with target servant portrait
    f_team_after = _make_team_frame(mapper, support_slot=1)
    portrait_scaled = cv2.resize(face_img, (295, 295), interpolation=cv2.INTER_LINEAR)
    f_team_after[250:545, 55:350] = portrait_scaled

    # Tap 1 (slot 0) -> enters f_box; Tap 2 (face) -> returns directly to f_team_after
    driver = _ScriptedDriver([f_team_before, f_box, f_team_after])
    builder = TeamFormationBuilder(driver, cache)
    _run_builder_and_wait(
        builder,
        plan,
        TeamSyncConfig(
            support_policy="keep",
            sync_ce=False,
            sync_mystic_code=False,
            use_box_filter=False,
            action_delay_sec=0.01,
            screen_wait_timeout_sec=1.0,
        ),
    )
    st = builder.status()
    assert st.state == "finished"
    assert st.slots_updated == [0]


# ---------------------------------------------------------------------------
# 5. FastAPI Endpoints & Settings Persistence Tests
# ---------------------------------------------------------------------------


def test_team_sync_api_routes_and_settings(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)

    # Default auto-team settings present and persisted cleanly
    s0 = client.get("/api/settings").json()
    assert s0["auto_team_tutorial_seen"] is False
    assert s0["auto_team_support_policy"] == "keep"
    assert s0["auto_team_sync_ce"] is True

    s0["auto_team_tutorial_seen"] = True
    s0["auto_team_support_policy"] = "self_replace"
    s0["auto_team_sync_ce"] = False
    saved = client.put("/api/settings", json=s0)
    assert saved.status_code == 200
    assert saved.json()["auto_team_tutorial_seen"] is True
    assert saved.json()["auto_team_support_policy"] == "self_replace"
    assert saved.json()["auto_team_sync_ce"] is False

    # Seed a plan (sample share has 3 members and no support -> defaults to self_replace)
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    assert plan.auto_team.support_policy == "self_replace"
    assert plan.auto_team.sync_ce is True
    stored = app.state.ctx.plan_store.save(plan)
    assert stored.plan_id is not None

    # Persist custom per-plan auto_team strategy (e.g. disable CE sync)
    fetched = client.get(f"/api/plans/{stored.plan_id}").json()
    fetched["auto_team"]["sync_ce"] = False
    fetched["auto_team"]["sync_mystic_code"] = False
    r_save = client.put(f"/api/plans/{stored.plan_id}", json=fetched)
    assert r_save.status_code == 200
    assert r_save.json()["auto_team"]["sync_ce"] is False

    # Toggling support slot aligns support_policy -> "keep" while preserving saved CE/MC toggles
    r_sup = client.post(f"/api/plans/{stored.plan_id}/support", json={"slot": 2})
    assert r_sup.status_code == 200
    sup_body = r_sup.json()
    assert sup_body["auto_team"]["support_policy"] == "keep"
    assert sup_body["auto_team"]["sync_ce"] is False
    assert sup_body["auto_team"]["sync_mystic_code"] is False

    # Canceling support slot aligns support_policy -> "self_replace" and preserves saved CE/MC toggles
    r_nosup = client.post(f"/api/plans/{stored.plan_id}/support", json={"slot": None})
    assert r_nosup.status_code == 200
    nosup_body = r_nosup.json()
    assert nosup_body["auto_team"]["support_policy"] == "self_replace"
    assert nosup_body["auto_team"]["sync_ce"] is False
    assert nosup_body["assist"]["mode"] == "any"

    # Re-compiling from share link refreshes auto_team back to fresh imported defaults
    reimported = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    assert reimported.auto_team.sync_ce is True
    assert reimported.auto_team.sync_mystic_code is True

    # Status starts idle
    st = client.get("/api/engine/team-sync/status")
    assert st.status_code == 200
    assert st.json()["state"] == "idle"

    # Starting without connected device returns 400 (and persists self_replace + clears support)
    client.post(f"/api/plans/{stored.plan_id}/support", json={"slot": 1})
    r_err = client.post(
        "/api/engine/team-sync/start",
        json={"plan_id": stored.plan_id, "support_policy": "self_replace", "sync_ce": False},
    )
    assert r_err.status_code == 400
    reloaded = client.get(f"/api/plans/{stored.plan_id}").json()
    assert reloaded["auto_team"]["support_policy"] == "self_replace"
    assert reloaded["auto_team"]["sync_ce"] is False
    assert all(not m["is_support"] for m in reloaded["team"])

    # Stop is idempotent
    r_stop = client.post("/api/engine/team-sync/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["state"] == "idle"

    # WebSocket welcome includes team_sync_status
    with client.websocket_connect("/ws/monitor") as ws:
        welcome = ws.receive_json()
        assert "team_sync_status" in welcome
        assert welcome["team_sync_status"]["state"] == "idle"


# ---------------------------------------------------------------------------
# 6. Regression Tests: Filter Modal OCR/Anchors, Bond-CE Bleed, Scroll-to-Top, CE Scroll Budget
# ---------------------------------------------------------------------------


def _draw_scrollbar_thumb(
    frame: np.ndarray, *, x1: int, x2: int, y1: int, y2: int
) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), (245, 245, 245), -1)
    return out


def test_filter_ocr_and_grid_anchor_never_misclicks_avenger_or_bond_ce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shifted filter modal must click Caster (never Avenger) and ★5 (never Bond CE)."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)

    # Modal body offset in frame: modal_rect=(140, 35, 1780, 1035), body_y1=140 -> abs_y = 175 + ly
    # Simulate an Event Bonus section shifting レアリティ down by +120px and クラス down by +120px!
    # So ★5 sits at abs_y=482, キャスター at abs_y=720, アヴェンジャー at abs_y=840.
    shifted_boxes = [
        ("レアリティ", (740, 195, 900, 225), 0.99),  # abs_cy = 385
        ("★5", (215, 290, 295, 324), 0.98),          # abs_cx = 395, abs_cy = 482
        ("★4", (500, 290, 580, 324), 0.98),
        ("クラス", (760, 425, 880, 455), 0.99),      # abs_cy = 615
        ("セイバー", (200, 525, 315, 565), 0.99),    # abs_cy = 720
        ("キャスタ一", (1325, 525, 1445, 565), 0.96),  # katakana 'ー' misread as kanji '一'!
        ("アヴェンジャー", (1310, 645, 1460, 685), 0.99),  # abs_cy = 840
        ("絆アップ", (200, 645, 340, 685), 0.99),
    ]
    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(
        LocalOcrEngine, "read_boxes", classmethod(lambda cls, img, server="JP": shifted_boxes)
    )

    rar_hit = vision.find_filter_rarity_button(frame, 5)
    assert rar_hit is not None
    (rx, ry), _ = rar_hit
    assert 370 <= rx <= 425 and 465 <= ry <= 500  # ★5 at shifted row, NOT blind (397, 362)

    cls_hit = vision.find_filter_class_button(frame, "caster")
    assert cls_hit is not None
    (cx, cy), _ = cls_hit
    assert 1480 <= cx <= 1565 and 705 <= cy <= 735  # Caster row, NEVER Avenger (y=840)

    # Even if ★5 and キャスター OCR boxes are dropped, header/sibling grid anchors still hit exact coords!
    dropped_boxes = [
        ("レアリティ", (740, 195, 900, 225), 0.99),
        ("★4", (500, 290, 580, 324), 0.98),
        ("セイバー", (200, 525, 315, 565), 0.99),
        ("アヴェンジャー", (1310, 645, 1460, 685), 0.99),
    ]
    monkeypatch.setattr(
        LocalOcrEngine, "read_boxes", classmethod(lambda cls, img, server="JP": dropped_boxes)
    )
    rar_anchor = vision.find_filter_rarity_button(frame, 5)
    assert rar_anchor is not None
    assert abs(rar_anchor[0][0] - 397) <= 5 and abs(rar_anchor[0][1] - 482) <= 6

    cls_anchor = vision.find_filter_class_button(frame, "caster")
    assert cls_anchor is not None
    assert abs(cls_anchor[0][0] - 1524) <= 5 and abs(cls_anchor[0][1] - 720) <= 6


def test_scrollbar_detection_and_scroll_to_top_before_scan(tmp_path: Path) -> None:
    """Mid-scrolled Servant Box, CE Box, and Filter Modal must be dragged/swiped back to top."""
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    base = np.full((1080, 1920, 3), 30, dtype=np.uint8)

    # Filter modal scrollbar: top y=159..245 vs scrolled y=420..510
    f_modal_top = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=159, y2=245)
    f_modal_mid = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=420, y2=510)
    assert vision.is_filter_modal_at_top(f_modal_top) is True
    assert vision.is_filter_modal_at_top(f_modal_mid) is False

    # Servant Box scrollbar: top y=280..350 vs mid y=432..495
    f_svt_top = _draw_scrollbar_thumb(base, x1=1844, x2=1875, y1=280, y2=350)
    f_svt_mid = _draw_scrollbar_thumb(base, x1=1844, x2=1875, y1=432, y2=495)
    assert vision.is_box_scrolled_to_top(f_svt_top, is_ce=False) is True
    assert vision.is_box_scrolled_to_top(f_svt_mid, is_ce=False) is False

    # CE Box scrollbar: top y=548..582 vs mid y=740..780 vs bottom y=1000..1042
    f_ce_top = _draw_scrollbar_thumb(base, x1=1845, x2=1876, y1=548, y2=582)
    f_ce_mid = _draw_scrollbar_thumb(base, x1=1845, x2=1876, y1=740, y2=780)
    f_ce_bot = _draw_scrollbar_thumb(base, x1=1845, x2=1876, y1=1000, y2=1042)
    assert vision.is_box_scrolled_to_top(f_ce_top, is_ce=True) is True
    assert vision.is_box_scrolled_to_top(f_ce_mid, is_ce=True) is False
    assert vision.is_box_scrolled_to_bottom(f_ce_mid, is_ce=True) is False
    assert vision.is_box_scrolled_to_bottom(f_ce_bot, is_ce=True) is True

    # Builder _scroll_box_to_top drags the scrollbar thumb directly to track top (y=278)
    driver = _ScriptedDriver([f_svt_mid, f_svt_top])
    builder = TeamFormationBuilder(driver, cache)
    builder._scroll_box_to_top(TeamSyncConfig(action_delay_sec=0.01), is_ce=False)
    assert len(driver.swipes) == 1
    sx1, sy1, sx2, sy2 = driver.swipes[0]
    assert 1840 <= sx1 <= 1880 and sx1 == sx2
    assert sy1 > 430 and sy2 <= 285


def test_apply_box_filter_clears_active_orange_filter_and_selects_rarity_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active orange filter must be reset even with no rarity/class, and rarity tapped before class."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    base = np.full((1080, 1920, 3), 30, dtype=np.uint8)

    # Active orange 'フィルター' button at box_filter_btn ROI (1370, 145, 1545, 240)
    f_orange_box = base.copy()
    cv2.rectangle(f_orange_box, (1390, 165), (1530, 225), (20, 130, 245), -1)  # bright orange BGR
    vision = TeamVision(mapper, cache)
    assert vision.is_box_filter_active(f_orange_box) is True
    assert vision.is_box_filter_active(base) is False

    # Case 1: active orange filter + rarity=None, class_key=None -> still opens modal & resets!
    f_modal_top = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=159, y2=245)
    driver_clear = _ScriptedDriver([f_orange_box, f_modal_top])
    builder_clear = TeamFormationBuilder(driver_clear, cache)
    monkeypatch.setattr(builder_clear.team_vision, "is_filter_modal_open", lambda _f: True)
    builder_clear._apply_box_filter(
        class_key=None, rarity=None, cfg=TeamSyncConfig(action_delay_sec=0.01)
    )
    # Taps: filter_btn, reset_btn, confirm_btn (no stray rarity/class/bond taps)
    assert len(driver_clear.taps) == 3

    # Case 2: rarity=5 + class_key="caster" with OCR -> rarity MUST be tapped BEFORE class!
    top_boxes = [
        ("レアリティ", (740, 75, 900, 105), 0.99),
        ("★5", (215, 170, 295, 204), 0.99),       # abs (395, 362)
        ("キャスター", (1325, 405, 1445, 445), 0.99),  # abs (1525, 600)
    ]
    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(
        LocalOcrEngine, "read_boxes", classmethod(lambda cls, img, server="JP": top_boxes)
    )
    driver_order = _ScriptedDriver([f_orange_box, f_modal_top])
    builder_order = TeamFormationBuilder(driver_order, cache)
    monkeypatch.setattr(builder_order.team_vision, "is_filter_modal_open", lambda _f: True)
    builder_order._apply_box_filter(
        class_key="caster", rarity=5, cfg=TeamSyncConfig(action_delay_sec=0.01)
    )
    # Taps order: [0]=filter_btn, [1]=reset_btn, [2]=★5 (x≈395,y≈362), [3]=Caster (x≈1525,y≈600), [4]=confirm
    assert len(driver_order.taps) == 5
    rar_tap, cls_tap = driver_order.taps[2], driver_order.taps[3]
    assert 370 <= rar_tap[0] <= 420 and 345 <= rar_tap[1] <= 380
    assert 1500 <= cls_tap[0] <= 1550 and 580 <= cls_tap[1] <= 620


def test_ce_box_scan_budget_and_transient_unchanged_resilience(tmp_path: Path) -> None:
    """CE Box scan defaults to 80 scrolls and survives 2 transient unchanged frames before aborting."""
    assert TeamSyncConfig().max_ce_box_scrolls >= 80

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    ce_path = _write_synthetic_patch(tmp_path / "assets" / "ce_deep.png", seed=123, cool_palette=True)
    cache.upsert_entity("equip", 9409830, "JP", {"id": 9409830, "rarity": 5})
    cache.upsert_asset("equip", 9409830, "equip_face", "equip_1", "http://example/ce.png", ce_path)
    ce_img = load_image(ce_path)
    assert ce_img is not None

    f_team = _make_team_frame(mapper, support_slot=3)
    f_box_p1 = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    # Target CE appears only AFTER 2 transient identical frames (lag/dropped swipe)!
    f_box_hit = f_box_p1.copy()
    f_box_hit[600:728, 360:488] = ce_img
    cv2.circle(f_box_hit, (476, 714), 14, (0, 220, 255), -1)  # MLB gold star

    # Sequence: tap slot -> enter CE box (f_box_p1); swipe1 -> f_box_p1 (unchanged #1);
    # swipe2 -> f_box_p1 (unchanged #2); swipe3 (firm!) -> f_box_hit -> tap CE -> return f_team
    driver = _ScriptedDriver([f_team, f_box_p1, f_box_p1, f_box_p1, f_box_hit, f_team])
    builder = TeamFormationBuilder(driver, cache)
    res = builder._pick_ce_by_id_for_slot(
        0,
        9409830,
        "白雪と共に",
        require_mlb=True,
        cfg=TeamSyncConfig(
            use_box_filter=False,
            action_delay_sec=0.01,
            screen_wait_timeout_sec=1.0,
        ),
    )
    assert res == "ok"


def test_ce_filter_mlb_button_and_bottom_up_bond_filter_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CE MLB filter ticks '最大進化済み' (never '所持状況'), and bond filter jumps to bottom then scans up."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    base = np.full((1080, 1920, 3), 30, dtype=np.uint8)

    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))

    # 1) When 強化状況 is peeking at bottom (abs_y=785), row_y=885 is clipped -> must return None (trigger scroll)
    top_peeking_boxes = [
        ("強化状況", (740, 595, 900, 625), 0.99),  # abs_cy = 175 + 610 = 785
    ]
    monkeypatch.setattr(
        LocalOcrEngine, "read_boxes", classmethod(lambda cls, img, server="JP": top_peeking_boxes)
    )
    assert vision.find_ce_filter_mlb_button(base) is None

    # 2) After 1 scroll: 強化状況 at abs_cy=403, 最大進化済み at abs (537, 503), 所持状況 at abs_cy=700
    scrolled_mlb_boxes = [
        ("強化状況", (740, 213, 900, 243), 0.99),       # abs_cy = 403
        ("最大進化済み", (270, 310, 524, 346), 0.99),    # abs_cx = 537, abs_cy = 503
        ("最大進化可能", (560, 310, 810, 346), 0.99),
        ("所持状況", (740, 510, 900, 540), 0.99),       # abs_cy = 700
        ("最大進化済み未所持", (260, 600, 530, 640), 0.99),  # abs_cy = 795 (must NEVER match)
    ]
    monkeypatch.setattr(
        LocalOcrEngine, "read_boxes", classmethod(lambda cls, img, server="JP": scrolled_mlb_boxes)
    )
    mlb_hit = vision.find_ce_filter_mlb_button(base)
    assert mlb_hit is not None
    assert 500 <= mlb_hit[0][0] <= 575 and 485 <= mlb_hit[0][1] <= 525

    # 3) If ONLY 所持状況 ('最大進化済み未所持' / '最大進化済み1枚以上所持') is visible -> must return None!
    own_only_boxes = [
        ("所持状況", (740, 213, 900, 243), 0.99),
        ("最大進化済み未所持", (260, 310, 530, 346), 0.99),
        ("最大進化済み1枚以上所持", (560, 310, 820, 346), 0.99),
    ]
    monkeypatch.setattr(
        LocalOcrEngine, "read_boxes", classmethod(lambda cls, img, server="JP": own_only_boxes)
    )
    assert vision.find_ce_filter_mlb_button(base) is None

    # 4) Bond CE filter: starts at top, drags scrollbar thumb to bottom, then swipes UPWARD to find 絆ポイント
    f_modal_top = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=159, y2=307)
    f_modal_bot = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=710, y2=858)
    f_modal_up1 = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=560, y2=708)
    assert vision.is_filter_modal_at_top(f_modal_top) is True
    assert vision.is_filter_modal_at_bottom(f_modal_top) is False
    assert vision.is_filter_modal_at_bottom(f_modal_bot) is True

    # Scripted frames:
    # - open/reset/top: f_modal_top (★5 tapped)
    # - _scroll_filter_modal_to_bottom captures f_modal_top -> drags thumb to y=860 -> captures f_modal_bot
    # - bottom scan (scroll 0): no bond button -> swipes finger DOWN (320 -> 720, scrolling list UP)
    # - upward scan (scroll 1): f_modal_up1 has '絆ポイント' -> clicks it & confirms!
    ocr_calls = {"n": 0}

    def _fake_read_boxes(_cls, _img, server="JP"):
        ocr_calls["n"] += 1
        if ocr_calls["n"] == 1:
            return [("レアリティ", (740, 75, 900, 105), 0.99), ("★5", (215, 170, 295, 204), 0.99)]
        if ocr_calls["n"] in (2, 3):
            # Very bottom page (checked by both CN & JP models): other effect labels, no bond yet
            return [("QP獲得量アップ", (215, 300, 450, 340), 0.99)]
        # One step up from bottom: 2-line wrapped '絆ポイント' hit!
        return [("絆ポイント", (215, 340, 420, 380), 0.99)]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_fake_read_boxes))
    # Give f_modal_up1 distinct grid content so unchanged check doesn't match f_modal_bot
    f_modal_up1_diff = f_modal_up1.copy()
    cv2.rectangle(f_modal_up1_diff, (300, 300), (900, 600), (90, 90, 90), -1)

    driver = _ScriptedDriver(
        [
            base,             # tap box_filter_btn -> f_modal_top
            f_modal_top,      # is_filter_modal_open + reset tap -> f_modal_top
            f_modal_top,      # ★5 tap -> f_modal_top
            f_modal_top,      # _scroll_filter_modal_to_bottom initial capture -> drags thumb -> f_modal_bot
            f_modal_bot,      # bottom capture -> swipe finger DOWN (scroll UP) -> f_modal_up1_diff
            f_modal_up1_diff, # upward scan hits '絆ポイント' -> tap -> confirm
            f_modal_up1_diff,
        ]
    )
    builder = TeamFormationBuilder(driver, cache)
    monkeypatch.setattr(builder.team_vision, "is_filter_modal_open", lambda _f: True)
    ok = builder._apply_bond_ce_box_filter(
        TeamSyncConfig(bond_include_4star=False, action_delay_sec=0.01)
    )
    assert ok is True
    # Verify swipe[0] dragged modal scrollbar thumb straight to bottom (x≈1704, y2>=850)
    # and swipe[1] swiped finger DOWN (y1 < y2) to scroll the modal UPWARD!
    assert len(driver.swipes) == 2
    s0 = driver.swipes[0]
    assert 1685 <= s0[0] <= 1725 and s0[0] == s0[2] and s0[3] >= 850
    s1 = driver.swipes[1]
    assert s1[1] < s1[3]


def test_scroll_filter_modal_to_top_returns_frame_and_completes_ce_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When CE Filter modal opens scrolled down, _scroll_filter_modal_to_top must return frame & apply ★5+MLB+confirm."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    base = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    f_modal_mid = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=480, y2=628)
    f_modal_top = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=159, y2=307)
    f_modal_mlb = _draw_scrollbar_thumb(base, x1=1688, x2=1720, y1=320, y2=468)
    cv2.rectangle(f_modal_mlb, (300, 300), (800, 600), (80, 80, 80), -1)

    ocr_step = {"n": 0}

    def _fake_ocr(_cls, _img, server="JP"):
        ocr_step["n"] += 1
        if ocr_step["n"] == 1:
            return [("レアリティ", (740, 75, 900, 105), 0.99), ("★5", (215, 170, 295, 204), 0.99)]
        if ocr_step["n"] == 2:
            # Still at top view -> 強化状況 peeking at bottom, needs 1 scroll down
            return [("強化状況", (740, 595, 900, 625), 0.99)]
        return [
            ("強化状況", (740, 213, 900, 243), 0.99),
            ("最大進化済み", (270, 310, 524, 346), 0.99),
        ]

    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_fake_ocr))

    # Sequence:
    # 1. initial cur_box capture (base) -> open filter tap -> f_modal_mid
    # 2. reset tap -> f_modal_mid -> _scroll_filter_modal_to_top drags thumb to top -> f_modal_top
    # 3. tap ★5 -> f_modal_top -> mlb_scroll 0 sees peeking 強化状況 -> swipe down -> f_modal_mlb
    # 4. mlb_scroll 1 hits 最大進化済み -> tap -> confirm tap!
    driver = _ScriptedDriver(
        [
            base,
            f_modal_mid,
            f_modal_mid,
            f_modal_top,
            f_modal_mlb,
            f_modal_mlb,
        ]
    )
    builder = TeamFormationBuilder(driver, cache)
    monkeypatch.setattr(builder.team_vision, "is_filter_modal_open", lambda _f: True)

    applied = builder._apply_box_filter(
        class_key=None,
        rarity=5,
        require_mlb=True,
        cfg=TeamSyncConfig(action_delay_sec=0.01),
    )
    assert applied is True
    # Must have tapped: filter_btn, reset_btn, ★5, 最大進化済み, confirm_btn (5 taps total)
    assert len(driver.taps) == 5
    # First swipe must drag scrollbar thumb back to top (x≈1704, y2<=165)
    assert len(driver.swipes) == 2
    assert 1685 <= driver.swipes[0][0] <= 1725 and driver.swipes[0][3] <= 165


def test_find_ce_filter_bond_button_handles_jp_oov_kanji_and_rejects_bond_ce_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """JP PP-OCRv3 lacks kanji '絆'; dual CN/JP OCR must match '絆アップ' & reject '種別 -> 絆礼装'."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)

    # 1) CN model reads '絆アップ' as '绊アッブ' while JP model reads OOV '綿アップ' -> hits via CN!
    def _dual_ocr(_cls, _img, server="JP"):
        if server == "CN":
            return [("QP获得量", (200, 200, 400, 240), 0.95), ("绊アッブ", (210, 340, 420, 380), 0.92)]
        return [("QP獲得量アップ", (200, 200, 400, 240), 0.98), ("綿アップ", (210, 340, 420, 380), 0.91)]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_dual_ocr))
    hit_cn = vision.find_ce_filter_bond_button(frame)
    assert hit_cn is not None
    assert hit_cn[1].startswith("CN:")
    assert 400 <= hit_cn[0][0] <= 500 and 515 <= hit_cn[0][1] <= 555

    # 2) Combat-buff screens WITHOUT reward-bonus siblings (including '件アップ' or 2-line
    #    wrapped '強化成功' + '率アップ' / '特定条' + '件アップ') must NEVER false-match!
    def _combat_only_oov(_cls, _img, server="JP"):
        if server == "CN":
            return []
        return [
            ("ATKアップ", (200, 200, 400, 240), 0.99),
            ("件アップ", (210, 340, 420, 380), 0.91),
            ("強化成功", (520, 300, 720, 330), 0.96),
            ("率アップ", (520, 336, 720, 366), 0.95),
            ("特定条", (840, 300, 1020, 330), 0.93),
            ("件アップ", (840, 336, 1020, 366), 0.92),
        ]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_combat_only_oov))
    assert vision.find_ce_filter_bond_button(frame) is None

    # 3) When a Reward-Bonus sibling ('QPアップ' / 'マスターEXPアップ') IS on the same screen,
    #    standalone JP OOV '綿アップ' / '件アップ' matches cleanly and logs the sibling anchor!
    def _jp_oov_with_reward_anchor(_cls, _img, server="JP"):
        if server == "CN":
            return []
        return [
            ("QPアップ", (520, 340, 720, 380), 0.98),
            ("綿アップ", (210, 340, 420, 380), 0.91),
        ]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_jp_oov_with_reward_anchor))
    hit_jp = vision.find_ce_filter_bond_button(frame)
    assert hit_jp is not None
    assert hit_jp[1].startswith("JP:綿アップ")
    assert "QPアップ" in hit_jp[1]

    # 4) Clipped button peeking at bottom modal border (abs_cy=860 > safe_y2) must NOT be clicked
    def _clipped_bottom_edge(_cls, _img, server="JP"):
        return [
            ("QPアップ", (520, 665, 720, 700), 0.98),
            ("絆アップ", (210, 665, 420, 700), 0.96),  # abs_cy = 175 + 682 = 857 (clipped!)
        ]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_clipped_bottom_edge))
    assert vision.find_ce_filter_bond_button(frame) is None

    # 5) Top '種別' section containing '絆礼装' (or even truncated '絆') must NEVER match!
    def _kind_section(_cls, _img, server="JP"):
        return [
            ("種別", (740, 160, 880, 195), 0.99),
            ("絆礼装", (480, 250, 680, 290), 0.98),
            ("絆", (480, 250, 560, 290), 0.90),
        ]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_kind_section))
    assert vision.find_ce_filter_bond_button(frame) is None


def test_mlb_ce_slots_prioritized_first_and_non_mlb_never_steals_equipped_mlb(
    tmp_path: Path,
) -> None:
    """MLB-requiring slots must run before non-MLB slots, and later slots must not steal equipped CEs."""
    plan = _make_plan(num_members=4, support_slot=3, with_ce=True, with_mc=False)
    # Slot 0: non-MLB CE 9409830, Slot 1: non-MLB CE 9409830, Slot 2: MLB CE 9409830!
    for m in plan.team:
        if m.slot < 3:
            m.ce_id = 9409830
            m.ce_limit_break = m.slot == 2

    sync_plan = build_team_sync_plan(
        plan,
        TeamSyncConfig(support_policy="keep", sync_ce=True, require_mlb_ce=True),
        game_support_slot=3,
        current_slots_svt={0: 100100, 1: 100200, 2: 100300, 3: None, 4: None, 5: None},
        current_slots_loaded={0: True, 1: True, 2: True, 3: True, 4: False, 5: False},
        current_ce_ok={0: False, 1: False, 2: False},
        current_mc_ok=True,
    )
    assert isinstance(sync_plan, TeamSyncPlan)
    # Slot 2 (MLB required) MUST be scheduled first ahead of slots 0 & 1!
    assert [s for s, _ in sync_plan.ces_to_pick] == [2, 0, 1]

    # In CE Box: left card = equipped (dimmed) MLB copy, middle = unequipped MLB, right = unequipped non-MLB
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    ce_path = _write_synthetic_patch(
        tmp_path / "assets" / "ce_prio.png", seed=77, cool_palette=True
    )
    cache.upsert_entity("equip", 9409830, "JP", {"id": 9409830, "rarity": 5})
    cache.upsert_asset("equip", 9409830, "equip_face", "equip_1", "http://example/ce.png", ce_path)
    ce_img = load_image(ce_path)
    assert ce_img is not None

    frame = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    # Card A (x=220..348): dimmed equipped MLB copy (already on Slot 2)
    frame[580:708, 220:348] = (ce_img.astype(np.float32) * 0.35).astype(np.uint8)
    cv2.circle(frame, (336, 694), 14, (0, 220, 255), -1)
    # Card B (x=540..668): unequipped MLB copy
    frame[580:708, 540:668] = ce_img
    cv2.circle(frame, (656, 694), 14, (0, 220, 255), -1)
    # Card C (x=860..988): unequipped non-MLB copy
    frame[580:708, 860:988] = ce_img

    # Non-MLB slot with exclude_in_party=True must pick Card C (unequipped non-MLB), leaving MLB untouched!
    res_non_mlb = vision.find_ce_in_box(
        frame, 9409830, require_mlb=False, exclude_in_party=True
    )
    assert res_non_mlb.match is not None
    assert 860 <= res_non_mlb.match.click_pos[0] <= 988
    assert res_non_mlb.match.is_mlb is False
    assert res_non_mlb.match.is_in_party is False

    # MLB slot with exclude_in_party=True must skip Card A (equipped) & Card C (non-MLB) and pick Card B!
    res_mlb = vision.find_ce_in_box(
        frame, 9409830, require_mlb=True, exclude_in_party=True
    )
    assert res_mlb.match is not None
    assert 540 <= res_mlb.match.click_pos[0] <= 668
    assert res_mlb.match.is_mlb is True
    assert res_mlb.match.is_in_party is False


def test_ce_matching_rejects_color_mismatched_card_and_deduplicates_bond_scan(
    tmp_path: Path,
) -> None:
    """Color-mismatched cards (e.g. dark-red Black Grail vs bright Holmes) must be rejected everywhere."""
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    # Create a bright warm/blue Holmes-like 150x68 equipFace template (CE #9403990)
    rng = np.random.default_rng(9403990)
    base_pat = rng.integers(0, 60, size=(17, 38), dtype=np.uint8)
    pat = cv2.resize(base_pat, (150, 68), interpolation=cv2.INTER_NEAREST)
    holmes = np.zeros((68, 150, 3), dtype=np.uint8)
    holmes[:, :, 0] = np.clip(175 + pat, 0, 255)  # bright blue
    holmes[:, :, 1] = np.clip(165 + pat, 0, 255)  # bright green
    holmes[:, :, 2] = np.clip(150 + pat, 0, 255)  # bright red (warm cream/blue)
    cv2.rectangle(holmes, (12, 8), (138, 60), (235, 220, 190), 3)

    # Create an adversarial dark-crimson Black-Grail-like card with IDENTICAL edge correlation
    # (linear affine shift in BGR -> TM_CCOEFF_NORMED ≈ 1.0, yet completely wrong color!)
    black_grail = np.zeros_like(holmes)
    black_grail[:, :, 0] = np.clip(15 + (pat // 3), 0, 255)   # almost no blue
    black_grail[:, :, 1] = np.clip(12 + (pat // 3), 0, 255)   # almost no green
    black_grail[:, :, 2] = np.clip(85 + pat, 0, 255)          # dark crimson red
    cv2.rectangle(black_grail, (12, 8), (138, 60), (20, 18, 130), 3)

    # Also register a near-twin bond CE (#9408800) to test Cross-CE Spatial NMS deduplication
    holmes_path = tmp_path / "assets" / "holmes.png"
    holmes_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(holmes_path), holmes)
    cache.upsert_entity("equip", 9403990, "JP", {"id": 9403990, "rarity": 5})
    cache.upsert_asset("equip", 9403990, "equip_face", "equip_1", "http://local/h", holmes_path)

    twin = np.clip(holmes.astype(np.int16) - 8, 0, 255).astype(np.uint8)
    twin_path = tmp_path / "assets" / "twin.png"
    cv2.imwrite(str(twin_path), twin)
    cache.upsert_entity("equip", 9408800, "JP", {"id": 9408800, "rarity": 5})
    cache.upsert_asset("equip", 9408800, "equip_face", "equip_1", "http://local/t", twin_path)

    # 1) CE Box containing ONLY the dark-crimson Black Grail at 1.85x scale
    bg_scaled = cv2.resize(black_grail, (round(150 * 1.85), round(68 * 1.85)))
    frame_bg = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    frame_bg[560 : 560 + bg_scaled.shape[0], 200 : 200 + bg_scaled.shape[1]] = bg_scaled

    assert vision.find_ce_in_box(frame_bg, 9403990).match is None
    found_bg, _ = vision.scan_bond_ces_on_page(frame_bg, [9403990, 9408800])
    assert found_bg == []

    # 2) Team Formation verification also rejects Black Grail equipped on Slot 4
    bg_team = cv2.resize(black_grail, (round(150 * 1.65), round(68 * 1.65)))
    team_bg = np.zeros((1080, 1920, 3), dtype=np.uint8)
    sx4 = vision.battle_vision.TEAM_SLOT_X[4] + 10
    team_bg[660 : 660 + bg_team.shape[0], sx4 : sx4 + bg_team.shape[1]] = bg_team
    ok_bg, _ = vision.battle_vision.verify_team_ce(team_bg, 4, 9403990)
    assert ok_bg is False

    # 3) Real Holmes card (and a uniformly dimmed equipped Holmes) MUST match, and Cross-CE NMS
    #    must emit at most 1 CE per physical card slot (choosing the exact #9403990 over #9408800)!
    h_scaled = cv2.resize(holmes, (round(150 * 1.85), round(68 * 1.85)))
    frame_ok = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    frame_ok[560 : 560 + h_scaled.shape[0], 200 : 200 + h_scaled.shape[1]] = h_scaled
    # Dimmed (55%) real Holmes copy in another column
    frame_ok[560 : 560 + h_scaled.shape[0], 600 : 600 + h_scaled.shape[1]] = (
        h_scaled.astype(np.float32) * 0.55
    ).astype(np.uint8)

    hit_box = vision.find_ce_in_box(frame_ok, 9403990)
    assert hit_box.match is not None
    found_ok, _ = vision.scan_bond_ces_on_page(frame_ok, [9403990, 9408800])
    # 2 physical cards -> exactly 2 detections (NOT 4!), both assigned to the true #9403990!
    assert len(found_ok) == 2
    assert all(f.ce_id == 9403990 for f in found_ok)


def test_ce_filter_bond_checkbox_detection_and_toggle_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FGO '効果' uses `[☐] 絆アップ` checkboxes: must click the left square (NOT text) & verify toggle."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    # Dark-navy filter modal body with a hollow white-bordered 40x40 checkbox `[☐]` at x=300..340, y=515..555
    # directly to the left of OCR label '粋アップ' (frame rect x=360..540, y=518..552; body_roi offset: x0=140, y0=175)
    f_unchecked = np.full((1080, 1920, 3), (65, 32, 18), dtype=np.uint8)
    f_unchecked = _draw_scrollbar_thumb(f_unchecked, x1=1688, x2=1720, y1=710, y2=858)
    cv2.rectangle(f_unchecked, (300, 515), (340, 555), (225, 225, 225), 3)

    # Checked state `[☑]`: bright golden-yellow checkmark drawn inside (300..340, 515..555)
    f_checked = f_unchecked.copy()
    cv2.line(f_checked, (308, 536), (318, 546), (40, 225, 255), 5)
    cv2.line(f_checked, (318, 546), (334, 523), (40, 225, 255), 5)

    def _ocr_bond_row(_cls, _img, server="JP"):
        if server == "CN":
            return []
        # body_roi coords -> frame x = 140 + rx, y = 175 + ry
        return [
            ("粋アップ", (220, 343, 400, 377), 0.94),  # frame x=360..540, y=518..552
            ("QP", (620, 343, 690, 377), 0.99),        # sibling reward anchor
        ]

    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_ocr_bond_row))

    # 1) Vision must locate the checkbox square at (320, 535) — strictly LEFT of text_x1=360!
    btn = vision.find_ce_filter_bond_button(f_unchecked)
    assert btn is not None
    (cb_x, cb_y), lbl = btn
    assert "粋アップ" in lbl and "QP" in lbl
    assert 304 <= cb_x <= 336 and 519 <= cb_y <= 551

    # 2) End-to-end _apply_bond_ce_box_filter taps checkbox (320, 535), sees checkmark appear,
    #    does NOT tap text center (450, 535), and confirms filter!
    f_top = _draw_scrollbar_thumb(
        np.full((1080, 1920, 3), (65, 32, 18), dtype=np.uint8),
        x1=1688,
        x2=1720,
        y1=159,
        y2=307,
    )
    ocr_phase = {"n": 0}

    def _ocr_flow(_cls, _img, server="JP"):
        ocr_phase["n"] += 1
        if ocr_phase["n"] == 1:
            return [("レアリティ", (740, 75, 900, 105), 0.99), ("★5", (215, 170, 295, 204), 0.99)]
        return _ocr_bond_row(_cls, _img, server=server)

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_ocr_flow))
    driver = _ScriptedDriver(
        [
            f_top,       # open filter tap -> f_top
            f_top,       # reset tap -> f_top
            f_top,       # ★5 tap -> f_top
            f_top,       # _scroll_filter_modal_to_bottom drag -> f_unchecked
            f_unchecked, # tap checkbox (320, 535) -> f_checked!
            f_checked,   # confirm tap -> f_checked
        ]
    )
    builder = TeamFormationBuilder(driver, cache)
    monkeypatch.setattr(builder.team_vision, "is_filter_modal_open", lambda _f: True)
    ok = builder._apply_bond_ce_box_filter(
        TeamSyncConfig(bond_include_4star=False, action_delay_sec=0.01)
    )
    assert ok is True
    # Must have tapped the checkbox square (x≈320), NEVER the text center (x≈450)!
    cb_taps = [pt for pt in driver.taps if 304 <= pt[0] <= 336 and 519 <= pt[1] <= 551]
    text_taps = [pt for pt in driver.taps if 360 <= pt[0] <= 540 and 515 <= pt[1] <= 555]
    assert len(cb_taps) == 1
    assert text_taps == []


def test_post_sync_action_stop_notify_and_auto_start_battle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify both 'stop_and_notify' completion modal and 'start_battle' automatic handoff."""
    from backend.api.state import AppContext
    from backend.core.engine.runner import EngineStatus, RunConfig

    # 1) stop_and_notify (default) emits completed_modal with reason='auto_team_completed'
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    plan = _make_plan(num_members=1, support_slot=0, with_ce=False, with_mc=False)
    f_team = _make_team_frame(mapper, support_slot=0)

    events_notify: list[dict] = []
    driver1 = _ScriptedDriver([f_team, f_team])
    builder1 = TeamFormationBuilder(driver1, cache, on_event=events_notify.append)
    builder1.start(plan, TeamSyncConfig(support_policy="keep", post_sync_action="stop_and_notify"))
    deadline = time.monotonic() + 3.0
    while builder1.is_running() and time.monotonic() < deadline:
        time.sleep(0.02)
    st1 = builder1.status()
    assert st1.state == "finished"
    assert st1.alert_reason == "auto_team_completed"
    assert any(
        isinstance(ev.get("completed_modal"), dict)
        and ev["completed_modal"].get("reason") == "auto_team_completed"
        for ev in events_notify
    )

    # 2) start_battle via AppContext automatically hands off to start_battle() on clean finish
    ctx = AppContext(AppSettings(data_dir=tmp_path / "ctx1"))
    ctx.device = _ScriptedDriver([f_team, f_team])  # type: ignore[assignment]
    started_battles: list[tuple[str | None, int]] = []

    def _fake_start_battle(p: BattlePlan, rc: RunConfig) -> EngineStatus:
        started_battles.append((p.plan_id, rc.target_runs))
        return EngineStatus(state="running", plan_id=p.plan_id, target_runs=rc.target_runs)

    monkeypatch.setattr(ctx, "start_battle", _fake_start_battle)
    ctx.start_team_sync(
        plan,
        TeamSyncConfig(support_policy="keep", post_sync_action="start_battle"),
        auto_battle_run_cfg=RunConfig(target_runs=7),
    )
    deadline = time.monotonic() + 3.0
    while (ctx.is_team_sync_running() or not started_battles) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert started_battles == [(plan.plan_id, 7)]
    assert ctx.team_sync_status().alert_reason is None

    # 3) start_battle must NOT launch battle when team sync pauses on precheck alert
    started_battles.clear()
    f_wrong_sup = _make_team_frame(mapper, support_slot=2)  # plan expects support at slot 0!
    ctx.device = _ScriptedDriver([f_wrong_sup])  # type: ignore[assignment]
    ctx.start_team_sync(
        plan,
        TeamSyncConfig(support_policy="keep", post_sync_action="start_battle"),
        auto_battle_run_cfg=RunConfig(target_runs=7),
    )
    deadline = time.monotonic() + 3.0
    while ctx.is_team_sync_running() and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.08)
    assert ctx.team_sync_status().state == "paused_alert"
    assert started_battles == []

    # 4) API persists post_sync_action per plan
    app = create_app(AppSettings(data_dir=tmp_path / "api"))
    client = TestClient(app)
    saved_plan = app.state.ctx.plan_store.save(plan)
    assert saved_plan.plan_id is not None
    r_err = client.post(
        "/api/engine/team-sync/start",
        json={"plan_id": saved_plan.plan_id, "post_sync_action": "start_battle"},
    )
    assert r_err.status_code == 400  # no device connected, but config persisted
    reloaded = client.get(f"/api/plans/{saved_plan.plan_id}").json()
    assert reloaded["auto_team"]["post_sync_action"] == "start_battle"


def test_empty_slot_servant_detail_long_press_class_disambiguation_and_learned_portrait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty-slot servants are identified via long-press Servant Detail OCR, disambiguated by class/cost, and cached."""
    from backend.core.engine.bond_ce import ServantDirectoryEntry, match_servant_in_directory
    from backend.core.vision.ocr import LocalOcrEngine

    directory = {
        100100: ServantDirectoryEntry(
            100100, "アルトリア・ペンドラゴン", "阿尔托莉雅·潘德拉贡", "アルトリア・ペンドラゴン",
            "saber", 5, 16, (100, 2001, 2002, 2795),
        ),
        302000: ServantDirectoryEntry(
            302000, "アルトリア・ペンドラゴン", "阿尔托莉雅·潘德拉贡(枪)", "アルトリア・ペンドラゴン",
            "lancer", 5, 16, (101, 102, 2001, 2002, 2795),
        ),
        504500: ServantDirectoryEntry(
            504500, "アルトリア・キャスター", "阿尔托莉雅·卡斯特", "アルトリア・キャスター",
            "caster", 5, 16, (104, 203, 302, 303),
        ),
        304800: ServantDirectoryEntry(
            304800, "妖精騎士ランスロット", "妖精骑士兰斯洛特", "妖精騎士ランスロット",
            "lancer", 5, 16, (101, 102, 2002, 2858),
        ),
    }

    # 1) Class disambiguation picks Lancer Artoria (302000) over Saber Artoria (100100) despite identical name
    hit_lancer = match_servant_in_directory(
        ["アルトリア・ペンドラゴン"], directory, preferred_class="lancer", preferred_cost=16
    )
    assert hit_lancer is not None and hit_lancer[0].svt_id == 302000

    # 1b) Unlocked True Name ('メリュジーヌ') resolves to spoiler-titled directory entry 304800
    hit_melusine = match_servant_in_directory(
        ["メリュジーヌ"], directory, preferred_class="lancer", preferred_cost=16
    )
    assert hit_melusine is not None and hit_melusine[0].svt_id == 304800

    # 2) is_servant_box_screen distinguishes Servant Detail ('サーヴァント詳細') vs Servant Box ('サーヴァント選択')
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))

    blank = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    monkeypatch.setattr(
        LocalOcrEngine, "read_line", classmethod(lambda cls, img, server="JP": ("サーヴァント詳細", 0.99))
    )
    assert vision.is_servant_box_screen(blank) is False
    monkeypatch.setattr(
        LocalOcrEngine, "read_line", classmethod(lambda cls, img, server="JP": ("サーヴァント選択", 0.99))
    )
    assert vision.is_servant_box_screen(blank) is True

    # 3) End-to-end long-press inspection on Slot 4 -> Detail OCR identifies Lancer Artoria -> saves portrait
    f_team = _make_team_frame(mapper, support_slot=2)
    rng = np.random.default_rng(302000)
    sx4 = vision.battle_vision.TEAM_SLOT_X[4]
    svt_art = rng.integers(40, 230, size=(310, 236, 3), dtype=np.uint8)
    cv2.circle(svt_art, (118, 120), 60, (240, 200, 90), -1)
    f_team[265:575, sx4 + 24 : sx4 + 260] = svt_art

    f_detail = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    monkeypatch.setattr(
        LocalOcrEngine, "read_line", classmethod(lambda cls, img, server="JP": ("サーヴァント詳細", 0.99))
    )

    def _detail_boxes(_cls, img, server="JP"):
        # Band 1 (padded): w≈1275, h≈256; Band 2 (padded Class): w≈530, h≈124; Band 3 (COST): w≈410, h≈85
        h, w = img.shape[:2]
        if w >= 1000:
            return [("アルトリア・ペンドラゴン", (440, 94, 980, 158), 0.98)]
        if 460 <= w <= 580:
            return [("ランサー", (280, 48, 440, 76), 0.99)]
        if 360 <= w <= 460 and h <= 105:
            return [("COST 16", (60, 15, 220, 55), 0.99)]
        return [("16+12", (10, 5, 110, 35), 0.99)]

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_detail_boxes))

    # ScriptedDriver: initial f_team -> long-press swipe -> f_detail -> close tap -> f_team
    driver = _ScriptedDriver([f_team, f_detail, f_team])
    builder = TeamFormationBuilder(driver, cache)
    profile, cands, returned_team = builder._inspect_empty_slot_via_detail(
        f_team,
        4,
        TeamSyncConfig(action_delay_sec=0.01, screen_wait_timeout_sec=1.0),
        directory=directory,
        excluded_svt_ids=set(),
    )
    assert profile is not None
    assert profile.svt_id == 302000
    assert 101 in profile.trait_ids and 2795 in profile.trait_ids
    assert cands
    assert returned_team is f_team
    # Verify a true stationary long-press (x1==x2, y1==y2) was sent on slot 4,
    # and close tap targeted top-left '◀ 閉じる' (x≈60, y≈62)
    assert len(driver.swipes) == 1
    assert driver.swipes[0][0] == driver.swipes[0][2] and driver.swipes[0][1] == driver.swipes[0][3]
    assert len(driver.taps) == 1
    assert 20 <= driver.taps[0][0] <= 110 and 20 <= driver.taps[0][1] <= 110

    # 4) Next run: zero-tap identify_live_empty_slot_servant hits learned portrait cache immediately!
    cached_hit = builder.team_vision.identify_live_empty_slot_servant(
        f_team, 4, directory=directory, excluded_svt_ids=set()
    )
    assert cached_hit is not None
    assert cached_hit.svt_id == 302000
    assert cached_hit.name == "阿尔托莉雅·潘德拉贡(枪)"


def test_sync_optimal_bond_ces_unequips_unallocated_slot_before_equipping_empty_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When TOTAL COST is full (115/115) with slot 3 empty & slots 4/5 holding COST 12 CEs,
    unallocated slot 5 MUST be unequipped FIRST and delta<=0 slot 4 equipped BEFORE empty slot 3
    so temporary TOTAL COST never exceeds 115!"""
    from backend.core.engine.bond_ce import BondServantProfile, ScannedOwnedCe

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_team = _make_team_frame(mapper, support_slot=1)
    f_box = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    driver = _ScriptedDriver([f_team, f_box, f_team, f_team])
    builder = TeamFormationBuilder(driver, cache)

    # Party state: 115/115 full; slot 3 = COST 0 (empty), slot 4 = Teatime (COST 12), slot 5 = Alien God (COST 12)
    slot_costs: dict[int, int] = {0: 12, 2: 12, 3: 0, 4: 12, 5: 12}
    slot_ces: dict[int, int | None] = {0: 9409830, 2: 9409830, 3: None, 4: 9403520, 5: 9408800}
    cur_total_cost = [115]
    max_total_cost = 115
    actions: list[tuple[str, int, int | None]] = []

    monkeypatch.setattr(builder, "_wait_for_team_screen", lambda _t: f_team)
    monkeypatch.setattr(builder, "_wait_leave_team_screen", lambda _t: f_box)
    monkeypatch.setattr(builder.battle_vision, "is_team_slot_loaded", lambda _f, _s: True)
    monkeypatch.setattr(
        builder.team_vision, "read_total_cost", lambda _f, on_box_screen=False: (115, 115)
    )
    monkeypatch.setattr(
        builder.team_vision,
        "is_team_ce_slot_equipped",
        lambda _f, slot: slot_costs.get(slot, 0) > 0,
    )
    monkeypatch.setattr(
        builder.team_vision,
        "detect_team_slot_ce_id",
        lambda _f, slot, _cids: slot_ces.get(slot),
    )
    monkeypatch.setattr(
        builder.team_vision,
        "read_team_slot_ce_cost",
        lambda _f, slot: slot_costs.get(slot, 0),
    )
    monkeypatch.setattr(
        builder.team_vision,
        "identify_live_empty_slot_servant",
        lambda _f, slot, **_kw: {
            3: BondServantProfile(3, 405900, "リリス", 16, frozenset({2821, 103})),
            4: BondServantProfile(4, 304800, "妖兰", 16, frozenset({2821, 304})),
            5: BondServantProfile(5, 700900, "阿斯忒里俄斯", 3, frozenset({2821, 304})),
        }.get(slot),
    )
    monkeypatch.setattr(builder, "_apply_bond_ce_box_filter", lambda _cfg: True)
    monkeypatch.setattr(
        builder,
        "_scan_owned_bond_ces_in_box",
        lambda _cat, _cfg, bond_filter_applied=True: [
            ScannedOwnedCe(9403520, is_mlb=True),  # Teatime
            ScannedOwnedCe(9407480, is_mlb=True),  # NFF Love (Beast-like +20%, Pure ATK 2000)
            ScannedOwnedCe(9408800, is_mlb=True),  # Alien God (Evil/Star +20%, Pure ATK 2000)
        ],
    )

    def _fake_unequip(slot: int, _cfg: TeamSyncConfig) -> tuple[bool, bool]:
        actions.append(("unequip", slot, slot_ces.get(slot)))
        cur_total_cost[0] -= slot_costs.get(slot, 0)
        slot_costs[slot] = 0
        slot_ces[slot] = None
        return True, False

    def _fake_pick(
        slot: int, ce_id: int, _ce_name: str, **_kw: object
    ) -> str:
        delta = 12 - slot_costs.get(slot, 0)
        if cur_total_cost[0] + delta > max_total_cost:
            actions.append(("overflow", slot, ce_id))
            return "cost_exceeded"
        cur_total_cost[0] += delta
        slot_costs[slot] = 12
        slot_ces[slot] = ce_id
        actions.append(("equip", slot, ce_id))
        return "ok"

    monkeypatch.setattr(builder, "_unequip_ce_on_slot", _fake_unequip)
    monkeypatch.setattr(builder, "_pick_ce_by_id_for_slot", _fake_pick)

    # Seed Draco & Tamamo (with traitAdd 2821) in cache
    cache.upsert_entity(
        "servant",
        3300100,
        "JP",
        {"id": 3300100, "name": "ドラコー", "cost": 16, "traits": [{"id": 2821}, {"id": 304}]},
    )
    cache.upsert_entity(
        "servant",
        500300,
        "JP",
        {
            "id": 500300,
            "name": "玉藻の前",
            "cost": 16,
            "traits": [{"id": 104}, {"id": 304}],
            "traitAdd": [{"idx": 1, "trait": [{"id": 2821}], "limitCount": -1, "eventId": 0}],
        },
    )

    plan = BattlePlan(
        plan_id="p-kemono",
        name="兽科队测试",
        server="JP",
        team=[
            TeamMember(slot=0, svt_id=3300100, name_cn="德拉科", ce_id=9409830, check_ce=True),
            TeamMember(slot=1, svt_id=2801400, name_cn="助战", is_support=True),
            TeamMember(slot=2, svt_id=500300, name_cn="玉藻前", ce_id=9409830, check_ce=True),
        ],
    )
    cfg = TeamSyncConfig(
        auto_bond_ce=True,
        bond_ce_slots=[3, 4, 5],
        bond_atk_priority_slots=[4],
        bond_include_4star=False,
        action_delay_sec=0.01,
    )
    own_by_slot = {m.slot: m for m in plan.team if not m.is_support}
    ok, assigned, _grand_rew, _ = builder._sync_optimal_bond_ces(
        plan,
        cfg,
        game_support_slot=1,
        target_slots=[3, 4, 5],
        own_by_slot=own_by_slot,
        step_idx=0,
        total_steps=10,
    )
    assert ok is True
    assert cur_total_cost[0] == 115
    # Exact safe order: 1) unequip slot 5 (115->103), 2) equip slot 4 (delta 0, stays 103), 3) equip slot 3 (103->115)
    assert actions == [
        ("unequip", 5, 9408800),
        ("equip", 4, 9407480),
        ("equip", 3, 9408800),
    ]
    assert assigned[4][0] == 9407480  # NFF Love on ATK priority slot 5 (index 4)
    assert assigned[3][0] == 9408800  # Alien God on slot 4 (index 3)


def test_filter_orange_selected_star5_never_double_tapped_and_detail_waits_for_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1) Orange/gold selected ★5 filter button must NOT be double-tapped back off.
    2) Long-press Servant Detail must wait until bottom-right Loading/Connecting clears before OCR."""
    from backend.core.engine.bond_ce import ServantDirectoryEntry
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    # 1) Blue unselected ★5 pill at (397, 362) turns bright orange/gold (BGR ~(20, 165, 245)) when tapped
    f_blue = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    cv2.rectangle(f_blue, (340, 330), (455, 395), (190, 95, 30), -1)  # vivid blue in BGR
    f_orange = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    cv2.rectangle(f_orange, (340, 330), (455, 395), (20, 165, 245), -1)  # bright orange/gold in BGR

    assert vision.is_filter_button_blue(f_blue, (397, 362)) is True
    assert vision.is_filter_button_selected(f_orange, (397, 362)) is True
    assert vision.is_filter_button_toggled_from_blue(f_blue, f_orange, (397, 362)) is True

    # 2) _inspect_empty_slot_via_detail waits through bottom-right Loading frames before running OCR
    f_team = _make_team_frame(mapper, support_slot=1)
    f_loading = np.full((1080, 1920, 3), 12, dtype=np.uint8)  # dark loading transition
    f_detail = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    # Draw bright white patch in bottom-right on f_loading to simulate 'Loading...'
    cv2.rectangle(f_loading, (1400, 1005), (1650, 1055), (240, 240, 240), -1)

    directory = {
        304800: ServantDirectoryEntry(
            304800, "妖精騎士ランスロット", "妖精骑士兰斯洛特", "妖精騎士ランスロット",
            "lancer", 5, 16, (101, 102, 2821, 2858),
        ),
    }

    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(
        LocalOcrEngine, "read_line", classmethod(lambda cls, img, server="JP": ("", 0.0))
    )

    def _ocr_boxes(_cls, img, server="JP"):
        h, w = img.shape[:2]
        # Bottom-right Loading ROI check: bright white patch on f_loading returns 'Loading...'
        if w >= 550 and h <= 140 and float(img.mean()) < 100 and (img[:, :, 2] > 200).sum() > 200:
            return [("Loading...", (140, 45, 390, 95), 0.99)]
        if w >= 1000:
            return [("メリュジーヌ", (440, 94, 980, 158), 0.98)]
        if 440 <= w <= 580:
            return [("ランサー", (280, 48, 440, 76), 0.99)]
        if 360 <= w <= 460 and h <= 105:
            return [("COST 16", (60, 15, 220, 55), 0.99)]
        return []

    monkeypatch.setattr(LocalOcrEngine, "read_boxes", classmethod(_ocr_boxes))

    # Sequence on captures: 1st & 2nd after swipe return f_loading, 3rd+ return f_detail!
    cap_seq = {"n": 0}
    driver = _ScriptedDriver([f_team, f_detail, f_team])
    orig_capture = driver.capture

    def _seq_capture() -> np.ndarray:
        if len(driver.swipes) == 1 and len(driver.taps) == 0:
            cap_seq["n"] += 1
            if cap_seq["n"] <= 2:
                return f_loading
            return f_detail
        return orig_capture()

    driver.capture = _seq_capture  # type: ignore[method-assign]
    builder = TeamFormationBuilder(driver, cache)
    prof, _cands, _ret = builder._inspect_empty_slot_via_detail(
        f_team,
        4,
        TeamSyncConfig(action_delay_sec=0.01, screen_wait_timeout_sec=1.5),
        directory=directory,
        excluded_svt_ids=set(),
    )
    assert cap_seq["n"] >= 3  # Proves we waited through both Loading frames before OCR
    assert prof is not None and prof.svt_id == 304800


def test_party_edit_clear_all_ces_button_detection_and_disband_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect magenta 'パーティ編集' in both saved (x≈561) & unsaved (x≈518) states,
    run 'パーティの概念礼装をすべて解除 -> 決定', and strictly reject '解散' dialogs."""
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)
    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": False))

    # 1) Saved 'パーティ確認' state: magenta button at (508..614, 975..1060) -> center (561, 1017)
    f_saved = _make_team_frame(mapper, support_slot=1)
    cv2.rectangle(f_saved, (508, 975), (614, 1060), (75, 15, 200), -1)  # magenta/crimson in BGR
    pt_saved = vision.detect_party_edit_button(f_saved)
    assert 540 <= pt_saved[0] <= 580 and 1000 <= pt_saved[1] <= 1035

    # 2) Unsaved 'パーティ編成' state: Cancel on far left (85..345) + magenta Party Edit shifted to (444..592)
    f_unsaved = _make_team_frame(mapper, support_slot=1)
    cv2.rectangle(f_unsaved, (85, 975), (345, 1060), (75, 15, 200), -1)  # Cancel (must be ignored!)
    cv2.rectangle(f_unsaved, (444, 975), (592, 1060), (75, 15, 200), -1)  # Shifted パーティ編集
    pt_unsaved = vision.detect_party_edit_button(f_unsaved)
    assert 495 <= pt_unsaved[0] <= 540 and 1000 <= pt_unsaved[1] <= 1035

    # 3) Synthetic 'パーティ編集' modal (5 white pills) & '概念礼装選択解除' confirm dialog (2 bottom pills)
    f_modal = np.full((1080, 1920, 3), (110, 60, 20), dtype=np.uint8)
    for (x1, y1, x2, y2) in (
        (428, 409, 931, 502),
        (991, 409, 1494, 502),
        (428, 541, 931, 633),
        (991, 541, 1493, 633),
        (709, 672, 1212, 764),
        (775, 808, 1146, 890),
    ):
        cv2.rectangle(f_modal, (x1, y1), (x2, y2), (240, 240, 240), -1)

    f_confirm = np.full((1080, 1920, 3), (110, 60, 20), dtype=np.uint8)
    cv2.rectangle(f_confirm, (479, 859), (849, 942), (240, 240, 240), -1)
    cv2.rectangle(f_confirm, (1070, 859), (1443, 942), (240, 240, 240), -1)

    clear_pt = vision.detect_party_edit_clear_ces_button(f_modal)
    assert clear_pt is not None and 1200 <= clear_pt[0] <= 1280 and 560 <= clear_pt[1] <= 615

    confirm_pt = vision.detect_party_clear_ces_confirm_button(f_confirm)
    assert confirm_pt is not None and 1210 <= confirm_pt[0] <= 1300 and 875 <= confirm_pt[1] <= 925

    # 4) End-to-end _clear_all_party_ces taps: Party Edit -> Clear All CEs -> Decide
    driver = _ScriptedDriver([f_unsaved, f_modal, f_confirm, f_unsaved])
    builder = TeamFormationBuilder(driver, cache)
    ok = builder._clear_all_party_ces(TeamSyncConfig(action_delay_sec=0.01, screen_wait_timeout_sec=1.0))
    assert ok is True
    assert len(driver.taps) == 3
    assert 495 <= driver.taps[0][0] <= 540   # パーティ編集 (unsaved shift)
    assert 1200 <= driver.taps[1][0] <= 1280 and 560 <= driver.taps[1][1] <= 615  # 概念礼装すべて解除
    assert 1210 <= driver.taps[2][0] <= 1300 and 875 <= driver.taps[2][1] <= 925  # 決定

    # 5) Safety guard: OCR detecting 'パーティを解散' MUST NEVER be confirmed!
    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(
        LocalOcrEngine,
        "read_boxes",
        classmethod(
            lambda cls, img, server="JP": [
                ("パーティを解散します", (400, 200, 900, 260), 0.99),
                ("決定", (900, 780, 1080, 830), 0.99),
            ]
        ),
    )
    assert vision.detect_party_clear_ces_confirm_button(f_confirm) is None


def test_box_face_preferred_for_ce_box_and_cleared_empty_slot_never_hallucinates_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1) CE Box scan prefers 128x128 `box_face` over 150x68 `equip_face`.
    2) When party CEs were cleared (or slot is visually empty), noisy OCR '3+9' must NEVER trigger
       a false unequip or reset the active 5★+絆アップ CE Box filter."""
    from backend.core.engine.bond_ce import BondServantProfile, ScannedOwnedCe

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    # Register a mismatched dummy equip_face AND a true 128x128 box_face for CE #9407480 (NFF Love)
    wrong_ef = _write_synthetic_patch(tmp_path / "wrong_ef.png", seed=1, size=(150, 68), cool_palette=True)
    true_bf = _write_synthetic_patch(tmp_path / "true_bf.png", seed=7480, size=(128, 128), cool_palette=True)
    cache.upsert_asset("equip", 9407480, "equip_face", "equip_9407480", "http://x/ef", wrong_ef)
    cache.upsert_asset("equip", 9407480, "box_face", "box_9407480", "http://x/bf", true_bf)

    # Render scaled 208x208 box_face card in CE Box grid (like real 1080p FGO 7-col grid)
    bf_img = load_image(true_bf)
    assert bf_img is not None
    bf_card = cv2.resize(bf_img, (211, 211), interpolation=cv2.INTER_AREA)
    f_box = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    f_box[570 : 570 + 211, 220 : 220 + 211] = bf_card
    cv2.circle(f_box, (220 + 190, 570 + 190), 14, (20, 220, 250), -1)  # golden MLB star

    found, _ = vision.scan_bond_ces_on_page(f_box, [9407480])
    assert len(found) == 1 and found[0].ce_id == 9407480 and found[0].is_mlb is True
    box_hit = vision.find_ce_in_box(f_box, 9407480, require_mlb=True)
    assert box_hit.match is not None and box_hit.match.score >= 0.90

    # 2) Empty slot 5 with noisy OCR returning CE cost 9 MUST be ignored when all_party_ces_cleared=True,
    #    keeping skip_filter=True (5★+絆アップ intact) across all bond CE equips!
    f_team = _make_team_frame(mapper, support_slot=1)
    driver = _ScriptedDriver([f_team, f_box, f_team, f_team])
    builder = TeamFormationBuilder(driver, cache)

    monkeypatch.setattr(builder, "_wait_for_team_screen", lambda _t: f_team)
    monkeypatch.setattr(builder, "_wait_leave_team_screen", lambda _t: f_box)
    monkeypatch.setattr(builder.battle_vision, "is_team_slot_loaded", lambda _f, _s: True)
    monkeypatch.setattr(
        builder.team_vision, "read_total_cost", lambda _f, on_box_screen=False: (67, 115)
    )
    # Simulate noisy OCR hallucinating CE cost 9 on empty slot 5!
    monkeypatch.setattr(builder.team_vision, "read_team_slot_ce_cost", lambda _f, slot: 9 if slot == 5 else 0)
    monkeypatch.setattr(builder.team_vision, "is_team_ce_slot_equipped", lambda _f, _s: False)
    monkeypatch.setattr(
        builder.team_vision,
        "identify_live_empty_slot_servant",
        lambda _f, slot, **_kw: {
            3: BondServantProfile(3, 500300, "玉藻前", 16, frozenset({2821, 304})),
            4: BondServantProfile(4, 302400, "玉藻前", 16, frozenset({2821})),
            5: BondServantProfile(5, 700900, "阿斯忒里俄斯", 3, frozenset({2821, 304})),
        }.get(slot),
    )
    monkeypatch.setattr(builder, "_apply_bond_ce_box_filter", lambda _cfg: True)
    monkeypatch.setattr(
        builder,
        "_scan_owned_bond_ces_in_box",
        lambda _cat, _cfg, bond_filter_applied=True: [
            ScannedOwnedCe(9407480, is_mlb=True),  # NFF Love (Beast-like +20%, 5/5 = +1318)
            ScannedOwnedCe(9408800, is_mlb=True),  # Alien God (Evil +20%, 4/5 = +1054)
        ],
    )

    unequip_calls: list[int] = []
    pick_skip_flags: list[bool] = []
    monkeypatch.setattr(
        builder,
        "_unequip_ce_on_slot",
        lambda slot, _cfg: (unequip_calls.append(slot) or True, False),
    )

    def _rec_pick(slot: int, ce_id: int, _name: str, **kw: object) -> str:
        pick_skip_flags.append(bool(kw.get("skip_filter")))
        return "ok"

    monkeypatch.setattr(builder, "_pick_ce_by_id_for_slot", _rec_pick)

    cache.upsert_entity(
        "servant", 3300100, "JP", {"id": 3300100, "cost": 16, "traits": [{"id": 2821}, {"id": 304}]}
    )
    cache.upsert_entity(
        "servant",
        604200,
        "JP",
        {
            "id": 604200,
            "cost": 16,
            "traits": [{"id": 105}, {"id": 304}],
            "traitAdd": [{"idx": 1, "trait": [{"id": 2821}], "limitCount": -1, "eventId": 0}],
        },
    )
    plan = BattlePlan(
        plan_id="p-kemono-clear",
        name="全解除兽科测试",
        server="JP",
        team=[
            TeamMember(slot=0, svt_id=3300100, name_cn="德拉科"),
            TeamMember(slot=1, svt_id=2801400, name_cn="助战", is_support=True),
            TeamMember(slot=2, svt_id=604200, name_cn="光狐"),
        ],
    )
    ok, assigned, _grand_rew, _ = builder._sync_optimal_bond_ces(
        plan,
        TeamSyncConfig(
            auto_bond_ce=True,
            bond_ce_slots=[0, 2, 3, 4, 5],
            bond_atk_priority_slots=[0],
            bond_include_4star=False,
            action_delay_sec=0.01,
        ),
        game_support_slot=1,
        target_slots=[0, 2, 3, 4, 5],
        own_by_slot={m.slot: m for m in plan.team if not m.is_support},
        step_idx=0,
        total_steps=10,
        all_party_ces_cleared=True,
    )
    assert ok is True
    assert unequip_calls == []  # Never tries to unequip empty slot 5!
    assert pick_skip_flags == [True, True]  # 5★+絆アップ filter stayed active for every bond CE!
    assert assigned[0][0] == 9407480  # NFF Love on ATK-priority slot 1 (index 0)
    assert assigned[2][0] == 9408800  # Alien God on frontline slot 3 (index 2)


def test_grand_duel_p0_guards_plan_carousel_clear_and_steal_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0: Grand slots are protected from removal/single-slot CE taps/party-clear/stealing and verified via carousel."""
    cache = AtlasCacheStore(tmp_path / "idx.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))

    # 1) build_team_sync_plan protects Grand slot from removal & routes Grand fixed CEs to grand_ces_to_pick
    plan = BattlePlan(
        plan_id="p-grand-p0",
        name="戴冠战安全测试",
        server="JP",
        team=[
            TeamMember(
                slot=0,
                svt_id=100100,
                name_cn="冠位剑",
                is_grand=True,
                ce_id=9400140,
                check_ce=True,
                bond_ce_id=9400100,
                check_bond_ce=True,
                reward_ce_id=9409320,
                check_reward_ce=True,
            ),
            TeamMember(slot=1, svt_id=100100, name_cn="助战", is_support=True, is_grand=True),
            TeamMember(slot=2, svt_id=100200, name_cn="副手", ce_id=9401970, check_ce=True),
        ],
    )
    cfg = TeamSyncConfig(
        sync_ce=True,
        keep_empty_slot_servants=False,
        auto_bond_ce=True,
        bond_ce_slots=[3],  # Slot 0 keeps fixed normal CE; Slot 0 reward CE is fixed
        action_delay_sec=0.01,
    )
    sync_plan = build_team_sync_plan(
        plan,
        cfg,
        game_support_slot=1,
        current_slots_svt={0: 100100, 1: None, 2: 100200, 3: None, 4: None, 5: None},
        current_slots_loaded={0: True, 1: True, 2: True, 3: True, 4: False, 5: False},
        current_ce_ok={0: False, 2: False},
        current_mc_ok=True,
        grand_slots={0, 3},  # Slot 3 is also a live-detected Grand slot in empty slot
        current_grand_sub_ces={0: {"normal": None, "bond": 9400100, "reward": None}},
    )
    assert isinstance(sync_plan, TeamSyncPlan)
    assert 3 not in sync_plan.slots_to_remove  # Never remove live Grand slot!
    assert [s for s, _ in sync_plan.ces_to_pick] == [2]  # Only normal slot 2 in ces_to_pick
    assert [(s, sub, cid) for s, sub, cid, *_ in sync_plan.grand_ces_to_pick] == [
        (0, "normal", 9400140),
        (0, "reward", 9409320),  # bond 9400100 already matched -> skipped!
    ]

    # 2) Carousel multi-frame sampling finds Grand CE appearing on frame 3
    f0 = _make_team_frame(mapper, support_slot=1)
    f1 = f0.copy()
    f2 = f0.copy()
    f3 = f0.copy()
    driver = _ScriptedDriver([f1, f2, f3])
    builder = TeamFormationBuilder(driver, cache)
    seen_frames = [0]

    monkeypatch.setattr(builder.battle_vision, "has_team_ce_templates", lambda _cid: True)

    def _fake_verify_ce(_frame: np.ndarray, slot: int, cid: int) -> tuple[bool, float]:
        seen_frames[0] += 1
        if slot == 0 and cid == 9400140 and seen_frames[0] >= 3:
            return True, 0.94
        return False, 0.20

    monkeypatch.setattr(builder.battle_vision, "verify_team_ce", _fake_verify_ce)
    found, _last_frame = builder._sample_grand_slot_ces(
        f0, 0, [9400140], cfg, stop_on_all_found=True
    )
    assert found == {9400140}
    assert seen_frames[0] == 3

    # 3) _pick_ce_by_id_for_slot with allow_steal_confirm=False refuses transfer popup & returns not_found
    from backend.core.engine.team_builder import BoxMatch, BoxSearchOutcome

    f_box = np.full((1080, 1920, 3), 35, dtype=np.uint8)
    driver2 = _ScriptedDriver([f_box, f_box, f0])
    builder2 = TeamFormationBuilder(driver2, cache)
    monkeypatch.setattr(builder2.team_vision, "_get_ce_box_template_paths", lambda _cid: ({"0": Path("x")}, True))
    monkeypatch.setattr(builder2, "_wait_leave_team_screen", lambda _t: f_box)
    monkeypatch.setattr(builder2, "_wait_for_team_screen", lambda _t: f0)
    monkeypatch.setattr(builder2, "_scroll_box_to_top", lambda _cfg, is_ce=True: None)
    monkeypatch.setattr(
        builder2.team_vision,
        "find_ce_in_box",
        lambda _f, _cid, **_kw: BoxSearchOutcome(
            match=BoxMatch(click_pos=(500, 650), rect=(400, 550, 600, 750), score=0.95, variant_key="0")
        ),
    )
    monkeypatch.setattr(
        builder2.team_vision,
        "detect_confirm_yes_button",
        lambda _f: (1255, 845),  # Transfer confirmation dialog popped up!
    )
    monkeypatch.setattr(builder2.team_vision, "detect_party_modal_cancel_button", lambda _f: (664, 845))

    res = builder2._pick_ce_by_id_for_slot(
        2,
        9409320,
        "流转的剑圣",
        require_mlb=True,
        cfg=TeamSyncConfig(action_delay_sec=0.01, screen_wait_timeout_sec=1.0),
        skip_filter=True,
        alert_on_missing=False,
        exclude_in_party=True,
        allow_steal_confirm=False,
    )
    assert res == "not_found"
    # Verify it tapped Cancel (664, 845) instead of Yes (1255, 845)!
    assert (1255, 845) not in driver2.taps
    assert (664, 845) in driver2.taps


def test_sync_optimal_bond_ces_grand_duel_p0_p1_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0+P1: Live Grand Duel optimization protects Grand carousel CEs & jointly solves 0-COST Grand Reward slot."""
    from backend.core.engine.bond_ce import ScannedOwnedCe

    cache = AtlasCacheStore(tmp_path / "idx.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    f_team = _make_team_frame(mapper, support_slot=1)
    f_box = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    driver = _ScriptedDriver([f_team, f_box, f_team, f_team])
    builder = TeamFormationBuilder(driver, cache)

    # Seed Saber metadata for slot 0 (Grand) and slot 2 (Normal)
    cache.upsert_entity(
        "servant",
        100100,
        "JP",
        {"id": 100100, "name": "アルトリア", "className": "saber", "cost": 16, "traits": [{"id": 100}, {"id": 300}, {"id": 303}, {"id": 2858}]},
    )
    cache.upsert_entity(
        "servant",
        100200,
        "JP",
        {"id": 100200, "name": "ネロ", "className": "saber", "cost": 12, "traits": [{"id": 100}, {"id": 301}, {"id": 2858}]},
    )

    monkeypatch.setattr(builder, "_wait_for_team_screen", lambda _t: f_team)
    monkeypatch.setattr(builder, "_wait_leave_team_screen", lambda _t: f_box)
    monkeypatch.setattr(builder.battle_vision, "is_team_slot_loaded", lambda _f, s: s in (0, 1, 2))
    monkeypatch.setattr(
        builder.team_vision, "read_total_cost", lambda _f, on_box_screen=False: (103, 115)
    )  # 12 COST remaining!
    monkeypatch.setattr(builder.team_vision, "is_team_ce_slot_equipped", lambda _f, s: s == 0)
    monkeypatch.setattr(builder, "_apply_bond_ce_box_filter", lambda _cfg: True)
    monkeypatch.setattr(
        builder,
        "_scan_owned_bond_ces_in_box",
        lambda _cat, _cfg, bond_filter_applied=True: [
            ScannedOwnedCe(9409320, is_mlb=True),  # 流转的剑圣 (Saber +20%, Pure ATK 2000)
            ScannedOwnedCe(9401970, is_mlb=True),  # 午餐 (+10%, Balanced)
            ScannedOwnedCe(9403520, is_mlb=True),  # 午茶 (+5%, Pure HP)
        ],
    )
    # Grand slot 0 modal inspection returns empty (fallback to carousel) for Case 1 & 2
    monkeypatch.setattr(
        builder,
        "_inspect_grand_slot_via_modal",
        lambda _slot, _cids, _cfg: ({}, None),
    )
    # Grand slot 0 live carousel already shows 流转的剑圣 (9409320)
    monkeypatch.setattr(
        builder,
        "_sample_grand_slot_ces",
        lambda frame, slot, _cids, _cfg, **_kw: ({9409320} if slot == 0 else set(), frame),
    )

    picked_calls: list[tuple[int, int, bool, bool]] = []
    grand_picked_calls: list[tuple[int, str, int]] = []

    def _rec_pick(slot: int, ce_id: int, _name: str, **kw: object) -> str:
        picked_calls.append(
            (slot, ce_id, bool(kw.get("exclude_in_party")), bool(kw.get("allow_steal_confirm", True)))
        )
        return "ok"

    def _rec_grand_pick(slot: int, sub_slot: str, ce_id: int, _name: str, **_kw: object) -> str:
        grand_picked_calls.append((slot, sub_slot, ce_id))
        return "ok"

    monkeypatch.setattr(builder, "_pick_ce_by_id_for_slot", _rec_pick)
    monkeypatch.setattr(builder, "_pick_grand_sub_ce_by_id", _rec_grand_pick)

    plan = BattlePlan(
        plan_id="p-grand-live",
        name="剑阶戴冠战",
        server="JP",
        team=[
            TeamMember(slot=0, svt_id=100100, name_cn="冠位呆毛", is_grand=True, ce_id=9400140),
            TeamMember(slot=1, svt_id=100100, name_cn="助战冠位", is_support=True, is_grand=True),
            TeamMember(slot=2, svt_id=100200, name_cn="尼禄", ce_id=None, check_ce=False),
        ],
    )
    own_by_slot = {m.slot: m for m in plan.team if not m.is_support}

    # Case 1: Grand Reward slot 0 NOT optimized -> carousel CE 9409320 is protected & excluded!
    # Normal slot 2 must pick Lunchtime (9401970), never stealing 9409320!
    ok1, assigned1, grand_rew1, _ = builder._sync_optimal_bond_ces(
        plan,
        TeamSyncConfig(
            auto_bond_ce=True,
            bond_ce_slots=[2],
            bond_grand_reward_slots=[],
            bond_include_4star=False,
            action_delay_sec=0.01,
        ),
        game_support_slot=1,
        target_slots=[2],
        grand_slots={0},
        grand_reward_slots=[],
        own_by_slot=own_by_slot,
        step_idx=0,
        total_steps=5,
    )
    assert ok1 is True
    assert assigned1 == {2: (9401970, "迦勒底午餐时光")}
    assert grand_rew1 == {}
    assert all(call[0] != 0 for call in picked_calls)  # Never taps Grand slot 0!

    # Case 2: Grand Reward slot 0 IS optimized (0 COST) + already equipped on live carousel -> skips re-equip!
    picked_calls.clear()
    grand_picked_calls.clear()
    ok2, assigned2, grand_rew2, _ = builder._sync_optimal_bond_ces(
        plan,
        TeamSyncConfig(
            auto_bond_ce=True,
            bond_ce_slots=[2],
            bond_grand_reward_slots=[0],
            bond_atk_priority_slots=[0],
            bond_include_4star=False,
            action_delay_sec=0.01,
        ),
        game_support_slot=1,
        target_slots=[2],
        grand_slots={0},
        grand_reward_slots=[0],
        own_by_slot=own_by_slot,
        step_idx=0,
        total_steps=5,
    )
    assert ok2 is True
    assert assigned2 == {2: (9401970, "迦勒底午餐时光")}
    assert grand_rew2 == {0: (9409320, "流转的剑圣")}
    assert grand_picked_calls == []  # Already worn -> skipped cleanly!
    opt_dict = builder.status().bond_optimization
    assert opt_dict is not None
    assert opt_dict["total_ce_cost"] == 12
    assert len(opt_dict["grand_reward_hints"]) == 1
    assert opt_dict["grand_reward_hints"][0]["ce_id"] == 9409320
    assert opt_dict["grand_reward_hints"][0]["already_equipped"] is True

    # Case 3 (P2): Grand Reward slot 0 currently holds a different CE (9403520 Teatime) via modal ->
    # auto-equips optimal 9409320 into Grand 'reward' sub-slot via _pick_grand_sub_ce_by_id!
    picked_calls.clear()
    grand_picked_calls.clear()
    monkeypatch.setattr(
        builder,
        "_inspect_grand_slot_via_modal",
        lambda slot, _cids, _cfg: (
            {
                "normal": (9400140, True, True),
                "bond": (None, False, False),
                "reward": (9403520, True, True),
            },
            f_team,
        )
        if slot == 0
        else ({}, None),
    )
    ok3, assigned3, grand_rew3, _ = builder._sync_optimal_bond_ces(
        plan,
        TeamSyncConfig(
            auto_bond_ce=True,
            bond_ce_slots=[2],
            bond_grand_reward_slots=[0],
            bond_atk_priority_slots=[0],
            bond_include_4star=False,
            action_delay_sec=0.01,
        ),
        game_support_slot=1,
        target_slots=[2],
        grand_slots={0},
        grand_reward_slots=[0],
        own_by_slot=own_by_slot,
        step_idx=0,
        total_steps=5,
    )
    assert ok3 is True
    assert assigned3 == {2: (9401970, "迦勒底午餐时光")}
    assert grand_rew3 == {0: (9409320, "流转的剑圣")}
    assert grand_picked_calls == [(0, "reward", 9409320)]
    opt_dict3 = builder.status().bond_optimization
    assert opt_dict3 is not None
    assert opt_dict3["grand_reward_hints"][0]["auto_equipped"] is True


def test_grand_duel_p2_relocation_modal_vision_and_sub_ce_pick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2: Live Grand Servant safe relocation + 3-CE modal recognition + _pick_grand_sub_ce_by_id."""
    from backend.core.engine.team_builder import BoxMatch, BoxSearchOutcome
    from backend.core.vision.ocr import LocalOcrEngine

    cache = AtlasCacheStore(tmp_path / "idx.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    # 1) Grand safe relocation: live Grand at Slot 1 (not Eresh) moves to empty Slot 5 first!
    plan = BattlePlan(
        plan_id="p-grand-reloc",
        name="Extra II 戴冠战",
        server="JP",
        team=[
            TeamMember(slot=0, svt_id=2800100, name_cn="奥伯龙", is_support=True),
            TeamMember(slot=1, svt_id=3300200, name_cn="兽埃列什", ce_id=None),
            TeamMember(
                slot=2,
                svt_id=4000100,
                name_cn="奥尔加玛丽",
                is_grand=True,
                ce_id=9403990,
                check_ce=True,
            ),
        ],
    )
    sync_plan = build_team_sync_plan(
        plan,
        TeamSyncConfig(sync_ce=True, action_delay_sec=0.01),
        game_support_slot=0,
        current_slots_svt={0: None, 1: None, 2: None, 3: None, 4: None, 5: None},
        current_slots_loaded={0: True, 1: True, 2: True, 3: True, 4: True, 5: False},
        current_ce_ok={},
        current_mc_ok=True,
        grand_slots={1},  # Account's live Grand is Typhon at Slot 1 (not Olga Marie at Slot 2!)
    )
    assert isinstance(sync_plan, TeamSyncPlan)
    assert sync_plan.party_swaps == [(1, 5)]  # Relocates live Grand from Slot 1 -> empty Slot 5
    assert [s for s, _ in sync_plan.servants_to_pick] == [1, 2]
    # Because Slot 2 is NOT live Grand on this account, Olga's CE goes to normal ces_to_pick!
    assert [s for s, _ in sync_plan.ces_to_pick] == [2]
    assert sync_plan.grand_ces_to_pick == []

    # 2) TeamVision Grand 3-CE modal recognition (OCR labels + equip_face + cyan NP50% badge)
    f_modal = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    ef_path = _write_synthetic_patch(tmp_path / "ef_9401970.png", seed=1970, size=(150, 68))
    cache.upsert_asset("equip", 9401970, "equip_face", "ef_0", "http://x/ef", ef_path)
    ef_img = load_image(ef_path)
    assert ef_img is not None
    scaled_ef = cv2.resize(ef_img, (283, 126), interpolation=cv2.INTER_AREA)
    # Paint reward card [1193..1476, 402..528] and cyan NP50% badge on bond card [819..1102, 402..528]
    f_modal[402:528, 1193:1476] = scaled_ef
    f_modal[405:465, 825:895] = (235, 210, 40)  # cyan-blue in BGR

    monkeypatch.setattr(LocalOcrEngine, "is_available", classmethod(lambda cls, server="JP": True))
    monkeypatch.setattr(
        LocalOcrEngine,
        "read_boxes",
        classmethod(
            lambda cls, img, server="JP": [
                ("通常礼装", (80, 20, 240, 60), 0.99),
                ("件礼装", (470, 20, 600, 60), 0.95),
                ("報動アップ礼装", (770, 20, 1050, 60), 0.96),
            ]
        ),
    )
    assert vision.is_grand_ce_modal_open(f_modal) is True
    assert vision.is_grand_modal_slot_equipped(f_modal, "reward") is True
    assert vision.is_grand_modal_slot_equipped(f_modal, "normal") is False
    assert vision.is_grand_modal_bond_np50_active(f_modal) is True
    assert vision.detect_grand_modal_ce_id(f_modal, "reward", [9401970]) == 9401970

    # 3) _pick_grand_sub_ce_by_id end-to-end: open modal -> reward sub-box -> pick -> decide -> commit
    f_team = _make_team_frame(mapper, support_slot=0)
    f_sub = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    state = {"phase": "team"}

    class _ModalDriver(_ScriptedDriver):
        def capture(self) -> np.ndarray:
            if state["phase"] == "modal":
                return f_modal
            if state["phase"] == "sub":
                return f_sub
            return f_team

        def tap(self, x: int, y: int) -> None:
            super().tap(x, y)
            if state["phase"] == "team":
                state["phase"] = "modal"
            elif state["phase"] == "modal" and abs(x - 1335) < 60:
                state["phase"] = "sub"
            elif state["phase"] == "sub" and abs(x - 1700) < 80:
                state["phase"] = "modal"
            elif state["phase"] == "modal" and abs(x - 1260) < 80:
                state["phase"] = "team"

    driver = _ModalDriver([f_team])
    builder = TeamFormationBuilder(driver, cache)
    monkeypatch.setattr(builder.team_vision, "is_grand_ce_modal_open", lambda fr: fr is f_modal)
    monkeypatch.setattr(builder.team_vision, "detect_grand_modal_ce_id", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        builder.team_vision, "_get_ce_box_template_paths", lambda _cid: ({"0": ef_path}, True)
    )
    monkeypatch.setattr(builder, "_scroll_box_to_top", lambda _cfg, is_ce=True: None)
    monkeypatch.setattr(
        builder.team_vision,
        "find_ce_in_box",
        lambda _f, _cid, **_kw: BoxSearchOutcome(
            match=BoxMatch(click_pos=(420, 680), rect=(320, 580, 520, 780), score=0.96, variant_key="0")
        ),
    )
    monkeypatch.setattr(builder.team_vision, "detect_confirm_yes_button", lambda _f: None)
    monkeypatch.setattr(
        builder.team_vision,
        "detect_button_point",
        lambda _f, _pk, _rk, **_kw: (1700, 455),
    )

    res = builder._pick_grand_sub_ce_by_id(
        5,
        "reward",
        9401970,
        "迦勒底午餐时光",
        require_mlb=True,
        cfg=TeamSyncConfig(action_delay_sec=0.01, screen_wait_timeout_sec=1.0),
        skip_filter=True,
        alert_on_missing=False,
    )
    assert res == "ok"
    assert state["phase"] == "team"
    # Verify exact sequence: tap team slot 5 CE -> tap reward (1335,465) -> tap card (420,680) -> decide (1700,455) -> modal confirm (1260,845)
    assert (1335, 465) in driver.taps
    assert (420, 680) in driver.taps
    assert (1700, 455) in driver.taps
    assert (1260, 845) in driver.taps
