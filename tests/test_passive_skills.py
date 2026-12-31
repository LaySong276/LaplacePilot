import os
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper
from backend.core.engine.append_skills import append_differences
from backend.core.engine.runner import BattleRunner, RunConfig
from backend.core.laplace import (
    AssistFilter,
    BattlePlan,
    LaplaceCompiler,
    decode_laplace_share,
    recompute_assist_and_team_check,
    swap_plan_frontline_slots,
)
from backend.core.vision.append_skills import (
    detect_assist_skill_mode,
    detect_team_append_levels,
    read_assist_row_append_levels,
)
from tests.test_laplace_and_atlas import SAMPLE_SHARE_URL


def sample_plan() -> BattlePlan:
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    servant = share.team.onFieldSvts[0]
    assert servant is not None
    servant.appendLvs = [0, 10, 3, 4, 5]
    servant.disabledExtraSkills = [12, 34]
    servant.allowedExtraSkills = [34]
    servant.customPassives = [{"id": 42, "future": {"keys": [1, None]}}]
    servant.customPassiveLvs = [0, 9]
    plan = LaplaceCompiler().compile(share, server="JP")
    servant.customPassives[0]["future"]["keys"].clear()
    return plan


def test_passive_roundtrip(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)
    store = app.state.ctx.plan_store
    plan = store.save(swap_plan_frontline_slots(sample_plan(), 0, 1))
    url = f"/api/plans/{plan.plan_id}"
    body = client.get(url).json()
    assert client.put(url, json=body).status_code == 200
    member = next(m for m in store.get(plan.plan_id).team if m.slot == 1)
    assert member.append_lvs == [0, 10, 3, 4, 5]
    assert member.disabled_extra_skills == [12, 34]
    assert member.allowed_extra_skills == [34]
    assert member.custom_passives == [{"id": 42, "future": {"keys": [1, None]}}]
    assert member.custom_passive_lvs == [0, 9]
    assert type(member)(slot=0, svt_id=42).custom_passives is None


PASSIVE2 = [0, 10, 0, 0, 0]


def test_own_minimum_api(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)
    plan = app.state.ctx.plan_store.save(sample_plan())
    url = f"/api/plans/{plan.plan_id}"
    body = client.get(url).json()
    assert body["team"][0]["min_append_lvs"] is None
    for invalid in ([1], [0, 11, 0, 0, 0], [0, -1, 0, 0, 0]):
        body["team"][0]["min_append_lvs"] = invalid
        assert client.put(url, json=body).status_code == 422
    body["team"][0]["min_append_lvs"] = PASSIVE2
    assert client.put(url, json=body).status_code == 200
    saved = BattlePlan.model_validate(client.get(url).json())
    swap_plan_frontline_slots(saved, 0, 1)
    member = next(m for m in saved.team if m.slot == 1)
    assert member.min_append_lvs == PASSIVE2
    assert member.append_lvs == [0, 10, 3, 4, 5]


def test_append_retry_and_all_five_slots() -> None:
    read = Mock(side_effect=[[None], [None, 10]])
    assert append_differences(PASSIVE2, read) == ([], [])
    assert read.call_count == 2
    read = Mock(return_value=[10, None])
    assert append_differences(PASSIVE2, read)[1]
    assert read.call_count == 2

    # Every passive slot (被动1..被动5) must be checked independently.
    for slot_idx in range(5):
        req = [10 if i == slot_idx else 0 for i in range(5)]
        all_ten = [10] * 5
        assert append_differences(req, lambda v=all_ten: v) == ([], [])
        locked = [0 if i == slot_idx else 10 for i in range(5)]
        failures, unknown = append_differences(req, lambda v=locked: v)
        assert not unknown and failures == [f"被动{slot_idx + 1} 未开启，要求满 10 级"]
        not_max = [1 if i == slot_idx else 10 for i in range(5)]
        failures, unknown = append_differences(req, lambda v=not_max: v)
        assert not unknown and failures == [f"被动{slot_idx + 1} 未满 10 级"]


def make_runner(tmp_path: Path) -> BattleRunner:
    device = Mock(mapper=CoordinateMapper("JP", screen_size=(1920, 1080)))
    device.capture.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    runner = BattleRunner(device, cache)
    runner._sleep = Mock()
    return runner


@pytest.mark.parametrize(
    "level,detail",
    [(None, "无法确认"), (0, "未开启"), (9, "未满 10 级"), (10, "")],
)
def test_own_gate(tmp_path: Path, level: int | None, detail: str) -> None:
    runner = make_runner(tmp_path)
    plan = sample_plan()
    plan.team_check.check_mystic_code = "never"
    plan.team_check.check_support_servant = "never"
    plan.team[0].is_support = False
    plan.team[0].min_append_lvs = PASSIVE2
    if level is not None:
        runner.read_own_append = Mock(return_value=[None, level])
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert runner._handle_team(frame, plan) == bool(detail)
    if detail:
        runner.device.tap.assert_not_called()
        assert f"被动2 {detail}" in (runner.status().alert_detail or "")
    else:
        runner._handle_team(frame, plan)
        runner.read_own_append.assert_called_once_with(0)


def test_assist_append_recompute(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)
    plan = app.state.ctx.plan_store.save(sample_plan())
    url = f"/api/plans/{plan.plan_id}"
    plan = BattlePlan.model_validate(
        client.post(url + "/support", json={"slot": 0, "mode": "servant_only"}).json()
    )
    assert plan.assist.min_append_lvs == [0, 10, 3, 4, 5]
    assert not plan.assist.required_append_lvs
    plan.assist.check_append_lvs = True
    assert plan.assist.required_append_lvs == plan.assist.min_append_lvs
    plan.assist.append_lvs_override = PASSIVE2
    swap_plan_frontline_slots(plan, 0, 1)
    for mode in ("ce_only", "any", "servant_ce"):
        recompute_assist_and_team_check(plan, mode_override=mode)
        assert plan.assist.required_append_lvs == (PASSIVE2 if mode == "servant_ce" else [])
        assert plan.assist.append_lvs_override == PASSIVE2
    plan.team[0].svt_id = plan.team[1].svt_id
    assert client.put(url, json=plan.model_dump(mode="json")).status_code == 200
    assert client.get(url).json()["assist"]["append_lvs_override"] == PASSIVE2
    changed = client.post(url + "/support", json={"slot": 0}).json()["assist"]
    assert changed["append_lvs_override"] is None
    assert not changed["check_append_lvs"]


def test_assist_append_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = make_runner(tmp_path)
    matcher = runner.assist_matcher
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    matcher.is_assist_list_empty = Mock(return_value=(False, "", {}))
    matcher._load_servant_face_templates = Mock(return_value=[frame])
    matcher._verify_servant_name_ocr = Mock(return_value=(True, "test", 1.0))
    matcher._check_row_skills_min_detail = Mock(return_value=(True, {"S1": 1.0}))
    hits = [(0.99, (20, 40, 240, 260)), (0.98, (20, 350, 240, 570))]
    monkeypatch.setattr("backend.core.engine.assist.match_template_all", Mock(return_value=hits))
    plan = sample_plan()
    filt = plan.assist = AssistFilter(
        mode="servant_only", svt_id=42, min_skill_lvs=[10, 0, 0], min_append_lvs=PASSIVE2
    )
    matcher.read_append = Mock(side_effect=[[0, 9], [0, 10]])
    first = matcher.find_match(frame, filt)
    assert first is not None
    matcher.read_append.assert_not_called()
    filt.check_append_lvs = True
    second = matcher.find_match(frame, filt)
    assert second and second.click_pos[1] > first.click_pos[1]
    assert matcher.last_scan_report.candidates[0].reject_code == "append_low"
    matcher.read_append = Mock(return_value=[None])
    runner._handle_assist(frame, plan, RunConfig())
    assert matcher.read_append.call_count == 2
    assert runner.status().alert_reason == "append_unknown"
    runner.device.tap.assert_not_called()
    runner.device.swipe.assert_not_called()


def test_assist_auto_toggle_two_phase_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = make_runner(tmp_path)
    matcher = runner.assist_matcher
    active_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    append_frame = np.ones((1080, 1920, 3), dtype=np.uint8)
    runner.device.capture.return_value = append_frame

    matcher.is_assist_list_empty = Mock(return_value=(False, "", {}))
    matcher._load_servant_face_templates = Mock(return_value=[active_frame])
    matcher._verify_servant_name_ocr = Mock(return_value=(True, "test", 1.0))
    matcher._check_row_skills_min_detail = Mock(return_value=(True, {"S1": 1.0}))
    hits = [(0.99, (20, 120, 240, 340)), (0.98, (20, 420, 240, 640))]
    monkeypatch.setattr("backend.core.engine.assist.match_template_all", Mock(return_value=hits))
    matcher.detect_skill_mode = Mock(
        side_effect=lambda f: "append" if int(f[0, 0, 0]) == 1 else "active"
    )
    # Row 1 lacks 被动3 (locked), Row 2 has 被动1 & 被动3 Lv.10 -> must skip Row 1 and click Row 2!
    matcher.read_row_append_levels = Mock(
        side_effect=lambda _f, y1, _y2: [10, 0, 0, 0, 0] if y1 < 400 else [10, 0, 10, 0, 0]
    )

    plan = sample_plan()
    plan.assist = AssistFilter(
        mode="servant_only",
        svt_id=42,
        min_skill_lvs=[10, 0, 0],
        min_append_lvs=[10, 0, 10, 0, 0],
        check_append_lvs=True,
    )
    runner._handle_assist(active_frame, plan, RunConfig())
    assert runner.status().state != "paused_alert"
    # Tap 1: skill toggle button; Tap 2: Row 2 support card
    assert runner.device.tap.call_count == 2
    toggle_pt = matcher.get_skill_toggle_point()
    assert runner.device.tap.call_args_list[0].args == toggle_pt
    assert runner.device.tap.call_args_list[1].args[1] > 600


def test_assist_auto_restores_active_view_when_append_disabled(tmp_path: Path) -> None:
    runner = make_runner(tmp_path)
    append_frame = np.ones((1080, 1920, 3), dtype=np.uint8)
    runner.assist_matcher.detect_skill_mode = Mock(return_value="append")
    plan = sample_plan()
    plan.assist = AssistFilter(
        mode="servant_only",
        svt_id=42,
        min_skill_lvs=[10, 0, 0],
        check_append_lvs=False,
    )
    runner._handle_assist(append_frame, plan, RunConfig())
    runner.device.tap.assert_called_once_with(*runner.assist_matcher.get_skill_toggle_point())


def _jp_capture(name: str) -> np.ndarray:
    """Opt in with a local directory of redacted, full-resolution JP captures."""
    directory = os.getenv("LAPLACE_JP_APPEND_FIXTURES")
    if not directory:
        pytest.skip("JP append captures are local only")
    raw = np.fromfile(Path(directory) / name, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert image is not None and image.shape == (2160, 3840, 3)
    return image


def test_jp_party_rotation() -> None:
    from backend.core.vision.append_replay import JpAppendReplay

    replay = JpAppendReplay()
    expected = [
        [0, 10, 0, 0, 10],
        [0, 10, 0, 0, 0],
        [0, 10, 0, 0, 0],
        [0, 10, 0, 10, 10],
        [0] * 5,
        [0] * 5,
    ]
    unknown = [[None] * 5 for _ in range(6)]
    pages = ["append", "unknown", "unknown", "append", "active", "append", "unknown"]
    frames = [_jp_capture(f"party_{i}.png") for i in range(len(pages))]
    for frame, page in zip(frames, pages, strict=True):
        assert replay.party(frame) == (page, expected if page == "append" else unknown)
    assert replay.party_consensus(frames[:3]) == unknown
    consensus = replay.party_consensus(frames)
    assert consensus == expected
    assert append_differences(PASSIVE2, lambda: consensus[0]) == ([], [])
    assert append_differences(PASSIVE2, lambda: consensus[4])[0]
    frames[0][1236:1298, 280:350] = 0
    assert replay.party_consensus(frames)[0][1] is None
    frames[3][1225:1300, 127:201] = 0
    assert replay.party(frames[3]) == ("unknown", unknown)


@pytest.mark.parametrize("width", [3840, 1920, 1280])
def test_live_append_vision_multi_resolution_replay(width: int) -> None:
    height = width * 9 // 16
    mapper = CoordinateMapper("JP", screen_size=(width, height))
    scale = height / 1080.0

    active = cv2.resize(_jp_capture("support.png"), (width, height), interpolation=cv2.INTER_AREA)
    assert detect_assist_skill_mode(active, mapper) == "active"

    toggle = cv2.resize(
        _jp_capture("support_toggle.png"), (width, height), interpolation=cv2.INTER_AREA
    )
    assert detect_assist_skill_mode(toggle, mapper) == "append"
    row1 = read_assist_row_append_levels(toggle, mapper, round(300 * scale), round(580 * scale))
    row2 = read_assist_row_append_levels(toggle, mapper, round(600 * scale), round(880 * scale))
    assert row1 == [0, 10, 0, 10, 10]
    assert row2 == [0, 10, 0, 0, 0]

    ok, jpg = cv2.imencode(".jpg", toggle, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    toggle_jpg = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    assert read_assist_row_append_levels(
        toggle_jpg, mapper, round(300 * scale), round(580 * scale)
    ) == [0, 10, 0, 10, 10]

    party_append = cv2.resize(
        _jp_capture("party_0.png"), (width, height), interpolation=cv2.INTER_AREA
    )
    mode, levels = detect_team_append_levels(party_append, mapper)
    assert mode == "append"
    assert levels == [
        [0, 10, 0, 0, 10],
        [0, 10, 0, 0, 0],
        [0, 10, 0, 0, 0],
        [0, 10, 0, 10, 10],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    party_active = cv2.resize(
        _jp_capture("party_4.png"), (width, height), interpolation=cv2.INTER_AREA
    )
    assert detect_team_append_levels(party_active, mapper)[0] == "active"


def test_jp_append_private_replay() -> None:
    from backend.core.vision.append_replay import JpAppendReplay

    replay = JpAppendReplay()
    active = _jp_capture("support.png")
    assert replay.support(active) == [("active", [None] * 5)] * 2
    support = _jp_capture("support_toggle.png")
    rows = replay.support(support)
    assert replay.support(np.roll(support, 12, axis=0)) == rows
    assert rows == [("append", [0, 10, 0, 10, 10]), ("append", [0, 10, 0, 0, 0])]
    assert append_differences(PASSIVE2, lambda: rows[1][1]) == ([], [])
    p4 = [0, 0, 0, 10, 0]
    assert append_differences(p4, lambda: rows[0][1]) == ([], [])
    failures, unknown = append_differences(p4, lambda: rows[1][1])
    assert not unknown and "未开启" in failures[0]
    support[1030:1094, 2604:2704] = 0
    masked = replay.support(support)[0][1]
    assert masked[1] is None
    failures, unknown = append_differences(PASSIVE2, lambda: masked)
    assert not failures and unknown
    support[896:980, 2540:2850] = 0
    assert replay.support(support)[0] == ("unknown", [None] * 5)
    assert replay.support(support[::2, ::2]) == [("unknown", [None] * 5)] * 2

    first, second = _jp_capture("own_4.png"), _jp_capture("own_5.png")
    own = replay.own(first, second)
    assert replay.own(first, np.roll(second, 12, axis=0)) == own
    assert own == [0, 10, 0, 0, 10]
    assert append_differences(PASSIVE2, lambda: own) == ([], [])
    assert replay.own(second, first) == [None] * 5
    second[820:980, 2280:3270] = 0
    assert replay.own(first, second) == [None] * 5
