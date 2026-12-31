"""Class board import, offline persistence and Grand activation regressions."""

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.atlas.service import AtlasService, AtlasSyncResult
from backend.core.device.mapper import CoordinateMapper
from backend.core.engine import BattleRunner, RunConfig
from backend.core.engine.assist import AssistMatcher
from backend.core.laplace import LaplaceCompiler, decode_laplace_share
from backend.core.laplace.compiler import (
    is_grand_duel_plan,
    recompute_assist_and_team_check,
    swap_plan_frontline_slots,
)
from backend.core.laplace.models import AssistFilter
from backend.core.plan_store import PlanStore
from backend.core.vision.class_board import full_support_rows
from scripts.replay_class_board import UNKNOWN, effects, inspect_frame, replay, ring_color
from tests.test_laplace_and_atlas import SAMPLE_SHARE_URL


def test_real_board_survives_frontline_swap_and_reload(tmp_path: Path) -> None:
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    first = share.team.onFieldSvts[0]
    assert first and first.classBoardData
    board = first.classBoardData
    assert board["classBoardSquares"] == list(range(1, 63))
    assert board["grandClassBoardSquares"] == []
    plan = LaplaceCompiler().compile(share, server="JP")
    store = PlanStore(tmp_path)
    plan_id = store.save(plan).plan_id
    assert plan_id
    loaded = store.get(plan_id)
    assert loaded and loaded.team[0].class_board_data == board
    store.save(swap_plan_frontline_slots(loaded, 0, 1))
    reopened = PlanStore(tmp_path).get(plan_id)
    assert reopened
    moved = next(m for m in reopened.team if m.slot == 1)
    assert moved.svt_id == first.svtId
    assert moved.class_board_data == board


@pytest.mark.parametrize(
    "board",
    [
        None,
        {},
        {"classBoardSquares": [], "grandClassBoardSquares": []},
        {"classStatistics": [{"unknown": 1}]},
        {"future": {"nested": [3, 2]}, "classBoardSquares": ["unresolved", 4, 4]},
    ],
)
def test_board_round_trip_and_legacy_plan(
    tmp_path: Path,
    board: dict[str, Any] | None,
) -> None:
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    first = share.team.onFieldSvts[0]
    assert first
    first.classBoardData = board
    plan = LaplaceCompiler().compile(share, server="CN")
    copied = plan.team[0].class_board_data
    assert copied == board
    if board and "future" in board:
        assert copied and copied["future"]["nested"] is not board["future"]["nested"]
    store = PlanStore(tmp_path)
    plan_id = store.save(plan).plan_id
    assert plan_id
    loaded = store.get(plan_id)
    assert loaded
    restored = loaded.team[0].class_board_data
    assert restored == board
    assert list(restored or {}) == list(board or {})

    legacy = plan.model_dump(mode="json")
    legacy["team"][0].pop("class_board_data")
    legacy["assist"].pop("check_full_class_board")
    (tmp_path / f"{plan_id}.json").write_text(json.dumps(legacy), encoding="utf-8")
    loaded = store.get(plan_id)
    assert loaded and loaded.team[0].class_board_data is None
    assert loaded.assist.check_full_class_board is False


@pytest.mark.parametrize("enabled,grand_nodes", [(True, []), (False, [7]), (True, [7])])
@pytest.mark.parametrize("bond", [True, False])
def test_grand_board_activation(enabled: bool, grand_nodes: list[int], bond: bool) -> None:
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    first = share.team.onFieldSvts[0]
    assert first and first.equip2 is None and first.equip3 is None
    first.grandSvt = enabled
    first.classBoardData = {
        "classBoardSquares": [1],
        "grandClassBoardSquares": grand_nodes,
        "grandBondEquipSkillChange": bond,
    }
    plan = LaplaceCompiler().compile(share, server="JP")
    member = next(m for m in plan.team if m.svt_id == first.svtId)
    active = enabled and bool(grand_nodes)
    assert is_grand_duel_plan(plan) is active
    assert member.is_grand is active
    assert member.grand_bond_np50 is (active and bond)
    assert member.class_board_data == first.classBoardData


def test_api_offline_import_and_reimport(tmp_path: Path) -> None:
    client = TestClient(create_app(AppSettings(data_dir=tmp_path)))
    request = {"share_input": SAMPLE_SHARE_URL, "server": "JP", "download_assets": False}
    sync = AsyncMock(return_value=AtlasSyncResult(server="JP"))
    with patch.object(AtlasService, "prepare_for_share", sync):
        plan = client.post("/api/laplace/import", json=request).json()["plan"]
        board = plan["team"][0]["class_board_data"]
        assert board["classBoardSquares"] == list(range(1, 63))
        assert plan["assist"]["check_full_class_board"] is False
        path = f"/api/plans/{plan['plan_id']}"
        plan["name"] = "本地编辑"
        plan["assist"]["check_full_class_board"] = True
        assert client.put(path, json=plan).status_code == 200
        other = client.post("/api/laplace/import", json=request).json()["plan"]
        assert other["plan_id"] != plan["plan_id"]
        assert other["assist"]["check_full_class_board"] is False
    saved = client.get(path).json()
    assert saved["name"] == "本地编辑"
    assert saved["team"][0]["class_board_data"] == board
    assert saved["assist"]["check_full_class_board"] is True
    reassigned = client.post(f"{path}/support", json={"slot": 1})
    assert reassigned.status_code == 200
    assert reassigned.json()["assist"]["check_full_class_board"] is True


def test_three_features_coexist_round_trip(tmp_path: Path) -> None:
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    first = share.team.onFieldSvts[0]
    assert first is not None
    first.commandCodeIds = [1001, None, 1002, None, None]
    first.disabledExtraSkills = [1]
    first.customPassives = [{"id": 99}]
    first.customPassiveLvs = [10]
    first.classBoardData = {"classBoardSquares": list(range(1, 63)), "grandClassBoardSquares": []}

    plan = LaplaceCompiler().compile(share, server="JP")
    plan.team[0].min_append_lvs = [0, 10, 0, 0, 0]
    plan.team[1].is_support = True
    plan = recompute_assist_and_team_check(plan, preserve_policies=True)
    plan.assist.check_full_class_board = True
    plan.assist.check_append_lvs = True
    plan.assist.append_lvs_override = [10, 10, 0, 0, 0]

    store = PlanStore(tmp_path)
    saved = store.save(plan)
    assert saved.plan_id is not None
    reloaded = store.get(saved.plan_id)
    assert reloaded is not None
    assert reloaded.team[0].command_code_ids == [1001, None, 1002, None, None]
    assert reloaded.team[0].disabled_extra_skills == [1]
    assert reloaded.team[0].custom_passives == [{"id": 99}]
    assert reloaded.team[0].min_append_lvs == [0, 10, 0, 0, 0]
    assert reloaded.team[0].class_board_data == first.classBoardData

    recomputed = recompute_assist_and_team_check(reloaded, preserve_policies=True)
    assert recomputed.assist.check_full_class_board is True
    assert recomputed.assist.check_append_lvs is True
    assert recomputed.assist.append_lvs_override == [10, 10, 0, 0, 0]


@pytest.fixture
def assist_matcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AssistMatcher:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    matcher = AssistMatcher(CoordinateMapper("JP"), cache)
    monkeypatch.setattr(matcher, "is_assist_list_empty", Mock(return_value=(False, "", {})))
    monkeypatch.setattr(matcher, "detect_active_class_tab", Mock(return_value="saber"))
    return matcher


def test_any_support_requires_visible_full_badge_only_when_enabled(
    assist_matcher: AssistMatcher,
) -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    filt = AssistFilter(mode="any")
    with patch("backend.core.engine.assist.full_support_rows") as read:
        assert assist_matcher.find_match(frame, filt)
        read.assert_not_called()
        filt.check_full_class_board = True
        read.return_value = []
        assert assist_matcher.find_match(frame, filt) is None
        read.return_value = [827]
        match = assist_matcher.find_match(frame, filt)
        assert match and 600 < match.click_pos[1] < 860


def test_full_score_requires_gold_and_unambiguous_ocr() -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    # Synthetic gold region isolates the OCR decision without any private images.
    frame[518:538, 1542:1590] = (0, 220, 255)
    with patch("backend.core.vision.class_board.LocalOcrEngine.read_line") as read:
        for result in (("+61", 1.0), ("+16", 1.0), ("+62/+16", 1.0), ("+62", 0.5), ("+62", 0.87), ("", 0.0)):
            read.return_value = result
            assert full_support_rows(frame) == []
        for good_score in (0.939, 1.0):
            read.return_value = ("+62", good_score)
            assert full_support_rows(frame) == [528]
        frame[518:538, 1542:1590] = (255, 255, 255)
        read.reset_mock()
        assert full_support_rows(frame) == []
        read.assert_not_called()


def test_full_badge_must_belong_to_matching_servant(assist_matcher: AssistMatcher) -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    filt = AssistFilter(mode="servant_only", svt_id=1, check_full_class_board=True)
    # Face coordinates relative to the list crop. Only row 2 carries a full score.
    first = (0.98, (10, 90, 232, 312))
    second = (0.95, (10, 390, 232, 612))
    with (
        patch("backend.core.engine.assist.full_support_rows", return_value=[827]),
        patch("backend.core.engine.assist.match_template_all", return_value=[first]) as hits,
        patch.object(assist_matcher, "_load_servant_face_templates", return_value=[frame]),
        patch.object(assist_matcher, "_resolve_expected_servant_names", return_value=[]),
        patch.object(assist_matcher, "_detect_grand_row_detail", return_value=(False, None, {})),
        patch.object(assist_matcher, "_verify_servant_name_ocr", return_value=(True, "", 1.0)),
    ):
        assert assist_matcher.find_match(frame, filt) is None
        hits.return_value = [first, second]
        match = assist_matcher.find_match(frame, filt)
        assert match and 600 < match.click_pos[1] < 860


@pytest.mark.parametrize("case", ["skip_assist", "CN", "ultrawide", "low_res"])
def test_unverified_full_board_pauses_before_tapping(tmp_path: Path, case: str) -> None:
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan.assist = AssistFilter(mode="any", check_full_class_board=True)
    if case == "CN":
        plan.server = "CN"
    if case == "ultrawide":
        width, height = 2400, 1080
    elif case == "low_res":
        width, height = 960, 540
    else:
        width, height = 1920, 1080
    frame = np.zeros((height, width, 3), np.uint8)
    device = Mock(mapper=CoordinateMapper(plan.server, screen_size=(width, height)))
    runner = BattleRunner(device, AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets"))
    if case == "skip_assist":
        assert runner._handle_team(frame, plan)
    else:
        runner._handle_assist(frame, plan, RunConfig())
    assert runner.status().state == "paused_alert"
    assert runner.status().alert_reason == "support_board_unverified"
    device.tap.assert_not_called()
    device.swipe.assert_not_called()


def test_full_board_pauses_after_three_refreshes(tmp_path: Path) -> None:
    plan = LaplaceCompiler().compile(decode_laplace_share(SAMPLE_SHARE_URL), server="JP")
    plan.assist = AssistFilter(mode="any", check_full_class_board=True)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    device = Mock(mapper=CoordinateMapper("JP", screen_size=(1920, 1080)))
    device.capture.return_value = frame
    runner = BattleRunner(device, AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets"))
    runner._sleep = Mock()
    runner.assist_matcher.find_match = Mock(return_value=None)
    runner.assist_matcher.last_scan_report = None
    runner.assist_matcher.detect_active_class_tab = Mock(return_value="all")
    runner.assist_matcher.is_scrolled_to_bottom = Mock(return_value=True)

    for expected_attempts in (1, 2, 3):
        runner._handle_assist(frame, plan, RunConfig())
        assert runner._board_refresh_attempts == expected_attempts
        assert runner.status().state != "paused_alert"

    taps_before = device.tap.call_count
    runner._handle_assist(frame, plan, RunConfig())
    assert runner.status().state == "paused_alert"
    assert runner.status().alert_reason == "support_board_unverified"
    assert device.tap.call_count == taps_before

    runner._reset_battle_state(plan)
    assert runner._board_refresh_attempts == 0
    assert runner._full_board_selected is False


@pytest.mark.skipif(not os.getenv("JP_SCORE_FIXTURES"), reason="local JP screenshots required")
@pytest.mark.parametrize("width", [3840, 1920, 1280])
def test_jp_full_support_rows_replay(width: int) -> None:
    path = Path(os.environ["JP_SCORE_FIXTURES"]) / "support.png"
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    frame = cv2.resize(image, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    scale = width / 1920
    rows = full_support_rows(frame)
    assert rows == pytest.approx([528 * scale, 828 * scale], abs=3)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    assert full_support_rows(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)) == pytest.approx(rows, abs=3)
    frame[round(500 * scale) : round(550 * scale), round(1520 * scale) :] = 0
    assert full_support_rows(frame) == [rows[1]]
    frame[:, round(1520 * scale) :] = 0
    assert full_support_rows(frame) == []


def test_score_probe_requires_heading_and_matching_card() -> None:
    title = "Quickカード性能アップ"
    body = "Quickカードの性能を23,8%アップ・最大50%"
    heading = "グランドスコア効果"
    assert effects([title, body]) == (UNKNOWN, {})
    assert effects(["クラススコア効果", title, body]) == ("普通", {})
    assert effects([heading, title, body]) == ("冠位", {"Quick": "23.8%"})
    assert effects([heading, title, body.replace("Quick", "Arts")]) == ("冠位", {})
    assert effects([heading, title, body.replace("23,8", "238")]) == ("冠位", {})
    assert effects(["クラススコア効果", heading, title, body]) == (UNKNOWN, {})
    assert effects(
        [
            "クラススコア効果",
            "Quickクリティカル威力アップ",
            "Quickカードのクリティカル威力を6%アップ",
        ]
    ) == ("普通", {})


@pytest.mark.skipif(not os.getenv("JP_SCORE_FIXTURES"), reason="local JP screenshots required")
def test_jp_score_replay() -> None:
    frames = replay(Path(os.environ["JP_SCORE_FIXTURES"]))
    assert frames["class_info"] == ("スコア効果入口", UNKNOWN, {})
    assert frames["score1"] == ("Saber", "普通", {"Quick": "4%", "Arts": "2%", "Buster": "2%"})
    assert frames["score5"] == ("Saber", "冠位", {"Quick": "23.8%"})
    assert frames["score_extra"] == ("EXTRA II", "普通", {})
    for name in ("score2", "score_bottom", "score4", "score3"):
        assert frames[name] == ("Saber", UNKNOWN, {})
    assert frames["support_score"] == ("Saber", "助战", {"Quick": "20%"})
    assert frames["board_index"] == ("职阶选择", "九个入口", {})
    assert frames["board_saber_ready"] == ("普通树", "冠位入口", {})
    page, mode, rims = frames["grand_ready"]
    assert (page, mode) == ("冠位树", "边框颜色")
    assert set(rims) == {f"外{i:03}°" for i in range(15, 360, 30)} | {
        f"内{i:03}°" for i in range(45, 360, 90)
    }
    assert set(rims.values()) == {"金", "蓝"}

    path = Path(os.environ["JP_SCORE_FIXTURES"]) / "grand_ready.png"
    masked = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    masked[180:550, 2450:2800] = 0
    assert inspect_frame(masked) == ("冠位树", UNKNOWN, {})


def test_grand_rim_ignores_center_and_rejects_ambiguous_color() -> None:
    crop = np.zeros((149, 149, 3), dtype=np.uint8)
    cv2.circle(crop, (74, 74), 40, (0, 210, 255), -1)
    assert ring_color(crop) == UNKNOWN
    cv2.circle(crop, (74, 74), 52, (255, 90, 0), 14)
    assert ring_color(crop) == "蓝"
    crop[:, 74:] = (0, 210, 255)
    assert ring_color(crop) == UNKNOWN
    crop[:, :74] = (0, 210, 255)
    assert ring_color(crop) == "金"
    assert ring_color(crop[:80]) == UNKNOWN
