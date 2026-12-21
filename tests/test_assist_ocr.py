"""Unit tests for offline local OCR verification and Assist/unknown-stage safety."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper
from backend.core.engine.assist import AssistMatcher
from backend.core.engine.runner import BattleRunner, RunConfig
from backend.core.laplace.models import AssistFilter, BattlePlan
from backend.core.vision.ocr import normalize_servant_name, servant_name_matches
from backend.core.vision.recognizer import FrameAnalysis


def test_servant_name_matching_jp_and_cn() -> None:
    assert normalize_servant_name("サーヴァント ロウヒ") == "ロウヒ"
    assert normalize_servant_name("アルトリア・キャスター") == "アルトリアキャスター"

    ok, sim = servant_name_matches("ロウヒ", ["ロウヒ"])
    assert ok and sim == 1.0

    ok, sim = servant_name_matches("アルトリア・キャスター", ["アルトリア・キャスター"])
    assert ok and sim == 1.0

    # Different servants must be firmly rejected
    ok_ibuki, sim_ibuki = servant_name_matches("伊吹童子", ["ロウヒ"])
    assert not ok_ibuki and sim_ibuki < 0.2

    ok_kintoki, sim_kintoki = servant_name_matches("坂田金時", ["ロウヒ"])
    assert not ok_kintoki and sim_kintoki < 0.2

    ok_cn, sim_cn = servant_name_matches("娄希", ["娄希"])
    assert ok_cn and sim_cn == 1.0


def test_dual_stage_assist_ocr_rejects_wrong_servant_and_accepts_exact(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP")
    mapper.update_screen_size(1920, 1080)
    matcher = AssistMatcher(mapper, cache)

    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    face_rect = (120, 500, 265, 630)

    # Case 1: Image pre-screen matched a look-alike face, but offline OCR reads '伊吹童子' != 'ロウヒ'
    with patch(
        "backend.core.engine.assist.LocalOcrEngine.read_assist_servant_name",
        return_value=("伊吹童子", 0.96),
    ):
        ok, text, conf = matcher._verify_servant_name_ocr(dummy_frame, face_rect, ["ロウヒ"], 0.78)
        assert not ok
        assert text == "伊吹童子"
        assert conf == 0.96

    # Case 2: Image pre-screen matched and offline OCR confirms 'ロウヒ'
    with patch(
        "backend.core.engine.assist.LocalOcrEngine.read_assist_servant_name",
        return_value=("ロウヒ", 0.998),
    ):
        ok, text, conf = matcher._verify_servant_name_ocr(dummy_frame, face_rect, ["ロウヒ"], 0.74)
        assert ok
        assert text == "ロウヒ"
        assert conf is not None and conf >= 0.99


class _StubDevice:
    def __init__(self) -> None:
        self.mapper = CoordinateMapper("JP")
        self.mapper.update_screen_size(1920, 1080)
        self.taps: list[tuple[int, int]] = []
        self.frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def capture(self) -> np.ndarray:
        return self.frame

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        pass

    def restart_game(self) -> None:
        pass


def test_runner_unknown_stage_never_taps_row1_during_assist_transition(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    dev = _StubDevice()
    runner = BattleRunner(dev, cache)  # type: ignore[arg-type]
    plan = BattlePlan(
        plan_id="test",
        name="Test Plan",
        server="JP",
        assist=AssistFilter(mode="servant_only", svt_id=705000, svt_name="娄希"),
    )

    stages = iter(["connecting", "unknown", "unknown"])

    def fake_analyze(*args, **kwargs) -> FrameAnalysis:
        try:
            st = next(stages)
        except StopIteration:
            runner._stop_event.set()
            st = "unknown"
        return FrameAnalysis(stage=st)

    with (
        patch.object(runner.vision, "analyze_frame", side_effect=fake_analyze),
        patch.object(runner.vision, "detect_stray_popup_close", return_value=None),
        patch.object(runner, "_sleep", return_value=None),
    ):
        runner._loop_entry(plan, RunConfig(target_runs=1))

    # Must NEVER blindly tap (1160, 340) (Assist Row 1) during connecting -> unknown transition!
    assert dev.taps == []


def test_runner_unknown_stage_still_taps_skip_after_settlement(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    dev = _StubDevice()
    runner = BattleRunner(dev, cache)  # type: ignore[arg-type]
    plan = BattlePlan(plan_id="test2", name="Test Plan 2", server="JP")

    stages = iter(["settlement", "unknown"])

    def fake_analyze(*args, **kwargs) -> FrameAnalysis:
        try:
            st = next(stages)
        except StopIteration:
            runner._stop_event.set()
            st = "unknown"
        return FrameAnalysis(stage=st)

    with (
        patch.object(runner.vision, "analyze_frame", side_effect=fake_analyze),
        patch.object(runner.vision, "detect_stray_popup_close", return_value=None),
        patch.object(runner, "_handle_settlement", return_value=False),
        patch.object(runner, "_sleep", return_value=None),
    ):
        runner._loop_entry(plan, RunConfig(target_runs=1))

    # After settlement, unknown transition frame SHOULD tap settle_skip_tap!
    assert len(dev.taps) >= 1
