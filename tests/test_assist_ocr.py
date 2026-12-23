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


def test_assist_matcher_require_grand_and_bond_np50(tmp_path: Path) -> None:
    from backend.config import PROJECT_ROOT
    from backend.core.vision.matcher import load_image

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP")
    mapper.update_screen_size(1920, 1080)
    matcher = AssistMatcher(mapper, cache)

    # Synthetic 1080p Assist list: Row 1 is normal (no grand_gnlz), Row 2 is Grand with NP50 icon
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    gnlz = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "grand_gnlz.png")
    np50 = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "shared" / "grand_bond_np50.png")
    assert gnlz is not None and np50 is not None

    gh, gw = gnlz.shape[:2]
    frame[550 : 550 + gh, 330 : 330 + gw] = gnlz
    nh, nw = np50.shape[:2]
    frame[660 : 660 + nh, 332 : 332 + nw] = np50

    # Row 1 (y=260) is normal -> detect_grand_row must return False
    is_g1, _ = matcher.detect_grand_row(frame, (80, 260, 300, 480))
    assert is_g1 is False

    # Row 2 (y=550) has grand_gnlz -> detect_grand_row must return True with exact header Y
    is_g2, gnlz_y = matcher.detect_grand_row(frame, (80, 550, 300, 770))
    assert is_g2 is True
    assert gnlz_y == 550

    # Mode "any" + require_grand + require_bond_np50 must select Row 2!
    hit = matcher.find_match(
        frame,
        AssistFilter(mode="any", require_grand=True, require_bond_np50=True),
    )
    assert hit is not None
    assert hit.is_grand is True
    assert 600 <= hit.click_pos[1] <= 750

    # Removing the NP50 sword icon must cause require_bond_np50=True to reject Row 2
    frame[660 : 660 + nh, 332 : 332 + nw] = 0
    miss = matcher.find_match(
        frame,
        AssistFilter(mode="any", require_grand=True, require_bond_np50=True),
    )
    assert miss is None


def test_grand_assist_three_ce_order_independent_and_independent_toggles(tmp_path: Path) -> None:
    import cv2

    from backend.config import PROJECT_ROOT
    from backend.core.vision.matcher import load_image

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP")
    mapper.update_screen_size(1920, 1080)
    matcher = AssistMatcher(mapper, cache)

    rng = np.random.default_rng(2026)
    ce1 = rng.integers(30, 225, size=(68, 150, 3), dtype=np.uint8)
    ce2 = rng.integers(30, 225, size=(68, 150, 3), dtype=np.uint8)
    ce3 = rng.integers(30, 225, size=(68, 150, 3), dtype=np.uint8)
    for cid, img in ((9403520, ce1), (9309100, ce2), (9408800, ce3)):
        p = cache.asset_file_path("equip", cid, "equip_face", f"equip_{cid}")
        cv2.imwrite(str(p), img)
        cache.upsert_asset("equip", cid, "equip_face", f"equip_{cid}", f"https://local/{cid}", p)

    gnlz = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "grand_gnlz.png")
    assert gnlz is not None
    gh, gw = gnlz.shape[:2]

    # Build a synthetic Grand Support row at y=300 where:
    # - Slot 0 (top) holds ce3 (9408800)
    # - Slot 1 (middle) holds ce2 (9309100)
    # - Slot 2 (bottom) holds ce1 (9403520)  <-- SWAPPED relative to Chaldea equip1/equip3!
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    gnlz_y = 300
    frame[gnlz_y : gnlz_y + gh, 330 : 330 + gw] = gnlz
    for slot_y, img in ((gnlz_y + 32, ce3), (gnlz_y + 104, ce2), (gnlz_y + 176, ce1)):
        crop = img[int(68 * 0.20) : int(68 * 0.80), int(150 * 0.08) : int(150 * 0.78)]
        rz = cv2.resize(crop, (round(crop.shape[1] * 1.56), round(crop.shape[0] * 1.56)))
        rh, rw = rz.shape[:2]
        frame[slot_y : slot_y + rh, 345 : 345 + rw] = rz

    # All 3 CEs enabled in swapped slots -> MUST MATCH (order-independent!)
    filt_all3 = AssistFilter(
        mode="ce_only",
        require_grand=True,
        require_full_ce=False,
        ce_id=9403520,
        check_ce=True,
        bond_ce_id=9309100,
        check_bond_ce=True,
        reward_ce_id=9408800,
        check_reward_ce=True,
    )
    hit = matcher.find_match(frame, filt_all3)
    assert hit is not None and hit.is_grand is True

    # If reward_ce is changed to a different CE with check_reward_ce=True -> MUST REJECT
    ce_other = rng.integers(30, 225, size=(68, 150, 3), dtype=np.uint8)
    p_other = cache.asset_file_path("equip", 9409999, "equip_face", "equip_9409999")
    cv2.imwrite(str(p_other), ce_other)
    cache.upsert_asset("equip", 9409999, "equip_face", "equip_9409999", "https://local/9999", p_other)

    filt_miss = filt_all3.model_copy(update={"reward_ce_id": 9409999, "check_reward_ce": True})
    assert matcher.find_match(frame, filt_miss) is None

    # Disabling check_reward_ce independently -> ce1 + ce2 still match!
    filt_skip_rw = filt_miss.model_copy(update={"check_reward_ce": False})
    hit2 = matcher.find_match(frame, filt_skip_rw)
    assert hit2 is not None and hit2.is_grand is True

    # Disabling require_grand ignores stale Grand-only bond/reward CE & NP50 flags
    filt_grand_off = filt_miss.model_copy(
        update={
            "require_grand": False,
            "require_bond_np50": True,
            "check_bond_ce": True,
            "check_reward_ce": True,
        }
    )
    assert matcher._resolve_grand_required_ces(filt_grand_off) == [(9403520, False)]
    assert matcher._resolve_grand_extra_only_ces(filt_grand_off) == []
    hit3 = matcher.find_match(frame, filt_grand_off)
    assert hit3 is not None and hit3.is_grand is True


def test_detect_grand_row_with_cropped_face_offset_and_bond_ce_left_icon_overlay(
    tmp_path: Path,
) -> None:
    """Regression test for CN Grand Servant Assist rows (e.g. Enkidu with +100% event bonus):
    1) Cropped central face `[0.22..0.78]` starts ~58-62px below '概念礼装' (`gnlz_y`);
       `detect_grand_row` must still locate `grand_gnlz.png` even when '+100%' hides the bottom badge.
    2) Grand Bond CE left ~22% is covered by the orange NP50% sword icon; Grand CE template crop
       `[0.22..0.78]` must remain immune to that overlay.
    3) `last_scan_report` records detailed candidate diagnostics and concise rejection reasons.
    """
    import cv2

    from backend.config import PROJECT_ROOT
    from backend.core.vision.matcher import load_image

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("CN")
    mapper.update_screen_size(1920, 1080)
    matcher = AssistMatcher(mapper, cache)

    gnlz = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "cn" / "grand_gnlz.png")
    assert gnlz is not None
    gh, gw = gnlz.shape[:2]

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    gnlz_y = 601
    frame[gnlz_y : gnlz_y + gh, 321 : 321 + gw] = gnlz

    # Real cropped `[0.22..0.78]` face rect sits +59px below gnlz_y (y1=660) with NO bottom badge
    cropped_face_rect = (106, gnlz_y + 59, 254, gnlz_y + 188)
    is_grand, found_y = matcher.detect_grand_row(frame, cropped_face_rect)
    assert is_grand is True
    assert found_y == gnlz_y

    # Create a synthetic Bond CE and stamp a bright orange block over its left 22% (NP50% icon)
    rng = np.random.default_rng(777)
    bond_ce = rng.integers(40, 220, size=(68, 150, 3), dtype=np.uint8)
    p = cache.asset_file_path("equip", 9301234, "equip_face", "equip_9301234")
    cv2.imwrite(str(p), bond_ce)
    cache.upsert_asset("equip", 9301234, "equip_face", "equip_9301234", "https://local/b", p)

    # Paste full CE strip scaled by 1.56 into Slot 1 (y = gnlz_y + 109) and occlude left 22%
    ce_rz = cv2.resize(bond_ce, (round(150 * 1.56), round(68 * 1.56)))
    ch, cw = ce_rz.shape[:2]
    slot_y = gnlz_y + 94
    frame[slot_y : slot_y + ch, 322 : 322 + cw] = ce_rz
    frame[slot_y + 8 : slot_y + ch - 8, 322 : 322 + round(cw * 0.21)] = (0, 140, 255)

    filt = AssistFilter(
        mode="ce_only",
        require_grand=True,
        require_full_ce=False,
        check_ce=False,
        bond_ce_id=9301234,
        check_bond_ce=True,
    )
    hit = matcher.find_match(frame, filt)
    assert hit is not None and hit.is_grand is True
    assert matcher.last_scan_report is not None
    assert matcher.last_scan_report.matched is True

    # Now require a different CE -> must record detailed rejection in `last_scan_report`
    other_ce = rng.integers(40, 220, size=(68, 150, 3), dtype=np.uint8)
    p2 = cache.asset_file_path("equip", 9309998, "equip_face", "equip_9309998")
    cv2.imwrite(str(p2), other_ce)
    cache.upsert_asset("equip", 9309998, "equip_face", "equip_9309998", "https://local/o", p2)

    miss = matcher.find_match(frame, filt.model_copy(update={"bond_ce_id": 9309998}))
    assert miss is None
    assert matcher.last_scan_report is not None
    assert matcher.last_scan_report.matched is False
    assert len(matcher.last_scan_report.candidates) == 1
    assert matcher.last_scan_report.candidates[0].reject_code == "grand_ce_mismatch"
    assert matcher.last_scan_report.concise_reject_summary() is not None



