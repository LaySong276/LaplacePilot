"""Unit tests for M3: CoordinateMapper, BattleVision narrow-pool recognition, and device API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import PROJECT_ROOT, AppSettings
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper
from backend.core.vision import (
    BattleVision,
    compute_dhash,
    encode_jpeg,
    hamming_distance,
    load_image,
    render_overlay,
)


def test_coordinate_mapper_resolutions_and_anchors() -> None:
    # 1. Exact 16:9 1920x1080
    m_jp = CoordinateMapper("JP", screen_size=(1920, 1080))
    assert m_jp.metrics.scale == 1.0
    assert m_jp.metrics.dx == 0.0 and m_jp.metrics.dy == 0.0
    assert m_jp.get_point("attack_btn") == (1705, 905)
    assert m_jp.package_name == "com.aniplex.fategrandorder"

    # 2. Downscaled 16:9 1280x720
    m_jp.update_screen_size(1280, 720)
    ax, ay = m_jp.get_point("attack_btn")
    assert abs(ax - round(1705 * (720 / 1080))) <= 1
    assert abs(ay - round(905 * (720 / 1080))) <= 1

    # 3. Ultra-wide 2560x1080: right-anchored attack shifts outward right; left-anchored skill shifts left
    m_wide = CoordinateMapper("CN", screen_size=(2560, 1080))
    assert m_wide.package_name == "com.bilibili.fatego"
    assert m_wide.metrics.dx == 320.0
    assert m_wide.metrics.extra_wide_px == 180.0
    wx, _ = m_wide.get_point("attack_btn")
    assert wx > 1705 + 320  # shifted further right by anchor rule

    # 4. 4:3 tablet 1600x1200: letterboxed top/bottom
    m_tab = CoordinateMapper("JP", screen_size=(1600, 1200))
    assert m_tab.metrics.dy > 0
    assert m_tab.metrics.dx == 0.0


def test_battle_vision_stage_cards_and_overlay(tmp_path: Path) -> None:
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"

    # Prepare synthetic 1920x1080 frame containing Attack button -> should detect battle_main
    frame_main = np.zeros((1080, 1920, 3), dtype=np.uint8)
    atk_tpl = load_image(ui_jp / "attack.png")
    assert atk_tpl is not None
    ah, aw = atk_tpl.shape[:2]
    ax1, ay1, _, _ = mapper.get_roi("attack_btn")
    frame_main[ay1 + 10 : ay1 + 10 + ah, ax1 + 10 : ax1 + 10 + aw] = atk_tpl

    vision = BattleVision(mapper)
    analysis = vision.analyze_frame(frame_main)
    assert analysis.stage == "battle_main"
    assert len(analysis.skills_available) == 9
    assert len(analysis.np_gauges) == 3

    # Synthetic battle_cards frame with Back button + Buster/Arts/Quick + synthetic narrow-pool servant
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    rng = np.random.default_rng(42)
    svt_patch_0 = rng.integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
    svt_patch_1 = rng.integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
    import cv2

    p0 = cache.asset_file_path("servant", 3300100, "commands", "asc_4")
    p1 = cache.asset_file_path("servant", 604200, "commands", "asc_4")
    cv2.imwrite(str(p0), svt_patch_0)
    cv2.imwrite(str(p1), svt_patch_1)
    cache.upsert_asset("servant", 3300100, "commands", "asc_4", "https://local/0", p0)
    cache.upsert_asset("servant", 604200, "commands", "asc_4", "https://local/1", p1)

    frame_cards = np.zeros((1080, 1920, 3), dtype=np.uint8)
    back_tpl = load_image(ui_jp / "back.png")
    assert back_tpl is not None
    bh, bw = back_tpl.shape[:2]
    bx1, by1, _, _ = mapper.get_roi("back_btn")
    frame_cards[by1 + 5 : by1 + 5 + bh, bx1 + 5 : bx1 + 5 + bw] = back_tpl

    buster_tpl = load_image(ui_jp / "Buster.png")
    arts_tpl = load_image(ui_jp / "Arts.png")
    assert buster_tpl is not None and arts_tpl is not None

    # Card 0: Buster + servant 3300100; Card 1: Arts + servant 604200
    c0x1, c0y1, _, _ = mapper.get_roi("command_cards", 0)
    frame_cards[c0y1 + 20 : c0y1 + 120, c0x1 + 20 : c0x1 + 120] = svt_patch_0
    b_h, b_w = buster_tpl.shape[:2]
    frame_cards[c0y1 + 220 : c0y1 + 220 + b_h, c0x1 + 20 : c0x1 + 20 + b_w] = buster_tpl

    c1x1, c1y1, _, _ = mapper.get_roi("command_cards", 1)
    frame_cards[c1y1 + 20 : c1y1 + 120, c1x1 + 20 : c1x1 + 120] = svt_patch_1
    a_h, a_w = arts_tpl.shape[:2]
    frame_cards[c1y1 + 220 : c1y1 + 220 + a_h, c1x1 + 20 : c1x1 + 20 + a_w] = arts_tpl

    vision_with_cache = BattleVision(mapper, atlas_cache=cache)
    res = vision_with_cache.analyze_frame(frame_cards, frontline_svt_ids=[3300100, 604200, None])
    assert res.stage == "battle_cards"
    assert res.cards[0].color == "B"
    assert res.cards[0].servant_slot == 0
    assert res.cards[0].svt_id == 3300100
    assert res.cards[1].color == "A"
    assert res.cards[1].servant_slot == 1
    assert res.cards[1].svt_id == 604200

    # Render debug overlay and encode JPEG
    annotated = render_overlay(frame_cards, res.boxes)
    jpeg = encode_jpeg(annotated, max_width=960)
    assert jpeg[:2] == b"\xff\xd8"  # JPEG SOI marker

    # Verify dhash identical vs different
    assert hamming_distance(compute_dhash(svt_patch_0), compute_dhash(svt_patch_0)) == 0
    assert hamming_distance(compute_dhash(svt_patch_0), compute_dhash(svt_patch_1)) > 5


def test_device_status_api_without_device(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)

    r = client.get("/api/devices/status")
    assert r.status_code == 200
    body = r.json()
    assert body["connected"] is False
    assert body["capture_backend"] == "none"
    assert body["model"] is None

    # Screenshot while disconnected returns 400
    assert client.get("/api/devices/screenshot").status_code == 400


def test_device_connect_populates_serial_model_and_persists_setting(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import cv2

    from backend.core.device.adb import AdbClient, AdbDeviceInfo

    ok, encoded = cv2.imencode(".png", np.zeros((720, 1280, 3), dtype=np.uint8))
    assert ok
    fake_png = encoded.tobytes()

    monkeypatch.setattr(AdbClient, "__init__", lambda self, adb_path=None: setattr(self, "adb_path", "adb"))
    monkeypatch.setattr(AdbClient, "connect", lambda self, addr: f"connected to {addr}")
    monkeypatch.setattr(AdbClient, "exec_out_screencap", lambda self, serial, timeout=10.0: fake_png)
    monkeypatch.setattr(
        AdbClient,
        "list_devices",
        lambda self: [AdbDeviceInfo(serial="127.0.0.1:16384", state="device", model="MuMu12")],
    )

    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)

    resp = client.post(
        "/api/devices/connect",
        json={"serial": "127.0.0.1:16384", "server": "JP", "prefer_droidcast": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["connected"] is True
    assert body["serial"] == "127.0.0.1:16384"
    assert body["model"] == "MuMu12"

    # Settings should persist last_device_serial and /api/devices/status should reflect connected device
    assert client.get("/api/settings").json()["last_device_serial"] == "127.0.0.1:16384"
    status_body = client.get("/api/devices/status").json()
    assert status_body["connected"] is True
    assert status_body["serial"] == "127.0.0.1:16384"
    assert status_body["model"] == "MuMu12"

    # Disconnecting clears model and connection state
    disc = client.post("/api/devices/disconnect")
    assert disc.status_code == 200
    assert disc.json()["connected"] is False
    assert disc.json()["model"] is None


def test_duplicate_servant_disambiguation_and_crit_assets(tmp_path: Path) -> None:
    import cv2

    # Verify standalone crit_digits assets and run_again_btn / settle_skip_tap layout entries
    crit_dir = PROJECT_ROOT / "backend" / "assets" / "ui" / "shared" / "crit_digits"
    assert load_image(crit_dir / "critical.png") is not None
    assert load_image(crit_dir / "h1.png", gray=True) is not None
    for d in range(1, 10):
        assert load_image(crit_dir / f"{d}.png", gray=True) is not None
        assert load_image(crit_dir / f"mask{d}.png", gray=True) is not None

    for srv in ("JP", "CN"):
        m = CoordinateMapper(srv, screen_size=(1920, 1080))
        assert m.get_roi("run_again_btn")[2] > m.get_roi("run_again_btn")[0]
        assert m.get_roi("team_mystic_code")[2] > m.get_roi("team_mystic_code")[0]
        assert m.get_roi("modal_close_x")[2] > m.get_roi("modal_close_x")[0]
        # Safe sky zone (avoids enemy icons y<150 and servant portraits y>530)
        assert 200 <= m.get_point("settle_skip_tap")[1] <= 480

    # Synthetic duplicate servant frontline: [3300100, 705000 (support), 705000 (own)]
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    rng = np.random.default_rng(7)
    louhi_patch = rng.integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
    p = cache.asset_file_path("servant", 705000, "commands", "asc_1")
    cv2.imwrite(str(p), louhi_patch)
    cache.upsert_asset("servant", 705000, "commands", "asc_1", "https://local/705000", p)

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    back_tpl = load_image(ui_jp / "back.png")
    assist_tpl = load_image(ui_jp / "assist.png")
    assert back_tpl is not None and assist_tpl is not None
    bx1, by1, _, _ = mapper.get_roi("back_btn")
    frame[by1 + 5 : by1 + 5 + back_tpl.shape[0], bx1 + 5 : bx1 + 5 + back_tpl.shape[1]] = back_tpl

    # Card 0: Support Louhi (has assist.png badge); Card 1: Own Louhi (no badge)
    c0x1, c0y1, _, _ = mapper.get_roi("command_cards", 0)
    frame[c0y1 + 20 : c0y1 + 120, c0x1 + 20 : c0x1 + 120] = louhi_patch
    frame[c0y1 + 130 : c0y1 + 130 + assist_tpl.shape[0], c0x1 + 150 : c0x1 + 150 + assist_tpl.shape[1]] = assist_tpl

    c1x1, c1y1, _, _ = mapper.get_roi("command_cards", 1)
    frame[c1y1 + 20 : c1y1 + 120, c1x1 + 20 : c1x1 + 120] = louhi_patch

    vision = BattleVision(mapper, atlas_cache=cache)
    res = vision.analyze_frame(
        frame,
        frontline_svt_ids=[3300100, 705000, 705000],
        support_slot=1,
    )
    assert res.stage == "battle_cards"
    assert res.cards[0].is_support_card is True
    assert res.cards[0].servant_slot == 1  # Support Louhi
    assert res.cards[1].is_support_card is False
    assert res.cards[1].servant_slot == 2  # Own Louhi


def test_mystic_code_verification_and_stray_popup_close(tmp_path: Path) -> None:
    import cv2

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    # Create a distinct synthetic RGBA mystic code icon (blue jacket with bright yellow stripe)
    mc_rgba = np.zeros((150, 150, 4), dtype=np.uint8)
    mc_rgba[20:130, 30:120, :3] = (210, 130, 40)  # BGR sky-blue outfit
    mc_rgba[60:85, 35:115, :3] = (30, 220, 240)   # BGR yellow belt
    mc_rgba[20:130, 30:120, 3] = 255
    mc_path = cache.asset_file_path("mc", 330, "item", "female")
    cv2.imwrite(str(mc_path), mc_rgba)
    cache.upsert_asset("mc", 330, "item", "female", "https://local/mc330", mc_path)

    vision = BattleVision(mapper, atlas_cache=cache)

    # 1. Matching Team screen (white circle + scaled MC icon inside team_mystic_code ROI)
    frame_ok = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    rx1, ry1, _, _ = mapper.get_roi("team_mystic_code")
    scaled = cv2.resize(mc_rgba[18:133, 28:123, :3], (57, 69), interpolation=cv2.INTER_AREA)
    frame_ok[ry1 + 25 : ry1 + 25 + 69, rx1 + 35 : rx1 + 35 + 57] = scaled
    ok, score_ok = vision.verify_mystic_code(frame_ok, 330)
    assert ok is True and score_ok >= 0.74

    # 2. Mismatched Team screen (black outfit instead of blue-yellow MC 330)
    frame_bad = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    frame_bad[ry1 + 25 : ry1 + 25 + 69, rx1 + 35 : rx1 + 35 + 57] = (25, 25, 25)
    bad, score_bad = vision.verify_mystic_code(frame_bad, 330)
    assert bad is False and score_bad < 0.74

    # 3. Stray status popup close 'X' button detection
    frame_popup = np.zeros((1080, 1920, 3), dtype=np.uint8)
    x_tpl = load_image(PROJECT_ROOT / "backend" / "assets" / "ui" / "jp" / "x.png")
    assert x_tpl is not None
    mx1, my1, _, _ = mapper.get_roi("modal_close_x")
    frame_popup[my1 + 30 : my1 + 30 + x_tpl.shape[0], mx1 + 80 : mx1 + 80 + x_tpl.shape[1]] = x_tpl
    pt = vision.detect_stray_popup_close(frame_popup)
    assert pt is not None
    assert abs(pt[0] - (mx1 + 80 + x_tpl.shape[1] // 2)) <= 3
    assert abs(pt[1] - (my1 + 30 + x_tpl.shape[0] // 2)) <= 3


def test_verify_team_ce_matching_and_mismatch(tmp_path: Path) -> None:
    import cv2

    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    vision = BattleVision(mapper, atlas_cache=cache)

    # Without cached equip_face, verify_team_ce returns graceful pass
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert vision.has_team_ce_templates(9408800) is False
    ok_empty, _ = vision.verify_team_ce(blank, slot=2, ce_id=9408800)
    assert ok_empty is True

    # Seed a distinct synthetic 150x68 equip_face template in cache
    rng = np.random.default_rng(2026)
    ce_img = rng.integers(20, 235, size=(68, 150, 3), dtype=np.uint8)
    ce_path = cache.asset_file_path("equip", 9408800, "equip_face", "equip_9408800")
    cv2.imwrite(str(ce_path), ce_img)
    cache.upsert_asset("equip", 9408800, "equip_face", "equip_9408800", "https://local/ce", ce_path)
    assert vision.has_team_ce_templates(9408800) is True

    # Render 1.65x scaled CE inside Slot 2 CE ROI (vx = 650..960, vy = 665..885)
    frame_ok = np.zeros((1080, 1920, 3), dtype=np.uint8)
    scaled = cv2.resize(ce_img, (round(150 * 1.65), round(68 * 1.65)), interpolation=cv2.INTER_LINEAR)
    sh, sw = scaled.shape[:2]
    frame_ok[710 : 710 + sh, 675 : 675 + sw] = scaled

    ok_hit, score_hit = vision.verify_team_ce(frame_ok, slot=2, ce_id=9408800)
    assert ok_hit is True and score_hit >= 0.62

    # Wrong CE in Slot 2 should fail
    frame_bad = np.zeros((1080, 1920, 3), dtype=np.uint8)
    wrong_ce = rng.integers(20, 235, size=(sh, sw, 3), dtype=np.uint8)
    frame_bad[710 : 710 + sh, 675 : 675 + sw] = wrong_ce

    ok_bad, score_bad = vision.verify_team_ce(frame_bad, slot=2, ce_id=9408800)
    assert ok_bad is False and score_bad < 0.62


def test_detect_np_gauges_handles_100_percent_and_missing_hundreds_digit() -> None:
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = BattleVision(mapper)
    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"
    d0 = load_image(ui_jp / "digits" / "0.png")
    d1 = load_image(ui_jp / "digits" / "1.png")
    assert d0 is not None and d1 is not None

    cfg = mapper.layout["rois"]["np_digits"]
    base_x1 = int(cfg["base_x1"])
    y1 = int(cfg["y1"])
    stride = int(cfg["servant_stride"])
    step_dx = int(cfg["digit_step_dx"])

    # Slot 0: crisp '100' -> 100
    # Slot 1: '00' with missing hundreds digit (simulates glowing 100% missing '1') -> None (NOT 0!)
    # Slot 2: single '0' -> 0
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def _stamp(svt_i: int, place: int, tpl: np.ndarray) -> None:
        vx1 = base_x1 + svt_i * stride - place * step_dx + 2
        vy1 = y1 + 2
        h, w = tpl.shape[:2]
        frame[vy1 : vy1 + h, vx1 : vx1 + w] = tpl

    _stamp(0, 0, d0)
    _stamp(0, 1, d0)
    _stamp(0, 2, d1)

    _stamp(1, 0, d0)
    _stamp(1, 1, d0)

    _stamp(2, 0, d0)

    nps, _ = vision.detect_np_gauges(frame)
    assert nps == [100, None, 0]


def test_detect_friend_request_jp_and_cn_all_modes() -> None:
    import cv2

    for srv in ("JP", "CN"):
        mapper = CoordinateMapper(srv, screen_size=(1920, 1080))  # type: ignore[arg-type]
        vision = BattleVision(mapper)
        ui_dir = PROJECT_ROOT / "backend" / "assets" / "ui" / srv.lower()
        reject_tpl = load_image(ui_dir / "friend_apply.png")
        send_tpl = load_image(ui_dir / "friend_apply_1.png")
        assert reject_tpl is not None and send_tpl is not None

        rh, rw = reject_tpl.shape[:2]
        sh, sw = send_tpl.shape[:2]

        # 1. Both buttons visible (standard 2-button Friend Request screen)
        frame_both = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame_both[896 : 896 + rh, 408 : 408 + rw] = reject_tpl
        frame_both[890 : 890 + sh, 1250 : 1250 + sw] = send_tpl

        stage, boxes = vision.detect_stage(frame_both)
        assert stage == "settlement"
        assert any(b.label == "Friend Request" for b in boxes)

        hit = vision.detect_friend_request(frame_both)
        assert hit is not None
        score, _, (tx, ty) = hit
        assert score >= 0.95
        # Must tap exact center of bottom-left '終了する / 结束', never the right '申请好友' button!
        assert abs(tx - (408 + rw // 2)) <= 2
        assert abs(ty - (896 + rh // 2)) <= 2

        # 2. Only reject button visible (e.g. opponent's friend list is full)
        frame_reject_only = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame_reject_only[896 : 896 + rh, 300 : 300 + rw] = reject_tpl  # 3-button left-shifted pos
        hit_r = vision.detect_friend_request(frame_reject_only)
        assert hit_r is not None
        _, _, (rx, ry) = hit_r
        assert abs(rx - (300 + rw // 2)) <= 2
        assert abs(ry - (896 + rh // 2)) <= 2

        # 3. Only send button visible (e.g. alternative left-button text) -> taps safe left fallback
        frame_send_only = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame_send_only[890 : 890 + sh, 1250 : 1250 + sw] = send_tpl
        hit_s = vision.detect_friend_request(frame_send_only)
        assert hit_s is not None
        _, _, (sx, sy) = hit_s
        assert sx == 450
        assert abs(sy - (890 + sh // 2)) <= 2

        # 4. Downscaled 1280x720 screen still detects and maps coordinates accurately
        frame_720 = cv2.resize(frame_both, (1280, 720), interpolation=cv2.INTER_AREA)
        analysis_720 = vision.analyze_frame(frame_720)
        assert analysis_720.stage == "settlement"
        hit_720 = vision.detect_friend_request(frame_720)
        assert hit_720 is not None
        _, _, (tx720, ty720) = hit_720
        assert abs(tx720 - round((408 + rw / 2) * (720 / 1080))) <= 4
        assert abs(ty720 - round((896 + rh / 2) * (720 / 1080))) <= 4


def test_high_dpi_4k_downsampling_preserves_accuracy_and_coords() -> None:
    import cv2

    from backend.core.vision.matcher import match_template, match_template_all

    ui_jp = PROJECT_ROOT / "backend" / "assets" / "ui" / "jp"
    atk_tpl = load_image(ui_jp / "attack.png")
    assert atk_tpl is not None
    th, tw = atk_tpl.shape[:2]

    # Build a 4K-scaled ROI (scale=2.0) with two copies of 2x-upscaled template
    roi_4k = np.zeros((600, 1200, 3), dtype=np.uint8)
    tpl_2x = cv2.resize(atk_tpl, (tw * 2, th * 2), interpolation=cv2.INTER_LINEAR)
    roi_4k[100 : 100 + th * 2, 140 : 140 + tw * 2] = tpl_2x
    roi_4k[120 : 120 + th * 2, 680 : 680 + tw * 2] = tpl_2x

    hit = match_template(roi_4k, atk_tpl, threshold=0.90, scale=2.0)
    assert hit is not None
    score, rect = hit
    assert score >= 0.95
    # Coordinates must map back into 4K ROI space accurately
    assert abs(rect[0] - 140) <= 3 or abs(rect[0] - 680) <= 3
    assert abs((rect[2] - rect[0]) - tw * 2) <= 3
    assert abs((rect[3] - rect[1]) - th * 2) <= 3

    hits = match_template_all(roi_4k, atk_tpl, threshold=0.90, scale=2.0, max_hits=4)
    assert len(hits) == 2
    xs = sorted(h[1][0] for h in hits)
    assert abs(xs[0] - 140) <= 3
    assert abs(xs[1] - 680) <= 3


def test_droidcast_auto_recovery_and_lock_free_last_frame() -> None:
    from unittest.mock import patch

    import cv2

    from backend.core.device.driver import AdbDeviceDriver
    from backend.core.device.droidcast import DroidCastError

    frame_ok = np.full((1080, 1920, 3), 80, dtype=np.uint8)
    ok_png, png_buf = cv2.imencode(".png", frame_ok)
    assert ok_png
    png_bytes = png_buf.tobytes()

    class _FakeAdb:
        def __init__(self, *args, **kwargs) -> None:
            self.screencap_calls = 0

        def connect(self, addr: str) -> str:
            return "connected"

        def list_devices(self):
            return []

        def shell(self, serial: str, cmd: str, *, timeout: float = 15.0) -> str:
            return "FakeModel"

        def exec_out_screencap(self, serial: str, *, timeout: float = 10.0) -> bytes:
            self.screencap_calls += 1
            return png_bytes

    dc_state = {"fail_start": False, "fail_capture": False, "starts": 0}

    class _FakeDroidCast:
        def __init__(self, adb, serial: str) -> None:
            self.stopped = False

        def start(self) -> None:
            dc_state["starts"] += 1
            if dc_state["fail_start"]:
                raise DroidCastError("connection refused")

        def capture(self) -> np.ndarray:
            if dc_state["fail_capture"]:
                raise DroidCastError("WinError 10061")
            return frame_ok.copy()

        def stop(self) -> None:
            self.stopped = True

    with (
        patch("backend.core.device.driver.AdbClient", _FakeAdb),
        patch("backend.core.device.driver.DroidCastClient", _FakeDroidCast),
    ):
        drv = AdbDeviceDriver("127.0.0.1:5555", droidcast_retry_cooldown_sec=1.0)
        st = drv.connect()
        assert st.capture_backend == "droidcast"
        assert st.degraded_reason is None

        # 1. Immediate auto-recovery succeeds when DroidCast restarts cleanly
        dc_state["fail_capture"] = True

        def _recover_on_start(self) -> None:
            dc_state["starts"] += 1
            dc_state["fail_capture"] = False

        with patch.object(_FakeDroidCast, "start", _recover_on_start):
            _ = drv.capture()
        assert drv.stats().capture_backend == "droidcast"
        assert drv.adb.screencap_calls == 0  # type: ignore[attr-defined]

        # 2. When immediate recovery fails, fall back to adb_screencap and record degraded_reason
        dc_state["fail_capture"] = True
        dc_state["fail_start"] = True
        _ = drv.capture()
        degraded = drv.stats()
        assert degraded.capture_backend == "adb_screencap"
        assert degraded.degraded_reason is not None
        assert drv.adb.screencap_calls == 1  # type: ignore[attr-defined]

        # 3. last_frame() must NOT block while self._lock is held by an in-flight ADB call
        with drv._lock:
            cached = drv.last_frame()
        assert cached is not None
        assert cached.shape == (1080, 1920, 3)

        # 4. Once cooldown elapses and DroidCast becomes healthy again, driver auto-recovers
        dc_state["fail_start"] = False
        dc_state["fail_capture"] = False
        drv._droidcast_next_retry_ts = 0.0
        _ = drv.capture()
        recovered = drv.stats()
        assert recovered.capture_backend == "droidcast"
        assert recovered.degraded_reason is None





