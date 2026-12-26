"""FastAPI REST & WebSocket endpoint tests for M2."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.laplace import LaplaceCompiler, decode_laplace_share
from tests.test_laplace_and_atlas import SAMPLE_SHARE_URL


def test_settings_and_plans_crud_api(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)

    # Health
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Update settings with proxy & server
    r = client.put(
        "/api/settings",
        json={
            "server": "CN",
            "proxy": "http://127.0.0.1:8080",
            "adb_path": None,
            "last_device_serial": None,
            "apple_priority": ["gold", "silver"],
            "allow_other_apple": True,
            "clear_ap_after_target": False,
            "stop_on_full_bond": True,
        },
    )
    assert r.status_code == 200
    assert r.json()["proxy"] == "http://127.0.0.1:8080"
    assert client.get("/api/settings").json()["server"] == "CN"

    # Seed a compiled BattlePlan via PlanStore and verify CRUD + support toggle
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    plan = LaplaceCompiler().compile(share, server="JP")
    saved = app.state.ctx.plan_store.save(plan)
    assert saved.plan_id is not None

    r = client.get("/api/plans")
    assert r.status_code == 200
    assert len(r.json()) == 1
    assert r.json()[0]["plan_id"] == saved.plan_id

    # Mark slot 1 (Koyanskaya) as support -> all 3 skills used in sample replay -> [10, 10, 10]
    r = client.post(f"/api/plans/{saved.plan_id}/support", json={"slot": 1, "mode": "servant_only"})
    assert r.status_code == 200
    body = r.json()
    assert body["assist"]["slot"] == 1
    assert body["assist"]["svt_id"] == 604200
    assert body["assist"]["used_skill_indices"] == [0, 1, 2]
    assert body["assist"]["min_skill_lvs"] == [10, 10, 10]
    assert body["assist"]["check_td_lv"] is False
    assert body["team_check"]["script_uses_master_skill"] is True
    assert any(m["slot"] == 1 and m["is_support"] for m in body["team"])

    # Mark slot 0 (Draco, NP5, casts NP in T2) as support -> auto checks NP5
    r = client.post(f"/api/plans/{saved.plan_id}/support", json={"slot": 0})
    assert r.status_code == 200
    body = r.json()
    assert body["assist"]["mode"] == "servant_ce"
    assert body["assist"]["check_td_lv"] is True
    assert body["assist"]["min_td_lv"] == 5

    # Update plan name & non-support check_ce flag via PUT
    body["name"] = "测试速刷剧本"
    assert all(m["check_ce"] is True for m in body["team"])
    for m in body["team"]:
        if m["slot"] == 2:
            m["check_ce"] = False
    r = client.put(f"/api/plans/{saved.plan_id}", json=body)
    assert r.status_code == 200
    assert r.json()["name"] == "测试速刷剧本"
    assert any(m["slot"] == 2 and m["check_ce"] is False for m in r.json()["team"])

    # Delete plan
    r = client.delete(f"/api/plans/{saved.plan_id}")
    assert r.status_code == 200
    assert r.json()["deleted"] is True
    assert client.get(f"/api/plans/{saved.plan_id}").status_code == 404


def test_cache_alias_and_monitor_websocket(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    atlas = app.state.ctx.atlas_service()
    atlas.cache.upsert_entity("servant", 2801400, "JP", {"id": 2801400, "name": "卑弥呼＆壱与"})

    client = TestClient(app)

    r = client.post(
        "/api/cache/alias",
        json={"entity_type": "servant", "entity_id": 2801400, "alias_name": "卑弥呼与壹与"},
    )
    assert r.status_code == 200

    rows = client.get("/api/cache/entities").json()
    assert len(rows) == 1
    assert rows[0]["alias_name"] == "卑弥呼与壹与"

    with client.websocket_connect("/ws/monitor") as ws:
        welcome = ws.receive_json()
        assert welcome["type"] == "status"
        ws.send_text("ping")
        assert ws.receive_json() == {"type": "pong"}


def test_debug_log_export_endpoints(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    plan = LaplaceCompiler().compile(share, server="CN")
    saved = app.state.ctx.plan_store.save(plan)
    assert saved.plan_id is not None

    # Empty progress heartbeat should not clutter exported diagnostic logs
    app.state.ctx._handle_runner_event({"type": "progress", "message": ""})
    # Emit both normal runner log and verbose debug-only trace
    app.state.ctx._handle_runner_event(
        {
            "type": "log",
            "message": "助战第 1 页未命中（#1 礼装不匹配）",
        }
    )
    app.state.ctx._handle_runner_event(
        {
            "type": "debug",
            "source": "engine.assist",
            "message": "助战扫描第 1 页: 未命中",
            "detail": {"candidates": [{"y": 660, "reject_code": "grand_ce_mismatch"}]},
        }
    )

    client = TestClient(app)

    summary = client.get("/api/logs/summary")
    assert summary.status_code == 200
    assert summary.json()["entry_count"] >= 2

    post_resp = client.post("/api/logs/export", json={"plan_id": saved.plan_id})
    assert post_resp.status_code == 200
    body = post_resp.json()
    assert body["filename"].startswith("LaplacePilot-debug-")
    assert body["filename"].endswith(".log")
    assert body["saved_rel_path"] == f"data/logs/{body['filename']}"
    assert (tmp_path / "logs" / body["filename"]).is_file()
    assert "grand_ce_mismatch" in body["content"]
    assert "当前剧本与助战/校验配置" in body["content"]
    assert '"turns": [' in body["content"]
    assert "[engine.progress]" not in body["content"]

    dl_resp = client.get(f"/api/logs/export?plan_id={saved.plan_id}")
    assert dl_resp.status_code == 200
    assert "attachment;" in dl_resp.headers.get("content-disposition", "")
    assert "grand_ce_mismatch" in dl_resp.text


def test_live_preview_reuses_last_frame_while_runner_is_active(tmp_path: Path) -> None:
    import numpy as np

    from backend.core.device.driver import DeviceStats
    from backend.core.device.mapper import CoordinateMapper
    from backend.core.vision.matcher import DetectionBox

    app = create_app(AppSettings(data_dir=tmp_path))

    class _SpyDevice:
        def __init__(self) -> None:
            self.mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
            self.capture_calls = 0
            self.last_frame_calls = 0
            self._frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)

        def stats(self) -> DeviceStats:
            return DeviceStats(
                connected=True,
                serial="fake:5555",
                server="JP",
                capture_backend="adb_screencap",
                width=1920,
                height=1080,
                last_capture_ms=1800.0,
            )

        def capture(self) -> np.ndarray:
            self.capture_calls += 1
            return self._frame.copy()

        def last_frame(self) -> np.ndarray:
            self.last_frame_calls += 1
            return self._frame.copy()

    class _ActiveRunner:
        def __init__(self, running: bool) -> None:
            self._running = running

        def is_running(self) -> bool:
            return self._running

        def last_preview_boxes(self) -> list[DetectionBox]:
            return [DetectionBox(label="Attack", rect=(100, 100, 200, 180), score=0.98)]

    dev = _SpyDevice()
    app.state.ctx.device = dev
    app.state.ctx.runner = _ActiveRunner(running=True)

    client = TestClient(app)
    resp = client.get("/api/devices/screenshot?overlay=true")
    assert resp.status_code == 200
    assert resp.content[:2] == b"\xff\xd8"
    assert dev.last_frame_calls == 1
    assert dev.capture_calls == 0  # Zero device-lock / ADB capture contention while running!

    # When idle, manual screenshot still performs a fresh capture
    app.state.ctx.runner = _ActiveRunner(running=False)
    resp2 = client.get("/api/devices/screenshot?overlay=false")
    assert resp2.status_code == 200
    assert dev.capture_calls == 1


