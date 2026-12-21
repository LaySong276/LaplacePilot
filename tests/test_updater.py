"""Unit tests for GitHub release version checker and safe Windows auto-updater."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import ClassVar, Self
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.updater import (
    AppUpdater,
    _build_windows_replace_script,
    _safe_extract_zip,
    check_github_update,
    is_newer_version,
    select_windows_zip_asset,
)


def test_semver_comparison_and_asset_selection() -> None:
    assert is_newer_version("v0.2.0", "0.1.0")
    assert is_newer_version("1.0.0", "0.9.9")
    assert not is_newer_version("v0.1.0", "0.1.0")
    assert not is_newer_version("0.0.9", "0.1.0")

    assets = [
        {"name": "source.tar.gz", "browser_download_url": "https://example.com/src.tar.gz"},
        {"name": "LaplacePilot-v0.2.0-win64.zip", "browser_download_url": "https://example.com/win.zip", "size": 12345},
    ]
    picked = select_windows_zip_asset(assets)
    assert picked is not None
    assert picked["name"] == "LaplacePilot-v0.2.0-win64.zip"


def test_safe_extract_zip_and_replace_script_preserves_data(tmp_path: Path) -> None:
    zpath = tmp_path / "release.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("LaplacePilot/LaplacePilot.exe", b"MZ-dummy")
        zf.writestr("LaplacePilot/_internal/app.txt", b"ok")

    out_dir = tmp_path / "extracted"
    out_dir.mkdir()
    payload = _safe_extract_zip(zpath, out_dir)
    assert (payload / "LaplacePilot.exe").is_file()

    bat = _build_windows_replace_script(
        pid=9999,
        payload_dir=payload,
        app_dir=tmp_path / "install",
        staging_dir=tmp_path / ".update_staging",
    )
    # Must preserve user's data/ directory and relaunch LaplacePilot.exe
    assert "/XD data" in bat
    assert "LaplacePilot.exe" in bat

    # Reject zip-slip traversal
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", b"bad")
    with pytest.raises(RuntimeError, match="非法路径"):
        _safe_extract_zip(evil, tmp_path / "evil_out")


@pytest.mark.asyncio
async def test_check_update_unconfigured_repo_and_api_endpoint(tmp_path: Path) -> None:
    res = await check_github_update("", current_version="0.1.0")
    assert not res.has_update
    assert "尚未配置" in res.message

    app = create_app(AppSettings(data_dir=tmp_path / "data", github_repo="demo/LaplacePilot"))
    client = TestClient(app)

    fake_res = res
    fake_res.repo = "demo/LaplacePilot"
    fake_res.latest_version = "0.2.0"
    fake_res.has_update = True
    fake_res.download_url = "https://example.com/LaplacePilot-v0.2.0-win64.zip"

    with patch("backend.api.app.check_github_update", new=AsyncMock(return_value=fake_res)):
        resp = client.get("/api/updater/check")
        assert resp.status_code == 200
        body = resp.json()
        assert body["has_update"] is True
        assert body["latest_version"] == "0.2.0"

    prog = client.get("/api/updater/progress")
    assert prog.status_code == 200
    assert prog.json()["state"] == "idle"

    status = client.get("/api/updater/status")
    assert status.status_code == 200
    status_body = status.json()
    assert status_body["check"]["has_update"] is True
    assert status_body["check"]["latest_version"] == "0.2.0"
    assert status_body["progress"]["state"] == "idle"


def _make_valid_release_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("LaplacePilot/LaplacePilot.exe", b"MZ-dummy-new")
        zf.writestr("LaplacePilot/_internal/app.txt", b"ok")
    return buf.getvalue()


class _FakeStreamResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.headers = {"content-length": str(len(payload))}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_bytes(self, chunk_size: int = 131072):  # type: ignore[no-untyped-def]
        yield self._payload


class _FakeHttpClient:
    calls: ClassVar[list[str]] = []

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def stream(self, method: str, url: str) -> _FakeStreamResponse:
        self.calls.append(f"{method} {url}")
        return _FakeStreamResponse(self._payload)


def test_background_download_stages_without_restart_and_apply_reuses_cache(tmp_path: Path) -> None:
    zip_bytes = _make_valid_release_zip_bytes()
    _FakeHttpClient.calls = []
    updater = AppUpdater(app_dir=tmp_path)

    with patch("backend.core.updater.httpx.Client", return_value=_FakeHttpClient(zip_bytes)):
        prog = updater.start_download("https://example.com/v0.2.0.zip", "0.2.0")
        assert prog.state == "downloading"
        assert prog.auto_install is False

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = updater.progress()
            if cur.state == "downloaded":
                break
            time.sleep(0.02)

    done = updater.progress()
    assert done.state == "downloaded"
    assert done.latest_version == "0.2.0"
    assert done.percent == 100.0
    assert done.auto_install is False
    assert done.download_path is not None
    assert (Path(done.download_path) / "LaplacePilot.exe").is_file()
    assert len(_FakeHttpClient.calls) == 1

    # Second start_download for the same version should hit staged cache without HTTP call
    with patch("backend.core.updater.httpx.Client", side_effect=AssertionError("should not download")):
        cached = updater.start_download("https://example.com/v0.2.0.zip", "0.2.0")
        assert cached.state == "downloaded"
        assert cached.percent == 100.0

        # start_apply should reuse staged payload directly without re-downloading
        applied = updater.start_apply("https://example.com/v0.2.0.zip", "0.2.0")
        assert applied.state == "ready_manual"
        assert applied.auto_install is True
        assert applied.latest_version == "0.2.0"


def test_updater_download_api_endpoint_and_settings_defaults(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path / "data", github_repo="demo/LaplacePilot"))
    client = TestClient(app)

    # Defaults for auto-update settings
    cfg = client.get("/api/settings").json()
    assert cfg["auto_check_update"] is True
    assert cfg["auto_download_update"] is True

    # Toggle off and verify persistence
    cfg["auto_check_update"] = False
    cfg["auto_download_update"] = False
    saved = client.put("/api/settings", json=cfg)
    assert saved.status_code == 200
    assert saved.json()["auto_check_update"] is False
    assert saved.json()["auto_download_update"] is False
    assert client.get("/api/settings").json()["auto_check_update"] is False

    # POST /api/updater/download invokes start_download
    fake_prog = MagicMock()
    fake_prog.to_dict.return_value = {
        "state": "downloading",
        "latest_version": "0.2.0",
        "downloaded_bytes": 0,
        "total_bytes": 0,
        "percent": 0.0,
        "message": "正在后台下载 v0.2.0 更新包...",
        "error": None,
        "download_path": None,
        "auto_install": False,
    }
    with patch.object(app.state.ctx.updater, "start_download", return_value=fake_prog) as mock_dl:
        resp = client.post(
            "/api/updater/download",
            json={
                "download_url": "https://example.com/LaplacePilot-v0.2.0-win64.zip",
                "latest_version": "0.2.0",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["state"] == "downloading"
        assert resp.json()["auto_install"] is False
        mock_dl.assert_called_once()
