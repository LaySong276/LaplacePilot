"""Unit tests for GitHub release version checker and safe Windows auto-updater."""

from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.updater import (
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
