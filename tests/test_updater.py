"""Unit tests for GitHub release version checker and safe Windows auto-updater."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import ClassVar, Self
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.updater import (
    AFTER_UPDATE_ENV_VAR,
    AppUpdater,
    _build_windows_replace_script,
    _safe_extract_zip,
    apply_pending_startup_update,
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

    script = _build_windows_replace_script(
        pid=9999,
        payload_dir=payload,
        app_dir=tmp_path / "install",
        staging_dir=tmp_path / ".update_staging",
    )
    # Must wait natively without cmd pipes/tasklist/timeout, preserve data/, and relaunch cleanly
    assert "Wait-Process -Id $TargetPid" in script
    assert "tasklist" not in script.lower()
    assert "timeout /t" not in script.lower()
    assert "/XD data" in script
    assert "LaplacePilot.exe" in script
    assert f"$env:{AFTER_UPDATE_ENV_VAR} = '1'" in script
    assert "Start-Process -FilePath $ExePath -WorkingDirectory $AppDir -WindowStyle Normal" in script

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


def test_updater_check_endpoint_formats_network_errors(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path / "data", github_repo="demo/LaplacePilot"))
    client = TestClient(app)

    with patch(
        "backend.api.app.check_github_update",
        new=AsyncMock(side_effect=httpx.ConnectTimeout("")),
    ):
        resp = client.get("/api/updater/check")
        assert resp.status_code == 502
        assert "超时" in resp.json()["detail"]

    with patch(
        "backend.api.app.check_github_update",
        new=AsyncMock(side_effect=httpx.ProxyError("proxy refused")),
    ):
        resp = client.get("/api/updater/check")
        assert resp.status_code == 502
        assert "代理" in resp.json()["detail"]

    with patch(
        "backend.api.app.check_github_update",
        new=AsyncMock(side_effect=httpx.ConnectError("dns fail")),
    ):
        resp = client.get("/api/updater/check")
        assert resp.status_code == 502
        assert "无法连接 GitHub" in resp.json()["detail"]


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


def test_finalize_install_frozen_windows_avoids_detached_process_and_binds_devnull(
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "app"
    staging_dir = app_dir / ".update_staging"
    payload_dir = staging_dir / "extracted" / "LaplacePilot"
    payload_dir.mkdir(parents=True)
    (payload_dir / "LaplacePilot.exe").write_bytes(b"MZ-new")

    updater = AppUpdater(app_dir=app_dir)
    mock_timer = MagicMock()
    with (
        patch.object(sys, "frozen", True, create=True),
        patch("backend.core.updater.os.name", "nt"),
        patch("backend.core.updater.subprocess.Popen") as mock_popen,
        patch("backend.core.updater.threading.Timer", return_value=mock_timer),
    ):
        updater._finalize_install(payload_dir, staging_dir, "0.1.4")

    script_path = staging_dir / "apply_update.ps1"
    assert script_path.is_file()
    assert script_path.read_bytes().startswith(b"\xef\xbb\xbf")

    mock_popen.assert_called_once()
    args, kwargs = mock_popen.call_args
    cmd = args[0]
    assert cmd[0].lower().endswith("powershell.exe")
    assert "-File" in cmd and str(script_path) in cmd
    assert kwargs["cwd"] == str(app_dir.resolve())
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert kwargs["stdout"] == subprocess.DEVNULL
    assert kwargs["stderr"] == subprocess.DEVNULL
    flags = kwargs["creationflags"]
    assert flags & getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert not (flags & getattr(subprocess, "DETACHED_PROCESS", 0))
    assert updater.progress().state == "restarting"
    mock_timer.start.assert_called_once()


@pytest.mark.skipif(os.name != "nt", reason="Windows-only PowerShell self-replace execution test")
def test_windows_replace_script_runs_silently_and_preserves_data(tmp_path: Path) -> None:
    app_dir = tmp_path / "测试's 目录" / "Laplace Pilot"
    (app_dir / "_internal").mkdir(parents=True)
    (app_dir / "_internal" / "old.txt").write_text("old", encoding="utf-8")
    (app_dir / "data").mkdir(parents=True)
    (app_dir / "data" / "settings.json").write_text('{"server":"JP"}', encoding="utf-8")
    (app_dir / "LaplacePilot.exe").write_bytes(b"MZ-old")

    staging_dir = app_dir / ".update_staging"
    payload_dir = staging_dir / "extracted" / "LaplacePilot"
    (payload_dir / "_internal").mkdir(parents=True)
    (payload_dir / "_internal" / "new.txt").write_text("new", encoding="utf-8")
    (payload_dir / "LaplacePilot.exe").write_bytes(b"MZ-new")

    dummy = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.6)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    script = _build_windows_replace_script(
        pid=dummy.pid,
        payload_dir=payload_dir,
        app_dir=app_dir,
        staging_dir=staging_dir,
    )
    # Replace relaunch of dummy MZ bytes with a benign probe writing a marker file
    relaunch_marker = app_dir / "data" / "relaunched.txt"
    helper_py = tmp_path / "probe_relaunch.py"
    helper_py.write_text(
        "import os\n"
        "from pathlib import Path\n"
        f"val = os.environ.get('{AFTER_UPDATE_ENV_VAR}', '')\n"
        "(Path.cwd() / 'data' / 'relaunched.txt').write_text(f'{Path.cwd()}|{val}', encoding='utf-8')\n",
        encoding="utf-8",
    )
    script = script.replace(
        "Start-Process -FilePath $ExePath -WorkingDirectory $AppDir -WindowStyle Normal",
        f"Start-Process -FilePath '{sys.executable}' -ArgumentList '{helper_py}' -WorkingDirectory $AppDir -WindowStyle Hidden",
    )

    script_path = staging_dir / "apply_update.ps1"
    script_path.write_text(script, encoding="utf-8-sig")

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-File",
            str(script_path),
        ],
        cwd=str(app_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        close_fds=True,
    )
    assert proc.wait(timeout=15) == 0
    assert time.monotonic() - t0 >= 0.5
    assert not (app_dir / "_internal" / "old.txt").exists()
    assert (app_dir / "_internal" / "new.txt").read_text(encoding="utf-8") == "new"
    assert (app_dir / "LaplacePilot.exe").read_bytes() == b"MZ-new"
    assert (app_dir / "data" / "settings.json").read_text(encoding="utf-8") == '{"server":"JP"}'
    assert not staging_dir.exists()
    assert (app_dir / "data" / "logs" / "updater.log").is_file()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not relaunch_marker.exists():
        time.sleep(0.05)
    assert relaunch_marker.exists()
    recorded_cwd, recorded_env = relaunch_marker.read_text(encoding="utf-8").strip().split("|", 1)
    assert Path(recorded_cwd).resolve() == app_dir.resolve()
    assert recorded_env == "1"


def test_apply_pending_startup_update_happy_path_guards_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    app_dir = tmp_path / "portable_app"
    staging_dir = app_dir / ".update_staging"
    payload_dir = staging_dir / "extracted" / "LaplacePilot"
    payload_dir.mkdir(parents=True)
    (payload_dir / "LaplacePilot.exe").write_bytes(b"MZ-v0.2.0")

    ready_meta = staging_dir / "ready.json"
    # Deliberately set stale absolute payload_dir (simulating user moved portable folder)
    # while keeping valid relative payload_rel_dir
    ready_meta.write_text(
        json.dumps(
            {
                "version": "0.2.0",
                "payload_dir": str(tmp_path / "moved_old_location" / "LaplacePilot"),
                "payload_rel_dir": "extracted/LaplacePilot",
                "startup_attempts": 0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv(AFTER_UPDATE_ENV_VAR, raising=False)

    # 1. Source (non-frozen) mode must NOT auto-apply
    with patch("backend.core.updater.subprocess.Popen") as mock_popen:
        assert apply_pending_startup_update(app_dir=app_dir, current_version="0.1.7") is False
        mock_popen.assert_not_called()

    # 2. Loop guard #1: env var LAPLACEPILOT_AFTER_UPDATE=1 blocks re-trigger
    monkeypatch.setenv(AFTER_UPDATE_ENV_VAR, "1")
    with (
        patch.object(sys, "frozen", True, create=True),
        patch("backend.core.updater.os.name", "nt"),
        patch("backend.core.updater.subprocess.Popen") as mock_popen,
    ):
        assert apply_pending_startup_update(app_dir=app_dir, current_version="0.1.7") is False
        mock_popen.assert_not_called()
    monkeypatch.delenv(AFTER_UPDATE_ENV_VAR, raising=False)

    # 3. Frozen Windows happy path: resolves via payload_rel_dir, increments startup_attempts, launches script
    with (
        patch.object(sys, "frozen", True, create=True),
        patch("backend.core.updater.os.name", "nt"),
        patch("backend.core.updater.subprocess.Popen") as mock_popen,
    ):
        assert apply_pending_startup_update(app_dir=app_dir, current_version="0.1.7") is True
        mock_popen.assert_called_once()
        script_path = staging_dir / "apply_update.ps1"
        assert script_path.is_file()
        assert str(payload_dir.resolve()) in script_path.read_text(encoding="utf-8-sig")

    saved_meta = json.loads(ready_meta.read_text(encoding="utf-8"))
    assert saved_meta["startup_attempts"] == 1

    # 4. Loop guard #2: second startup attempt with same staged build is skipped (no infinite loop)
    with (
        patch.object(sys, "frozen", True, create=True),
        patch("backend.core.updater.os.name", "nt"),
        patch("backend.core.updater.subprocess.Popen") as mock_popen,
    ):
        assert apply_pending_startup_update(app_dir=app_dir, current_version="0.1.7") is False
        mock_popen.assert_not_called()

    # 5. Once running the target (or newer) version, stale staging folder is automatically cleaned up
    with (
        patch.object(sys, "frozen", True, create=True),
        patch("backend.core.updater.os.name", "nt"),
        patch("backend.core.updater.subprocess.Popen") as mock_popen,
    ):
        assert apply_pending_startup_update(app_dir=app_dir, current_version="0.2.0") is False
        mock_popen.assert_not_called()
    assert not staging_dir.exists()
