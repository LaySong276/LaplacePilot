"""Desktop launcher for LaplacePilot: embeds FastAPI + pywebview (Edge WebView2)."""

from __future__ import annotations

import argparse
import io
import multiprocessing
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from backend.config import PROJECT_ROOT, WRITABLE_ROOT
from backend.core.updater import apply_pending_startup_update


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    return False


def _ensure_stdio_streams() -> None:
    """Ensure sys.stdout/sys.stderr are valid writable streams in PyInstaller --windowed mode."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    # Ensure .isatty exists on custom streams
    for stream in (sys.stdout, sys.stderr):
        if not hasattr(stream, "isatty") and isinstance(stream, io.IOBase):
            stream.isatty = lambda: False  # type: ignore[method-assign]


def _unblock_windows_motw() -> None:
    """Remove Windows Mark-of-the-Web (:Zone.Identifier) from bundled .NET/WebView DLLs.

    When a portable ZIP downloaded from GitHub is extracted by Windows Explorer, NTFS
    propagates Zone.Identifier=3 onto DLLs, causing .NET Framework (pythonnet/clr_loader)
    to reject loading Python.Runtime.dll. Stripping the ADS before `import webview`
    prevents that crash without requiring admin rights or user intervention.
    """
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return
    scan_dirs = [
        PROJECT_ROOT / "pythonnet",
        PROJECT_ROOT / "clr_loader",
        PROJECT_ROOT / "webview",
    ]
    for folder in scan_dirs:
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            ads = f"{path}:Zone.Identifier"
            try:
                if os.path.exists(ads):
                    os.remove(ads)
            except OSError:
                pass


def _find_chromium_app_browser() -> str | None:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def _launch_browser_app_fallback(target_url: str, exc: Exception) -> None:
    """Fallback to Edge/Chrome standalone --app window if pywebview/.NET fails to initialize."""
    try:
        log_dir = WRITABLE_ROOT / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "webview_fallback.log").write_text(
            f"pywebview failed, fell back to browser app mode:\n{exc!r}\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    browser = _find_chromium_app_browser()
    if browser:
        profile_dir = WRITABLE_ROOT / "data" / "browser_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                browser,
                f"--app={target_url}",
                "--window-size=1360,860",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
            ]
        )
        proc.wait()
    else:
        webbrowser.open(target_url)
        # Keep local server alive until user closes the process
        while True:
            time.sleep(1.0)


def main() -> None:
    multiprocessing.freeze_support()
    _ensure_stdio_streams()
    _unblock_windows_motw()

    parser = argparse.ArgumentParser(description="Launch LaplacePilot Desktop App")
    parser.add_argument("--host", default="127.0.0.1", help="Local API host")
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Local API port (0 picks an available port automatically; defaults to 8765 in --dev)",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Connect pywebview window to Vite dev server (http://127.0.0.1:5173)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run only the FastAPI backend without opening a pywebview window",
    )
    args = parser.parse_args()

    # If a newer version finished downloading before last exit, replace files and relaunch
    # immediately before importing FastAPI/OpenCV/pywebview (avoids old UI flash & DLL locks).
    if not args.headless and not args.dev and apply_pending_startup_update(app_dir=WRITABLE_ROOT):
        return

    import uvicorn

    from backend.api.app import create_app

    port = args.port or (8765 if (args.dev or args.headless) else _find_free_port(args.host))
    fastapi_app = create_app()

    is_frozen = bool(getattr(sys, "frozen", False))
    uvicorn_log_cfg = None if is_frozen else uvicorn.config.LOGGING_CONFIG

    if args.headless:
        print(f"LaplacePilot API listening at http://{args.host}:{port}")
        uvicorn.run(
            fastapi_app,
            host=args.host,
            port=port,
            log_level="info",
            log_config=uvicorn_log_cfg,
        )
        return

    server_config = uvicorn.Config(
        fastapi_app,
        host=args.host,
        port=port,
        log_level="warning",
        log_config=uvicorn_log_cfg,
    )
    server = uvicorn.Server(server_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    health_url = f"http://{args.host}:{port}/api/health"
    if not _wait_for_server(health_url, timeout=10.0):
        raise RuntimeError(f"Backend server failed to start at {health_url}")

    target_url = "http://127.0.0.1:5173" if args.dev else f"http://{args.host}:{port}"
    icon_path = PROJECT_ROOT / "backend" / "assets" / "app_icon.ico"
    webview_storage = WRITABLE_ROOT / "data" / "webview_profile"
    try:
        try:
            import webview

            webview_storage.mkdir(parents=True, exist_ok=True)
            main_window = webview.create_window(
                title="LaplacePilot — FGO 现代化智能刷本终端",
                url=target_url,
                width=1360,
                height=860,
                min_size=(1080, 700),
                background_color="#0B1020",
            )
            fastapi_app.state.ctx.chaldea_browser.set_webview_enabled(True)
            if main_window is not None:
                main_window.events.closing += lambda: fastapi_app.state.ctx.chaldea_browser.shutdown()
            webview.start(
                gui="edgechromium",
                debug=args.dev,
                private_mode=False,
                storage_path=str(webview_storage),
                icon=str(icon_path) if icon_path.is_file() else None,
            )
        except Exception as exc:  # noqa: BLE001
            fastapi_app.state.ctx.chaldea_browser.set_webview_enabled(False)
            _launch_browser_app_fallback(target_url, exc)
    finally:
        fastapi_app.state.ctx.chaldea_browser.shutdown()
        server.should_exit = True
        thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
