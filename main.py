"""Desktop launcher for LaplacePilot: embeds FastAPI + pywebview (Edge WebView2)."""

from __future__ import annotations

import argparse
import io
import multiprocessing
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import uvicorn

from backend.api.app import create_app
from backend.config import PROJECT_ROOT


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


def main() -> None:
    multiprocessing.freeze_support()
    _ensure_stdio_streams()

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

    import webview

    target_url = "http://127.0.0.1:5173" if args.dev else f"http://{args.host}:{port}"
    webview.create_window(
        title="LaplacePilot — FGO 现代化智能刷本终端",
        url=target_url,
        width=1360,
        height=860,
        min_size=(1080, 700),
        background_color="#0B1020",
    )
    icon_path = PROJECT_ROOT / "backend" / "assets" / "app_icon.ico"
    try:
        webview.start(
            gui="edgechromium",
            debug=args.dev,
            icon=str(icon_path) if icon_path.is_file() else None,
        )
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
