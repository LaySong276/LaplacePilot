"""High-speed HTTP screenshot bridge via DroidCast over ADB port forwarding."""

from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path

import cv2
import httpx
import numpy as np

from backend.config import PROJECT_ROOT
from backend.core.device.adb import AdbClient, AdbError, _creation_flags


class DroidCastError(RuntimeError):
    """Raised when DroidCast cannot start or capture a frame."""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class DroidCastClient:
    """Manages the DroidCast Android process and pulls fast frames over localhost HTTP."""

    PACKAGE_NAME = "com.rayworks.droidcast"
    MAIN_CLASS = "com.rayworks.droidcast.Main"

    def __init__(
        self,
        adb: AdbClient,
        serial: str,
        *,
        apk_path: Path | None = None,
    ) -> None:
        self.adb = adb
        self.serial = serial
        self.apk_path = apk_path or (
            PROJECT_ROOT / "backend" / "assets" / "apks" / "DroidCast-debug-1.2.1.apk"
        )
        self.local_port: int | None = None
        self.remote_port: int = 53516
        self._proc: subprocess.Popen[bytes] | None = None
        self._http: httpx.Client | None = None

    def _get_classpath(self) -> str | None:
        try:
            out = self.adb.shell(self.serial, f"pm path {self.PACKAGE_NAME}", timeout=8.0)
        except AdbError:
            return None
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("package:") and line.endswith(".apk"):
                return line.removeprefix("package:").strip()
        return None

    def _ensure_installed(self) -> str:
        cp = self._get_classpath()
        if cp:
            return cp
        if not self.apk_path.is_file():
            raise DroidCastError(f"DroidCast APK missing at {self.apk_path}")
        self.adb.install_apk(self.serial, self.apk_path)
        cp = self._get_classpath()
        if not cp:
            raise DroidCastError("Installed DroidCast APK but could not resolve CLASSPATH")
        return cp

    def start(self) -> None:
        self.stop()
        classpath = self._ensure_installed()
        self.local_port = _find_free_port()
        self.adb.forward(self.serial, self.local_port, self.remote_port)

        cmd = [
            self.adb.adb_path,
            "-s",
            self.serial,
            "shell",
            f"CLASSPATH={classpath} app_process / {self.MAIN_CLASS} --port={self.remote_port}",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_creation_flags(),
        )
        self._http = httpx.Client(timeout=httpx.Timeout(5.0), trust_env=False)

        # Wait briefly for DroidCast HTTP server to become ready
        deadline = time.monotonic() + 5.0
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                _ = self.capture()
                return
            except (DroidCastError, OSError) as exc:
                last_err = exc
                time.sleep(0.25)

        self.stop()
        raise DroidCastError(f"DroidCast failed to respond in time: {last_err}")

    def capture(self) -> np.ndarray:
        if self.local_port is None or self._http is None:
            raise DroidCastError("DroidCast is not started")
        url = f"http://127.0.0.1:{self.local_port}/screenshot"
        try:
            resp = self._http.get(url)
            resp.raise_for_status()
            buf = np.frombuffer(resp.content, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                raise DroidCastError("Decoded empty image from DroidCast")
            return img
        except httpx.HTTPError as exc:
            raise DroidCastError(f"DroidCast HTTP capture error: {exc}") from exc

    def stop(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except (subprocess.SubprocessError, OSError):
                self._proc.kill()
            self._proc = None
        if self.local_port is not None:
            self.adb.remove_forward(self.serial, self.local_port)
            self.local_port = None
