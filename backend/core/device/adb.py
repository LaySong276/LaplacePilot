"""Lightweight universal ADB wrapper with automatic binary discovery."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from backend.config import PROJECT_ROOT


class AdbError(RuntimeError):
    """Raised when an ADB command fails or adb.exe cannot be located."""


@dataclass(slots=True)
class AdbDeviceInfo:
    serial: str
    state: str
    model: str | None = None
    product: str | None = None


BUNDLED_ADB_PATH = PROJECT_ROOT / "backend" / "assets" / "adb" / (
    "adb.exe" if os.name == "nt" else "adb"
)

COMMON_ADB_CANDIDATES = [
    BUNDLED_ADB_PATH,
    Path(r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe"),
    Path(r"C:\Program Files\Netease\MuMu Player 12\shell\adb.exe"),
    Path(r"D:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe"),
    Path(r"C:\leidian\LDPlayer9\adb.exe"),
    Path(r"D:\leidian\LDPlayer9\adb.exe"),
    Path(r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"),
]

COMMON_EMULATOR_PORTS = [
    "127.0.0.1:7555",   # MuMu 6 / 12
    "127.0.0.1:16384",  # MuMu 12 default multi-instance 0
    "127.0.0.1:5555",   # LDPlayer / BlueStacks
    "127.0.0.1:62001",  # Nox
    "127.0.0.1:21503",  # MEmu
]


def resolve_adb_path(configured_path: str | None = None) -> str:
    """Locate an executable `adb` binary from user setting, PATH, or common emulator installs."""
    if configured_path:
        p = Path(configured_path)
        if p.is_file():
            return str(p)
        raise AdbError(f"Configured ADB path does not exist: {configured_path}")

    if BUNDLED_ADB_PATH.is_file():
        return str(BUNDLED_ADB_PATH)

    in_path = shutil.which("adb")
    if in_path:
        return in_path

    android_home = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    if android_home:
        sdk_adb = Path(android_home) / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
        if sdk_adb.is_file():
            return str(sdk_adb)

    for candidate in COMMON_ADB_CANDIDATES:
        if candidate.is_file():
            return str(candidate)

    raise AdbError(
        "未找到 adb.exe。请将 Android platform-tools 加入 PATH，或在设置中指定模拟器/ADB 路径。"
    )


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class AdbClient:
    """Thin subprocess wrapper around `adb`."""

    def __init__(self, adb_path: str | None = None) -> None:
        self.adb_path = resolve_adb_path(adb_path)

    def run(
        self,
        args: list[str],
        *,
        serial: str | None = None,
        timeout: float = 15.0,
        binary: bool = False,
    ) -> bytes | str:
        cmd = [self.adb_path]
        if serial:
            cmd.extend(["-s", serial])
        cmd.extend(args)

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout,
                creationflags=_creation_flags(),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AdbError(f"ADB command timed out ({timeout}s): {' '.join(cmd)}") from exc
        except OSError as exc:
            raise AdbError(f"Failed to execute ADB: {exc}") from exc

        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            out_msg = proc.stdout.decode("utf-8", errors="replace").strip()
            raise AdbError(err_msg or out_msg or f"ADB exited with code {proc.returncode}")

        return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")

    def list_devices(self) -> list[AdbDeviceInfo]:
        out = str(self.run(["devices", "-l"], timeout=10.0))
        devices: list[AdbDeviceInfo] = []
        for line in out.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            serial, state = parts[0], parts[1]
            model: str | None = None
            product: str | None = None
            for token in parts[2:]:
                if token.startswith("model:"):
                    model = token.split(":", 1)[1]
                elif token.startswith("product:"):
                    product = token.split(":", 1)[1]
            devices.append(AdbDeviceInfo(serial=serial, state=state, model=model, product=product))
        return devices

    def connect(self, address: str) -> str:
        return str(self.run(["connect", address], timeout=8.0)).strip()

    def disconnect(self, address: str) -> str:
        return str(self.run(["disconnect", address], timeout=8.0)).strip()

    def probe_common_emulators(self) -> list[AdbDeviceInfo]:
        """Try connecting common local emulator ports silently, then return `adb devices`."""
        for addr in COMMON_EMULATOR_PORTS:
            try:
                self.run(["connect", addr], timeout=1.5)
            except AdbError:
                continue
        return self.list_devices()

    def shell(self, serial: str, command: str, *, timeout: float = 15.0) -> str:
        return str(self.run(["shell", command], serial=serial, timeout=timeout))

    def exec_out_screencap(self, serial: str, *, timeout: float = 10.0) -> bytes:
        data = self.run(["exec-out", "screencap", "-p"], serial=serial, timeout=timeout, binary=True)
        assert isinstance(data, bytes)
        return data

    def install_apk(self, serial: str, apk_path: Path, *, timeout: float = 60.0) -> str:
        return str(self.run(["install", "-r", str(apk_path)], serial=serial, timeout=timeout))

    def forward(self, serial: str, local_port: int, remote_port: int) -> None:
        self.run(["forward", f"tcp:{local_port}", f"tcp:{remote_port}"], serial=serial)

    def remove_forward(self, serial: str, local_port: int) -> None:
        try:
            self.run(["forward", "--remove", f"tcp:{local_port}"], serial=serial, timeout=5.0)
        except AdbError:
            pass

    def get_top_activity(self, serial: str) -> str | None:
        out = self.shell(serial, "dumpsys activity top", timeout=8.0)
        matches = re.findall(r"ACTIVITY\s+([A-Za-z0-9_.$]+)/([A-Za-z0-9_.$]+)", out)
        if not matches:
            return None
        pkg, act = matches[-1]
        return f"{pkg}/{act}"

    def start_activity(self, serial: str, package: str, activity: str) -> None:
        self.shell(serial, f"am start -n {package}/{activity}", timeout=10.0)

    def force_stop(self, serial: str, package: str) -> None:
        self.shell(serial, f"am force-stop {package}", timeout=10.0)
