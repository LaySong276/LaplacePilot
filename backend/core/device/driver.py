"""Unified DeviceDriver interface and primary ADB + DroidCast driver implementation."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from backend.config import ServerRegion
from backend.core.device.adb import AdbClient, AdbError
from backend.core.device.droidcast import DroidCastClient, DroidCastError
from backend.core.device.mapper import CoordinateMapper

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DeviceStats:
    connected: bool
    serial: str | None = None
    server: ServerRegion = "JP"
    capture_backend: str = "none"  # "droidcast" | "adb_screencap" | "none"
    width: int = 0
    height: int = 0
    last_capture_ms: float = 0.0
    error: str | None = None
    model: str | None = None
    degraded_reason: str | None = None


class DeviceDriver(Protocol):
    """Abstract device driver allowing future MuMu/LD IPC drivers without changing upper layers."""

    mapper: CoordinateMapper

    def connect(self) -> DeviceStats: ...

    def disconnect(self) -> None: ...

    def capture(self) -> np.ndarray: ...

    def tap(self, x: int, y: int) -> None: ...

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None: ...

    def check_game_alive(self) -> bool: ...

    def restart_game(self) -> None: ...

    def stats(self) -> DeviceStats: ...


class AdbDeviceDriver:
    """Universal Android device driver using DroidCast (fast) with ADB screencap fallback."""

    def __init__(
        self,
        serial: str,
        *,
        server: ServerRegion = "JP",
        adb_path: str | None = None,
        prefer_droidcast: bool = True,
        droidcast_retry_cooldown_sec: float = 30.0,
    ) -> None:
        self.serial = serial
        self.server = server
        self.prefer_droidcast = prefer_droidcast
        self.adb = AdbClient(adb_path)
        self.mapper = CoordinateMapper(server=server)
        self._droidcast: DroidCastClient | None = None
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._connected = False
        self._capture_backend = "none"
        self._last_capture_ms = 0.0
        self._last_error: str | None = None
        self._model: str | None = None
        self._last_frame: np.ndarray | None = None
        self._droidcast_retry_cooldown_sec = max(1.0, float(droidcast_retry_cooldown_sec))
        self._droidcast_next_retry_ts: float = 0.0
        self._droidcast_recovery_attempts: int = 0
        self._droidcast_degraded_reason: str | None = None

    def _detect_model(self) -> str | None:
        try:
            for dev in self.adb.list_devices():
                if dev.serial == self.serial and dev.model:
                    return dev.model
        except AdbError:
            pass
        try:
            raw = self.adb.shell(self.serial, "getprop ro.product.model", timeout=3.0).strip()
            if raw:
                return raw
        except AdbError:
            pass
        return None

    def connect(self) -> DeviceStats:
        with self._lock:
            self._last_error = None
            # If serial looks like host:port, ensure adb connect is invoked first
            if ":" in self.serial:
                try:
                    self.adb.connect(self.serial)
                except AdbError as exc:
                    logger.warning("adb connect %s returned warning: %s", self.serial, exc)

            # Try high-speed DroidCast first
            self._droidcast_degraded_reason = None
            self._droidcast_recovery_attempts = 0
            self._droidcast_next_retry_ts = 0.0
            if self.prefer_droidcast:
                try:
                    dc = DroidCastClient(self.adb, self.serial)
                    dc.start()
                    self._droidcast = dc
                    self._capture_backend = "droidcast"
                except (DroidCastError, AdbError) as exc:
                    logger.warning("DroidCast unavailable, falling back to adb screencap: %s", exc)
                    self._droidcast = None
                    self._capture_backend = "adb_screencap"
                    self._droidcast_degraded_reason = str(exc)
                    self._droidcast_recovery_attempts = 1
                    self._droidcast_next_retry_ts = (
                        time.monotonic() + self._droidcast_retry_cooldown_sec
                    )
            else:
                self._capture_backend = "adb_screencap"

            # Verify live screenshot and calibrate CoordinateMapper
            frame = self._capture_unlocked()
            h, w = frame.shape[:2]
            self.mapper.update_screen_size(w, h)
            self._model = self._detect_model()
            self._connected = True
            return self.stats()

    def disconnect(self) -> None:
        with self._lock:
            if self._droidcast is not None:
                self._droidcast.stop()
                self._droidcast = None
            self._connected = False
            self._capture_backend = "none"
            self._model = None
            self._droidcast_degraded_reason = None
            self._droidcast_recovery_attempts = 0
            self._droidcast_next_retry_ts = 0.0
            with self._frame_lock:
                self._last_frame = None

    def _try_start_droidcast_unlocked(self) -> tuple[bool, str | None]:
        """Attempt to (re-)start DroidCast while holding `self._lock`."""
        if ":" in self.serial:
            try:
                self.adb.connect(self.serial)
            except AdbError:
                pass
        dc = DroidCastClient(self.adb, self.serial)
        try:
            dc.start()
        except (DroidCastError, AdbError) as exc:
            return False, str(exc)
        self._droidcast = dc
        self._capture_backend = "droidcast"
        self._droidcast_degraded_reason = None
        self._droidcast_recovery_attempts = 0
        self._droidcast_next_retry_ts = 0.0
        return True, None

    def _schedule_droidcast_retry(self, reason: str) -> float:
        self._droidcast_recovery_attempts += 1
        backoff_mult = 2 ** min(self._droidcast_recovery_attempts - 1, 2)
        cooldown = min(120.0, self._droidcast_retry_cooldown_sec * backoff_mult)
        self._droidcast_next_retry_ts = time.monotonic() + cooldown
        self._droidcast_degraded_reason = reason
        return cooldown

    def _capture_unlocked(self) -> np.ndarray:
        t0 = time.perf_counter()
        frame: np.ndarray | None = None

        if self._droidcast is not None:
            try:
                frame = self._droidcast.capture()
            except DroidCastError as exc:
                logger.warning("DroidCast capture failed (%s), attempting auto-recovery...", exc)
                self._droidcast.stop()
                self._droidcast = None
                if self.prefer_droidcast:
                    ok, rec_err = self._try_start_droidcast_unlocked()
                    if ok and self._droidcast is not None:
                        try:
                            frame = self._droidcast.capture()
                            logger.info("DroidCast auto-recovered successfully")
                        except DroidCastError as retry_exc:
                            self._droidcast.stop()
                            self._droidcast = None
                            rec_err = str(retry_exc)
                    if frame is None:
                        cooldown = self._schedule_droidcast_retry(rec_err or str(exc))
                        logger.warning(
                            "DroidCast auto-recovery failed (%s), falling back to adb screencap "
                            "(next retry in %.0fs)",
                            rec_err or exc,
                            cooldown,
                        )
                        self._capture_backend = "adb_screencap"
                else:
                    self._capture_backend = "adb_screencap"
        elif (
            self.prefer_droidcast
            and self._capture_backend == "adb_screencap"
            and time.monotonic() >= self._droidcast_next_retry_ts
        ):
            ok, rec_err = self._try_start_droidcast_unlocked()
            if ok and self._droidcast is not None:
                try:
                    frame = self._droidcast.capture()
                    logger.info("DroidCast recovered after cooldown; switched back from adb screencap")
                except DroidCastError as retry_exc:
                    self._droidcast.stop()
                    self._droidcast = None
                    rec_err = str(retry_exc)
            if frame is None:
                cooldown = self._schedule_droidcast_retry(rec_err or "DroidCast reconnect failed")
                logger.debug(
                    "Periodic DroidCast recovery retry failed (%s), next retry in %.0fs",
                    rec_err,
                    cooldown,
                )
                self._capture_backend = "adb_screencap"

        if frame is None:
            raw_png = self.adb.exec_out_screencap(self.serial)
            buf = np.frombuffer(raw_png, dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise AdbError("Failed to decode PNG from `adb exec-out screencap -p`")
            self._capture_backend = "adb_screencap"

        # Normalize portrait-rotated frame if device reports upright while game is landscape
        h, w = frame.shape[:2]
        if h > w:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            h, w = frame.shape[:2]

        if (w, h) != (self.mapper.metrics.width, self.mapper.metrics.height):
            self.mapper.update_screen_size(w, h)

        self._last_capture_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        with self._frame_lock:
            self._last_frame = frame
        return frame

    def capture(self) -> np.ndarray:
        with self._lock:
            return self._capture_unlocked()

    def last_frame(self) -> np.ndarray | None:
        with self._frame_lock:
            return None if self._last_frame is None else self._last_frame.copy()

    def tap(self, x: int, y: int) -> None:
        with self._lock:
            self.adb.shell(self.serial, f"input tap {int(x)} {int(y)}", timeout=8.0)

    def tap_named(self, name: str, index: int | None = None) -> tuple[int, int]:
        x, y = self.mapper.get_point(name, index)
        self.tap(x, y)
        return (x, y)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 350) -> None:
        with self._lock:
            self.adb.shell(
                self.serial,
                f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)}",
                timeout=10.0,
            )

    def check_game_alive(self) -> bool:
        top = self.adb.get_top_activity(self.serial)
        if not top:
            return False
        return self.mapper.package_name in top or "fatego" in top.lower() or "fategrandorder" in top.lower()

    def restart_game(self) -> None:
        self.adb.force_stop(self.serial, self.mapper.package_name)
        time.sleep(1.0)
        self.adb.start_activity(self.serial, self.mapper.package_name, self.mapper.activity_name)

    def stats(self) -> DeviceStats:
        return DeviceStats(
            connected=self._connected,
            serial=self.serial,
            server=self.server,
            capture_backend=self._capture_backend,
            width=self.mapper.metrics.width if self._connected else 0,
            height=self.mapper.metrics.height if self._connected else 0,
            last_capture_ms=self._last_capture_ms,
            error=self._last_error,
            model=self._model,
            degraded_reason=self._droidcast_degraded_reason,
        )
