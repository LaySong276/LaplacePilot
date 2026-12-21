"""Device abstraction layer: ADB discovery, DroidCast fast screencap, and CoordinateMapper."""

from backend.core.device.adb import AdbClient, AdbDeviceInfo, AdbError, resolve_adb_path
from backend.core.device.driver import AdbDeviceDriver, DeviceDriver, DeviceStats
from backend.core.device.droidcast import DroidCastClient, DroidCastError
from backend.core.device.mapper import CoordinateMapper, Rect, ScreenMetrics

__all__ = [
    "AdbClient",
    "AdbDeviceDriver",
    "AdbDeviceInfo",
    "AdbError",
    "CoordinateMapper",
    "DeviceDriver",
    "DeviceStats",
    "DroidCastClient",
    "DroidCastError",
    "Rect",
    "ScreenMetrics",
    "resolve_adb_path",
]
