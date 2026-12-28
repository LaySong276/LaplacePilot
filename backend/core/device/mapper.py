"""Non-16:9 resolution scaling and UI anchor-aware coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from backend.config import PROJECT_ROOT, ServerRegion

Rect = tuple[int, int, int, int]  # (x1, y1, x2, y2)

# Horizontal anchor shifts on ultra-wide (> 16:9) displays in 1920x1080 virtual units.
# Derived from FGO's real safe-area layout anchor groups.
ULTRAWIDE_LEFT_ANCHORS = frozenset({"skill", "enemy", "assistHead", "masterFace", "narrow"})
ULTRAWIDE_RIGHT_ANCHORS = frozenset(
    {"attack", "master", "phase", "slideBar", "start", "lzDecide", "connecting", "classIcon", "top_right"}
)


@dataclass(slots=True)
class ScreenMetrics:
    width: int
    height: int
    scale: float
    dx: float  # letterbox/pillarbox horizontal margin in actual pixels
    dy: float  # letterbox/pillarbox vertical margin in actual pixels
    extra_wide_px: float  # half-width beyond 16:9 in 1920x1080 virtual units


class CoordinateMapper:
    """Maps 1920x1080 reference points & ROIs onto arbitrary device resolutions."""

    def __init__(
        self,
        server: ServerRegion = "JP",
        *,
        screen_size: tuple[int, int] = (1920, 1080),
        layouts_dir: Path | None = None,
    ) -> None:
        self.server = server
        self._layouts_dir = layouts_dir or (PROJECT_ROOT / "backend" / "layouts")
        self.layout: dict[str, Any] = self._load_layout(server)
        base_res = self.layout.get("base_resolution", [1920, 1080])
        self.base_w = int(base_res[0])
        self.base_h = int(base_res[1])
        self.metrics = self._compute_metrics(screen_size[0], screen_size[1])

    def _load_layout(self, server: ServerRegion) -> dict[str, Any]:
        path = self._layouts_dir / f"{server.lower()}.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Layout specification not found: {path}")
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def update_screen_size(self, width: int, height: int) -> ScreenMetrics:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid screen dimensions: {width}x{height}")
        self.metrics = self._compute_metrics(width, height)
        return self.metrics

    def _compute_metrics(self, width: int, height: int) -> ScreenMetrics:
        base_ratio = self.base_w / self.base_h  # 16:9 = 1.7777...
        actual_ratio = width / height

        if actual_ratio >= base_ratio:
            # 16:9 or ultra-wide (e.g., 21:9, 19.5:9): height drives scale
            scale = height / self.base_h
            dx = (width - self.base_w * scale) / 2.0
            dy = 0.0
            # Virtual pixels beyond 1920 width on each side, capped at FGO's max safe-area shift
            extra_wide = min((width / scale - self.base_w) / 2.0, 180.0)
        else:
            # Narrower than 16:9 (e.g., 16:10, 4:3 tablet): width drives scale, top/bottom bars
            scale = width / self.base_w
            dx = 0.0
            dy = (height - self.base_h * scale) / 2.0
            extra_wide = 0.0

        return ScreenMetrics(
            width=width,
            height=height,
            scale=scale,
            dx=dx,
            dy=dy,
            extra_wide_px=extra_wide,
        )

    def _anchor_shift_virtual(self, anchor: str | None) -> tuple[float, float]:
        if not anchor or self.metrics.extra_wide_px <= 0.5:
            return (0.0, 0.0)
        # FGO shifts edge-anchored HUD widgets outward on ultra-wide screens (up to ~65-90% of margin)
        if anchor in ULTRAWIDE_LEFT_ANCHORS:
            return (-self.metrics.extra_wide_px * 0.5, 0.0)
        if anchor in ULTRAWIDE_RIGHT_ANCHORS:
            return (self.metrics.extra_wide_px * 0.5, 0.0)
        return (0.0, 0.0)

    def map_point(
        self,
        pos: tuple[float, float] | list[float],
        anchor: str | None = None,
    ) -> tuple[int, int]:
        ax, ay = self._anchor_shift_virtual(anchor)
        x = round((pos[0] + ax) * self.metrics.scale + self.metrics.dx)
        y = round((pos[1] + ay) * self.metrics.scale + self.metrics.dy)
        x = max(0, min(self.metrics.width - 1, x))
        y = max(0, min(self.metrics.height - 1, y))
        return (x, y)

    def map_rect(
        self,
        rect: tuple[float, float, float, float] | list[float],
        anchor: str | None = None,
    ) -> Rect:
        x1, y1 = self.map_point((rect[0], rect[1]), anchor)
        x2, y2 = self.map_point((rect[2], rect[3]), anchor)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def get_point(self, name: str, index: int | None = None) -> tuple[int, int]:
        entry = self.layout["points"][name]
        if index is not None:
            entry = entry[index]
        return self.map_point(entry["pos"], entry.get("anchor"))

    def get_group_point(self, group_name: str, key: str) -> tuple[int, int] | None:
        """Resolve a keyed point entry inside a dict point group (e.g. `box_filter_classes`)."""
        group = self.layout.get("points", {}).get(group_name)
        if not isinstance(group, dict):
            return None
        entry = group.get(str(key))
        if not isinstance(entry, dict) or "pos" not in entry:
            return None
        return self.map_point(entry["pos"], entry.get("anchor"))

    def get_roi(self, name: str, index: int | None = None) -> Rect:
        entry = self.layout["rois"][name]
        if index is not None:
            entry = entry[index]
        return self.map_rect(entry["rect"], entry.get("anchor"))

    @property
    def package_name(self) -> str:
        return str(self.layout.get("package", "com.aniplex.fategrandorder"))

    @property
    def activity_name(self) -> str:
        return str(self.layout.get("activity", "jp.delightworks.Fgo.player.AndroidPlugin"))
