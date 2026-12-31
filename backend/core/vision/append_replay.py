"""Experimental JP 3840x2160 replay only. No navigation or live runner integration.

Only ten and visually locked icons have been observed. Other levels remain unknown.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np

from backend.core.device.mapper import CoordinateMapper
from backend.core.vision.ocr import LocalOcrEngine

Page = Literal["active", "append", "unknown"]
Levels = list[int | None]


def _party_levels(strip: np.ndarray) -> Levels:
    """Require five explicit tokens and four slashes. Missing text is never a dash."""
    white = (strip.min(axis=2) > 215).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    tokens = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if 12 <= y <= 16 and 18 <= w <= 22 and 33 <= h <= 37 and 155 <= area <= 220:
            tokens.append((x, "/"))
        elif 26 <= y <= 30 and 21 <= w <= 26 and 6 <= h <= 9 and 135 <= area <= 200:
            tokens.append((x, "-"))
        elif 8 <= y <= 12 and 16 <= w <= 21 and 42 <= h <= 46 and 350 <= area <= 450:
            tokens.append((x, "1"))
        elif 7 <= y <= 11 and 29 <= w <= 34 and 42 <= h <= 46 and 650 <= area <= 760:
            glyph = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
            contours, _ = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 2 and cv2.contourArea(contours[1]) > 240:
                tokens.append((x, "0"))
    fields = "".join(token for _, token in sorted(tokens)).split("/")
    if len(fields) != 5:
        return [None] * 5
    return [{"-": 0, "10": 10}.get(value) for value in fields]


def _color_anchor(
    strip: np.ndarray, low: tuple[int, int, int], high: tuple[int, int, int], min_width: int
) -> int | None:
    mask = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), low, high)
    ys = np.flatnonzero((mask > 0).sum(axis=1) > min_width)
    if not 32 <= len(ys) <= 52 or ys[-1] - ys[0] > 54:
        return None
    return round(float(ys.mean())) - strip.shape[0] // 2


def _text(strip: np.ndarray, threshold: float = 0.85) -> str:
    text, score = LocalOcrEngine.read_line(strip, "JP")
    if score < threshold:
        return ""
    return unicodedata.normalize("NFKC", text).replace(" ", "").upper()


def _dim_icon(icon: np.ndarray) -> bool:
    # Dimmed gold artwork still has contrast. Reject blank, clipped and black masks.
    return bool(74 <= icon.max() <= 92 and icon.std() >= 14 and icon.min() > 0)


def _support_level(icon: np.ndarray) -> int | None:
    # Require the dimmed frame on both edges, not just a dark interior.
    if (
        _dim_icon(icon[4:96, 6:94])
        and 46 <= icon[:2, 10:90].mean() <= 55
        and 46 <= icon[-3:-1, 10:90].mean() <= 55
    ):
        return 0
    # Isolate the two white glyphs from bright icon art before OCR.
    white = (icon[40:102, :78].min(axis=2) > 190).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    digits = [
        i
        for i, (x, y, w, h, _) in enumerate(stats)
        if 6 <= x <= 46 and 9 <= y <= 18 and 12 <= w <= 32 and 33 <= h <= 43
    ]
    if len(digits) != 2:
        return None
    mask = np.isin(labels, digits).astype(np.uint8)
    strip = cv2.cvtColor(255 - mask * 255, cv2.COLOR_GRAY2BGR)
    return 10 if _text(strip, 0.95) == "10" else None


def _own_level(frame: np.ndarray, y: int, icon_x: tuple[int, int], title: np.ndarray) -> int | None:
    left, right = icon_x
    icon = frame[y : y + 236, left:right]
    if _dim_icon(icon):
        condition = title[98:190, :360]
        return 0 if _text(condition).startswith("解放条件") else None
    # Read the title only. Descriptions also mention levels unrelated to the current level.
    title = title[:100]
    bright = (title.min(axis=2) > 170).astype(np.uint8)
    x, _, width, _ = cv2.boundingRect(bright)
    if not width:
        return None
    text = _text(title[:, : x + width + 44])
    return 10 if re.search(r"LV\.10$", text) else None


class JpAppendReplay:
    """Fixed viewports at 2x the layout baseline. Reject other formats and scroll positions."""

    def __init__(self) -> None:
        self.layout = CoordinateMapper("JP").layout["append_replay"]

    def _range(self, key: str) -> tuple[int, int]:
        left, right = self.layout[key]
        return 2 * left, 2 * right

    def party(self, frame: np.ndarray) -> tuple[Page, list[Levels]]:
        """Classify a complete six-member strip. Reject fades and mixed indicators."""
        unknown: list[Levels] = [[None] * 5 for _ in range(6)]
        if frame.shape != (2160, 3840, 3):
            return "unknown", unknown
        top, bottom = self._range("party_strip_y")
        centers = [x * 2 for x in self.layout["party_icon_x"]]
        cyan, gold = [], []
        for x in centers:
            icon = frame[top - 11 : bottom + 2, x - 37 : x + 37]
            hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
            cyan.append(cv2.countNonZero(cv2.inRange(hsv, (83, 155, 210), (102, 255, 255))))
            gold.append(cv2.countNonZero(cv2.inRange(hsv, (15, 125, 210), (40, 255, 255))))
        if min(gold) >= 100 and max(cyan) < 30:
            return "active", unknown
        if min(cyan) < 300 or max(gold) > 30:
            return "unknown", unknown
        return "append", [_party_levels(frame[top:bottom, x + 36 : x + 500]) for x in centers]

    def party_consensus(self, frames: Iterable[np.ndarray]) -> list[Levels]:
        """Use only on a bounded sequence from one unchanged party."""
        samples = []
        for frame in frames:
            page, levels = self.party(frame)
            if page == "append":
                samples.append(levels)
        result: list[Levels] = [[None] * 5 for _ in range(6)]
        for member in range(6):
            for slot in range(5):
                values = [sample[member][slot] for sample in samples]
                if len(values) >= 2 and len(set(values)) == 1:
                    result[member][slot] = values[0]
        return result

    def support(self, frame: np.ndarray) -> list[tuple[Page, Levels]]:
        rows: list[tuple[Page, Levels]] = []
        left, right = self._range("support_title_x")
        for anchor in self.layout["support_header_y"]:
            y = anchor * 2
            if frame.shape != (2160, 3840, 3):
                rows.append(("unknown", [None] * 5))
                continue
            offset = _color_anchor(
                frame[y - 50 : y + 50, left:right], (80, 130, 160), (105, 255, 255), 45
            )
            y += offset or 0
            header = _text(frame[y - 46 : y + 38, left:right])
            if header != "アペンドスキル":
                rows.append(("active" if header == "固有スキル" else "unknown", [None] * 5))
                continue
            if offset is None:
                rows.append(("unknown", [None] * 5))
                continue
            levels = [
                _support_level(frame[y + 50 : y + 152, x * 2 : x * 2 + 100])
                for x in self.layout["support_icon_x"]
            ]
            rows.append(("append", levels))
        return rows

    def own(self, first: np.ndarray, second: np.ndarray) -> Levels:
        unknown: Levels = [None] * 5
        if first.shape != (2160, 3840, 3) or first.shape != second.shape:
            return unknown
        x1, y1, x2, y2 = (2 * v for v in self.layout["own_header"])
        if _text(first[y1:y2, x1:x2]) != "アペンドスキル":
            return unknown
        left, right = self._range("own_title_x")
        index_left, index_right = self._range("own_index_x")
        label_left, label_right = self._range("own_label_x")
        aligned: list[list[int]] = []
        for frame, anchors in zip((first, second), self.layout["own_row_y"], strict=True):
            rows = []
            for anchor in anchors:
                y = anchor * 2
                shift = _color_anchor(
                    frame[y - 80 : y + 80, label_left:label_right],
                    (35, 45, 100),
                    (90, 255, 255),
                    15,
                )
                if shift is None:
                    return unknown
                rows.append(y + shift)
            aligned.append(rows)
        top, bottom = aligned
        # The same AS3 title must be present on both screens, allowing small Y drift.
        a, b = top[-1], bottom[0]
        overlap = cv2.matchTemplate(
            second[b - 76 : b + 66, left:right],
            first[a - 56 : a + 44, left:right],
            cv2.TM_CCOEFF_NORMED,
        )
        if float(overlap.max()) < 0.95:
            return unknown
        values: Levels = []
        for start, rows, frame in ((1, top, first), (3, bottom, second)):
            for index, y in enumerate(rows, start):
                label = frame[y - 38 : y + 38, index_left:index_right]
                if _text(label, 0.65) != str(index):
                    return unknown
                title = frame[y - 56 : y + 134, left:right]
                level = _own_level(frame, y, self._range("own_icon_x"), title)
                if index == 3 and len(values) == 3:
                    if values[-1] != level:
                        return unknown
                    continue
                values.append(level)
        return values
