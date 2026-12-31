"""Multi-resolution live visual detector for FGO Append Skills (被动1~被动5).

Supports:
1. Detecting whether the Assist List currently displays Active Skills (`固有スキル`/`保有技能`)
   or Append Skills (`アペンドスキル`/`附加技能`).
2. Reading all 5 Append Skill slots (`被动1..被动5`) on any Assist List row (normal or Grand,
   scrolled or unscrolled, 720p..4K) to determine confirmed Lv.10 vs confirmed <10 (locked or
   Lv.1..9) vs unreadable.
3. Reading all 5 Append Skill slots across all 6 slots on the Team Confirmation screen when
   the skill bar cycles to the cyan Append Skills strip.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from backend.config import PROJECT_ROOT
from backend.core.device.mapper import CoordinateMapper
from backend.core.vision.matcher import crop_roi, load_image, match_template
from backend.core.vision.ocr import LocalOcrEngine

SkillViewMode = Literal["active", "append", "unknown"]

# Virtual 1920x1080 left-edge X positions of the 5 Append Skill icons on an Assist List row
ASSIST_APPEND_ICON_XS: tuple[int, ...] = (1246, 1302, 1358, 1414, 1470)
# Virtual 1920x1080 center X positions of the 6 Team Confirmation skill-cycle icons
TEAM_CYCLE_ICON_XS: tuple[int, ...] = (82, 382, 682, 1004, 1304, 1604)

_APPEND_HEADER_TOKENS = ("アペンド", "附加技能", "附加")
_ACTIVE_HEADER_TOKENS = ("固有スキル", "固有", "保有技能", "保有")


def _find_assist_skill_headers(
    frame: np.ndarray,
    mapper: CoordinateMapper,
    y_min: int | None = None,
    y_max: int | None = None,
) -> list[tuple[Literal["active", "append"], int]]:
    """Locate visible Active/Append skill section header centers inside the Assist List."""
    fh, fw = frame.shape[:2]
    scale = mapper.metrics.scale
    dx = mapper.metrics.dx
    if scale <= 0 or fh < 540:
        return []

    vx1 = max(0, round(1270 * scale + dx))
    vx2 = min(fw, round(1425 * scale + dx))
    vy1 = max(round(240 * scale), y_min if y_min is not None else round(240 * scale))
    vy2 = min(fh, y_max if y_max is not None else round(1025 * scale))
    if vx2 <= vx1 + 12 or vy2 <= vy1 + 12:
        return []

    strip = frame[vy1:vy2, vx1:vx2]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    cyan = (
        (hsv[:, :, 0] >= 80)
        & (hsv[:, :, 0] <= 108)
        & (hsv[:, :, 1] >= 120)
        & (hsv[:, :, 2] >= 150)
    )
    gold = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 85)
        & (hsv[:, :, 2] >= 105)
    )

    ocr_x1 = max(0, round(1265 * scale + dx))
    ocr_x2 = min(fw, round(1438 * scale + dx))
    ocr_server = "CN" if mapper.server == "CN" else "JP"

    found: list[tuple[Literal["active", "append"], int]] = []
    for kind, mask, min_w in (("append", cyan, 38 * scale), ("active", gold, 30 * scale)):
        active_rows = mask.sum(axis=1) >= min_w
        bounds = np.flatnonzero(np.diff(np.r_[False, active_rows, False])).reshape(-1, 2)
        for top, bot in bounds:
            if not (10 * scale <= (bot - top) <= 36 * scale):
                continue
            hy = vy1 + int((top + bot) // 2)
            crop = frame[
                max(0, round(hy - 18 * scale)) : min(fh, round(hy + 18 * scale)),
                ocr_x1:ocr_x2,
            ]
            if crop.size == 0:
                continue
            text, score = LocalOcrEngine.read_line(crop, ocr_server)
            norm = unicodedata.normalize("NFKC", text).replace(" ", "")
            if score < 0.72:
                continue
            if kind == "append" and any(tok in norm for tok in _APPEND_HEADER_TOKENS):
                found.append(("append", hy))
            elif kind == "active" and any(tok in norm for tok in _ACTIVE_HEADER_TOKENS):
                found.append(("active", hy))

    found.sort(key=lambda item: item[1])
    return found


def detect_assist_skill_mode(frame: np.ndarray, mapper: CoordinateMapper) -> SkillViewMode:
    """Return whether visible Assist List rows are currently in `active` or `append` skill view."""
    headers = _find_assist_skill_headers(frame, mapper)
    if not headers:
        return "unknown"
    kinds = {k for k, _ in headers}
    if kinds == {"append"}:
        return "append"
    if kinds == {"active"}:
        return "active"
    return "unknown"


def read_assist_row_append_levels(
    frame: np.ndarray,
    mapper: CoordinateMapper,
    row_y1: int,
    row_y2: int,
    *,
    shared_dir: Path | None = None,
) -> list[int | None]:
    """Read all 5 Append Skill slots (`被动1..被动5`) for a single Assist List row.

    Returns a 5-element list where each slot is:
    - `10`: confirmed unlocked and Lv.10 (matched `10.png` badge)
    - `0`: confirmed locked (dimmed icon, no `10` badge)
    - `1`: confirmed unlocked but `< 10` (bright icon, no `10` badge)
    - `None`: header missing (not in Append view), slot clipped, or ambiguous score
    """
    unknown: list[int | None] = [None] * 5
    fh, fw = frame.shape[:2]
    scale = mapper.metrics.scale
    dx = mapper.metrics.dx
    if scale <= 0 or fh < 540:
        return unknown

    tpl_dir = shared_dir or (PROJECT_ROOT / "backend" / "assets" / "ui" / "shared")
    tpl_10 = load_image(tpl_dir / "10.png")
    if tpl_10 is None:
        return unknown

    headers = _find_assist_skill_headers(
        frame,
        mapper,
        y_min=max(round(240 * scale), row_y1 - round(20 * scale)),
        y_max=min(fh, row_y2 + round(20 * scale)),
    )
    append_ys = [hy for kind, hy in headers if kind == "append"]
    if not append_ys:
        return unknown

    row_mid = (row_y1 + row_y2) // 2
    hy = min(append_ys, key=lambda y: abs(y - row_mid))

    ry1 = round(hy + 22 * scale)
    ry2 = round(hy + 78 * scale)
    if ry1 < round(240 * scale) or ry2 > min(fh, round(1050 * scale)):
        return unknown

    levels: list[int | None] = []
    for vx in ASSIST_APPEND_ICON_XS:
        rx1 = round(vx * scale + dx)
        rx2 = round((vx + 50) * scale + dx)
        if rx1 < 0 or rx2 > fw or rx2 <= rx1 + 8:
            levels.append(None)
            continue
        icon = crop_roi(frame, (rx1, ry1, rx2, ry2))
        if icon.size == 0:
            levels.append(None)
            continue

        best_10 = 0.0
        for mul in (0.88, 0.92, 0.96, 1.0):
            probe = match_template(icon, tpl_10, threshold=0.0, scale=scale * mul)
            if probe is not None and probe[0] > best_10:
                best_10 = probe[0]

        if best_10 >= 0.68:
            levels.append(10)
            continue
        if best_10 >= 0.58:
            # Ambiguous zone: avoid false negative or false positive
            levels.append(None)
            continue

        # Inspect interior pixels (excluding outer border) to distinguish locked vs Lv.1..9
        ih, iw = icon.shape[:2]
        pad_y, pad_x = max(2, ih // 6), max(2, iw // 6)
        core = icon[pad_y : ih - pad_y, pad_x : iw - pad_x]
        if core.size == 0:
            levels.append(None)
            continue
        core_max = int(core.max())
        core_std = float(core.std())
        if core_max < 45 or core_std < 6.0:
            # Occluded / blank / black mask -> do not guess
            levels.append(None)
        elif core_max <= 108:
            # Dimmed locked append skill icon
            levels.append(0)
        else:
            # Bright unlocked icon without a "10" badge -> confirmed Lv.1..9 (< 10)
            levels.append(1)

    return levels


def _parse_team_append_strip(strip: np.ndarray) -> list[int | None]:
    """Parse one member's cyan Append Skills strip (`-/10/-/-/10`, `10/10/10/10/-`, etc.)."""
    if strip.size == 0 or strip.shape[0] < 8 or strip.shape[1] < 40:
        return [None] * 5

    norm = cv2.resize(strip, (464, 62), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 45)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)

    tokens: list[tuple[int, str]] = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if y < 3 or y + h > 59:
            continue
        if 10 <= y <= 20 and 14 <= w <= 26 and 28 <= h <= 42 and 110 <= area <= 260:
            glyph = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
            tr_bl = int(glyph[: h // 2, w // 2 :].sum() + glyph[h // 2 :, : w // 2].sum())
            tl_br = int(glyph[: h // 2, : w // 2].sum() + glyph[h // 2 :, w // 2 :].sum())
            if tr_bl > tl_br * 1.4:
                tokens.append((x, "/"))
                continue
        if 22 <= y <= 34 and 16 <= w <= 30 and 4 <= h <= 12 and 80 <= area <= 240:
            tokens.append((x, "-"))
        elif 5 <= y <= 16 and 11 <= w <= 24 and 36 <= h <= 50 and 240 <= area <= 520:
            tokens.append((x, "1"))
        elif 4 <= y <= 16 and 24 <= w <= 38 and 36 <= h <= 50 and 500 <= area <= 900:
            glyph = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
            contours, _ = cv2.findContours(glyph, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) >= 2 and max(cv2.contourArea(c) for c in contours[1:]) > 150:
                tokens.append((x, "0"))
            else:
                tokens.append((x, "D"))
        elif 4 <= y <= 16 and 14 <= w <= 36 and 34 <= h <= 50 and area >= 220:
            tokens.append((x, "D"))

    fields = "".join(tok for _, tok in sorted(tokens)).split("/")
    if len(fields) == 5:
        out: list[int | None] = []
        for val in fields:
            if val == "-":
                out.append(0)
            elif val == "10":
                out.append(10)
            elif val in ("1", "D", "0"):
                out.append(1)
            else:
                out.append(None)
        if any(v is not None for v in out):
            return out

    # Strict OCR fallback (e.g. tight `10/10/10/10/-` kerning at 720p)
    inv = cv2.cvtColor(255 - white * 255, cv2.COLOR_GRAY2BGR)
    text, score = LocalOcrEngine.read_line(inv, "JP")
    norm_txt = unicodedata.normalize("NFKC", text).replace(" ", "")
    if score >= 0.90 and re.fullmatch(r"(?:-|10|[1-9])(?:/(?:-|10|[1-9])){4}", norm_txt):
        return [0 if part == "-" else int(part) for part in norm_txt.split("/")]
    return [None] * 5


def detect_team_append_levels(
    frame: np.ndarray,
    mapper: CoordinateMapper,
) -> tuple[SkillViewMode, list[list[int | None]]]:
    """Detect Team Confirmation skill-bar cycle and read Append Skill levels for all 6 slots."""
    unknown: list[list[int | None]] = [[None] * 5 for _ in range(6)]
    fh, fw = frame.shape[:2]
    scale = mapper.metrics.scale
    dx = mapper.metrics.dx
    if scale <= 0 or fh < 540:
        return "unknown", unknown

    cyan_ratios: list[float] = []
    gold_ratios: list[float] = []
    for vx in TEAM_CYCLE_ICON_XS:
        icon = crop_roi(
            frame,
            (
                max(0, round((vx - 18) * scale + dx)),
                max(0, round(612 * scale)),
                min(fw, round((vx + 18) * scale + dx)),
                min(fh, round(650 * scale)),
            ),
        )
        if icon.size == 0:
            return "unknown", unknown
        hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
        cyan_ratios.append(
            float(
                (
                    (hsv[:, :, 0] >= 82)
                    & (hsv[:, :, 0] <= 105)
                    & (hsv[:, :, 1] >= 140)
                    & (hsv[:, :, 2] >= 180)
                ).mean()
            )
        )
        gold_ratios.append(
            float(
                (
                    (hsv[:, :, 0] >= 14)
                    & (hsv[:, :, 0] <= 40)
                    & (hsv[:, :, 1] >= 120)
                    & (hsv[:, :, 2] >= 180)
                ).mean()
            )
        )

    # Empty slots may not show an icon, so check max/median across populated slots rather than
    # requiring all 6 slots to be non-empty.
    has_cyan = sum(r >= 0.05 for r in cyan_ratios) >= 1 and max(gold_ratios) < 0.03
    has_gold = sum(r >= 0.035 for r in gold_ratios) >= 1 and max(cyan_ratios) < 0.03
    if has_gold and not has_cyan:
        return "active", unknown
    if not has_cyan:
        return "unknown", unknown

    results: list[list[int | None]] = []
    for idx, vx in enumerate(TEAM_CYCLE_ICON_XS):
        if cyan_ratios[idx] < 0.05:
            results.append([None] * 5)
            continue
        strip = crop_roi(
            frame,
            (
                max(0, round((vx + 18) * scale + dx)),
                max(0, round(618 * scale)),
                min(fw, round((vx + 250) * scale + dx)),
                min(fh, round(649 * scale)),
            ),
        )
        results.append(_parse_team_append_strip(strip))
    return "append", results
