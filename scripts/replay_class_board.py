"""Local JP score screenshot probe. Run python -m scripts.replay_class_board DIR.

Only reports visible card effects for manual review. No device or plan access.
"""

from __future__ import annotations

import math
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from backend.core.vision.ocr import LocalOcrEngine

FRAMES = (
    "class_info",
    "score1",
    "score2",
    "score_bottom",
    "score5",
    "score4",
    "score3",
    "score_extra",
    "support_score",
    "board_index",
    "board_saber_ready",
    "grand_ready",
)
HEADINGS = {"クラススコア効果": "普通", "グランドスコア効果": "冠位"}
UNKNOWN = "无法核对"


def selected_tab(frame: np.ndarray) -> str:
    """Only the first and last tabs have JP reference frames."""
    b, g, r = cv2.split(frame[119:230])
    blue = (b > 220) & (r < 65) & (g > 75)
    counts = [blue[:, x - 48 : x + 48].sum() for x in range(570, 1351, 97)]
    if sum(n > 100 for n in counts) != 1 or max(counts) < 300:
        return UNKNOWN
    return {0: "Saber", 8: "EXTRA II"}.get(int(np.argmax(counts)), UNKNOWN)


def card_name(line: str) -> str | None:
    # Restrict OCR substitutions to the Latin prefix of a card label.
    prefix = line.partition("カード")[0].casefold()
    letters = unicodedata.normalize("NFKD", prefix)
    key = "".join(c for c in letters if not unicodedata.combining(c))
    return {
        "quick": "Quick",
        "ouick": "Quick",
        "0uick": "Quick",
        "arts": "Arts",
        "ar七s": "Arts",
        "ars": "Arts",
        "arłs": "Arts",
        "buster": "Buster",
    }.get(key)


def effects(lines: list[str], *, support: bool = False) -> tuple[str, dict[str, str]]:
    """Never inherit a section from a different frame or use maximum/critical values."""
    headings = [(i, HEADINGS[s]) for i, s in enumerate(lines) if s in HEADINGS]
    if support and not headings:
        start, section = -1, "助战"
    elif len(headings) == 1 and not support:
        start, section = headings[0]
    else:
        return UNKNOWN, {}
    label = "性能" if section == "冠位" else "威[力カ]"
    values: dict[str, str] = {}
    for title, body in zip(lines[start + 1 :], lines[start + 2 :], strict=False):
        if not re.search(rf"カード{label}アップ$", title):
            continue
        card = card_name(title)
        if not card or card_name(body) != card:
            continue
        # The JP model may confuse 威 with 成 in the description.
        description = label if section == "冠位" else "[威成][力カ]"
        match = re.search(rf"カードの{description}を([0-9]{{1,2}}(?:[.,][0-9])?)%アップ", body)
        if match:
            value = match[1].replace(",", ".") + "%"
            values[card] = value if values.get(card, value) == value else UNKNOWN
    return section, values


def ring_color(crop: np.ndarray) -> str:
    """Sample the rim only, excluding the colored effect glyph and white outline."""
    if crop.shape[:2] != (149, 149):
        return UNKNOWN
    y, x = np.indices((149, 149)) - 74
    radius = np.hypot(x, y)
    mask = (radius > 45) & (radius < 58)
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    gold = np.mean(((h >= 12) & (h < 39) & (s > 65) & (v > 130))[mask])
    blue = np.mean(((h >= 90) & (h < 135) & (s > 65) & (v > 50))[mask])
    if gold > 0.4 and blue < 0.15:
        return "金"
    if blue > 0.5 and gold < 0.15:
        return "蓝"
    return UNKNOWN


def grand_rims(frame: np.ndarray) -> dict[str, str]:
    """Screen positions clockwise from 12 o'clock. Never node IDs or unlock flags."""
    gray = cv2.cvtColor(frame[:, 900:], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1.2, 130, param1=120, param2=42, minRadius=56, maxRadius=74
    )
    if circles is None or len(circles[0]) != 16:
        return {}
    centers = circles[0, :, :2] + [900, 0]
    cx, cy = centers.mean(axis=0)
    result = {}
    for x, y in np.rint(centers).astype(int):
        dx, dy = x - cx, y - cy
        radius = math.hypot(dx, dy)
        if abs(radius - 184) < 12:
            ring, step = "内", 90
        elif abs(radius - 392) < 12:
            ring, step = "外", 30
        else:
            return {}
        angle = math.degrees(math.atan2(dx, -dy)) % 360
        slot = int(angle // step) * step + step // 2
        if abs(angle - slot) > 4:
            return {}
        result[f"{ring}{slot:03}°"] = ring_color(frame[y - 74 : y + 75, x - 74 : x + 75])
    return dict(sorted(result.items())) if len(result) == 16 else {}


def is_board_index(frame: np.ndarray) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1.2, 160, param1=120, param2=70, minRadius=68, maxRadius=80
    )
    if circles is None or len(circles[0]) != 9:
        return False
    radii = np.linalg.norm(circles[0, :, :2] - [960, 540], axis=1)
    return bool(np.allclose(np.sort(radii), [332] * 7 + [605] * 2, atol=12))


def inspect_frame(image: np.ndarray) -> tuple[str, str, dict[str, str]]:
    if image.shape[:2] != (2160, 3840):
        return UNKNOWN, UNKNOWN, {}
    frame = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_AREA)
    wide, confidence = LocalOcrEngine.read_line(frame[36:117, 582:1325])
    wide = unicodedata.normalize("NFKC", wide).casefold()
    support = confidence >= 0.9 and wide in {"スコア効果一覧(support)", "スコア効果ー覧(support)"}
    title, score = LocalOcrEngine.read_line(frame[36:109, 760:1160])
    if not support and (title not in {"スコア効果一覧", "スコア効果ー覧"} or score < 0.9):
        button, score = LocalOcrEngine.read_line(frame[793:885, 1055:1350])
        if button == "スコア効果" and score >= 0.95:
            return "スコア効果入口", UNKNOWN, {}
        switch, score = LocalOcrEngine.read_line(frame[147:209, 1630:1880])
        if score >= 0.9 and switch == "グランドスコア":
            return "普通树", "冠位入口", {}
        if score >= 0.9 and switch == "冠位編成":
            rims = grand_rims(frame)
            return "冠位树", "边框颜色" if rims else UNKNOWN, rims
        if is_board_index(frame):
            return "职阶选择", "九个入口", {}
        return UNKNOWN, UNKNOWN, {}
    tab = selected_tab(frame)
    if tab == UNKNOWN:
        return UNKNOWN, UNKNOWN, {}
    boxes = LocalOcrEngine.read_boxes(frame[252:891, 490:1430])
    lines = [unicodedata.normalize("NFKC", text) if conf >= 0.85 else "" for text, _, conf in boxes]
    section, values = effects(lines, support=support)
    return tab, section, values


def replay(directory: Path) -> dict[str, tuple[str, str, dict[str, str]]]:
    results = {}
    for name in FRAMES:
        path = directory / f"{name}.png"
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable frame: {name}")
        results[name] = inspect_frame(image)
    return results


if __name__ == "__main__":
    for name, result in replay(Path(sys.argv[1])).items():
        print(name, result)
