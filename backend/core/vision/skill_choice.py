"""Find text-labelled skill choices without guessing button order or fixed tap positions."""

from __future__ import annotations

import unicodedata
from itertools import pairwise

import cv2
import numpy as np

from backend.core.device.mapper import CoordinateMapper, Rect
from backend.core.vision.matcher import crop_roi
from backend.core.vision.ocr import LocalOcrEngine

# Chaldea's SelectAddInfo labels may still be Japanese for CN servers.
_CN_NAMES = {
    "付与しない": "不付与",
    "付与する": "付与",
    "消費しない": "不消耗",
    "10個消費する": "消耗10个",
    "単体化しない": "不单体化",
    "単体化する": "单体化",
}
_ALLY_PROMPTS = {"対象を選択してください", "対象を選択", "请选择对象", "请选择目标"}
_HAKUNO = [f"威力アップ〔{attr}の力〕" for attr in "天地人"]


def _normalize(label: str) -> str:
    return "".join(unicodedata.normalize("NFKC", label).split()).strip("。").casefold()


def _read_jp_row(
    frame: np.ndarray, mapper: CoordinateMapper, options: list[str]
) -> list[Rect] | None:
    """Read the JP cancel + choices row. None means the layout doesn't apply."""
    hakuno = options == _HAKUNO
    if not hakuno and options != ["付与しない", "付与する"]:
        return None
    if "skill_choice_row" not in mapper.layout.get("rois", {}):
        return None
    x, y, right, bottom = mapper.get_roi("skill_choice_row")
    row = frame[y:bottom, x:right]
    if not row.size or np.mean(row > 190) < 0.25:
        return None
    # Four buttons compress Japanese glyphs horizontally. Expand them before OCR.
    width = 2200 if hakuno else 1460
    boxes = sorted(
        LocalOcrEngine.read_boxes(cv2.resize(row, (width, 140)), "JP"),
        key=lambda box: box[1][0],
    )
    if len(boxes) != len(options) + 1:
        return []
    result = []
    for i, (text, (l, t, r, b), score) in enumerate(boxes):
        expected = options[i - 1] if i else "キャンセル"
        if i and hakuno:
            # OCR confuses katakana カ and kanji 力, and varies the brackets.
            # Preserve every other character, especially 天 / 地 / 人.
            strip = str.maketrans("カ", "力", "〔〕()[]「」【】")
            text = _normalize(text).translate(strip)
            expected = _normalize(expected).translate(strip)
        if score < 0.85 or text != expected or not (0 <= t < 70 < b <= 140):
            return []
        if not (i * width / len(boxes) <= l < r <= (i + 1) * width / len(boxes)):
            return []
        if i:
            result.append((
                x + round(l * (right - x) / width), y + round(t * (bottom - y) / 140),
                x + round(r * (right - x) / width), y + round(b * (bottom - y) / 140),
            ))
    return result


def read_skill_modal(
    frame: np.ndarray, mapper: CoordinateMapper, options: list[str]
) -> tuple[list[Rect], bool]:
    """Return one unique aligned box per option in plan order, or an ally prompt.

    Never fuzzy-match: a missed negative suffix would invert e.g. Lilith's death choice.
    """
    if mapper.server == "JP":
        row = _read_jp_row(frame, mapper, options)
        if row is not None:
            return row, False
    roi = mapper.get_roi("skill_choice")
    boxes = LocalOcrEngine.read_boxes(crop_roi(frame, roi), mapper.server)
    labels = [
        _normalize(_CN_NAMES.get(name, name) if mapper.server == "CN" else name)
        for name in options
    ]
    if len(set(labels)) != len(options) or "" in labels:
        return [], False
    found: dict[str, Rect] = {}
    ally = False
    for text, (x1, y1, x2, y2), score in boxes:
        name = _normalize(text)
        if score >= 0.85 and name in _ALLY_PROMPTS:
            ally = True
        if name not in labels:
            continue
        if score < 0.85 or name in found or x2 <= x1 or y2 <= y1:
            return [], False
        found[name] = x1 + roi[0], y1 + roi[1], x2 + roi[0], y2 + roi[1]
    if not found:
        return [], ally
    if ally or len(found) != len(options):
        return [], False
    rects = [found[name] for name in labels]
    # Button centres must form one row or column, with disjoint text boxes.
    for axis in (0, 1):
        ordered = sorted(rects, key=lambda r: r[axis])
        aligned = max(r[1 - axis] for r in rects) < min(r[3 - axis] for r in rects)
        if aligned and all(a[axis + 2] < b[axis] for a, b in pairwise(ordered)):
            return rects, False
    return [], False
