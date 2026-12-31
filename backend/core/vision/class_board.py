"""Read only the ordinary JP support score badge in the verified 16:9 layout."""

import unicodedata

import cv2
import numpy as np

from backend.core.vision.ocr import LocalOcrEngine


def full_support_rows(frame: np.ndarray) -> list[int]:
    """Return screen Y centers with independent gold-color and +62 text evidence."""
    height, width = frame.shape[:2]
    if height < 720 or width * 9 != height * 16:
        return []
    scale = height / 1080
    left, right = round(1530 * scale), round(1605 * scale)
    strip = frame[:, left:right]
    hue, sat, val = cv2.split(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV))
    gold = (hue > 17) & (hue < 40) & (sat > 130) & (val > 150)
    active = gold.sum(axis=1) >= 3 * scale
    bounds = np.flatnonzero(np.diff(np.r_[False, active, False]))
    rows = []
    for top, bottom in bounds.reshape(-1, 2):
        y = int((top + bottom) // 2)
        if not (15 * scale <= bottom - top <= 26 * scale and 300 * scale < y < 1030 * scale):
            continue
        # A standalone score is centered in the badge with gold glyphs on
        # both sides. Don't accept a partial or combined +62/+16 read.
        cols = np.flatnonzero(gold[top:bottom].any(axis=0))
        if not (8 * scale <= cols[0] <= 20 * scale and 54 * scale <= cols[-1] <= 66 * scale):
            continue
        pad = round(16 * scale)
        patch = cv2.resize(strip[y - pad : y + pad], (150, 64))
        # OCR on luminance avoids JPEG chroma bleeding around the gold strokes.
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        text, score = LocalOcrEngine.read_line(cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR), "JP")
        if score >= 0.88 and unicodedata.normalize("NFKC", text) == "+62":
            rows.append(y)
    return rows
