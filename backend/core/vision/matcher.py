"""OpenCV matching primitives, perceptual hashing, and debug overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.core.device.mapper import Rect


@dataclass(slots=True)
class DetectionBox:
    """Unified visual detection annotation for both decision engine and UI debug overlay."""

    label: str
    rect: Rect  # (x1, y1, x2, y2) in frame coordinates
    score: float
    category: str = "ui"  # "stage" | "wave" | "np" | "skill" | "card" | "assist" | "ui"
    color_bgr: tuple[int, int, int] = (248, 189, 56)  # Sky blue in BGR
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "rect": list(self.rect),
            "score": round(float(self.score), 3),
            "category": self.category,
            "extra": self.extra,
        }


@lru_cache(maxsize=512)
def _load_image_cached(path_str: str, flags: int) -> np.ndarray | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    raw = np.fromfile(str(p), dtype=np.uint8)
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, flags)


def load_image(path: Path | str, *, gray: bool = False) -> np.ndarray | None:
    """Unicode-safe OpenCV image loader (supports non-ASCII Windows paths)."""
    flags = cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    img = _load_image_cached(str(path), flags)
    return None if img is None else img


def crop_roi(frame: np.ndarray, rect: Rect) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, rect[0]))
    y1 = max(0, min(h - 1, rect[1]))
    x2 = max(x1 + 1, min(w, rect[2]))
    y2 = max(y1 + 1, min(h, rect[3]))
    return frame[y1:y2, x1:x2]


def _resize_template(img: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-3:
        return img
    h, w = img.shape[:2]
    nw = max(2, round(w * scale))
    nh = max(2, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def _prepare_match_inputs(
    roi: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray | None,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float, float]:
    """Normalize high-DPI ROIs (`scale > 1.05`) down to native template scale instead of
    upscaling templates to 2K/4K, cutting template-matching compute by 4x-16x with identical geometry.
    """
    orig_rh, orig_rw = roi.shape[:2]
    if scale > 1.05 and orig_rw > 2 and orig_rh > 2:
        nw = max(2, round(orig_rw / scale))
        nh = max(2, round(orig_rh / scale))
        th, tw = template.shape[:2]
        if th <= nh and tw <= nw:
            work_roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
            return work_roi, template, mask, orig_rw / nw, orig_rh / nh

    tpl = _resize_template(template, scale)
    msk = _resize_template(mask, scale) if mask is not None else None
    return roi, tpl, msk, 1.0, 1.0


def _scale_rect_back(
    x: int,
    y: int,
    tw: int,
    th: int,
    sx: float,
    sy: float,
    orig_rw: int,
    orig_rh: int,
) -> Rect:
    if sx == 1.0 and sy == 1.0:
        return (x, y, x + tw, y + th)
    x1 = max(0, min(orig_rw - 1, round(x * sx)))
    y1 = max(0, min(orig_rh - 1, round(y * sy)))
    x2 = max(x1 + 1, min(orig_rw, round((x + tw) * sx)))
    y2 = max(y1 + 1, min(orig_rh, round((y + th) * sy)))
    return (x1, y1, x2, y2)


def match_template(
    roi: np.ndarray,
    template: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    threshold: float = 0.75,
    scale: float = 1.0,
    gray: bool = False,
) -> tuple[float, Rect] | None:
    """Single best template match inside `roi`. Returns `(score, local_rect)` or `None`."""
    orig_rh, orig_rw = roi.shape[:2]
    work_roi, tpl, msk, sx, sy = _prepare_match_inputs(roi, template, mask, scale)

    src = cv2.cvtColor(work_roi, cv2.COLOR_BGR2GRAY) if (gray and work_roi.ndim == 3) else work_roi
    if gray and tpl.ndim == 3:
        tpl = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)

    rh, rw = src.shape[:2]
    th, tw = tpl.shape[:2]
    if th > rh or tw > rw:
        return None

    if msk is not None:
        if msk.ndim == 3:
            msk = cv2.cvtColor(msk, cv2.COLOR_BGR2GRAY)
        _, msk = cv2.threshold(msk, 127, 255, cv2.THRESH_BINARY)
        res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
    else:
        res = cv2.matchTemplate(src, tpl, cv2.TM_CCOEFF_NORMED)

    if not np.all(np.isfinite(res)):
        res = np.where(np.isfinite(res), res, -1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not np.isfinite(max_val) or max_val < threshold:
        return None
    x, y = max_loc
    return float(max_val), _scale_rect_back(x, y, tw, th, sx, sy, orig_rw, orig_rh)


def match_template_all(
    roi: np.ndarray,
    template: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    threshold: float = 0.78,
    scale: float = 1.0,
    max_hits: int = 8,
) -> list[tuple[float, Rect]]:
    """Find multiple non-overlapping template matches inside `roi`."""
    orig_rh, orig_rw = roi.shape[:2]
    work_roi, tpl, msk, sx, sy = _prepare_match_inputs(roi, template, mask, scale)
    rh, rw = work_roi.shape[:2]
    th, tw = tpl.shape[:2]
    if th > rh or tw > rw:
        return []

    if msk is not None:
        if msk.ndim == 3:
            msk = cv2.cvtColor(msk, cv2.COLOR_BGR2GRAY)
        _, msk = cv2.threshold(msk, 127, 255, cv2.THRESH_BINARY)
        res = cv2.matchTemplate(work_roi, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
    else:
        res = cv2.matchTemplate(work_roi, tpl, cv2.TM_CCOEFF_NORMED)

    hits: list[tuple[float, Rect]] = []
    work = np.where(np.isfinite(res), res, -1.0) if not np.all(np.isfinite(res)) else res.copy()
    for _ in range(max_hits):
        _, max_val, _, max_loc = cv2.minMaxLoc(work)
        if not np.isfinite(max_val) or max_val < threshold:
            break
        x, y = max_loc
        hits.append((float(max_val), _scale_rect_back(x, y, tw, th, sx, sy, orig_rw, orig_rh)))
        # Suppress neighborhood to avoid duplicate hits on same object
        x1 = max(0, x - tw // 2)
        y1 = max(0, y - th // 2)
        x2 = min(work.shape[1], x + tw // 2 + 1)
        y2 = min(work.shape[0], y + th // 2 + 1)
        work[y1:y2, x1:x2] = -1.0
    return hits


def ce_color_similarity(
    patch: np.ndarray,
    template: np.ndarray,
    *,
    allow_dimmed: bool = True,
) -> float:
    """Compute BGR MAE color similarity (0..1) between a matched CE patch and its template.

    When `allow_dimmed=True` and the patch is uniformly darkened (e.g. an '装備中' CE card in
    FGO's CE Box), also evaluates brightness-normalized RGB channels so real dimmed copies pass
    while hue-mismatched cards (such as dark-red Black Grail vs bright Holmes) are still rejected.
    """
    if patch is None or template is None or patch.size == 0 or template.size == 0:
        return 0.0
    ph, pw = patch.shape[:2]
    th, tw = template.shape[:2]
    if ph < 2 or pw < 2 or th < 2 or tw < 2:
        return 0.0
    interp = cv2.INTER_AREA if (pw <= tw and ph <= th) else cv2.INTER_LINEAR
    tpl_res = cv2.resize(template, (pw, ph), interpolation=interp).astype(np.float32)
    p_f = patch.astype(np.float32)

    raw_mae = float(np.mean(np.abs(p_f - tpl_res)))
    raw_sim = max(0.0, 1.0 - raw_mae / 128.0)
    if not allow_dimmed:
        return raw_sim

    p_mean = float(p_f.mean())
    t_mean = float(tpl_res.mean())
    if p_mean >= 18.0 and t_mean > 0.0 and p_mean < t_mean * 0.80:
        gain = min(2.2, max(1.0, t_mean / p_mean))
        norm_p = np.clip(p_f * gain, 0.0, 255.0)
        norm_mae = float(np.mean(np.abs(norm_p - tpl_res)))
        norm_sim = max(0.0, 1.0 - norm_mae / 128.0)
        return max(raw_sim, norm_sim)
    return raw_sim


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash for fast portrait/narrow-figure comparison."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def render_overlay(frame: np.ndarray, boxes: list[DetectionBox]) -> np.ndarray:
    """Draw clean debug bounding boxes and confidence labels onto a copy of `frame`."""
    canvas = frame.copy()
    if not boxes:
        return canvas

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_factor = max(0.45, min(0.85, frame.shape[1] / 1920.0 * 0.65))
    thickness = max(1, round(frame.shape[1] / 960.0))

    for box in boxes:
        x1, y1, x2, y2 = box.rect
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box.color_bgr, thickness + 1)
        text = f"{box.label} {box.score:.2f}" if box.score > 0 else box.label
        (tw, th), baseline = cv2.getTextSize(text, font, scale_factor, thickness)
        ty = max(th + 6, y1 - 4)
        tx = max(0, min(frame.shape[1] - tw - 8, x1))
        cv2.rectangle(
            canvas,
            (tx, ty - th - 6),
            (tx + tw + 8, ty + baseline),
            box.color_bgr,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (tx + 4, ty - 2),
            font,
            scale_factor,
            (12, 16, 28),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def encode_jpeg(frame: np.ndarray, *, quality: int = 82, max_width: int = 1280) -> bytes:
    """Encode BGR frame as JPEG bytes (downscaled for snappy UI preview)."""
    img = frame
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buf.tobytes()
