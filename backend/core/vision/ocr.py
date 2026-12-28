"""Offline local OCR verifier (RapidOCR + ONNXRuntime, zero cloud/AI dependency)."""

from __future__ import annotations

import logging
import re
import threading
import unicodedata
from difflib import SequenceMatcher
from typing import Any, ClassVar

import cv2
import numpy as np

from backend.config import PROJECT_ROOT, ServerRegion
from backend.core.device.mapper import Rect

logger = logging.getLogger(__name__)

_PREFIX_RE = re.compile(r"^(?:サーヴァント|从者|從者)\s*")
_PUNCT_RE = re.compile(r"[\s・･·　〔〕\[\]()（）／/「」『』【】<>＜＞\-－—–~〜_.,、。:：!！?？&＆]+")
_COST_FRAC_RE = re.compile(r"(\d{1,3})\s*[/／|lI]\s*(\d{2,3})")
_SLOT_COST_PAIR_RE = re.compile(r"(\d{1,2})\s*[+＋]\s*(\d{1,2})")


def parse_cost_fraction(text: str) -> tuple[int, int] | None:
    """Parse an FGO `COST current/max` OCR string into `(current_cost, max_cost)`."""
    if not text:
        return None
    norm = unicodedata.normalize("NFKC", text).strip()
    for match in _COST_FRAC_RE.finditer(norm):
        cur = int(match.group(1))
        mx = int(match.group(2))
        # Valid FGO party cost ceiling is typically 25..150 (allow generous 20..200)
        if 20 <= mx <= 200 and 0 <= cur <= 260:
            return cur, mx
    return None


def parse_slot_cost_pair(text: str) -> tuple[int, int] | None:
    """Parse a Team Formation card's `svt_cost+ce_cost` string (e.g. '16+12', '7+0')."""
    if not text:
        return None
    norm = unicodedata.normalize("NFKC", text).strip()
    for match in _SLOT_COST_PAIR_RE.finditer(norm):
        svt_c = int(match.group(1))
        ce_c = int(match.group(2))
        if 0 <= svt_c <= 20 and 0 <= ce_c <= 16:
            return svt_c, ce_c
    return None


def _preprocess_cost_roi(roi_bgr: np.ndarray) -> np.ndarray | None:
    """Upscale and isolate bright white/crimson COST digits onto a clean high-contrast strip."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    h, w = roi_bgr.shape[:2]
    up = cv2.resize(roi_bgr, (max(4, w * 2), max(4, h * 2)), interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
    # Normal white/gold digits OR crimson over-limit digits
    white_mask = (hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 165)
    red_mask = (
        ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168))
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 140)
    )
    fg = (white_mask | red_mask).astype(np.uint8) * 255
    ys, xs = np.where(fg > 0)
    if len(xs) < 10:
        return up
    pad = 8
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(up.shape[1], int(xs.max()) + pad)
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(up.shape[0], int(ys.max()) + pad)
    crop = fg[y1:y2, x1:x2]
    # Dark text on white background works best for PP-OCR recognition
    inv = 255 - crop
    return cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)


def normalize_servant_name(text: str) -> str:
    """Normalize an FGO servant name for robust cross-font OCR comparison."""
    s = unicodedata.normalize("NFKC", text or "").strip()
    s = _PREFIX_RE.sub("", s)
    s = _PUNCT_RE.sub("", s)
    return s.lower()


def servant_name_matches(
    recognized: str,
    expected_names: list[str],
    *,
    min_ratio: float = 0.66,
) -> tuple[bool, float]:
    """Return `(matched, best_similarity)` comparing OCR text against official servant names."""
    rec_norm = normalize_servant_name(recognized)
    if not rec_norm:
        return False, 0.0

    best_sim = 0.0
    for exp in expected_names:
        exp_norm = normalize_servant_name(exp)
        if not exp_norm:
            continue
        if rec_norm == exp_norm:
            return True, 1.0
        # Handle slight right-edge truncation or parenthetical subtitle (e.g. 〔オルタ〕)
        shorter, longer = (rec_norm, exp_norm) if len(rec_norm) <= len(exp_norm) else (exp_norm, rec_norm)
        if len(shorter) >= 2 and shorter in longer:
            # Ensure shorter covers a meaningful portion (avoid 2-char random substring hit on 10-char name)
            coverage = len(shorter) / len(longer)
            if coverage >= 0.55 or (len(shorter) >= 4 and longer.startswith(shorter)):
                return True, max(0.92, coverage)
        ratio = SequenceMatcher(None, rec_norm, exp_norm).ratio()
        best_sim = max(best_sim, ratio)

    return best_sim >= min_ratio, best_sim


def extract_assist_name_strip(
    frame_bgr: np.ndarray,
    face_abs_rect: Rect,
    scale: float,
    dx: float = 0.0,
    *,
    is_grand: bool = False,
) -> np.ndarray | None:
    """Locate the dark-navy servant info box beside `face_abs_rect` and tight-crop the white name text.

    Automatically adapts to Assist rows both WITH and WITHOUT a player comment line above the box,
    as well as Grand Servant rows where the 3-CE column shifts the navy banner rightward.
    """
    if scale <= 0 or frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    fy1 = face_abs_rect[1]

    # Search vertical band covering both no-comment (+55..+110) and with-comment (+85..+165) rows
    sy1 = max(0, round(fy1 + 38 * scale))
    sy2 = min(h, round(fy1 + (190 if is_grand else 152) * scale))
    # Grand Servant rows place a 3-CE column at x=330..575, shifting the navy name box right to x~585
    sx1 = max(0, round((585 if is_grand else 530) * scale + dx))
    sx2 = min(w, round(1190 * scale + dx))
    if sy2 - sy1 < max(16, int(20 * scale)) or sx2 - sx1 < max(40, int(60 * scale)):
        return None

    band = frame_bgr[sy1:sy2, sx1:sx2]
    if band.size == 0:
        return None

    # Normalize to 1080p scale for uniform morphological kernel & color thresholds
    if abs(scale - 1.0) > 0.05:
        norm_w = max(16, round(band.shape[1] / scale))
        norm_h = max(16, round(band.shape[0] / scale))
        band = cv2.resize(band, (norm_w, norm_h), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    # Dark-navy servant info box background (H: 96..124, S > 60, V: 60..190)
    navy = (
        (hsv[:, :, 0] >= 96)
        & (hsv[:, :, 0] <= 124)
        & (hsv[:, :, 1] > 60)
        & (hsv[:, :, 2] >= 60)
        & (hsv[:, :, 2] <= 190)
    )
    row_ratio = navy.mean(axis=1)
    hits = np.where(row_ratio > 0.42)[0]
    if len(hits) == 0:
        return None

    box_top = int(hits[0])
    # Servant name always sits in the top ~44px of the dark-navy info box (above '宝具')
    ny1 = max(0, box_top + 2)
    ny2 = min(band.shape[0], box_top + 46)
    if ny2 - ny1 < 18:
        return None
    line = band[ny1:ny2, :]

    # Tight-crop the crisp white foreground glyphs (removes trailing empty blue gradient that fools rec-only)
    lhsv = cv2.cvtColor(line, cv2.COLOR_BGR2HSV)
    wmask = (lhsv[:, :, 2] > 205) & (lhsv[:, :, 1] < 55)
    wmask[:2, :] = False
    wmask[-2:, :] = False

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    dil = cv2.dilate(wmask.astype(np.uint8) * 255, kernel, iterations=1)
    ys, xs = np.where(dil > 0)
    if len(xs) < 12:
        return None

    x1 = max(0, int(xs.min()) - 8)
    x2 = min(line.shape[1], int(xs.max()) + 10)
    y1 = max(0, int(ys.min()) - 5)
    y2 = min(line.shape[0], int(ys.max()) + 5)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    return line[y1:y2, x1:x2]


class LocalOcrEngine:
    """Thread-safe lazy singleton wrapper around RapidOCR ONNXRuntime (100% offline)."""

    _lock: ClassVar[threading.Lock] = threading.Lock()
    _engines: ClassVar[dict[str, Any]] = {}
    _unavailable: ClassVar[bool] = False

    @classmethod
    def _get_engine(cls, server: ServerRegion, *, with_det: bool = False) -> Any | None:
        key = f"{server.upper()}{'_DET' if with_det else ''}"
        if cls._unavailable:
            return None
        with cls._lock:
            if key in cls._engines:
                return cls._engines[key]
            try:
                from rapidocr_onnxruntime import RapidOCR
            except Exception as exc:  # noqa: BLE001
                logger.warning("rapidocr_onnxruntime unavailable, falling back to image-only: %s", exc)
                cls._unavailable = True
                return None

            kwargs: dict[str, Any] = {
                "use_det": with_det,
                "use_cls": False,
                "use_rec": True,
            }
            if server.upper() == "JP":
                jp_model = PROJECT_ROOT / "backend" / "assets" / "ocr" / "japan_PP-OCRv3_rec_infer.onnx"
                if jp_model.exists():
                    kwargs["rec_model_path"] = str(jp_model)
                else:
                    logger.warning("Japanese OCR model missing at %s; using default model", jp_model)

            try:
                engine = RapidOCR(**kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to initialize RapidOCR (%s): %s", key, exc)
                return None

            cls._engines[key] = engine
            return engine

    @classmethod
    def is_available(cls, server: ServerRegion = "JP") -> bool:
        return cls._get_engine(server) is not None

    @classmethod
    def read_line(cls, strip_bgr: np.ndarray, server: ServerRegion = "JP") -> tuple[str, float]:
        """Recognize a single cropped text line in ~5-15ms on CPU."""
        if strip_bgr is None or strip_bgr.size == 0:
            return "", 0.0
        engine = cls._get_engine(server)
        if engine is None:
            return "", 0.0
        try:
            res, _ = engine(strip_bgr)
        except Exception as exc:  # noqa: BLE001
            logger.debug("RapidOCR inference error: %s", exc)
            return "", 0.0
        if not res:
            return "", 0.0
        first = res[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            # rec-only mode returns [[text, score]]
            text = str(first[0] or "").strip()
            try:
                conf = float(first[1])
            except (TypeError, ValueError):
                conf = 0.0
            return text, conf
        return "", 0.0

    @classmethod
    def read_boxes(
        cls, image_bgr: np.ndarray, server: ServerRegion = "JP"
    ) -> list[tuple[str, Rect, float]]:
        """Detect and recognize all text boxes inside `image_bgr`, returning `(text, rect, score)`."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        engine = cls._get_engine(server, with_det=True)
        if engine is None:
            return []
        try:
            res, _ = engine(image_bgr)
        except Exception as exc:  # noqa: BLE001
            logger.debug("RapidOCR det+rec inference error: %s", exc)
            return []
        if not res:
            return []
        out: list[tuple[str, Rect, float]] = []
        for item in res:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            poly, text_raw, score_raw = item[0], item[1], item[2]
            text = str(text_raw or "").strip()
            if not text:
                continue
            try:
                score = float(score_raw)
            except (TypeError, ValueError):
                score = 0.0
            try:
                xs = [round(pt[0]) for pt in poly]
                ys = [round(pt[1]) for pt in poly]
                rect: Rect = (min(xs), min(ys), max(xs), max(ys))
            except (TypeError, ValueError, IndexError):
                continue
            if rect[2] > rect[0] and rect[3] > rect[1]:
                out.append((text, rect, score))
        return out

    @classmethod
    def read_cost_fraction(
        cls, roi_bgr: np.ndarray, server: ServerRegion = "JP"
    ) -> tuple[int, int] | None:
        """Read `current/max` party COST digits from a cropped Team or CE-Box COST ROI."""
        if roi_bgr is None or roi_bgr.size == 0:
            return None
        # 1) Fast det+rec scan handles 2-line layouts ('TOTAL COST' stacked above '98/114')
        boxes = cls.read_boxes(roi_bgr, server=server)
        for text, _rect, _score in boxes:
            parsed = parse_cost_fraction(text)
            if parsed is not None:
                return parsed
        if boxes:
            joined = " ".join(t for t, _, _ in boxes)
            parsed = parse_cost_fraction(joined)
            if parsed is not None:
                return parsed

        # 2) Direct rec-only line pass
        txt, _ = cls.read_line(roi_bgr, server=server)
        parsed = parse_cost_fraction(txt)
        if parsed is not None:
            return parsed

        # 3) High-contrast upscaled digit preprocessing fallback
        prep = _preprocess_cost_roi(roi_bgr)
        if prep is not None:
            txt2, _ = cls.read_line(prep, server=server)
            parsed2 = parse_cost_fraction(txt2)
            if parsed2 is not None:
                return parsed2
            for text, _rect, _score in cls.read_boxes(prep, server=server):
                parsed3 = parse_cost_fraction(text)
                if parsed3 is not None:
                    return parsed3
        return None

    @classmethod
    def read_slot_cost_pair(
        cls, roi_bgr: np.ndarray, server: ServerRegion = "JP"
    ) -> tuple[int, int] | None:
        """Read `(svt_cost, ce_cost)` from a Team card's bottom COST row (e.g. 'COST 16+12')."""
        if roi_bgr is None or roi_bgr.size == 0:
            return None
        boxes = cls.read_boxes(roi_bgr, server=server)
        for text, _rect, _score in boxes:
            parsed = parse_slot_cost_pair(text)
            if parsed is not None:
                return parsed
        if boxes:
            joined = " ".join(t for t, _, _ in boxes)
            parsed = parse_slot_cost_pair(joined)
            if parsed is not None:
                return parsed
        txt, _ = cls.read_line(roi_bgr, server=server)
        parsed = parse_slot_cost_pair(txt)
        if parsed is not None:
            return parsed
        prep = _preprocess_cost_roi(roi_bgr)
        if prep is not None:
            txt2, _ = cls.read_line(prep, server=server)
            parsed2 = parse_slot_cost_pair(txt2)
            if parsed2 is not None:
                return parsed2
        return None

    @classmethod
    def read_assist_servant_name(
        cls,
        frame_bgr: np.ndarray,
        face_abs_rect: Rect,
        scale: float,
        dx: float = 0.0,
        server: ServerRegion = "JP",
        *,
        is_grand: bool = False,
    ) -> tuple[str, float]:
        """Extract and OCR the servant name on the Assist row corresponding to `face_abs_rect`."""
        strip = extract_assist_name_strip(
            frame_bgr,
            face_abs_rect,
            scale,
            dx=dx,
            is_grand=is_grand,
        )
        if strip is None:
            return "", 0.0
        return cls.read_line(strip, server=server)
