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
    def _get_engine(cls, server: ServerRegion) -> Any | None:
        key = server.upper()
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
                "use_det": False,
                "use_cls": False,
                "use_rec": True,
            }
            if key == "JP":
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
