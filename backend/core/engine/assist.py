"""Assist (Support) list matcher using Atlas cached servant faces & CE icons."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from backend.config import PROJECT_ROOT
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper, Rect
from backend.core.laplace.models import AssistFilter
from backend.core.vision.matcher import (
    DetectionBox,
    crop_roi,
    load_image,
    match_template,
    match_template_all,
)
from backend.core.vision.ocr import LocalOcrEngine, servant_name_matches

logger = logging.getLogger(__name__)

CLASS_TAB_NAMES: tuple[str, ...] = (
    "all",
    "saber",
    "archer",
    "lancer",
    "rider",
    "caster",
    "assassin",
    "berserker",
    "extra",
    "mix",
)

CLASS_TAB_LABELS_CN: dict[str, str] = {
    "all": "ALL",
    "saber": "剑阶",
    "archer": "弓阶",
    "lancer": "枪阶",
    "rider": "骑阶",
    "caster": "术阶",
    "assassin": "杀阶",
    "berserker": "狂阶",
    "extra": "Extra",
    "mix": "MIX",
}

EXTRA_CLASSES = frozenset(
    {
        "extra",
        "ruler",
        "avenger",
        "alterego",
        "mooncancer",
        "foreigner",
        "pretender",
        "beast",
        "shielder",
        "unbeast",
    }
)


@dataclass(slots=True)
class AssistMatch:
    click_pos: tuple[int, int]
    score: float
    boxes: list[DetectionBox] = field(default_factory=list)
    ocr_text: str | None = None
    ocr_score: float | None = None
    is_grand: bool = False


class AssistMatcher:
    """Finds a matching support row on the Assist List screen per `AssistFilter`."""

    # Reference 1920x1080 region covering the scrollable support list
    ASSIST_LIST_RECT = (80, 235, 1840, 1050)
    # Left column containing servant faces & CE thumbnails (prevents spurious full-row hits)
    FACE_COL_RECT = (60, 235, 340, 1050)
    # Column immediately right of face containing Grand Servant '概念礼装' header & 3 CE slots
    GRAND_HEADER_COL_RECT = (310, 230, 495, 1020)

    def __init__(
        self,
        mapper: CoordinateMapper,
        atlas_cache: AtlasCacheStore,
        *,
        ui_assets_dir: Path | None = None,
    ) -> None:
        self.mapper = mapper
        self.atlas_cache = atlas_cache
        base_ui = ui_assets_dir or (PROJECT_ROOT / "backend" / "assets" / "ui")
        self.ui_dir = base_ui / mapper.server.lower()
        self.shared_dir = base_ui / "shared"

    @staticmethod
    def resolve_class_tab(class_name: str | None) -> str | None:
        """Map an Atlas servant className (e.g. 'berserker', 'pretender') to one of the 10 Assist tabs."""
        if not class_name:
            return None
        key = class_name.strip().lower().replace("_", "").replace(" ", "")
        if key in CLASS_TAB_NAMES:
            return key
        if key in EXTRA_CLASSES:
            return "extra"
        return None

    def get_class_tab_point(self, tab_name: str) -> tuple[int, int]:
        idx = CLASS_TAB_NAMES.index(tab_name)
        return self.mapper.get_point("assist_class_tabs", idx)

    def detect_active_class_tab(self, frame: np.ndarray) -> str | None:
        """Detect which Assist List class filter tab currently has the bright cyan active border."""
        scale = self.mapper.metrics.scale
        if scale <= 0:
            return None

        best_tab: str | None = None
        best_ratio = 0.0
        for idx, tab_name in enumerate(CLASS_TAB_NAMES):
            cx, cy = self.mapper.get_point("assist_class_tabs", idx)
            half = max(12, round(44 * scale))
            patch = crop_roi(frame, (cx - half, cy - half, cx + half, cy + half))
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            # Active diamond border glows bright cyan/sky-blue (H: 88..118, S > 120, V > 175)
            cyan_mask = (
                (hsv[:, :, 0] >= 88)
                & (hsv[:, :, 0] <= 118)
                & (hsv[:, :, 1] > 120)
                & (hsv[:, :, 2] > 175)
            )
            ratio = float(cyan_mask.mean())
            if ratio > best_ratio:
                best_ratio = ratio
                best_tab = tab_name

        return best_tab if best_ratio >= 0.08 else None

    def detect_grand_row(self, frame: np.ndarray, face_abs_rect: Rect) -> tuple[bool, int | None]:
        """Detect whether the Assist row at `face_abs_rect` is a Grand Servant row.

        Returns `(is_grand, header_y_abs)` where `header_y_abs` is the top Y of the Grand 3-CE
        '概念礼装' label (used to locate Top / Bond / Reward CE slots accurately).
        """
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        h, w = frame.shape[:2]

        # Primary cue: static '概念礼装' header immediately right of a Grand portrait
        gnlz_tpl = load_image(self.ui_dir / "grand_gnlz.png")
        if gnlz_tpl is not None:
            gx1 = max(0, round(310 * scale + dx))
            gx2 = min(w, round(495 * scale + dx))
            gy1 = max(0, face_abs_rect[1] - round(55 * scale))
            gy2 = min(h, face_abs_rect[1] + round(70 * scale))
            if gx2 > gx1 + 4 and gy2 > gy1 + 4:
                hit = match_template(
                    crop_roi(frame, (gx1, gy1, gx2, gy2)),
                    gnlz_tpl,
                    threshold=0.66,
                    scale=scale,
                )
                if hit is not None:
                    return True, gy1 + hit[1][1]

        # Secondary cue: 'Grand Servant' cyan bar below the portrait (grayscale-matched for animation resilience)
        badge_tpl = load_image(self.shared_dir / "grand_servant_badge.png", gray=True)
        if badge_tpl is not None:
            bx1 = max(0, face_abs_rect[0] - round(35 * scale))
            bx2 = min(w, face_abs_rect[2] + round(35 * scale))
            by1 = max(0, face_abs_rect[3] - round(35 * scale))
            by2 = min(h, face_abs_rect[3] + round(115 * scale))
            if bx2 > bx1 + 4 and by2 > by1 + 4:
                hit = match_template(
                    crop_roi(frame, (bx1, by1, bx2, by2)),
                    badge_tpl,
                    threshold=0.68,
                    scale=scale,
                    gray=True,
                )
                if hit is not None:
                    return True, max(0, face_abs_rect[1] - round(12 * scale))

        return False, None

    def _find_grand_headers(self, frame: np.ndarray) -> list[tuple[float, Rect]]:
        """Locate all visible Grand Servant '概念礼装' headers sorted top-to-bottom."""
        gnlz_tpl = load_image(self.ui_dir / "grand_gnlz.png")
        if gnlz_tpl is None:
            return []
        scale = self.mapper.metrics.scale
        col_rect = self.mapper.map_rect(self.GRAND_HEADER_COL_RECT, "assistHead")
        hits = match_template_all(
            crop_roi(frame, col_rect),
            gnlz_tpl,
            threshold=0.66,
            scale=scale,
            max_hits=6,
        )
        abs_hits = [(sc, self._offset(col_rect, r)) for sc, r in hits]
        abs_hits.sort(key=lambda item: item[1][1])
        return abs_hits

    def find_match(self, frame: np.ndarray, filt: AssistFilter) -> AssistMatch | None:
        scale = self.mapper.metrics.scale

        # Mode 1: "any" -> click first support row (or first matching Grand row if require_grand)
        if filt.mode == "any":
            if filt.require_grand:
                for score, hdr_rect in self._find_grand_headers(frame):
                    gnlz_y = hdr_rect[1]
                    row_y1 = max(0, gnlz_y - round(20 * scale))
                    row_y2 = min(frame.shape[0], gnlz_y + round(265 * scale))
                    if filt.only_friend and not self._check_friend_row(frame, row_y1, row_y2):
                        continue
                    if (
                        filt.require_grand
                        and filt.require_bond_np50
                        and not self._check_grand_bond_np50(frame, gnlz_y)
                    ):
                        continue
                    cx = round(650 * scale + self.mapper.metrics.dx)
                    cy = min(frame.shape[0] - 10, gnlz_y + round(120 * scale))
                    return AssistMatch(
                        click_pos=(cx, cy),
                        score=score,
                        boxes=[DetectionBox("Assist Grand(Any)", hdr_rect, score, category="assist")],
                        is_grand=True,
                    )
                return None

            pos = self.mapper.map_point((650, 360), "assistHead")
            return AssistMatch(
                click_pos=pos,
                score=1.0,
                boxes=[
                    DetectionBox(
                        label="Assist(Any)",
                        rect=(pos[0] - 80, pos[1] - 40, pos[0] + 80, pos[1] + 40),
                        score=1.0,
                        category="assist",
                    )
                ],
            )

        list_rect = self.mapper.map_rect(self.FACE_COL_RECT, "assistHead")
        list_roi = crop_roi(frame, list_rect)

        # Mode 2: "ce_only" -> search CE thumbnails (both normal below-face & Grand 3-CE column)
        if filt.mode == "ce_only":
            grand_req_ces = self._resolve_grand_required_ces(filt)
            if not filt.require_grand and filt.check_ce and filt.ce_id is not None and len(grand_req_ces) <= 1:
                ce_tpls = self._load_ce_templates(filt.ce_id)
                ce_scale = scale * (242.0 / 150.0)
                for tpl in ce_tpls:
                    hits = match_template_all(list_roi, tpl, threshold=0.70, scale=ce_scale, max_hits=6)
                    for score, local_rect in hits:
                        abs_rect = self._offset(list_rect, local_rect)
                        if filt.require_full_ce and not self._check_mlb_star(frame, abs_rect):
                            continue
                        row_y1 = max(0, abs_rect[1] - round(150 * scale))
                        row_y2 = min(frame.shape[0], abs_rect[3] + round(40 * scale))
                        if filt.only_friend and not self._check_friend_row(frame, row_y1, row_y2):
                            continue
                        cx = (abs_rect[0] + abs_rect[2]) // 2
                        cy = (abs_rect[1] + abs_rect[3]) // 2
                        return AssistMatch(
                            click_pos=(cx, cy),
                            score=score,
                            boxes=[DetectionBox("Assist CE", abs_rect, score, category="assist")],
                        )

            # Search Grand Servant rows across all 3 CE slots (order-independent!)
            if grand_req_ces:
                for _, hdr_rect in self._find_grand_headers(frame):
                    gnlz_y = hdr_rect[1]
                    row_y1 = max(0, gnlz_y - round(20 * scale))
                    row_y2 = min(frame.shape[0], gnlz_y + round(265 * scale))
                    if filt.only_friend and not self._check_friend_row(frame, row_y1, row_y2):
                        continue
                    if (
                        filt.require_grand
                        and filt.require_bond_np50
                        and not self._check_grand_bond_np50(frame, gnlz_y)
                    ):
                        continue
                    ce_hit = self._match_grand_ces_any_slot(frame, gnlz_y, grand_req_ces)
                    if ce_hit is None:
                        continue
                    ce_score, ce_rect = ce_hit
                    cx = (ce_rect[0] + ce_rect[2]) // 2
                    cy = (ce_rect[1] + ce_rect[3]) // 2
                    return AssistMatch(
                        click_pos=(cx, cy),
                        score=ce_score,
                        boxes=[DetectionBox("Assist Grand CE", ce_rect, ce_score, category="assist")],
                        is_grand=True,
                    )
            return None

        # Mode 3 & 4: "servant_only" / "servant_ce" (Atlas face 128x128 -> ~230..242px on 1080p)
        if filt.svt_id is None:
            return None

        svt_tpls = self._load_servant_face_templates(filt.svt_id)
        expected_names = self._resolve_expected_servant_names(filt.svt_id, filt.svt_name)
        ce_tpls = (
            self._load_ce_templates(filt.ce_id)
            if (filt.mode == "servant_ce" and filt.check_ce and filt.ce_id is not None)
            else []
        )
        grand_req_ces = (
            self._resolve_grand_required_ces(filt)
            if filt.mode == "servant_ce"
            else self._resolve_grand_extra_only_ces(filt)
        )
        face_scales = (scale * (230.0 / 128.0), scale * (242.0 / 128.0))

        # Stage 1: Image template pre-screening across all cached ascension faces
        raw_hits: list[tuple[float, Rect]] = []
        for tpl in svt_tpls:
            for f_sc in face_scales:
                raw_hits.extend(
                    match_template_all(list_roi, tpl, threshold=0.70, scale=f_sc, max_hits=6)
                )
        raw_hits.sort(key=lambda item: item[0], reverse=True)

        # Deduplicate overlapping hits on the same Assist row (keep best score per row)
        dedup_hits: list[tuple[float, Rect]] = []
        min_row_gap = max(24, round(60 * scale))
        for score, local_rect in raw_hits:
            cy = (local_rect[1] + local_rect[3]) // 2
            if any(abs(cy - ((r[1] + r[3]) // 2)) < min_row_gap for _, r in dedup_hits):
                continue
            dedup_hits.append((score, local_rect))

        for score, local_rect in dedup_hits:
            abs_rect = self._offset(list_rect, local_rect)
            is_grand, gnlz_y = self.detect_grand_row(frame, abs_rect)
            if filt.require_grand and not is_grand:
                logger.info(
                    "Assist candidate at y=%d rejected (require_grand=True, row is normal)",
                    abs_rect[1],
                )
                continue

            row_y1 = max(0, (gnlz_y - round(20 * scale)) if gnlz_y is not None else (abs_rect[1] - round(35 * scale)))
            row_y2 = min(frame.shape[0], (gnlz_y + round(265 * scale)) if gnlz_y is not None else (abs_rect[3] + round(150 * scale)))

            # Stage 2: Offline local OCR servant-name verification (rejects look-alike servants)
            ocr_ok, ocr_text, ocr_conf = self._verify_servant_name_ocr(
                frame, abs_rect, expected_names, score, is_grand=is_grand
            )
            if not ocr_ok:
                logger.info(
                    "Assist OCR rejected candidate at y=%d (grand=%s, face=%.3f, ocr=%r conf=%.2f, expected=%s)",
                    abs_rect[1],
                    is_grand,
                    score,
                    ocr_text,
                    ocr_conf or 0.0,
                    expected_names,
                )
                continue

            if filt.only_friend and not self._check_friend_row(frame, row_y1, row_y2):
                continue

            if is_grand and gnlz_y is not None:
                if grand_req_ces and self._match_grand_ces_any_slot(frame, gnlz_y, grand_req_ces) is None:
                    continue
                if (
                    filt.require_grand
                    and filt.require_bond_np50
                    and not self._check_grand_bond_np50(frame, gnlz_y)
                ):
                    continue
            elif filt.mode == "servant_ce" and ce_tpls:
                ce_rect = self._find_ce_below_face(frame, abs_rect, ce_tpls)
                if ce_rect is None:
                    continue
                if filt.require_full_ce and not self._check_mlb_star(frame, ce_rect):
                    continue

            if (
                filt.check_td_lv
                and filt.min_td_lv > 1
                and not self._check_np_level(frame, row_y1, row_y2, filt.min_td_lv)
            ):
                continue

            if any(lv > 0 for lv in filt.min_skill_lvs[:3]) and not self._check_row_skills_min(
                frame, row_y1, row_y2, filt.min_skill_lvs
            ):
                continue

            cx = (abs_rect[0] + abs_rect[2]) // 2
            cy = (abs_rect[1] + abs_rect[3]) // 2
            prefix = "Assist Grand Hit" if is_grand else "Assist Hit"
            label = f"{prefix} ({ocr_text})" if ocr_text else prefix
            return AssistMatch(
                click_pos=(cx, cy),
                score=score,
                boxes=[DetectionBox(label, abs_rect, score, category="assist")],
                ocr_text=ocr_text,
                ocr_score=ocr_conf,
                is_grand=is_grand,
            )

        return None

    def is_scrolled_to_bottom(self, frame: np.ndarray, limit_ratio: float = 0.94) -> bool:
        tpl = load_image(self.ui_dir / "scrollbar.png")
        if tpl is None:
            return True
        roi_rect = self.mapper.get_roi("assist_scrollbar")
        roi = crop_roi(frame, roi_rect)
        # scrollbar.png native resolution is 1788x1006
        scale = self.mapper.metrics.scale * (1920.0 / 1788.0)
        hit = match_template(roi, tpl, threshold=0.80, scale=scale)
        if hit is None:
            return True
        _, local_rect = hit
        roi_h = max(1, roi.shape[0])
        bottom_ratio = local_rect[3] / roi_h
        return bottom_ratio >= limit_ratio

    def _load_servant_face_templates(self, svt_id: int) -> list[np.ndarray]:
        paths = self.atlas_cache.list_entity_assets("servant", svt_id, "faces")
        loaded: list[np.ndarray] = []
        for p in paths.values():
            img = load_image(p)
            if img is not None:
                # Crop central face region to avoid top ATK text & bottom stars/grail overlays
                h, w = img.shape[:2]
                crop = img[int(h * 0.22) : int(h * 0.78), int(w * 0.18) : int(w * 0.82)]
                loaded.append(crop)
        return loaded

    def _load_ce_templates(self, ce_id: int) -> list[np.ndarray]:
        paths = self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face")
        loaded: list[np.ndarray] = []
        for p in paths.values():
            img = load_image(p)
            if img is not None:
                # Crop unobstructed left-center CE art (avoids bottom-right MLB star badge)
                h, w = img.shape[:2]
                crop = img[int(h * 0.10) : int(h * 0.88), int(w * 0.08) : int(w * 0.78)]
                loaded.append(crop)
        return loaded

    def _resolve_grand_required_ces(self, filt: AssistFilter) -> list[tuple[int, bool]]:
        """Return `(ce_id, require_mlb)` for all independently enabled CEs on a Grand Support."""
        reqs: list[tuple[int, bool]] = []
        if filt.check_ce and filt.ce_id is not None:
            reqs.append((filt.ce_id, filt.require_full_ce))
        if filt.require_grand and filt.check_bond_ce and filt.bond_ce_id is not None:
            reqs.append((filt.bond_ce_id, False))
        if filt.require_grand and filt.check_reward_ce and filt.reward_ce_id is not None:
            reqs.append((filt.reward_ce_id, filt.require_full_ce))
        return reqs

    def _resolve_grand_extra_only_ces(self, filt: AssistFilter) -> list[tuple[int, bool]]:
        """Extra Grand CE checks explicitly enabled even if mode == 'servant_only'."""
        if not filt.require_grand:
            return []
        reqs: list[tuple[int, bool]] = []
        if filt.check_bond_ce and filt.bond_ce_id is not None:
            reqs.append((filt.bond_ce_id, False))
        if filt.check_reward_ce and filt.reward_ce_id is not None:
            reqs.append((filt.reward_ce_id, filt.require_full_ce))
        return reqs

    def _match_grand_ces_any_slot(
        self,
        frame: np.ndarray,
        gnlz_y: int,
        required_ces: list[tuple[int, bool]],
    ) -> tuple[float, Rect] | None:
        """Match 1..3 required CEs against ANY distinct slots `(0, 1, 2)` of a Grand Assist row.

        Allows Grand CEs to appear in any slot order (e.g. Teatime in Slot 1 or Slot 3).
        """
        if not required_ces:
            return None

        # Gather valid (slot_idx, score, rect) candidates per required CE
        per_ce_candidates: list[list[tuple[int, float, Rect]]] = []
        for ce_id, need_mlb in required_ces:
            tpls = self._load_grand_ce_templates(ce_id)
            if not tpls:
                continue
            slot_hits: list[tuple[int, float, Rect]] = []
            for slot_idx in (0, 1, 2):
                hit = self._find_ce_in_grand_column(frame, gnlz_y, tpls, slot_index=slot_idx)
                if hit is None:
                    continue
                sc, rect = hit
                if need_mlb and not self._check_mlb_star(frame, rect):
                    continue
                slot_hits.append((slot_idx, sc, rect))
            if not slot_hits:
                return None
            per_ce_candidates.append(slot_hits)

        if not per_ce_candidates:
            return None

        # Find highest-scoring distinct-slot assignment over the 3 Grand CE slots
        best_total = -1.0
        best_first_rect: Rect | None = None

        def _backtrack(
            idx: int, used: set[int], acc_score: float, first_rect: Rect | None
        ) -> None:
            nonlocal best_total, best_first_rect
            if idx == len(per_ce_candidates):
                if acc_score > best_total:
                    best_total = acc_score
                    best_first_rect = first_rect
                return
            for slot_idx, sc, rect in per_ce_candidates[idx]:
                if slot_idx in used:
                    continue
                used.add(slot_idx)
                _backtrack(idx + 1, used, acc_score + sc, first_rect or rect)
                used.remove(slot_idx)

        _backtrack(0, set(), 0.0, None)
        if best_first_rect is None:
            return None
        return best_total / len(per_ce_candidates), best_first_rect

    def _load_grand_ce_templates(self, ce_id: int) -> list[np.ndarray]:
        """Load middle-strip CE templates tailored for Grand Servant's 3-slot thin CE column."""
        paths = self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face")
        loaded: list[np.ndarray] = []
        for p in paths.values():
            img = load_image(p)
            if img is not None:
                h, w = img.shape[:2]
                # Grand 3-CE strips crop top/bottom edges of equip_face; middle [0.20..0.80] matches ~0.99
                crop = img[int(h * 0.20) : int(h * 0.80), int(w * 0.08) : int(w * 0.78)]
                loaded.append(crop)
        return loaded

    def _find_ce_in_grand_column(
        self,
        frame: np.ndarray,
        gnlz_y: int,
        grand_ce_tpls: list[np.ndarray],
        *,
        slot_index: int = 0,
    ) -> tuple[float, Rect] | None:
        """Match a CE inside slot 0 (normal), 1 (bond), or 2 (reward) of a Grand Assist row."""
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        # Vertical offsets below '概念礼装' top edge (calibrated on 1080p: each strip ~72px tall)
        y_bands = ((22, 114), (92, 184), (160, 258))
        dy1, dy2 = y_bands[max(0, min(2, slot_index))]
        search_rect: Rect = (
            max(0, round(320 * scale + dx)),
            max(0, gnlz_y + round(dy1 * scale)),
            min(frame.shape[1], round(585 * scale + dx)),
            min(frame.shape[0], gnlz_y + round(dy2 * scale)),
        )
        roi = crop_roi(frame, search_rect)
        for tpl in grand_ce_tpls:
            for ce_sc in (scale * 1.56, scale * 1.62):
                hit = match_template(roi, tpl, threshold=0.68, scale=ce_sc)
                if hit is not None:
                    return hit[0], self._offset(search_rect, hit[1])
        return None

    def _check_grand_bond_np50(self, frame: np.ndarray, gnlz_y: int) -> bool:
        """Return True if the Grand Servant's Bond CE slot shows the orange NP50% sword icon."""
        tpl = load_image(self.shared_dir / "grand_bond_np50.png")
        msk = load_image(self.shared_dir / "grand_bond_np50_mask.png")
        if tpl is None:
            return True
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        icon_rect: Rect = (
            max(0, round(320 * scale + dx)),
            max(0, gnlz_y + round(88 * scale)),
            min(frame.shape[1], round(405 * scale + dx)),
            min(frame.shape[0], gnlz_y + round(176 * scale)),
        )
        roi = crop_roi(frame, icon_rect)
        return match_template(roi, tpl, mask=msk, threshold=0.68, scale=scale) is not None

    def _find_ce_below_face(
        self, frame: np.ndarray, face_rect: Rect, ce_tpls: list[np.ndarray]
    ) -> Rect | None:
        scale = self.mapper.metrics.scale
        ce_scale = scale * (242.0 / 150.0)
        search_rect: Rect = (
            max(0, face_rect[0] - round(60 * scale)),
            face_rect[3] - round(10 * scale),
            min(frame.shape[1], face_rect[2] + round(60 * scale)),
            min(frame.shape[0], face_rect[3] + round(160 * scale)),
        )
        roi = crop_roi(frame, search_rect)
        for tpl in ce_tpls:
            hit = match_template(roi, tpl, threshold=0.66, scale=ce_scale)
            if hit is not None:
                return self._offset(search_rect, hit[1])
        return None

    def _check_mlb_star(self, frame: np.ndarray, ce_rect: Rect) -> bool:
        star_tpl = load_image(self.shared_dir / "star.png")
        star_mask = load_image(self.shared_dir / "starMask.png")
        if star_tpl is None:
            return True
        scale = self.mapper.metrics.scale
        star_rect: Rect = (
            max(0, ce_rect[2] - round(60 * scale)),
            max(0, ce_rect[3] - round(55 * scale)),
            min(frame.shape[1], ce_rect[2] + round(78 * scale)),
            min(frame.shape[0], ce_rect[3] + round(35 * scale)),
        )
        roi = crop_roi(frame, star_rect)
        return match_template(roi, star_tpl, mask=star_mask, threshold=0.72, scale=scale) is not None

    def _resolve_expected_servant_names(
        self, svt_id: int, fallback_name: str | None = None
    ) -> list[str]:
        """Fetch official in-game servant name(s) for the active server from Atlas cache."""
        names: list[str] = []
        server = self.mapper.server
        ent = self.atlas_cache.get_entity("servant", svt_id, server)
        if ent is not None:
            if ent.name:
                names.append(ent.name)
            if server == "CN" and ent.name_cn and ent.name_cn not in names:
                names.append(ent.name_cn)
            if ent.meta_path and ent.meta_path.exists():
                try:
                    meta = json.loads(ent.meta_path.read_text(encoding="utf-8"))
                    for key in ("name", "originalName"):
                        val = meta.get(key)
                        if isinstance(val, str) and val.strip() and val not in names:
                            names.append(val)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Failed to parse servant meta %s: %s", ent.meta_path, exc)
        if not names and fallback_name:
            names.append(fallback_name)
        return names

    def _verify_servant_name_ocr(
        self,
        frame: np.ndarray,
        face_abs_rect: Rect,
        expected_names: list[str],
        face_score: float,
        *,
        is_grand: bool = False,
    ) -> tuple[bool, str | None, float | None]:
        """Stage 2 offline local OCR confirmation on the candidate's Assist row name banner."""
        if not expected_names:
            return True, None, None
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        ocr_text, ocr_conf = LocalOcrEngine.read_assist_servant_name(
            frame,
            face_abs_rect,
            scale,
            dx=dx,
            server=self.mapper.server,
            is_grand=is_grand,
        )
        if not ocr_text:
            # No readable dark-navy name strip (e.g. clipped edge or synthetic frame without banner)
            return True, None, None

        matched, sim = servant_name_matches(ocr_text, expected_names)
        if matched:
            return True, ocr_text, round(min(ocr_conf, sim), 3)

        # Clearly read a DIFFERENT servant's name (e.g. '伊吹童子' or '坂田金時' != 'ロウヒ') -> REJECT!
        if ocr_conf >= 0.45:
            return False, ocr_text, round(ocr_conf, 3)

        # Very low-confidence garbled read: only accept if face match itself is exceptionally strong
        if face_score >= 0.84:
            return True, ocr_text, round(ocr_conf, 3)
        return False, ocr_text, round(ocr_conf, 3)

    def _check_friend_row(self, frame: np.ndarray, row_y1: int, row_y2: int | None = None) -> bool:
        tpl = load_image(self.ui_dir / "is_friend.png")
        if tpl is None:
            return True
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        # Green friend handshake icon sits at the bottom-right of each Assist row (virtual x=1672..1776)
        x1 = max(0, round(1580 * scale + dx))
        x2 = min(frame.shape[1], round(1840 * scale + dx))
        y2 = min(
            frame.shape[0],
            (row_y2 + round(80 * scale)) if row_y2 is not None else (row_y1 + round(310 * scale)),
        )
        roi = crop_roi(frame, (x1, max(0, row_y1), max(x1 + 2, x2), max(row_y1 + 2, y2)))
        for mul in (1.0, 1.15, 1.25):
            if match_template(roi, tpl, threshold=0.65, scale=scale * mul) is not None:
                return True
        return False

    def _check_np_level(
        self, frame: np.ndarray, row_y1: int, row_y2: int, min_td_lv: int
    ) -> bool:
        scale = self.mapper.metrics.scale
        x1 = round(380 * scale + self.mapper.metrics.dx)
        x2 = min(frame.shape[1], round(1260 * scale + self.mapper.metrics.dx))
        roi = crop_roi(frame, (max(0, x1), row_y1, max(x1 + 2, x2), row_y2))
        best_lv: int | None = None
        best_score = -1.0
        for lv in range(1, 6):
            tpl = load_image(self.ui_dir / "np_level" / f"level{lv}.png")
            if tpl is None:
                continue
            hit = match_template(roi, tpl, threshold=0.66, scale=scale)
            if hit is not None and hit[0] > best_score:
                best_score = hit[0]
                best_lv = lv
        return best_lv is not None and best_lv >= min_td_lv

    def _check_row_skills_min(
        self, frame: np.ndarray, row_y1: int, row_y2: int, min_skill_lvs: list[int]
    ) -> bool:
        # Check Lv.10 per required skill slot using calibrated 0.90x scale on shared 10.png
        tpl_10 = load_image(self.shared_dir / "10.png")
        if tpl_10 is None:
            return True
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        # Exact virtual X bands for S1 / S2 / S3 skill level badges on 1920x1080 Assist rows
        slot_x_bands = [(1225, 1300), (1295, 1368), (1365, 1445)]
        for idx, min_lv in enumerate(min_skill_lvs[:3]):
            if min_lv < 10:
                continue
            vx1, vx2 = slot_x_bands[idx]
            rx1 = max(0, round(vx1 * scale + dx))
            rx2 = min(frame.shape[1], round(vx2 * scale + dx))
            roi = crop_roi(frame, (rx1, row_y1, max(rx1 + 2, rx2), row_y2))
            found = any(
                match_template(roi, tpl_10, threshold=0.70, scale=scale * mul) is not None
                for mul in (0.90, 1.0)
            )
            if not found:
                return False
        return True

    @staticmethod
    def _offset(base: Rect, local: Rect) -> Rect:
        return (
            base[0] + local[0],
            base[1] + local[1],
            base[0] + local[2],
            base[1] + local[3],
        )
