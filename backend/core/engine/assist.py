"""Assist (Support) list matcher using Atlas cached servant faces & CE icons."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import PROJECT_ROOT
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper, Rect
from backend.core.engine.append_skills import append_differences
from backend.core.laplace.models import AssistFilter
from backend.core.vision.append_skills import (
    SkillViewMode,
    detect_assist_skill_mode,
    read_assist_row_append_levels,
)
from backend.core.vision.class_board import full_support_rows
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


@dataclass(slots=True)
class AssistCandidateTrace:
    """Detailed per-row evaluation record captured during an Assist List scan."""

    row_index: int
    y: int
    face_score: float | None = None
    is_grand: bool = False
    gnlz_y: int | None = None
    grand_detail: dict[str, Any] = field(default_factory=dict)
    ocr_text: str | None = None
    ocr_conf: float | None = None
    ocr_ok: bool | None = None
    friend_ok: bool | None = None
    friend_score: float | None = None
    ce_ok: bool | None = None
    ce_detail: list[dict[str, Any]] = field(default_factory=list)
    bond_np50_ok: bool | None = None
    bond_np50_score: float | None = None
    np_ok: bool | None = None
    detected_np_lv: int | None = None
    np_scores: dict[int, float] = field(default_factory=dict)
    skills_ok: bool | None = None
    skill_scores: dict[str, float | None] = field(default_factory=dict)
    accepted: bool = False
    reject_code: str | None = None
    reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AssistScanReport:
    """Structured summary of a single `AssistMatcher.find_match` frame evaluation."""

    mode: str
    server: str
    frame_size: tuple[int, int]
    scale: float
    svt_id: int | None = None
    svt_name: str | None = None
    expected_names: list[str] = field(default_factory=list)
    active_tab: str | None = None
    svt_template_count: int = 0
    ce_template_counts: dict[str, int] = field(default_factory=dict)
    best_raw_face_score: float | None = None
    grand_headers_found: int = 0
    list_empty: bool = False
    empty_detail: dict[str, Any] = field(default_factory=dict)
    matched: bool = False
    append_unknown: list[str] = field(default_factory=list)
    candidates: list[AssistCandidateTrace] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "server": self.server,
            "frame_size": list(self.frame_size),
            "scale": round(self.scale, 4),
            "svt_id": self.svt_id,
            "svt_name": self.svt_name,
            "expected_names": self.expected_names,
            "active_tab": self.active_tab,
            "svt_template_count": self.svt_template_count,
            "ce_template_counts": self.ce_template_counts,
            "best_raw_face_score": (
                round(self.best_raw_face_score, 3)
                if self.best_raw_face_score is not None
                else None
            ),
            "grand_headers_found": self.grand_headers_found,
            "list_empty": self.list_empty,
            "empty_detail": self.empty_detail,
            "matched": self.matched,
            "note": self.note,
            "candidates": [c.to_dict() for c in self.candidates],
        }

    def concise_reject_summary(self) -> str | None:
        """Short Chinese summary of rejected candidates suitable for live UI logs."""
        rejected = [c for c in self.candidates if not c.accepted and c.reject_reason]
        if not rejected:
            if self.note:
                return self.note
            if self.mode in ("servant_ce", "servant_only") and self.svt_template_count == 0:
                return "缺少目标从者头像模板缓存"
            return None
        parts: list[str] = []
        for idx, c in enumerate(rejected[:3], 1):
            parts.append(f"#{idx} {c.reject_reason}")
        if len(rejected) > 3:
            parts.append(f"等 {len(rejected)} 项")
        return "；".join(parts)


class AssistMatcher:
    """Finds a matching support row on the Assist List screen per `AssistFilter`."""

    # Reference 1920x1080 region covering the scrollable support list
    ASSIST_LIST_RECT = (80, 235, 1840, 1050)
    # Left column containing servant faces & CE thumbnails (prevents spurious full-row hits)
    FACE_COL_RECT = (60, 235, 340, 1050)
    # Column immediately right of face containing Grand Servant '概念礼装' header & 3 CE slots
    GRAND_HEADER_COL_RECT = (295, 230, 505, 1020)
    # Center band where FGO displays empty-list notices ('設定条件に該当する対象がありません。' / '没有符合设定条件的对象。')
    NO_ASSIST_RECT = (220, 340, 1700, 840)
    # Right-side column where support rows render '最終ログイン' / '最后登录'
    ASSIST_EXISTS_COL_RECT = (1320, 235, 1860, 1050)
    # Support row card body regions (Row 1 and full list) excluding the portrait column
    ROW1_CARD_BODY_RECT = (340, 265, 1780, 485)
    LIST_CARD_BODY_RECT = (340, 265, 1780, 960)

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
        self.read_append: Callable[[Rect], list[int | None]] | None = None
        self.last_scan_report: AssistScanReport | None = None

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

    def get_skill_toggle_point(self) -> tuple[int, int]:
        return self.mapper.get_point("assist_skill_toggle")

    def detect_skill_mode(self, frame: np.ndarray) -> SkillViewMode:
        return detect_assist_skill_mode(frame, self.mapper)

    def read_row_append_levels(
        self, frame: np.ndarray, row_y1: int, row_y2: int
    ) -> list[int | None]:
        return read_assist_row_append_levels(
            frame,
            self.mapper,
            row_y1,
            row_y2,
            shared_dir=self.shared_dir,
        )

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

    def _detect_grand_row_detail(
        self, frame: np.ndarray, face_abs_rect: Rect
    ) -> tuple[bool, int | None, dict[str, Any]]:
        """Detect whether the Assist row at `face_abs_rect` is a Grand Servant row with diagnostics.

        Note: `face_abs_rect` comes from the central `[0.22..0.78]` cropped face template, so
        `face_abs_rect[1]` sits ~52-62px below the top edge of the portrait & '概念礼装' header.
        Searching `gy1 = face_abs_rect[1] - 110*scale` keeps generous top margin while staying
        well below the previous row's header (row pitch is ~300px).
        """
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        h, w = frame.shape[:2]
        detail: dict[str, Any] = {}

        # Primary cue: static '概念礼装' header immediately right of a Grand portrait
        gnlz_tpl = load_image(self.ui_dir / "grand_gnlz.png")
        if gnlz_tpl is not None:
            gx1 = max(0, round(295 * scale + dx))
            gx2 = min(w, round(505 * scale + dx))
            gy1 = max(0, face_abs_rect[1] - round(110 * scale))
            gy2 = min(h, face_abs_rect[1] + round(70 * scale))
            detail["gnlz_roi"] = [gx1, gy1, gx2, gy2]
            if gx2 > gx1 + 4 and gy2 > gy1 + 4:
                roi = crop_roi(frame, (gx1, gy1, gx2, gy2))
                raw_hit = match_template(roi, gnlz_tpl, threshold=0.0, scale=scale)
                if raw_hit is not None:
                    detail["gnlz_score"] = round(raw_hit[0], 3)
                    detail["gnlz_hit_y"] = gy1 + raw_hit[1][1]
                    if raw_hit[0] >= 0.66:
                        return True, gy1 + raw_hit[1][1], detail

        # Secondary cue: 'Grand Servant' cyan bar below the portrait (grayscale-matched for animation resilience)
        badge_tpl = load_image(self.shared_dir / "grand_servant_badge.png", gray=True)
        if badge_tpl is not None:
            bx1 = max(0, face_abs_rect[0] - round(35 * scale))
            bx2 = min(w, face_abs_rect[2] + round(35 * scale))
            by1 = max(0, face_abs_rect[3] - round(35 * scale))
            by2 = min(h, face_abs_rect[3] + round(115 * scale))
            if bx2 > bx1 + 4 and by2 > by1 + 4:
                roi = crop_roi(frame, (bx1, by1, bx2, by2))
                raw_hit = match_template(roi, badge_tpl, threshold=0.0, scale=scale, gray=True)
                if raw_hit is not None:
                    detail["badge_score"] = round(raw_hit[0], 3)
                    if raw_hit[0] >= 0.68:
                        badge_abs_y = by1 + raw_hit[1][1]
                        # Badge sits ~235px below '概念礼装' top edge (fallback: ~58px above cropped face_y1)
                        est_gnlz_y = max(0, badge_abs_y - round(235 * scale))
                        return True, est_gnlz_y, detail

        return False, None, detail

    def detect_grand_row(self, frame: np.ndarray, face_abs_rect: Rect) -> tuple[bool, int | None]:
        """Detect whether the Assist row at `face_abs_rect` is a Grand Servant row.

        Returns `(is_grand, header_y_abs)` where `header_y_abs` is the top Y of the Grand 3-CE
        '概念礼装' label (used to locate Top / Bond / Reward CE slots accurately).
        """
        is_grand, gnlz_y, _ = self._detect_grand_row_detail(frame, face_abs_rect)
        return is_grand, gnlz_y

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

    def is_assist_list_empty(
        self, frame: np.ndarray
    ) -> tuple[bool, str | None, dict[str, Any]]:
        """Detect whether the current Assist List tab has zero selectable support rows.

        Combines:
        1. Direct template matching of FGO's empty-list notice (`no_assist.png`, JP & CN).
        2. Fast bright-card presence check in Row 1 / full list body.
        3. Positive support-row cues (`assist_exists.png`, Grand `grand_gnlz.png`) before
           concluding a real dark backdrop is empty (ignores all-black synthetic frames).
        """
        scale = self.mapper.metrics.scale
        detail: dict[str, Any] = {}
        if scale <= 0 or frame is None or frame.size == 0:
            return False, None, detail

        # 1. Explicit empty-list notice ('設定条件に該当する対象がありません。' / '没有符合设定条件的对象。')
        no_assist_tpl = load_image(self.ui_dir / "no_assist.png", gray=True)
        if no_assist_tpl is not None:
            notice_rect = self.mapper.map_rect(self.NO_ASSIST_RECT, "center")
            notice_roi = crop_roi(frame, notice_rect)
            best_no_assist: float | None = None
            for mul in (0.72, 0.85, 1.0):
                probe = match_template(
                    notice_roi, no_assist_tpl, threshold=0.0, scale=scale * mul, gray=True
                )
                if probe is not None and (best_no_assist is None or probe[0] > best_no_assist):
                    best_no_assist = probe[0]
            if best_no_assist is not None:
                detail["no_assist_score"] = round(best_no_assist, 3)
                if best_no_assist >= 0.72:
                    return True, "助战列表为空（无符合条件的助战）", detail

        # 2. Fast card-body brightness check: any real support row renders a light panel
        row1_roi = crop_roi(frame, self.mapper.map_rect(self.ROW1_CARD_BODY_RECT, "center"))
        list_roi = crop_roi(frame, self.mapper.map_rect(self.LIST_CARD_BODY_RECT, "center"))
        if row1_roi.size == 0 or list_roi.size == 0:
            return False, None, detail

        row1_hsv = cv2.cvtColor(row1_roi, cv2.COLOR_BGR2HSV)
        list_hsv = cv2.cvtColor(list_roi, cv2.COLOR_BGR2HSV)
        row1_card_ratio = float(
            ((row1_hsv[:, :, 2] >= 165) & (row1_hsv[:, :, 1] <= 110)).mean()
        )
        full_card_ratio = float(
            ((list_hsv[:, :, 2] >= 165) & (list_hsv[:, :, 1] <= 110)).mean()
        )
        median_v = float(np.median(list_hsv[:, :, 2]))
        center_roi = crop_roi(frame, self.mapper.map_rect((240, 400, 1680, 760), "center"))
        center_white_ratio = 0.0
        if center_roi.size > 0:
            center_hsv = cv2.cvtColor(center_roi, cv2.COLOR_BGR2HSV)
            center_white_ratio = float(
                ((center_hsv[:, :, 2] >= 210) & (center_hsv[:, :, 1] <= 45)).mean()
            )

        detail.update(
            {
                "row1_card_ratio": round(row1_card_ratio, 3),
                "full_card_ratio": round(full_card_ratio, 3),
                "median_v": round(median_v, 1),
                "center_white_ratio": round(center_white_ratio, 4),
            }
        )

        if row1_card_ratio >= 0.12 or full_card_ratio >= 0.12:
            return False, None, detail

        # Ignore all-black synthetic test frames unless `no_assist.png` explicitly matched above
        if median_v < 8.0 and center_white_ratio < 0.002:
            return False, None, detail

        # 3. Positive row cues double-check (handles unusually dark/tinted rows)
        exists_tpl = load_image(self.ui_dir / "assist_exists.png", gray=True)
        if exists_tpl is not None:
            exists_rect = self.mapper.map_rect(self.ASSIST_EXISTS_COL_RECT, "center")
            exists_roi = crop_roi(frame, exists_rect)
            best_exists: float | None = None
            for mul in (0.72, 0.85, 1.0):
                probe = match_template(
                    exists_roi, exists_tpl, threshold=0.0, scale=scale * mul, gray=True
                )
                if probe is not None and (best_exists is None or probe[0] > best_exists):
                    best_exists = probe[0]
            if best_exists is not None:
                detail["assist_exists_score"] = round(best_exists, 3)
                if best_exists >= 0.72:
                    return False, None, detail

        if self._find_grand_headers(frame):
            detail["grand_headers_present"] = True
            return False, None, detail

        return True, "助战列表为空（当前页无可选助战）", detail

    def find_match(
        self,
        frame: np.ndarray,
        filt: AssistFilter,
        *,
        append_frame: np.ndarray | None = None,
        skip_active_skills: bool = False,
        skip_append: bool = False,
    ) -> AssistMatch | None:
        scale = self.mapper.metrics.scale
        fh, fw = frame.shape[:2]
        report = AssistScanReport(
            mode=filt.mode,
            server=self.mapper.server,
            frame_size=(fw, fh),
            scale=scale,
            svt_id=filt.svt_id,
            svt_name=filt.svt_name,
            active_tab=self.detect_active_class_tab(frame),
        )
        self.last_scan_report = report

        is_empty, empty_reason, empty_detail = self.is_assist_list_empty(frame)
        report.list_empty = is_empty
        report.empty_detail = empty_detail
        if is_empty:
            report.note = empty_reason or "助战列表为空"
            logger.info(
                "Assist list detected empty (mode=%s, tab=%s, detail=%s)",
                filt.mode,
                report.active_tab,
                empty_detail,
            )
            return None

        check_full_board = filt.check_full_class_board
        if check_full_board and self.mapper.server != "JP":
            report.note = "仅支持日服普通满树检测"
            return None
        full_rows = full_support_rows(frame) if check_full_board else []
        if check_full_board and not full_rows:
            report.note = "未识别到普通满树 +62"
            return None

        def board_ok(trace: AssistCandidateTrace, center: int) -> bool:
            if not check_full_board or any(abs(y - center) <= 85 * scale for y in full_rows):
                return True
            trace.reject_code = "board_unverified"
            trace.reject_reason = "无法确认普通满树 +62"
            return False

        # Mode 1: "any" -> click first support row (or first matching Grand row if require_grand)
        if filt.mode == "any":
            if filt.require_grand:
                headers = self._find_grand_headers(frame)
                report.grand_headers_found = len(headers)
                for row_idx, (score, hdr_rect) in enumerate(headers, 1):
                    gnlz_y = hdr_rect[1]
                    row_y1 = max(0, gnlz_y - round(20 * scale))
                    row_y2 = min(fh, gnlz_y + round(265 * scale))
                    trace = AssistCandidateTrace(
                        row_index=row_idx,
                        y=gnlz_y,
                        is_grand=True,
                        gnlz_y=gnlz_y,
                        grand_detail={"gnlz_score": round(score, 3)},
                    )
                    report.candidates.append(trace)

                    if filt.only_friend:
                        fr_ok, fr_sc = self._check_friend_row_detail(frame, row_y1, row_y2)
                        trace.friend_ok = fr_ok
                        trace.friend_score = fr_sc
                        if not fr_ok:
                            trace.reject_code = "not_friend"
                            trace.reject_reason = "非好友"
                            continue
                    if filt.require_grand and filt.require_bond_np50:
                        np50_ok, np50_sc = self._check_grand_bond_np50_detail(frame, gnlz_y)
                        trace.bond_np50_ok = np50_ok
                        trace.bond_np50_score = np50_sc
                        if not np50_ok:
                            trace.reject_code = "no_bond_np50"
                            trace.reject_reason = "无羁绊NP50%"
                            continue
                    if not board_ok(trace, gnlz_y + round(200 * scale)):
                        continue
                    trace.accepted = True
                    report.matched = True
                    cx = round(650 * scale + self.mapper.metrics.dx)
                    cy = min(fh - 10, gnlz_y + round(120 * scale))
                    return AssistMatch(
                        click_pos=(cx, cy),
                        score=score,
                        boxes=[DetectionBox("Assist Grand(Any)", hdr_rect, score, category="assist")],
                        is_grand=True,
                    )
                if not headers:
                    report.note = "当前页未检测到冠位助战"
                return None

            report.matched = True
            pos = self.mapper.map_point((650, 360), "assistHead")
            if check_full_board:
                # Aim at the card body, never the score button itself. A partial
                # top row can have its center hidden behind the fixed tab bar.
                pos = (pos[0], max(round(300 * scale), full_rows[0] - round(90 * scale)))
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
                report.ce_template_counts[str(filt.ce_id)] = len(ce_tpls)
                ce_scales = (scale * (236.0 / 150.0), scale * (242.0 / 150.0))
                raw_ce_hits: list[tuple[float, Rect]] = []
                for tpl in ce_tpls:
                    ce_mask = self._build_event_safe_ce_mask(tpl, x_lo=0.06, x_hi=0.78)
                    for ce_sc in ce_scales:
                        hits = match_template_all(
                            list_roi,
                            tpl,
                            mask=ce_mask,
                            threshold=0.70,
                            scale=ce_sc,
                            max_hits=6,
                        )
                        for sc, local_rect in hits:
                            patch = crop_roi(list_roi, local_rect)
                            if self._masked_color_similarity(patch, tpl, ce_mask) < 0.68:
                                continue
                            raw_ce_hits.append((sc, local_rect))
                raw_ce_hits.sort(key=lambda item: item[0], reverse=True)
                dedup_ce_hits: list[tuple[float, Rect]] = []
                min_ce_gap = max(24, round(60 * scale))
                for sc, local_rect in raw_ce_hits:
                    cy_local = (local_rect[1] + local_rect[3]) // 2
                    if any(
                        abs(cy_local - ((r[1] + r[3]) // 2)) < min_ce_gap
                        for _, r in dedup_ce_hits
                    ):
                        continue
                    dedup_ce_hits.append((sc, local_rect))
                for row_idx, (score, local_rect) in enumerate(dedup_ce_hits, 1):
                    abs_rect = self._offset(list_rect, local_rect)
                    trace = AssistCandidateTrace(row_index=row_idx, y=abs_rect[1], is_grand=False)
                    report.candidates.append(trace)
                    if filt.require_full_ce:
                        mlb_ok, mlb_sc = self._check_mlb_star_detail(frame, abs_rect)
                        trace.ce_detail.append(
                            {"ce_id": filt.ce_id, "score": round(score, 3), "mlb_ok": mlb_ok, "mlb_score": mlb_sc}
                        )
                        if not mlb_ok:
                            trace.ce_ok = False
                            trace.reject_code = "ce_not_mlb"
                            trace.reject_reason = "礼装未满破"
                            continue
                    row_y1 = max(0, abs_rect[1] - round(150 * scale))
                    row_y2 = min(fh, abs_rect[3] + round(40 * scale))
                    if filt.only_friend:
                        fr_ok, fr_sc = self._check_friend_row_detail(frame, row_y1, row_y2)
                        trace.friend_ok = fr_ok
                        trace.friend_score = fr_sc
                        if not fr_ok:
                            trace.reject_code = "not_friend"
                            trace.reject_reason = "非好友"
                            continue
                    trace.ce_ok = True
                    if not board_ok(trace, (abs_rect[1] + abs_rect[3]) // 2):
                        continue
                    trace.accepted = True
                    report.matched = True
                    cx = (abs_rect[0] + abs_rect[2]) // 2
                    cy = (abs_rect[1] + abs_rect[3]) // 2
                    return AssistMatch(
                        click_pos=(cx, cy),
                        score=score,
                        boxes=[DetectionBox("Assist CE", abs_rect, score, category="assist")],
                    )

            # Search Grand Servant rows across all 3 CE slots (order-independent!)
            if grand_req_ces:
                headers = self._find_grand_headers(frame)
                report.grand_headers_found = len(headers)
                for row_idx, (h_score, hdr_rect) in enumerate(headers, 1):
                    gnlz_y = hdr_rect[1]
                    row_y1 = max(0, gnlz_y - round(20 * scale))
                    row_y2 = min(fh, gnlz_y + round(265 * scale))
                    trace = AssistCandidateTrace(
                        row_index=row_idx,
                        y=gnlz_y,
                        is_grand=True,
                        gnlz_y=gnlz_y,
                        grand_detail={"gnlz_score": round(h_score, 3)},
                    )
                    report.candidates.append(trace)
                    if filt.only_friend:
                        fr_ok, fr_sc = self._check_friend_row_detail(frame, row_y1, row_y2)
                        trace.friend_ok = fr_ok
                        trace.friend_score = fr_sc
                        if not fr_ok:
                            trace.reject_code = "not_friend"
                            trace.reject_reason = "非好友"
                            continue
                    if filt.require_grand and filt.require_bond_np50:
                        np50_ok, np50_sc = self._check_grand_bond_np50_detail(frame, gnlz_y)
                        trace.bond_np50_ok = np50_ok
                        trace.bond_np50_score = np50_sc
                        if not np50_ok:
                            trace.reject_code = "no_bond_np50"
                            trace.reject_reason = "无羁绊NP50%"
                            continue
                    ce_hit, ce_details, ce_reason = self._match_grand_ces_any_slot_detail(
                        frame, gnlz_y, grand_req_ces
                    )
                    trace.ce_detail = ce_details
                    trace.ce_ok = ce_hit is not None
                    if ce_hit is None:
                        trace.reject_code = "grand_ce_mismatch"
                        trace.reject_reason = ce_reason or "冠位礼装不匹配"
                        continue
                    if not board_ok(trace, gnlz_y + round(200 * scale)):
                        continue
                    trace.accepted = True
                    report.matched = True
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

        # Mode 3 & 4: "servant_only" / "servant_ce" (Atlas face 128x128 -> ~222..242px on 1080p)
        if filt.svt_id is None:
            report.note = "剧本未指定助战从者 ID"
            return None

        svt_tpls = self._load_servant_face_templates(filt.svt_id)
        report.svt_template_count = len(svt_tpls)
        expected_names = self._resolve_expected_servant_names(filt.svt_id, filt.svt_name)
        report.expected_names = expected_names
        ce_tpls = (
            self._load_ce_templates(filt.ce_id)
            if (filt.mode == "servant_ce" and filt.check_ce and filt.ce_id is not None)
            else []
        )
        if filt.ce_id is not None and filt.mode == "servant_ce" and filt.check_ce:
            report.ce_template_counts[str(filt.ce_id)] = len(ce_tpls)
        grand_req_ces = (
            self._resolve_grand_required_ces(filt)
            if filt.mode == "servant_ce"
            else self._resolve_grand_extra_only_ces(filt)
        )
        for cid, _ in grand_req_ces:
            if str(cid) not in report.ce_template_counts:
                report.ce_template_counts[str(cid)] = len(self._load_grand_ce_templates(cid))

        face_scales = (
            scale * (222.0 / 128.0),
            scale * (230.0 / 128.0),
            scale * (242.0 / 128.0),
        )

        # Stage 1: Image template pre-screening across all cached ascension faces
        raw_hits: list[tuple[float, Rect]] = []
        best_raw_face: float | None = None
        for tpl in svt_tpls:
            for f_sc in face_scales:
                hits = match_template_all(list_roi, tpl, threshold=0.70, scale=f_sc, max_hits=6)
                if hits:
                    raw_hits.extend(hits)
                    top_sc = hits[0][0]
                    if best_raw_face is None or top_sc > best_raw_face:
                        best_raw_face = top_sc
                else:
                    probe = match_template(list_roi, tpl, threshold=0.0, scale=f_sc)
                    if probe is not None and (best_raw_face is None or probe[0] > best_raw_face):
                        best_raw_face = probe[0]
        report.best_raw_face_score = best_raw_face
        raw_hits.sort(key=lambda item: item[0], reverse=True)

        # Deduplicate overlapping hits on the same Assist row (keep best score per row)
        dedup_hits: list[tuple[float, Rect]] = []
        min_row_gap = max(24, round(60 * scale))
        for score, local_rect in raw_hits:
            cy = (local_rect[1] + local_rect[3]) // 2
            if any(abs(cy - ((r[1] + r[3]) // 2)) < min_row_gap for _, r in dedup_hits):
                continue
            dedup_hits.append((score, local_rect))

        if not dedup_hits:
            if not svt_tpls:
                report.note = f"缺少从者 {filt.svt_id} 头像模板"
            else:
                report.note = (
                    f"当前页未匹配到目标头像（最高相似度 {(best_raw_face or 0.0):.2f} < 0.70）"
                )
            logger.debug(
                "Assist scan: 0 face hits for svt=%s (tpls=%d, best_raw=%.3f, tab=%s)",
                filt.svt_id,
                len(svt_tpls),
                best_raw_face or 0.0,
                report.active_tab,
            )
            return None

        for row_idx, (score, local_rect) in enumerate(dedup_hits, 1):
            abs_rect = self._offset(list_rect, local_rect)
            is_grand, gnlz_y, grand_detail = self._detect_grand_row_detail(frame, abs_rect)
            trace = AssistCandidateTrace(
                row_index=row_idx,
                y=abs_rect[1],
                face_score=round(score, 3),
                is_grand=is_grand,
                gnlz_y=gnlz_y,
                grand_detail=grand_detail,
            )
            report.candidates.append(trace)

            if filt.require_grand and not is_grand:
                trace.reject_code = "not_grand"
                trace.reject_reason = "非冠位助战"
                logger.info(
                    "Assist candidate at y=%d rejected (require_grand=True, row is normal, detail=%s)",
                    abs_rect[1],
                    grand_detail,
                )
                continue

            row_y1 = max(
                0,
                (gnlz_y - round(20 * scale))
                if gnlz_y is not None
                else (abs_rect[1] - round(70 * scale)),
            )
            row_y2 = min(
                fh,
                (gnlz_y + round(265 * scale))
                if gnlz_y is not None
                else (abs_rect[3] + round(150 * scale)),
            )

            # Stage 2: Offline local OCR servant-name verification (rejects look-alike servants)
            ocr_ok, ocr_text, ocr_conf = self._verify_servant_name_ocr(
                frame, abs_rect, expected_names, score, is_grand=is_grand
            )
            trace.ocr_ok = ocr_ok
            trace.ocr_text = ocr_text
            trace.ocr_conf = ocr_conf
            if not ocr_ok:
                trace.reject_code = "ocr_mismatch"
                trace.reject_reason = f"名称不符(OCR「{ocr_text or '?'}」)"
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

            if filt.only_friend:
                fr_ok, fr_sc = self._check_friend_row_detail(frame, row_y1, row_y2)
                trace.friend_ok = fr_ok
                trace.friend_score = fr_sc
                if not fr_ok:
                    trace.reject_code = "not_friend"
                    trace.reject_reason = "非好友"
                    logger.info(
                        "Assist candidate at y=%d rejected (only_friend=True, friend_score=%.3f)",
                        abs_rect[1],
                        fr_sc or 0.0,
                    )
                    continue

            if is_grand and gnlz_y is not None:
                if grand_req_ces:
                    ce_hit, ce_details, ce_reason = self._match_grand_ces_any_slot_detail(
                        frame, gnlz_y, grand_req_ces
                    )
                    trace.ce_detail = ce_details
                    trace.ce_ok = ce_hit is not None
                    if ce_hit is None:
                        trace.reject_code = "grand_ce_mismatch"
                        trace.reject_reason = ce_reason or "礼装不匹配"
                        logger.info(
                            "Assist Grand candidate at y=%d rejected (CE mismatch: %s)",
                            abs_rect[1],
                            ce_details,
                        )
                        continue
                if filt.require_grand and filt.require_bond_np50:
                    np50_ok, np50_sc = self._check_grand_bond_np50_detail(frame, gnlz_y)
                    trace.bond_np50_ok = np50_ok
                    trace.bond_np50_score = np50_sc
                    if not np50_ok:
                        trace.reject_code = "no_bond_np50"
                        trace.reject_reason = "无羁绊NP50%"
                        logger.info(
                            "Assist Grand candidate at y=%d rejected (bond_np50_score=%.3f)",
                            abs_rect[1],
                            np50_sc or 0.0,
                        )
                        continue
            elif filt.mode == "servant_ce" and ce_tpls:
                ce_rect, ce_sc = self._find_ce_below_face_detail(frame, abs_rect, ce_tpls)
                if ce_rect is None:
                    trace.ce_ok = False
                    trace.ce_detail = [{"ce_id": filt.ce_id, "best_score": ce_sc}]
                    trace.reject_code = "ce_mismatch"
                    trace.reject_reason = "礼装不匹配"
                    logger.info(
                        "Assist candidate at y=%d rejected (CE mismatch, best=%.3f)",
                        abs_rect[1],
                        ce_sc or 0.0,
                    )
                    continue
                if filt.require_full_ce:
                    mlb_ok, mlb_sc = self._check_mlb_star_detail(frame, ce_rect)
                    trace.ce_detail = [
                        {"ce_id": filt.ce_id, "score": ce_sc, "mlb_ok": mlb_ok, "mlb_score": mlb_sc}
                    ]
                    if not mlb_ok:
                        trace.ce_ok = False
                        trace.reject_code = "ce_not_mlb"
                        trace.reject_reason = "礼装未满破"
                        logger.info(
                            "Assist candidate at y=%d rejected (CE not MLB, star=%.3f)",
                            abs_rect[1],
                            mlb_sc or 0.0,
                        )
                        continue
                trace.ce_ok = True

            if filt.check_td_lv and filt.min_td_lv > 1:
                np_ok, det_lv, np_scores = self._check_np_level_detail(
                    frame, row_y1, row_y2, filt.min_td_lv
                )
                trace.np_ok = np_ok
                trace.detected_np_lv = det_lv
                trace.np_scores = np_scores
                if not np_ok:
                    trace.reject_code = "np_lv_low"
                    trace.reject_reason = (
                        f"宝具等级不足(识别{det_lv}宝<{filt.min_td_lv}宝)"
                        if det_lv is not None
                        else f"未识别到{filt.min_td_lv}宝"
                    )
                    logger.info(
                        "Assist candidate at y=%d rejected (NP lv=%s < %d, scores=%s)",
                        abs_rect[1],
                        det_lv,
                        filt.min_td_lv,
                        np_scores,
                    )
                    continue

            if not skip_active_skills and any(lv > 0 for lv in filt.min_skill_lvs[:3]):
                sk_ok, sk_scores = self._check_row_skills_min_detail(
                    frame, row_y1, row_y2, filt.min_skill_lvs
                )
                trace.skills_ok = sk_ok
                trace.skill_scores = sk_scores
                if not sk_ok:
                    failed_slots = [
                        f"S{i + 1}"
                        for i, lv in enumerate(filt.min_skill_lvs[:3])
                        if lv >= 10 and (sk_scores.get(f"S{i + 1}") or 0.0) < 0.70
                    ]
                    trace.reject_code = "skill_lv_low"
                    trace.reject_reason = (
                        f"技能未满10({'/'.join(failed_slots)})" if failed_slots else "技能未满10"
                    )
                    logger.info(
                        "Assist candidate at y=%d rejected (skills=%s, req=%s)",
                        abs_rect[1],
                        sk_scores,
                        filt.min_skill_lvs[:3],
                    )
                    continue

            if not board_ok(trace, abs_rect[1] + round(185 * scale)):
                continue

            minimums = [] if skip_append else filt.required_append_lvs
            if any(minimums):
                if self.read_append is not None:
                    read = partial(self.read_append, abs_rect)
                    src_frame = None
                else:
                    src_frame = append_frame if append_frame is not None else frame
                    read = partial(self.read_row_append_levels, src_frame, row_y1, row_y2)
                failures, unknown = append_differences(minimums, read)
                if failures:
                    trace.reject_code = "append_low"
                    trace.reject_reason = "、".join(failures)
                    continue
                if unknown:
                    if (
                        src_frame is not None
                        and self.detect_skill_mode(src_frame) == "append"
                        and (row_y1 < round(260 * scale) or row_y2 > round(990 * scale))
                    ):
                        trace.reject_code = "append_clipped"
                        trace.reject_reason = "被动图标被遮挡"
                        continue
                    trace.reject_code = "append_unknown"
                    trace.reject_reason = "、".join(unknown)
                    report.append_unknown = unknown
                    return None

            trace.accepted = True
            report.matched = True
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

    @staticmethod
    def _build_event_safe_ce_mask(
        tpl: np.ndarray,
        *,
        x_lo: float,
        x_hi: float,
        bl_x_max: float = 0.44,
        bl_y_start: float = 0.46,
    ) -> np.ndarray:
        """Build an L-shaped binary mask excluding FGO's bottom-left event bonus overlay.

        During events, Support List CE strips draw an item icon + '+1'/' +2'/'+100%' badge across
        roughly the bottom-left 44% width x 54% height of the CE strip. Masking only that corner
        keeps both the full upper band and the center-right art intact while staying immune to
        event overlays.
        """
        th, tw = tpl.shape[:2]
        mask = np.full((th, tw), 255, dtype=np.uint8)
        if th < 4 or tw < 4 or x_hi <= x_lo or bl_x_max <= x_lo:
            return mask
        cut_x = max(0, min(tw, round((bl_x_max - x_lo) / (x_hi - x_lo) * tw)))
        cut_y = max(0, min(th, round(bl_y_start * th)))
        if cut_x > 0 and cut_y < th:
            mask[cut_y:, :cut_x] = 0
        return mask

    @staticmethod
    def _masked_color_similarity(
        patch: np.ndarray,
        template: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> float:
        """Compute BGR MAE color similarity (0..1) over unmasked CE pixels only."""
        if patch is None or template is None or patch.size == 0 or template.size == 0:
            return 0.0
        ph, pw = patch.shape[:2]
        th, tw = template.shape[:2]
        if ph < 2 or pw < 2 or th < 2 or tw < 2:
            return 0.0
        interp = cv2.INTER_AREA if (pw <= tw and ph <= th) else cv2.INTER_LINEAR
        tpl_res = cv2.resize(template, (pw, ph), interpolation=interp).astype(np.float32)
        p_f = patch.astype(np.float32)
        if mask is not None and mask.size > 0:
            m_res = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST) > 127
            if np.any(m_res):
                mae = float(np.mean(np.abs(p_f[m_res] - tpl_res[m_res])))
                return max(0.0, 1.0 - mae / 128.0)
        mae = float(np.mean(np.abs(p_f - tpl_res)))
        return max(0.0, 1.0 - mae / 128.0)

    def _load_ce_templates(self, ce_id: int) -> list[np.ndarray]:
        paths = self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face")
        loaded: list[np.ndarray] = []
        for p in paths.values():
            img = load_image(p)
            if img is not None:
                # Atlas `equip_face` is 150x68 (aspect 2.21), whereas FGO's Support List normal CE
                # strip renders at ~236x67 on 1080p (aspect 3.52, center-cropped to ~63% height).
                # Cropping y=[0.22..0.78] (~61..63px scaled) fits strictly inside the 67px strip
                # without overhanging into the servant portrait above or gold border below, while
                # x=[0.06..0.78] avoids the bottom-right MLB star and preserves `_check_mlb_star`
                # right-edge alignment. Bottom-left event bonus icons are masked at match time.
                h, w = img.shape[:2]
                crop = img[int(h * 0.22) : int(h * 0.78), int(w * 0.06) : int(w * 0.78)]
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
        hit, _, _ = self._match_grand_ces_any_slot_detail(frame, gnlz_y, required_ces)
        return hit

    def _match_grand_ces_any_slot_detail(
        self,
        frame: np.ndarray,
        gnlz_y: int,
        required_ces: list[tuple[int, bool]],
    ) -> tuple[tuple[float, Rect] | None, list[dict[str, Any]], str | None]:
        """Match 1..3 required CEs against ANY distinct slots `(0, 1, 2)` of a Grand Assist row.

        Allows Grand CEs to appear in any slot order (e.g. Teatime in Slot 1 or Slot 3) and
        returns per-CE slot/MLB diagnostic details.
        """
        if not required_ces:
            return None, [], None

        per_ce_candidates: list[list[tuple[int, float, Rect]]] = []
        diagnostics: list[dict[str, Any]] = []
        first_fail_reason: str | None = None

        for ce_id, need_mlb in required_ces:
            tpls = self._load_grand_ce_templates(ce_id)
            if not tpls:
                diagnostics.append({"ce_id": ce_id, "need_mlb": need_mlb, "templates": 0})
                continue
            slot_hits: list[tuple[int, float, Rect]] = []
            slot_probe: dict[str, Any] = {}
            any_matched_without_mlb = False
            for slot_idx in (0, 1, 2):
                hit, raw_sc = self._find_ce_in_grand_column_detail(
                    frame, gnlz_y, tpls, slot_index=slot_idx
                )
                slot_probe[f"slot{slot_idx}"] = raw_sc
                if hit is None:
                    continue
                sc, rect = hit
                if need_mlb:
                    mlb_ok, mlb_sc = self._check_mlb_star_detail(frame, rect)
                    slot_probe[f"slot{slot_idx}_mlb"] = {"ok": mlb_ok, "score": mlb_sc}
                    if not mlb_ok:
                        any_matched_without_mlb = True
                        continue
                slot_hits.append((slot_idx, sc, rect))

            diagnostics.append(
                {
                    "ce_id": ce_id,
                    "need_mlb": need_mlb,
                    "matched_slots": [s for s, _, _ in slot_hits],
                    "scores": slot_probe,
                }
            )
            if not slot_hits:
                if first_fail_reason is None:
                    first_fail_reason = "礼装未满破" if any_matched_without_mlb else "礼装不匹配"
                return None, diagnostics, first_fail_reason
            per_ce_candidates.append(slot_hits)

        if not per_ce_candidates:
            return None, diagnostics, "缺少礼装模板"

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
            return None, diagnostics, "冠位多礼装槽位冲突"
        return (best_total / len(per_ce_candidates), best_first_rect), diagnostics, None

    def _load_grand_ce_templates(self, ce_id: int) -> list[np.ndarray]:
        """Load middle-strip CE templates tailored for Grand Servant's 3-slot thin CE column."""
        paths = self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face")
        loaded: list[np.ndarray] = []
        for p in paths.values():
            img = load_image(p)
            if img is not None:
                h, w = img.shape[:2]
                # Grand 3-CE strips crop top/bottom edges and overlay an NP50%/Bond+20% icon on the
                # left ~22% of the Bond CE slot plus an MLB star on the right ~22%.
                # Cropping [0.20..0.80, 0.22..0.78] avoids BOTH overlays while preserving right-edge
                # alignment for `_check_mlb_star`.
                crop = img[int(h * 0.20) : int(h * 0.80), int(w * 0.22) : int(w * 0.78)]
                loaded.append(crop)
        return loaded

    def _find_ce_in_grand_column_detail(
        self,
        frame: np.ndarray,
        gnlz_y: int,
        grand_ce_tpls: list[np.ndarray],
        *,
        slot_index: int = 0,
    ) -> tuple[tuple[float, Rect] | None, float | None]:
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
        best_raw: float | None = None
        best_hit: tuple[float, Rect] | None = None
        for tpl in grand_ce_tpls:
            ce_mask = self._build_event_safe_ce_mask(tpl, x_lo=0.22, x_hi=0.78)
            for ce_sc in (scale * 1.56, scale * 1.62):
                probe = match_template(roi, tpl, mask=ce_mask, threshold=0.0, scale=ce_sc)
                if probe is None:
                    continue
                if best_raw is None or probe[0] > best_raw:
                    best_raw = probe[0]
                if probe[0] >= 0.68:
                    patch = crop_roi(roi, probe[1])
                    if self._masked_color_similarity(patch, tpl, ce_mask) < 0.65:
                        continue
                    if best_hit is None or probe[0] > best_hit[0]:
                        best_hit = (probe[0], self._offset(search_rect, probe[1]))
        return best_hit, (round(best_raw, 3) if best_raw is not None else None)

    def _find_ce_in_grand_column(
        self,
        frame: np.ndarray,
        gnlz_y: int,
        grand_ce_tpls: list[np.ndarray],
        *,
        slot_index: int = 0,
    ) -> tuple[float, Rect] | None:
        hit, _ = self._find_ce_in_grand_column_detail(
            frame, gnlz_y, grand_ce_tpls, slot_index=slot_index
        )
        return hit

    def _check_grand_bond_np50_detail(
        self, frame: np.ndarray, gnlz_y: int
    ) -> tuple[bool, float | None]:
        """Return `(matched, best_score)` for the Grand Bond CE orange NP50% sword icon."""
        tpl = load_image(self.shared_dir / "grand_bond_np50.png")
        msk = load_image(self.shared_dir / "grand_bond_np50_mask.png")
        if tpl is None:
            return True, None
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        icon_rect: Rect = (
            max(0, round(308 * scale + dx)),
            max(0, gnlz_y + round(88 * scale)),
            min(frame.shape[1], round(405 * scale + dx)),
            min(frame.shape[0], gnlz_y + round(176 * scale)),
        )
        roi = crop_roi(frame, icon_rect)
        best_score: float | None = None
        for mul in (0.95, 1.0):
            probe = match_template(roi, tpl, mask=msk, threshold=0.0, scale=scale * mul)
            if probe is not None and (best_score is None or probe[0] > best_score):
                best_score = probe[0]
        passed = best_score is not None and best_score >= 0.68
        return passed, (round(best_score, 3) if best_score is not None else None)

    def _check_grand_bond_np50(self, frame: np.ndarray, gnlz_y: int) -> bool:
        """Return True if the Grand Servant's Bond CE slot shows the orange NP50% sword icon."""
        ok, _ = self._check_grand_bond_np50_detail(frame, gnlz_y)
        return ok

    def _find_ce_below_face_detail(
        self, frame: np.ndarray, face_rect: Rect, ce_tpls: list[np.ndarray]
    ) -> tuple[Rect | None, float | None]:
        scale = self.mapper.metrics.scale
        ce_scales = (scale * (236.0 / 150.0), scale * (242.0 / 150.0))
        search_rect: Rect = (
            max(0, face_rect[0] - round(60 * scale)),
            max(0, face_rect[3] - round(18 * scale)),
            min(frame.shape[1], face_rect[2] + round(60 * scale)),
            min(frame.shape[0], face_rect[3] + round(160 * scale)),
        )
        roi = crop_roi(frame, search_rect)
        best_raw: float | None = None
        best_hit: tuple[float, Rect] | None = None
        for tpl in ce_tpls:
            ce_mask = self._build_event_safe_ce_mask(tpl, x_lo=0.06, x_hi=0.78)
            for ce_sc in ce_scales:
                probe = match_template(roi, tpl, mask=ce_mask, threshold=0.0, scale=ce_sc)
                if probe is None:
                    continue
                if best_raw is None or probe[0] > best_raw:
                    best_raw = probe[0]
                if probe[0] >= 0.68:
                    patch = crop_roi(roi, probe[1])
                    if self._masked_color_similarity(patch, tpl, ce_mask) < 0.65:
                        continue
                    if best_hit is None or probe[0] > best_hit[0]:
                        best_hit = (probe[0], self._offset(search_rect, probe[1]))
        if best_hit is not None:
            return best_hit[1], round(best_hit[0], 3)
        return None, (round(best_raw, 3) if best_raw is not None else None)

    def _find_ce_below_face(
        self, frame: np.ndarray, face_rect: Rect, ce_tpls: list[np.ndarray]
    ) -> Rect | None:
        rect, _ = self._find_ce_below_face_detail(frame, face_rect, ce_tpls)
        return rect

    def _check_mlb_star_detail(
        self, frame: np.ndarray, ce_rect: Rect
    ) -> tuple[bool, float | None]:
        star_tpl = load_image(self.shared_dir / "star.png")
        star_mask = load_image(self.shared_dir / "starMask.png")
        if star_tpl is None:
            return True, None
        scale = self.mapper.metrics.scale
        star_rect: Rect = (
            max(0, ce_rect[2] - round(60 * scale)),
            max(0, ce_rect[3] - round(55 * scale)),
            min(frame.shape[1], ce_rect[2] + round(78 * scale)),
            min(frame.shape[0], ce_rect[3] + round(35 * scale)),
        )
        roi = crop_roi(frame, star_rect)
        probe = match_template(roi, star_tpl, mask=star_mask, threshold=0.0, scale=scale)
        score = round(probe[0], 3) if probe is not None else None
        return (probe is not None and probe[0] >= 0.72), score

    def _check_mlb_star(self, frame: np.ndarray, ce_rect: Rect) -> bool:
        ok, _ = self._check_mlb_star_detail(frame, ce_rect)
        return ok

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

    def _check_friend_row_detail(
        self, frame: np.ndarray, row_y1: int, row_y2: int | None = None
    ) -> tuple[bool, float | None]:
        tpl = load_image(self.ui_dir / "is_friend.png")
        if tpl is None:
            return True, None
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
        best_score: float | None = None
        for mul in (1.0, 1.15, 1.25):
            probe = match_template(roi, tpl, threshold=0.0, scale=scale * mul)
            if probe is not None and (best_score is None or probe[0] > best_score):
                best_score = probe[0]
        passed = best_score is not None and best_score >= 0.65
        return passed, (round(best_score, 3) if best_score is not None else None)

    def _check_friend_row(self, frame: np.ndarray, row_y1: int, row_y2: int | None = None) -> bool:
        ok, _ = self._check_friend_row_detail(frame, row_y1, row_y2)
        return ok

    def _check_np_level_detail(
        self, frame: np.ndarray, row_y1: int, row_y2: int, min_td_lv: int
    ) -> tuple[bool, int | None, dict[int, float]]:
        scale = self.mapper.metrics.scale
        x1 = round(380 * scale + self.mapper.metrics.dx)
        x2 = min(frame.shape[1], round(1260 * scale + self.mapper.metrics.dx))
        roi = crop_roi(frame, (max(0, x1), row_y1, max(x1 + 2, x2), row_y2))
        best_lv: int | None = None
        best_score = -1.0
        scores: dict[int, float] = {}
        for lv in range(1, 6):
            tpl = load_image(self.ui_dir / "np_level" / f"level{lv}.png")
            if tpl is None:
                continue
            probe = match_template(roi, tpl, threshold=0.0, scale=scale)
            if probe is not None:
                scores[lv] = round(probe[0], 3)
                if probe[0] >= 0.66 and probe[0] > best_score:
                    best_score = probe[0]
                    best_lv = lv
        return (best_lv is not None and best_lv >= min_td_lv), best_lv, scores

    def _check_np_level(
        self, frame: np.ndarray, row_y1: int, row_y2: int, min_td_lv: int
    ) -> bool:
        ok, _, _ = self._check_np_level_detail(frame, row_y1, row_y2, min_td_lv)
        return ok

    def _check_row_skills_min_detail(
        self, frame: np.ndarray, row_y1: int, row_y2: int, min_skill_lvs: list[int]
    ) -> tuple[bool, dict[str, float | None]]:
        # Check Lv.10 per required skill slot using calibrated 0.90-1.0x scale on shared 10.png
        tpl_10 = load_image(self.shared_dir / "10.png")
        if tpl_10 is None:
            return True, {}
        scale = self.mapper.metrics.scale
        dx = self.mapper.metrics.dx
        # Exact virtual X bands for S1 / S2 / S3 skill level badges on 1920x1080 Assist rows
        slot_x_bands = [(1220, 1295), (1290, 1365), (1358, 1445)]
        scores: dict[str, float | None] = {}
        all_ok = True
        for idx, min_lv in enumerate(min_skill_lvs[:3]):
            if min_lv < 10:
                continue
            vx1, vx2 = slot_x_bands[idx]
            rx1 = max(0, round(vx1 * scale + dx))
            rx2 = min(frame.shape[1], round(vx2 * scale + dx))
            roi = crop_roi(frame, (rx1, row_y1, max(rx1 + 2, rx2), row_y2))
            best_sc: float | None = None
            for mul in (0.90, 0.95, 1.0):
                probe = match_template(roi, tpl_10, threshold=0.0, scale=scale * mul)
                if probe is not None and (best_sc is None or probe[0] > best_sc):
                    best_sc = probe[0]
            scores[f"S{idx + 1}"] = round(best_sc, 3) if best_sc is not None else None
            if best_sc is None or best_sc < 0.70:
                all_ok = False
        return all_ok, scores

    def _check_row_skills_min(
        self, frame: np.ndarray, row_y1: int, row_y2: int, min_skill_lvs: list[int]
    ) -> bool:
        ok, _ = self._check_row_skills_min_detail(frame, row_y1, row_y2, min_skill_lvs)
        return ok

    @staticmethod
    def _offset(base: Rect, local: Rect) -> Rect:
        return (
            base[0] + local[0],
            base[1] + local[1],
            base[0] + local[2],
            base[1] + local[3],
        )
