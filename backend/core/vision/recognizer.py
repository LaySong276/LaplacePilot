"""High-level FGO screen recognizer using generic UI templates + on-demand Atlas narrow pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from backend.config import PROJECT_ROOT, ServerRegion
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper, Rect
from backend.core.vision.matcher import (
    DetectionBox,
    ce_color_similarity,
    crop_roi,
    load_image,
    match_template,
)

BattleStage = Literal[
    "data_update",
    "connecting",
    "apple",
    "quest_confirm",
    "assist",
    "team",
    "loading",
    "battle_main",
    "battle_cards",
    "settlement",
    "unknown",
]

# BGR annotation palette for clean debug overlays
COLOR_STAGE = (248, 189, 56)      # Sky
COLOR_WAVE = (110, 231, 183)      # Mint
COLOR_NP = (80, 200, 255)         # Gold
COLOR_SKILL_OK = (129, 230, 110)  # Green
COLOR_SKILL_CD = (110, 110, 245)  # Red
COLOR_CARD_B = (95, 95, 245)      # Buster Red
COLOR_CARD_A = (245, 160, 80)     # Arts Blue
COLOR_CARD_Q = (125, 225, 115)    # Quick Green


@dataclass(slots=True)
class CommandCardInfo:
    index: int  # 0..4
    color: Literal["B", "A", "Q"] | None = None
    servant_slot: int | None = None  # 0..2 frontline index
    svt_id: int | None = None
    is_support_card: bool = False
    affinity: Literal["weak", "resist", "normal"] = "normal"
    sealed: bool = False
    crit_rate: int = 0
    servant_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "color": self.color,
            "servant_slot": self.servant_slot,
            "svt_id": self.svt_id,
            "is_support_card": self.is_support_card,
            "affinity": self.affinity,
            "sealed": self.sealed,
            "crit_rate": self.crit_rate,
            "servant_score": round(self.servant_score, 3),
        }


@dataclass(slots=True)
class FrameAnalysis:
    stage: BattleStage
    wave: int | None = None
    total_waves: int | None = None
    np_gauges: list[int | None] = field(default_factory=list)
    skills_available: list[bool] = field(default_factory=list)
    support_slot: int | None = None
    cards: list[CommandCardInfo] = field(default_factory=list)
    boxes: list[DetectionBox] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "wave": self.wave,
            "total_waves": self.total_waves,
            "np_gauges": self.np_gauges,
            "skills_available": self.skills_available,
            "support_slot": self.support_slot,
            "cards": [c.to_dict() for c in self.cards],
            "boxes": [b.to_dict() for b in self.boxes],
        }


# Native capture resolution for UI templates that were NOT captured at 1920x1080
TEMPLATE_NATIVE_RES: dict[str, tuple[int, int]] = {
    "start_task.png": (1788, 1006),
    "start_battle.png": (1788, 1006),
    "scrollbar.png": (1788, 1006),
}


@lru_cache(maxsize=64)
def _load_mystic_code_template(path_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Decode and pre-composite an Atlas Mystic Code RGBA icon once for fast matching."""
    p = Path(path_str)
    if not p.is_file():
        return None
    raw_bytes = np.fromfile(str(p), dtype=np.uint8)
    if raw_bytes.size == 0:
        return None
    rgba = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3:
        return None
    if rgba.shape[2] == 4:
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0
        bgr = rgba[:, :, :3].astype(np.float32)
        comp = (bgr * alpha[:, :, None] + 245.0 * (1.0 - alpha[:, :, None])).astype(np.uint8)
        ys, xs = np.where(rgba[:, :, 3] > 20)
        if ys.size == 0:
            return None
        y1, y2 = max(0, int(ys.min()) - 2), min(rgba.shape[0], int(ys.max()) + 3)
        x1, x2 = max(0, int(xs.min()) - 2), min(rgba.shape[1], int(xs.max()) + 3)
        comp = comp[y1:y2, x1:x2]
        amask = (rgba[y1:y2, x1:x2, 3] > 180).astype(np.uint8) * 255
        inner_mask = cv2.erode(amask, np.ones((7, 7), np.uint8), iterations=1)
    else:
        comp = rgba
        inner_mask = np.full(comp.shape[:2], 255, dtype=np.uint8)
    return comp, inner_mask


def _offset_rect(roi_rect: Rect, local_rect: Rect) -> Rect:
    return (
        roi_rect[0] + local_rect[0],
        roi_rect[1] + local_rect[1],
        roi_rect[0] + local_rect[2],
        roi_rect[1] + local_rect[3],
    )


class BattleVision:
    """Recognizes FGO screen stages, waves, NP gauges, skill CDs, and narrow-pool command cards."""

    # Exact 1080p left-edge X coordinates for the 6 Team Formation cards (3 Starting + 3 Sub)
    TEAM_SLOT_X: tuple[int, ...] = (57, 355, 653, 980, 1278, 1576)

    def __init__(
        self,
        mapper: CoordinateMapper,
        *,
        atlas_cache: AtlasCacheStore | None = None,
        ui_assets_dir: Path | None = None,
    ) -> None:
        self.mapper = mapper
        self.server: ServerRegion = mapper.server
        self.atlas_cache = atlas_cache
        base_ui = ui_assets_dir or (PROJECT_ROOT / "backend" / "assets" / "ui")
        self.ui_dir = base_ui / self.server.lower()
        self.shared_dir = base_ui / "shared"
        self._last_support_slot: int | None = None

    def _ui_tpl(self, rel_path: str) -> np.ndarray | None:
        return load_image(self.ui_dir / rel_path)

    def _template_scale(self, tpl_rel: str) -> float:
        native_w, native_h = TEMPLATE_NATIVE_RES.get(tpl_rel, (self.mapper.base_w, self.mapper.base_h))
        return self.mapper.metrics.scale * min(
            self.mapper.base_w / native_w,
            self.mapper.base_h / native_h,
        )

    def _match_in_roi(
        self,
        frame: np.ndarray,
        roi_name: str,
        tpl_rel: str,
        *,
        mask_rel: str | None = None,
        threshold: float = 0.78,
        roi_index: int | None = None,
    ) -> tuple[float, Rect] | None:
        tpl = self._ui_tpl(tpl_rel)
        if tpl is None:
            return None
        msk = self._ui_tpl(mask_rel) if mask_rel else None
        roi_rect = self.mapper.get_roi(roi_name, roi_index)
        roi = crop_roi(frame, roi_rect)
        hit = match_template(
            roi,
            tpl,
            mask=msk,
            threshold=threshold,
            scale=self._template_scale(tpl_rel),
        )
        if hit is None:
            return None
        score, local_rect = hit
        return score, _offset_rect(roi_rect, local_rect)

    # ------------------------------------------------------------------
    # 1. Stage Detection
    # ------------------------------------------------------------------

    def is_stage(self, frame: np.ndarray, expected: BattleStage) -> bool:
        """Fast single-target stage probe (~1-2ms) used by short transition waits."""
        if expected == "battle_main":
            return self._match_in_roi(frame, "attack_btn", "attack.png", threshold=0.76) is not None
        if expected == "battle_cards":
            return self._match_in_roi(frame, "back_btn", "back.png", threshold=0.76) is not None
        if expected == "loading":
            return self._match_in_roi(frame, "tips_loading", "tips.png", threshold=0.75) is not None
        if expected == "team":
            return any(
                self._match_in_roi(frame, "start_task_btn", tpl, threshold=0.76) is not None
                for tpl in ("start_task.png", "start_battle.png", "teamDecide.png")
            )
        if expected == "assist":
            return (
                self._match_in_roi(frame, "list_update_btn", "listupdatebtn.png", threshold=0.70)
                is not None
                or self._match_in_roi(
                    frame, "assist_skill_toggle", "assist_skill_toggle.png", threshold=0.80
                )
                is not None
            )
        if expected == "connecting":
            return (
                self.detect_reconnect_button(frame) is not None
                or self._match_in_roi(frame, "connecting", "connecting.png", threshold=0.76)
                is not None
            )
        stage, _ = self.detect_stage(frame)
        return stage == expected

    def detect_stage(
        self,
        frame: np.ndarray,
        *,
        include_post_battle: bool = True,
    ) -> tuple[BattleStage, list[DetectionBox]]:
        boxes: list[DetectionBox] = []
        # 1) Highest priority: modal "Data Update" popup can appear over Assist/Team/Battle screens
        upd_hit = self._match_in_roi(
            frame, "data_update_dialog", "data_update.png", threshold=0.78
        )
        if upd_hit is not None:
            score, rect = upd_hit
            boxes.append(
                DetectionBox(
                    label="Data Update",
                    rect=rect,
                    score=score,
                    category="stage",
                    color_bgr=COLOR_STAGE,
                )
            )
            return "data_update", boxes

        # 2) Network disconnect retry dialog ('やり直す / 重试') — handles both 2-button right & 1-button center
        reconn_hit = self.detect_reconnect_button(frame)
        if reconn_hit is not None:
            score, rect = reconn_hit
            boxes.append(
                DetectionBox(
                    label="Reconnect",
                    rect=rect,
                    score=score,
                    category="stage",
                    color_bgr=COLOR_STAGE,
                )
            )
            return "connecting", boxes

        checks: list[tuple[BattleStage, str, str, float, str]] = [
            ("connecting", "connecting", "connecting.png", 0.76, "Connecting"),
            ("apple", "apple_dialog", "apple_close.png", 0.76, "AP Dialog"),
            ("quest_confirm", "quest_confirm_btn", "grantrwks.png", 0.78, "Quest Confirm"),
            ("battle_main", "attack_btn", "attack.png", 0.76, "Attack"),
            ("battle_cards", "back_btn", "back.png", 0.76, "Card Select"),
            ("assist", "list_update_btn", "listupdatebtn.png", 0.70, "Assist List"),
            ("assist", "assist_skill_toggle", "assist_skill_toggle.png", 0.80, "Assist List (Cooldown)"),
            ("team", "start_task_btn", "start_task.png", 0.76, "Team Start"),
            ("team", "start_task_btn", "start_battle.png", 0.76, "Battle Start"),
            ("team", "start_task_btn", "teamDecide.png", 0.76, "Team Decide"),
            ("settlement", "battle_finish", "battleFinish.png", 0.74, "Battle Finish"),
            ("settlement", "battle_finish_1", "battleFinish1.png", 0.74, "Bond Finish"),
            ("settlement", "next_btn", "next.png", 0.76, "Next"),
            ("loading", "tips_loading", "tips.png", 0.75, "Loading"),
        ]
        for stage, roi_name, tpl_name, thresh, label in checks:
            hit = self._match_in_roi(frame, roi_name, tpl_name, threshold=thresh)
            if hit is not None:
                score, rect = hit
                boxes.append(
                    DetectionBox(
                        label=label,
                        rect=rect,
                        score=score,
                        category="stage",
                        color_bgr=COLOR_STAGE,
                    )
                )
                return stage, boxes

        if not include_post_battle:
            return "unknown", boxes

        # Multi-scale check for "Run Again" (連続出撃) button (handles 1080p/1440p template variance)
        again_hit = self.detect_run_again(frame)
        if again_hit is not None:
            score, rect = again_hit
            boxes.append(
                DetectionBox(
                    label="Run Again",
                    rect=rect,
                    score=score,
                    category="stage",
                    color_bgr=COLOR_STAGE,
                )
            )
            return "settlement", boxes

        # Post-battle "Friend Request" (非好友助战申请好友) screen -> handled in settlement stage
        friend_req = self.detect_friend_request(frame)
        if friend_req is not None:
            score, rect, _ = friend_req
            boxes.append(
                DetectionBox(
                    label="Friend Request",
                    rect=rect,
                    score=score,
                    category="stage",
                    color_bgr=COLOR_STAGE,
                )
            )
            return "settlement", boxes

        return "unknown", boxes

    def detect_reconnect_button(self, frame: np.ndarray) -> tuple[float, Rect] | None:
        """Detect the 'やり直す / 重试' network retry button (never matches left 'タイトルへ').

        Checks the tight right-side 2-button ROI first, then falls back to `reconnect_wide`
        to handle centered 1-button or vertically shifted communication error dialogs.
        """
        hit = self._match_in_roi(frame, "reconnect", "reconnect.png", threshold=0.74)
        if hit is not None:
            return hit
        if "reconnect_wide" in self.mapper.layout.get("rois", {}):
            return self._match_in_roi(frame, "reconnect_wide", "reconnect.png", threshold=0.78)
        return None

    def detect_battle_menu_button(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Detect the in-battle 'バトルメニュー / 战斗菜单' button and return its tap center."""
        hit = self._match_in_roi(frame, "battle_menu_btn", "fight_menu_button.png", threshold=0.72)
        if hit is None:
            return None
        _, rect = hit
        return ((rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2)

    def is_battle_menu_open(self, frame: np.ndarray) -> bool:
        """Return True if the Battle Menu modal ('撤退する / 撤退') is currently open."""
        return (
            self._match_in_roi(frame, "battle_menu_panel", "fight_menu.png", threshold=0.76)
            is not None
        )

    def detect_battle_menu_close(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Detect the Battle Menu modal's top-right 'X' close button and return its tap center."""
        x_tpl = self._ui_tpl("x.png")
        if x_tpl is None:
            return None
        roi_rect = self.mapper.get_roi("battle_menu_close")
        roi = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        best_hit: tuple[float, Rect] | None = None
        for mul in (0.85, 1.0):
            hit = match_template(roi, x_tpl, threshold=0.78, scale=base_scale * mul)
            if hit is not None and (best_hit is None or hit[0] > best_hit[0]):
                best_hit = hit
        if best_hit is None:
            return None
        _, local_rect = best_hit
        abs_rect = _offset_rect(roi_rect, local_rect)
        return ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)

    def detect_skill_confirm_state(
        self, frame: np.ndarray
    ) -> tuple[Literal["on", "off", "unknown"], tuple[int, int] | None]:
        """Inspect 'スキル使用確認 / 技能使用确认' toggle inside the Battle Menu modal."""
        on_tpl = self._ui_tpl("on.png")
        off_tpl = self._ui_tpl("off.png")
        if on_tpl is None and off_tpl is None:
            return "unknown", None
        roi_rect = self.mapper.get_roi("skill_confirm_toggle")
        roi = crop_roi(frame, roi_rect)
        scale = self.mapper.metrics.scale

        on_hit = (
            match_template(roi, on_tpl, threshold=0.70, scale=scale) if on_tpl is not None else None
        )
        off_hit = (
            match_template(roi, off_tpl, threshold=0.70, scale=scale)
            if off_tpl is not None
            else None
        )
        on_score = on_hit[0] if on_hit is not None else -1.0
        off_score = off_hit[0] if off_hit is not None else -1.0

        if on_hit is not None and on_score > off_score:
            abs_rect = _offset_rect(roi_rect, on_hit[1])
            return "on", ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
        if off_hit is not None and off_score >= on_score:
            abs_rect = _offset_rect(roi_rect, off_hit[1])
            return "off", ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
        return "unknown", None

    def detect_battle_speed_state(
        self, frame: np.ndarray
    ) -> tuple[Literal["fast", "normal", "unknown"], tuple[int, int] | None]:
        """Inspect top-right 'BATTLE SPEED' indicator on battle_cards (`▶▶` fast vs `▶` normal)."""
        fast_tpl = self._ui_tpl("speed_on.png")
        normal_tpl = self._ui_tpl("speed_off.png")
        if fast_tpl is None and normal_tpl is None:
            return "unknown", None
        roi_rect = self.mapper.get_roi("battle_speed")
        roi = crop_roi(frame, roi_rect)
        scale = self.mapper.metrics.scale

        # Grayscale matching keeps triangle shape recognition invariant to stage background hue
        fast_hit = (
            match_template(roi, fast_tpl, threshold=0.70, scale=scale, gray=True)
            if fast_tpl is not None
            else None
        )
        normal_hit = (
            match_template(roi, normal_tpl, threshold=0.70, scale=scale, gray=True)
            if normal_tpl is not None
            else None
        )
        fast_score = fast_hit[0] if fast_hit is not None else -1.0
        normal_score = normal_hit[0] if normal_hit is not None else -1.0

        if normal_hit is not None and normal_score > fast_score + 0.05:
            abs_rect = _offset_rect(roi_rect, normal_hit[1])
            return "normal", ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
        if fast_hit is not None and fast_score >= normal_score:
            abs_rect = _offset_rect(roi_rect, fast_hit[1])
            return "fast", ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
        return "unknown", None

    def detect_run_again(self, frame: np.ndarray) -> tuple[float, Rect] | None:
        """Multi-scale detection of the 'Run Again' (连续出击) button inside `run_again_btn` ROI."""
        tpl = self._ui_tpl("run_again.png")
        if tpl is None:
            return None
        roi_rect = self.mapper.get_roi("run_again_btn")
        roi = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        best: tuple[float, Rect] | None = None
        for mul in (0.72, 0.85, 1.0):
            hit = match_template(roi, tpl, threshold=0.72, scale=base_scale * mul)
            if hit is not None and (best is None or hit[0] > best[0]):
                best = (hit[0], _offset_rect(roi_rect, hit[1]))
        return best

    def detect_friend_request(
        self, frame: np.ndarray
    ) -> tuple[float, Rect, tuple[int, int]] | None:
        """Detect the post-battle Friend Request screen (non-friend support) and return reject tap.

        Uses BBchannel's paired templates for both JP and CN servers:
        - `friend_apply.png` ('終了する' / '结束') inside `friend_apply_reject` (bottom-left)
        - `friend_apply_1.png` ('[handshake] フレンド申請する' / '[handshake] 申请好友') inside
          `friend_apply_send` (bottom-right)

        Always returns a tap coordinate on the bottom-left reject button, never the apply button.
        """
        rois = self.mapper.layout.get("rois", {})
        if "friend_apply_reject" not in rois or "friend_apply_send" not in rois:
            return None

        base_scale = self.mapper.metrics.scale

        def _match_multi_scale(
            roi_name: str, tpl_name: str, threshold: float
        ) -> tuple[float, Rect] | None:
            tpl = self._ui_tpl(tpl_name)
            if tpl is None:
                return None
            roi_rect = self.mapper.get_roi(roi_name)
            roi = crop_roi(frame, roi_rect)
            best: tuple[float, Rect] | None = None
            for mul in (1.0, 0.92, 1.08):
                hit = match_template(roi, tpl, threshold=threshold, scale=base_scale * mul)
                if hit is not None and (best is None or hit[0] > best[0]):
                    best = (hit[0], _offset_rect(roi_rect, hit[1]))
                    if mul == 1.0 and hit[0] >= 0.85:
                        break
            return best

        reject_hit = _match_multi_scale("friend_apply_reject", "friend_apply.png", threshold=0.74)
        send_hit = _match_multi_scale("friend_apply_send", "friend_apply_1.png", threshold=0.72)

        # Case 1: Both bottom-left '終了する/结束' and bottom-right 'フレンド申請する/申请好友' matched
        if reject_hit is not None and send_hit is not None:
            r_score, r_rect = reject_hit
            s_score, _ = send_hit
            tap = ((r_rect[0] + r_rect[2]) // 2, (r_rect[1] + r_rect[3]) // 2)
            return max(r_score, s_score), r_rect, tap

        # Case 2: Only bottom-left '終了する/结束' matched with high confidence (e.g. opponent list full)
        if reject_hit is not None and reject_hit[0] >= 0.80:
            r_score, r_rect = reject_hit
            tap = ((r_rect[0] + r_rect[2]) // 2, (r_rect[1] + r_rect[3]) // 2)
            return r_score, r_rect, tap

        # Case 3: Only bottom-right '[handshake] フレンド申請する/申请好友' matched -> click left reject slot
        if send_hit is not None and send_hit[0] >= 0.78:
            s_score, s_rect = send_hit
            if "friend_apply_reject_btn" in self.mapper.layout.get("points", {}):
                fallback_x, _ = self.mapper.get_point("friend_apply_reject_btn")
            else:
                fallback_x, _ = self.mapper.map_point((450, 920), "center")
            send_cy = (s_rect[1] + s_rect[3]) // 2
            return s_score, s_rect, (fallback_x, send_cy)

        return None

    def detect_team_modal_close(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Detect a centered modal '閉じる / 关闭' dialog (e.g. Grand Duel 編成制限) on Team screen."""
        roi_rect = self.mapper.get_roi("team_modal_close")
        roi = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        for tpl_name, scales in (("dialog_close.png", (1.0,)), ("apple_close.png", (0.95, 1.0, 1.1))):
            tpl = self._ui_tpl(tpl_name)
            if tpl is None:
                continue
            for mul in scales:
                hit = match_template(roi, tpl, threshold=0.78, scale=base_scale * mul)
                if hit is not None:
                    abs_rect = _offset_rect(roi_rect, hit[1])
                    return ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
        return None

    def verify_team_grand(self, frame: np.ndarray, slot: int) -> tuple[bool, float]:
        """Verify whether slot `0..5` on the Team Formation screen is a Grand Servant.

        Combines two Grand-exclusive visual invariants calibrated across Caster/Pretender Grand
        cards vs Gold/AlterEgo/UnBeast normal cards (immune to halo pulse animation):
        1. Static blue Grand `HP/ATK/COST` stats panel (`blue_stats >= 0.50`).
        2. Static electric royal-blue 8-point Grand star arms behind the top-left class emblem
           (`H ∈ [112..132], S >= 170, V >= 130`), which stays `0.0000` even on blue-framed
           UnBeast cards, OR the 4-quadrant glowing aqua-cyan halo ring around the emblem.
        """
        if not (0 <= slot < 6):
            return True, 1.0
        scale = self.mapper.metrics.scale
        if scale <= 0:
            return True, 1.0

        def _norm_patch(vrect: tuple[int, int, int, int]) -> np.ndarray:
            raw = crop_roi(frame, self.mapper.map_rect(vrect, "center"))
            if raw.size == 0:
                return raw
            if abs(scale - 1.0) > 1e-3:
                return cv2.resize(
                    raw,
                    (max(8, round(raw.shape[1] / scale)), max(8, round(raw.shape[0] / scale))),
                    interpolation=cv2.INTER_AREA,
                )
            return raw

        x1 = self.TEAM_SLOT_X[slot]
        # 1) Static blue Grand card stats box (rejects all standard gold/silver/bronze cards)
        stats_patch = _norm_patch((x1 + 10, 830, x1 + 278, 915))
        if stats_patch.size == 0:
            return False, 0.0
        hsv_s = cv2.cvtColor(stats_patch, cv2.COLOR_BGR2HSV)
        blue_stats = float(
            (
                (hsv_s[:, :, 0] >= 90)
                & (hsv_s[:, :, 0] <= 125)
                & (hsv_s[:, :, 1] >= 80)
                & (hsv_s[:, :, 2] >= 80)
            ).mean()
        )
        if blue_stats < 0.48:
            return False, round(blue_stats, 3)

        # 2) Top-left class emblem region: static deep royal-blue Grand star arms + glowing aqua ring
        cx = x1 + 48
        cy = 250
        r_out = 58
        vx1 = max(0, cx - r_out)
        vy1 = max(0, cy - r_out)
        patch = _norm_patch((vx1, vy1, cx + r_out, cy + r_out))
        if patch.size == 0:
            return False, 0.0

        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        royal_blue = float(
            (
                (hsv[:, :, 0] >= 112)
                & (hsv[:, :, 0] <= 132)
                & (hsv[:, :, 1] >= 170)
                & (hsv[:, :, 2] >= 130)
            ).mean()
        )
        if royal_blue >= 0.0045:
            score = min(1.0, round(0.75 + royal_blue * 15.0, 3))
            return True, score

        # Fallback: 4-quadrant radiant aqua-cyan halo ring
        ph, pw = patch.shape[:2]
        yy, xx = np.ogrid[:ph, :pw]
        pcx = cx - vx1
        pcy = cy - vy1
        d2 = (xx - pcx) ** 2 + (yy - pcy) ** 2
        ring = (d2 >= 36**2) & (d2 <= 55**2)
        glow = (
            (hsv[:, :, 0] >= 82)
            & (hsv[:, :, 0] <= 97)
            & (hsv[:, :, 1] >= 55)
            & (hsv[:, :, 2] >= 215)
        )
        quads = (
            ring & (xx < pcx) & (yy < pcy),
            ring & (xx >= pcx) & (yy < pcy),
            ring & (xx < pcx) & (yy >= pcy),
            ring & (xx >= pcx) & (yy >= pcy),
        )
        q_scores = [float(glow[q].mean()) if q.any() else 0.0 for q in quads]
        mean_aqua = sum(q_scores) / 4.0
        quads_pass = sum(q >= 0.10 for q in q_scores)
        return (quads_pass >= 2 and mean_aqua >= 0.085), round(mean_aqua, 3)

    def detect_top_left_close(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Detect top-left '< 閉じる / < 关闭' button (e.g. Bond 10 CE obtain / detail popup)."""
        close_tpl = self._ui_tpl("close.png")
        if close_tpl is None:
            return None
        roi_rect = self.mapper.get_roi("top_left_close")
        roi = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        best_hit: tuple[float, Rect] | None = None
        for mul in (0.95, 1.0, 1.07):
            hit = match_template(roi, close_tpl, threshold=0.80, scale=base_scale * mul)
            if hit is not None and (best_hit is None or hit[0] > best_hit[0]):
                best_hit = hit
        if best_hit is None:
            return None
        _, local_rect = best_hit
        abs_rect = _offset_rect(roi_rect, local_rect)
        return ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)

    def detect_stray_popup_close(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Detect an accidental servant/enemy status popup close 'X' button and return tap point."""
        x_tpl = self._ui_tpl("x.png")
        if x_tpl is None:
            return None
        roi_rect = self.mapper.get_roi("modal_close_x")
        roi = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        best_hit: tuple[float, Rect] | None = None
        for mul in (0.85, 1.0):
            hit = match_template(roi, x_tpl, threshold=0.80, scale=base_scale * mul)
            if hit is not None and (best_hit is None or hit[0] > best_hit[0]):
                best_hit = hit
        if best_hit is None:
            return None
        _, local_rect = best_hit
        abs_rect = _offset_rect(roi_rect, local_rect)
        return ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)

    def detect_target_selector_open(self, frame: np.ndarray) -> bool:
        """Detect whether an ally-target or order-change selector modal is currently open.

        On FGO battle screens the centered 'Select Target / 対象を選択してください' modal sits
        above the bottom-right Attack button (`attack.png` still matches ~0.99!), so checking
        `not is_stage('battle_main')` alone misses it. The modal's diamond 'X' close button
        (`x.png`) inside `target_select_close_x` matches ~0.99 vs <0.42 on battle_main.
        """
        x_tpl = self._ui_tpl("x.png")
        if x_tpl is None:
            return False
        rois_cfg = self.mapper.layout.get("rois", {})
        roi_name = (
            "target_select_close_x" if "target_select_close_x" in rois_cfg else "modal_close_x"
        )
        roi_rect = self.mapper.get_roi(roi_name)
        roi = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        for mul in (0.85, 1.0):
            if match_template(roi, x_tpl, threshold=0.80, scale=base_scale * mul) is not None:
                return True
        return False

    def detect_battle_defeat_continue(self, frame: np.ndarray) -> bool:
        """Detect the party-wipe 'Continue / 续关' dialog (撤退する / 令呪を使う / 聖晶石を使う).

        Uses a fast (<0.5ms) geometric pre-filter (dark modal header + 3 white pill buttons)
        before invoking offline RapidOCR on the buttons/title so normal combat frames pay
        essentially zero overhead and false positives are eliminated.
        """
        rois_cfg = self.mapper.layout.get("rois", {})
        needed = (
            "defeat_modal_header",
            "defeat_title",
            "defeat_retreat_btn",
            "defeat_cs_btn",
            "defeat_sq_btn",
        )
        if not all(k in rois_cfg for k in needed):
            return False

        # 1) Fast geometric gate: dark modal header + 3 bright white pill buttons
        header_roi = crop_roi(frame, self.mapper.get_roi("defeat_modal_header"))
        if header_roi.size == 0:
            return False
        hdr_hsv = cv2.cvtColor(
            cv2.resize(header_roi, (160, 40), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2HSV,
        )
        dark_ratio = float((hdr_hsv[:, :, 2] < 65).mean())
        if dark_ratio < 0.45:
            return False

        btn_crops: list[np.ndarray] = []
        for roi_name in ("defeat_retreat_btn", "defeat_cs_btn", "defeat_sq_btn"):
            b_roi = crop_roi(frame, self.mapper.get_roi(roi_name))
            if b_roi.size == 0:
                return False
            # Focus on the inner horizontal band of the white pill button (skip dark outer border)
            bh, bw = b_roi.shape[:2]
            inner = b_roi[
                max(0, int(bh * 0.25)) : max(1, int(bh * 0.75)),
                max(0, int(bw * 0.12)) : max(1, int(bw * 0.88)),
            ]
            if inner.size == 0:
                return False
            b_hsv = cv2.cvtColor(
                cv2.resize(inner, (80, 20), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2HSV,
            )
            white_ratio = float(((b_hsv[:, :, 2] > 180) & (b_hsv[:, :, 1] < 55)).mean())
            if white_ratio < 0.55:
                return False
            btn_crops.append(b_roi)

        # 2) Offline RapidOCR confirmation (handles both JP & CN continue modals)
        from backend.core.vision.ocr import LocalOcrEngine

        if not LocalOcrEngine.is_available(self.server):
            return False

        def _ocr_crop(crop: np.ndarray, target_h: int = 80) -> str:
            h, w = crop.shape[:2]
            if h > target_h:
                scale = target_h / float(h)
                crop = cv2.resize(
                    crop,
                    (max(16, round(w * scale)), target_h),
                    interpolation=cv2.INTER_AREA,
                )
            text, _ = LocalOcrEngine.read_line(crop, server=self.server)
            return text.strip().lower()

        retreat_txt = _ocr_crop(btn_crops[0])
        if "撤退" not in retreat_txt:
            return False

        # Secondary confirmation against center/right buttons or title to rule out any other dialog
        cs_txt = _ocr_crop(btn_crops[1])
        if (
            "令呪" in cs_txt
            or "令咒" in cs_txt
            or ("令" in cs_txt and ("使" in cs_txt or "用" in cs_txt))
        ):
            return True

        sq_txt = _ocr_crop(btn_crops[2])
        if "晶石" in sq_txt or "聖晶" in sq_txt or "圣晶" in sq_txt:
            return True

        title_roi = crop_roi(frame, self.mapper.get_roi("defeat_title"))
        title_txt = _ocr_crop(title_roi, target_h=96)
        return any(
            kw in title_txt
            for kw in ("コンティ", "continue", "继续", "續關", "续关")
        )

    def verify_mystic_code(self, frame: np.ndarray, mc_id: int) -> tuple[bool, float]:
        """Verify bottom-left Mystic Code icon on the Team screen against Atlas `mc/{id}/item`."""
        if self.atlas_cache is None:
            return True, 1.0
        item_paths = self.atlas_cache.list_entity_assets("mc", mc_id, "item")
        if not item_paths:
            # No cached item icons available -> do not falsely block the user
            return True, 1.0

        roi_rect = self.mapper.get_roi("team_mystic_code")
        roi_raw = crop_roi(frame, roi_rect)
        scale = self.mapper.metrics.scale
        if roi_raw.size == 0 or scale <= 0:
            return True, 1.0
        if abs(scale - 1.0) > 1e-3:
            roi = cv2.resize(
                roi_raw,
                (max(8, round(roi_raw.shape[1] / scale)), max(8, round(roi_raw.shape[0] / scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw

        best_combined = 0.0
        for path in item_paths.values():
            cached = _load_mystic_code_template(str(path))
            if cached is None:
                continue
            comp, inner_mask = cached

            for sc in (0.60, 0.56, 0.64, 0.52, 0.68):
                tw, th = max(8, round(comp.shape[1] * sc)), max(8, round(comp.shape[0] * sc))
                if th > roi.shape[0] or tw > roi.shape[1]:
                    continue
                r = cv2.resize(comp, (tw, th), interpolation=cv2.INTER_AREA)
                rm = cv2.resize(inner_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                res = cv2.matchTemplate(roi, r, cv2.TM_CCOEFF_NORMED)
                _, comp_s, _, loc = cv2.minMaxLoc(res)
                if not np.isfinite(comp_s):
                    continue
                patch = roi[loc[1] : loc[1] + th, loc[0] : loc[0] + tw]
                pts = rm > 0
                if int(pts.sum()) > 40:
                    mae = float(
                        np.mean(np.abs(patch[pts].astype(np.float32) - r[pts].astype(np.float32)))
                    )
                    color_sim = max(0.0, 1.0 - mae / 128.0)
                else:
                    color_sim = float(comp_s)

                combined = 0.55 * float(comp_s) + 0.45 * color_sim
                best_combined = max(best_combined, combined)
                if float(comp_s) >= 0.76 and color_sim >= 0.68 and combined >= 0.74:
                    return True, round(best_combined, 3)

        return False, round(best_combined, 3)

    def is_team_slot_loaded(self, frame: np.ndarray, slot: int) -> bool:
        """Return True if Team Formation slot `0..5` shows a loaded servant portrait (not empty/loading)."""
        if not (0 <= slot < 6):
            return True
        vx1 = 45 + slot * 305
        roi_rect = self.mapper.map_rect((vx1 + 25, 235, vx1 + 275, 580), "center")
        roi_raw = crop_roi(frame, roi_rect)
        if roi_raw.size == 0:
            return False
        scale = self.mapper.metrics.scale
        if abs(scale - 1.0) > 1e-3 and scale > 0:
            roi = cv2.resize(
                roi_raw,
                (max(8, round(roi_raw.shape[1] / scale)), max(8, round(roi_raw.shape[0] / scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sat_mean = float(hsv[:, :, 1].mean())
        edge_mean = float(cv2.Canny(gray, 50, 150).mean())
        return sat_mean >= 18.0 and edge_mean >= 14.0

    def has_team_servant_templates(self, svt_id: int) -> bool:
        """Return True if Atlas cache contains narrow/face templates for `svt_id`."""
        if self.atlas_cache is None:
            return False
        return bool(
            self.atlas_cache.list_entity_assets("servant", svt_id, "narrow")
            or self.atlas_cache.list_entity_assets("servant", svt_id, "faces")
        )

    def has_team_ce_templates(self, ce_id: int) -> bool:
        """Return True if Atlas cache contains `equip_face` templates for `ce_id`."""
        if self.atlas_cache is None:
            return False
        return bool(self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face"))

    def verify_team_servant(
        self, frame: np.ndarray, slot: int, svt_id: int
    ) -> tuple[bool, float]:
        """Verify servant portrait in slot 0..5 on the Team Formation screen against Atlas assets."""
        if self.atlas_cache is None or not (0 <= slot < 6):
            return True, 1.0

        narrow_paths = self.atlas_cache.list_entity_assets("servant", svt_id, "narrow")
        face_paths = self.atlas_cache.list_entity_assets("servant", svt_id, "faces")
        if not narrow_paths and not face_paths:
            return True, 1.0

        # 6 Team Formation cards (exact 3 Starting + 3 Sub X anchors; portrait y = 210..620 at 1080p)
        vx1 = max(0, self.TEAM_SLOT_X[slot] - 12)
        vx2 = min(1920, self.TEAM_SLOT_X[slot] + 298)
        roi_rect = self.mapper.map_rect((vx1, 210, vx2, 620), "center")
        roi_raw = crop_roi(frame, roi_rect)
        scale = self.mapper.metrics.scale
        if roi_raw.size == 0 or scale <= 0:
            return True, 1.0
        if abs(scale - 1.0) > 1e-3:
            roi = cv2.resize(
                roi_raw,
                (max(8, round(roi_raw.shape[1] / scale)), max(8, round(roi_raw.shape[0] / scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw

        def _score_with_color(
            crop: np.ndarray, hit: tuple[float, Rect]
        ) -> tuple[float, float, float]:
            cc = float(hit[0])
            lx1, ly1, lx2, ly2 = hit[1]
            patch = roi[ly1:ly2, lx1:lx2]
            if patch.size == 0:
                return cc, cc, cc
            interp = (
                cv2.INTER_AREA
                if patch.shape[1] <= crop.shape[1] and patch.shape[0] <= crop.shape[0]
                else cv2.INTER_LINEAR
            )
            cr_res = cv2.resize(crop, (patch.shape[1], patch.shape[0]), interpolation=interp)
            mae = float(
                np.mean(np.abs(patch.astype(np.float32) - cr_res.astype(np.float32)))
            )
            color_sim = max(0.0, 1.0 - mae / 128.0)
            combined = 0.55 * cc + 0.45 * color_sim
            return cc, color_sim, combined

        best_score = 0.0
        for p in narrow_paths.values():
            tpl = load_image(p)
            if tpl is None:
                continue
            h, w = tpl.shape[:2]
            crop = tpl[int(h * 0.18) : int(h * 0.65), int(w * 0.10) : int(w * 0.90)]
            for sc in (2.0, 1.85, 2.15):
                hit = match_template(roi, crop, threshold=0.25, scale=sc)
                if hit is not None:
                    cc, color_sim, combined = _score_with_color(crop, hit)
                    best_score = max(best_score, combined)
                    if cc >= 0.62 and color_sim >= 0.65:
                        return True, round(best_score, 3)

        for p in face_paths.values():
            tpl = load_image(p)
            if tpl is None:
                continue
            h, w = tpl.shape[:2]
            crop = tpl[int(h * 0.20) : int(h * 0.80), int(w * 0.18) : int(w * 0.82)]
            for sc in (2.3, 2.1, 2.5):
                hit = match_template(roi, crop, threshold=0.25, scale=sc)
                if hit is not None:
                    cc, color_sim, combined = _score_with_color(crop, hit)
                    best_score = max(best_score, combined)
                    if cc >= 0.72 and color_sim >= 0.68 and combined >= 0.71:
                        return True, round(best_score, 3)

        return False, round(best_score, 3)

    def verify_team_ce(
        self, frame: np.ndarray, slot: int, ce_id: int
    ) -> tuple[bool, float]:
        """Verify Craft Essence thumbnail in slot 0..5 on the Team Formation screen."""
        if self.atlas_cache is None or not (0 <= slot < 6):
            return True, 1.0

        ce_paths = self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face")
        if not ce_paths:
            return True, 1.0

        # 6 Team Formation cards (exact 3 Starting + 3 Sub X anchors); CE box sits at y = 640..790 (1080p)
        vx1 = max(0, self.TEAM_SLOT_X[slot] - 15)
        vx2 = min(1920, self.TEAM_SLOT_X[slot] + 300)
        roi_rect = self.mapper.map_rect((vx1, 635, vx2, 865), "center")
        roi_raw = crop_roi(frame, roi_rect)
        scale = self.mapper.metrics.scale
        if roi_raw.size == 0 or scale <= 0:
            return True, 1.0
        if abs(scale - 1.0) > 1e-3:
            roi = cv2.resize(
                roi_raw,
                (max(8, round(roi_raw.shape[1] / scale)), max(8, round(roi_raw.shape[0] / scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw

        best_combined = 0.0
        for p in ce_paths.values():
            tpl = load_image(p)
            if tpl is None:
                continue
            h, w = tpl.shape[:2]
            # Crop unobstructed central CE art (avoids Lv badge & bottom-right MLB star)
            crop = tpl[int(h * 0.12) : int(h * 0.82), int(w * 0.10) : int(w * 0.78)]
            for sc in (1.65, 1.50, 1.80, 1.35, 1.95):
                hit = match_template(roi, crop, threshold=0.25, scale=sc)
                if hit is None:
                    continue
                cc = float(hit[0])
                lx1, ly1, lx2, ly2 = hit[1]
                patch = roi[ly1:ly2, lx1:lx2]
                color_sim = ce_color_similarity(patch, crop, allow_dimmed=False)
                combined = 0.55 * cc + 0.45 * color_sim
                best_combined = max(best_combined, combined)
                if cc >= 0.70 and color_sim >= 0.68 and combined >= 0.72:
                    return True, round(best_combined, 3)

        return False, round(best_combined, 3)

    # ------------------------------------------------------------------
    # 2. Wave / Round Detection
    # ------------------------------------------------------------------

    def detect_wave(self, frame: np.ndarray) -> tuple[int | None, int | None, list[DetectionBox]]:
        boxes: list[DetectionBox] = []
        cur = self._match_best_wave_digit(frame, "wave_current")
        tot = self._match_best_wave_digit(frame, "wave_total")
        if cur is not None:
            val, score, rect = cur
            boxes.append(
                DetectionBox(
                    label=f"Wave {val}",
                    rect=rect,
                    score=score,
                    category="wave",
                    color_bgr=COLOR_WAVE,
                )
            )
        if tot is not None:
            val_t, score_t, rect_t = tot
            boxes.append(
                DetectionBox(
                    label=f"Total {val_t}",
                    rect=rect_t,
                    score=score_t,
                    category="wave",
                    color_bgr=COLOR_WAVE,
                )
            )
        return (cur[0] if cur else None), (tot[0] if tot else None), boxes

    def _match_best_wave_digit(
        self, frame: np.ndarray, roi_name: str
    ) -> tuple[int, float, Rect] | None:
        roi_rect = self.mapper.get_roi(roi_name)
        roi = crop_roi(frame, roi_rect)
        best: tuple[int, float, Rect] | None = None
        for digit in (1, 2, 3):
            tpl = self._ui_tpl(f"digits/round{digit}.png")
            msk = self._ui_tpl(f"digits/round{digit}mask.png")
            if tpl is None:
                continue
            hit = match_template(
                roi,
                tpl,
                mask=msk,
                threshold=0.72,
                scale=self.mapper.metrics.scale,
            )
            if hit is not None and (best is None or hit[0] > best[1]):
                best = (digit, hit[0], _offset_rect(roi_rect, hit[1]))
        return best

    # ------------------------------------------------------------------
    # 3. Frontline Skill Availability (9 slots)
    # ------------------------------------------------------------------

    def detect_skills_available(self, frame: np.ndarray) -> tuple[list[bool], list[DetectionBox]]:
        cd_tpl = self._ui_tpl("incd.png" if self.server == "JP" else "incd1.png")
        freeze_tpl = self._ui_tpl("freeze1.png")
        freeze_mask = self._ui_tpl("freeze1mask.png")

        available: list[bool] = []
        boxes: list[DetectionBox] = []
        for idx in range(9):
            rect = self.mapper.get_roi("skill_cd", idx)
            roi = crop_roi(frame, rect)
            roi_40 = cv2.resize(roi, (40, 40), interpolation=cv2.INTER_AREA)

            on_cd = False
            score = 0.0
            if cd_tpl is not None:
                hit = match_template(roi_40, cd_tpl, threshold=0.62, scale=1.0)
                if hit is not None:
                    on_cd = True
                    score = hit[0]
            if not on_cd and freeze_tpl is not None:
                roi_50 = cv2.resize(roi, (50, 50), interpolation=cv2.INTER_AREA)
                hit = match_template(
                    roi_50, freeze_tpl, mask=freeze_mask, threshold=0.62, scale=1.0
                )
                if hit is not None:
                    on_cd = True
                    score = hit[0]

            is_ok = not on_cd
            available.append(is_ok)
            boxes.append(
                DetectionBox(
                    label=f"S{idx + 1}:{'OK' if is_ok else 'CD'}",
                    rect=rect,
                    score=score,
                    category="skill",
                    color_bgr=COLOR_SKILL_OK if is_ok else COLOR_SKILL_CD,
                )
            )
        return available, boxes

    # ------------------------------------------------------------------
    # 4. Frontline NP Gauge Digit Recognition (3 servants)
    # ------------------------------------------------------------------

    def detect_np_gauges(self, frame: np.ndarray) -> tuple[list[int | None], list[DetectionBox]]:
        cfg = self.mapper.layout["rois"]["np_digits"]
        anchor = cfg.get("anchor", "skill")
        base_x1 = int(cfg["base_x1"])
        base_x2 = int(cfg["base_x2"])
        y1 = int(cfg["y1"])
        y2 = int(cfg["y2"])
        stride = int(cfg["servant_stride"])
        step_dx = int(cfg["digit_step_dx"])
        step_one = int(cfg["digit_step_one_dx"])
        thresh = float(cfg.get("threshold", 0.65))

        digit_tpls = [
            (d, self._ui_tpl(f"digits/{d}.png"), self._ui_tpl(f"digits/mask{d}.png"))
            for d in range(10)
        ]

        results: list[int | None] = []
        boxes: list[DetectionBox] = []

        for svt_i in range(3):
            digits_found: list[int | None] = [None, None, None]
            dx = 0
            span_rect: Rect | None = None

            for place in range(3):
                vx1 = base_x1 + svt_i * stride - dx
                vx2 = base_x2 + svt_i * stride - dx
                rect = self.mapper.map_rect((vx1, y1, vx2, y2), anchor)
                roi = crop_roi(frame, rect)
                # Normalize digit crop back to 1920x1080 template scale
                scale = self.mapper.metrics.scale
                if abs(scale - 1.0) > 1e-3 and scale > 0:
                    norm_w = max(2, round(roi.shape[1] / scale))
                    norm_h = max(2, round(roi.shape[0] / scale))
                    roi = cv2.resize(roi, (norm_w, norm_h), interpolation=cv2.INTER_CUBIC)

                best_d: int | None = None
                best_score = -1.0
                # Hundreds place in FGO NP gauge can only be 1..3 (100%..300%) and glows brightly
                digit_candidates = (
                    [(d, tpl, msk) for d, tpl, msk in digit_tpls if d in (1, 2, 3)]
                    if place == 2
                    else digit_tpls
                )
                place_thresh = max(0.55, thresh - 0.12) if place == 2 else thresh
                for d, tpl, msk in digit_candidates:
                    if tpl is None:
                        continue
                    hit = match_template(roi, tpl, mask=msk, threshold=place_thresh, scale=1.0)
                    if hit is not None and hit[0] > best_score:
                        best_score = hit[0]
                        best_d = d

                digits_found[place] = best_d
                if best_d is not None:
                    span_rect = (
                        rect
                        if span_rect is None
                        else (
                            min(span_rect[0], rect[0]),
                            min(span_rect[1], rect[1]),
                            max(span_rect[2], rect[2]),
                            max(span_rect[3], rect[3]),
                        )
                    )
                    dx += step_one if best_d == 1 else step_dx
                else:
                    break

            if digits_found[0] is None:
                results.append(None)
            elif digits_found[1] == 0 and digits_found[2] is None:
                # FGO never renders leading-zero 2-digit NP (e.g. '00%' or '05%'):
                # a matched tens '0' with missing hundreds digit means >=100% whose '1'/'2'/'3'
                # missed matching — report None (uncertain) instead of falsely reporting 0%..9%!
                results.append(None)
            else:
                val = (
                    digits_found[0]
                    + (digits_found[1] or 0) * 10
                    + (digits_found[2] or 0) * 100
                )
                results.append(val)
                if span_rect is not None:
                    boxes.append(
                        DetectionBox(
                            label=f"NP{svt_i + 1}:{val}%",
                            rect=span_rect,
                            score=1.0,
                            category="np",
                            color_bgr=COLOR_NP,
                        )
                    )

        return results, boxes

    # ------------------------------------------------------------------
    # 5. Frontline Support Badge & Command Card Recognition (5 cards)
    # ------------------------------------------------------------------

    def detect_support_slot(
        self, frame: np.ndarray, *, stage: BattleStage = "battle_main"
    ) -> int | None:
        """Detect which frontline slot (0..2) carries the +SUPPORT badge."""
        scale = self.mapper.metrics.scale
        if stage == "battle_main":
            tpl = self._ui_tpl("assist1.png")
            if tpl is None:
                return None
            best_slot: int | None = None
            best_score = 0.0
            for slot in range(3):
                rect = self.mapper.map_rect((160 + slot * 480, 560, 520 + slot * 480, 720), "skill")
                hit = match_template(crop_roi(frame, rect), tpl, threshold=0.68, scale=scale)
                if hit is not None and hit[0] > best_score:
                    best_score = hit[0]
                    best_slot = slot
            if best_slot is not None:
                self._last_support_slot = best_slot
            return best_slot

        if stage == "battle_cards":
            # When directly inspecting battle_cards, check the top NP card badges if any NP is ready
            tpl = self._ui_tpl("assist.png")
            if tpl is None:
                return self._last_support_slot
            for slot in range(3):
                cx = 618 + slot * 347
                rect = self.mapper.map_rect((cx - 170, 120, cx + 170, 320), "cmdCard")
                hit = match_template(crop_roi(frame, rect), tpl, threshold=0.78, scale=scale)
                if hit is not None:
                    self._last_support_slot = slot
                    return slot
            return self._last_support_slot

        return self._last_support_slot

    def detect_card_crit_rate(self, frame: np.ndarray, card_index: int) -> int:
        """Recognize command card crit star percentage (0..100 in 10% steps)."""
        crit_dir = self.shared_dir / "crit_digits"
        crit_lbl = load_image(crit_dir / "critical.png")
        if crit_lbl is None:
            return 0

        scale = self.mapper.metrics.scale
        if scale <= 0:
            return 0
        # Use card layout virtual X directly from yaml to stay anchor-consistent across aspect ratios
        card_cfg = self.mapper.layout["rois"]["command_cards"][card_index]
        vx1 = int(card_cfg["rect"][0])
        anchor = card_cfg.get("anchor", "cmdCard")

        def _crop_1080(vrect: tuple[int, int, int, int]) -> np.ndarray:
            roi = crop_roi(frame, self.mapper.map_rect(vrect, anchor))
            if roi.size == 0:
                return roi
            tw = max(2, round(roi.shape[1] / scale))
            th = max(2, round(roi.shape[0] / scale))
            if abs(scale - 1.0) > 1e-3:
                return cv2.resize(roi, (tw, th), interpolation=cv2.INTER_AREA)
            return roi

        # Gate 1: golden "CRITICAL" label right below the percentage digits
        roi_lbl = _crop_1080((vx1, 582, vx1 + 160, 624))
        if (
            roi_lbl.size == 0
            or roi_lbl.shape[0] < crit_lbl.shape[0]
            or roi_lbl.shape[1] < crit_lbl.shape[1]
        ):
            return 0
        lbl_res = cv2.matchTemplate(roi_lbl, crit_lbl, cv2.TM_CCOEFF_NORMED)
        _, lbl_score, _, _ = cv2.minMaxLoc(lbl_res)
        if not np.isfinite(lbl_score) or float(lbl_score) < 0.58:
            return 0

        # Gate 2: hundreds digit "1" -> 100%
        h1_tpl = load_image(crit_dir / "h1.png", gray=True)
        h1_msk = load_image(crit_dir / "mask_h1.png", gray=True)
        roi_h_bgr = _crop_1080((vx1 + 10, 542, vx1 + 75, 604))
        if h1_tpl is not None and roi_h_bgr.size > 0:
            roi_h = cv2.cvtColor(roi_h_bgr, cv2.COLOR_BGR2GRAY)
            if roi_h.shape[0] >= h1_tpl.shape[0] and roi_h.shape[1] >= h1_tpl.shape[1]:
                res_h = cv2.matchTemplate(roi_h, h1_tpl, cv2.TM_CCOEFF_NORMED, mask=h1_msk)
                _, h1_score, _, _ = cv2.minMaxLoc(res_h)
                if np.isfinite(h1_score) and float(h1_score) >= 0.66:
                    return 100

        # Gate 3: tens digit "1".."9" -> 10%..90%
        roi_t_bgr = _crop_1080((vx1 + 35, 542, vx1 + 122, 604))
        if roi_t_bgr.size == 0:
            return 0
        roi_t = cv2.cvtColor(roi_t_bgr, cv2.COLOR_BGR2GRAY)
        best_digit = 0
        best_score = -1.0
        for d in range(1, 10):
            tpl = load_image(crit_dir / f"{d}.png", gray=True)
            msk = load_image(crit_dir / f"mask{d}.png", gray=True)
            if tpl is None or roi_t.shape[0] < tpl.shape[0] or roi_t.shape[1] < tpl.shape[1]:
                continue
            res_t = cv2.matchTemplate(roi_t, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
            _, mx, _, _ = cv2.minMaxLoc(res_t)
            if np.isfinite(mx) and float(mx) > best_score:
                best_score = float(mx)
                best_digit = d

        return best_digit * 10 if best_score >= 0.50 else 0

    def recognize_command_cards(
        self,
        frame: np.ndarray,
        frontline_svt_ids: list[int | None] | None = None,
        *,
        support_slot: int | None = None,
    ) -> tuple[list[CommandCardInfo], list[DetectionBox]]:
        """Identify color, affinity, seal, crit rate, and narrow-pool servant owner for all 5 cards."""
        color_tpls = {
            "B": self._ui_tpl("Buster.png"),
            "A": self._ui_tpl("Arts.png"),
            "Q": self._ui_tpl("Quick.png"),
        }
        weak_tpl = self._ui_tpl("weak.png")
        resist_tpl = self._ui_tpl("resist.png")
        freeze_tpl = self._ui_tpl("freeze.png")
        assist_tpl = self._ui_tpl("assist.png")
        assist1_tpl = self._ui_tpl("assist1.png")

        # Resolve which frontline slot (0..2) is the support servant (for duplicate-servant disambiguation)
        resolved_support_slot = (
            support_slot
            if support_slot is not None
            else self.detect_support_slot(frame, stage="battle_cards")
        )

        # Load narrow-pool cached servant templates for ONLY the 3 active frontline servants
        # Deduplicate template matching by svt_id, keeping all frontline slots that share that svt_id
        svt_slots_map: dict[int, list[int]] = {}
        svt_pool: list[tuple[int, list[tuple[np.ndarray, np.ndarray | None, float]]]] = []
        if frontline_svt_ids and self.atlas_cache is not None:
            for slot_idx, sid in enumerate(frontline_svt_ids[:3]):
                if sid is None:
                    continue
                if sid not in svt_slots_map:
                    tpls = self._load_servant_card_templates(sid)
                    if tpls:
                        svt_slots_map[sid] = [slot_idx]
                        svt_pool.append((sid, tpls))
                else:
                    svt_slots_map[sid].append(slot_idx)

        cards: list[CommandCardInfo] = []
        boxes: list[DetectionBox] = []
        scale = self.mapper.metrics.scale

        for idx in range(5):
            card_rect = self.mapper.get_roi("command_cards", idx)
            card_roi = crop_roi(frame, card_rect)

            # 1) Card Color (B/A/Q)
            best_color: Literal["B", "A", "Q"] | None = None
            best_color_score = -1.0
            for c_key, tpl in color_tpls.items():
                if tpl is None:
                    continue
                hit = match_template(card_roi, tpl, threshold=0.62, scale=scale)
                if hit is not None and hit[0] > best_color_score:
                    best_color_score = hit[0]
                    best_color = c_key  # type: ignore[assignment]

            # 2) Weak / Resist
            wr_rect = self.mapper.get_roi("weak_resist", idx)
            wr_roi = crop_roi(frame, wr_rect)
            affinity: Literal["weak", "resist", "normal"] = "normal"
            if weak_tpl is not None and match_template(wr_roi, weak_tpl, threshold=0.72, scale=scale):
                affinity = "weak"
            elif resist_tpl is not None and match_template(wr_roi, resist_tpl, threshold=0.72, scale=scale):
                affinity = "resist"

            # 3) Sealed / Frozen
            sealed = bool(
                freeze_tpl is not None
                and match_template(card_roi, freeze_tpl, threshold=0.75, scale=scale) is not None
            )

            # 4) Support badge on card (+SUPPORT)
            is_support_card = bool(
                (assist_tpl is not None and match_template(card_roi, assist_tpl, threshold=0.75, scale=scale))
                or (assist1_tpl is not None and match_template(card_roi, assist1_tpl, threshold=0.75, scale=scale))
            )

            # 5) Crit Star Percentage (0..100%)
            crit_rate = self.detect_card_crit_rate(frame, idx)

            # 6) Narrow-pool Servant Owner + Duplicate-Servant Support Disambiguation
            # Normalize upper-middle card portrait strip (above Buster/Arts/Quick text) to 1080p scale
            # and use alpha-masked TM_SQDIFF_NORMED to ignore red/blue/green card backgrounds!
            best_slot: int | None = None
            best_svt_id: int | None = None
            best_svt_score = -1.0
            if svt_pool and scale > 0:
                card_cfg = self.mapper.layout["rois"]["command_cards"][idx]
                vx1, vy1, vx2, _ = card_cfg["rect"]
                anchor = card_cfg.get("anchor", "cmdCard")
                art_raw = crop_roi(
                    frame, self.mapper.map_rect((vx1, vy1 + 45, vx2, vy1 + 260), anchor)
                )
                art_1080 = (
                    cv2.resize(
                        art_raw,
                        (
                            max(16, round(art_raw.shape[1] / scale)),
                            max(16, round(art_raw.shape[0] / scale)),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                    if (art_raw.size > 0 and abs(scale - 1.0) > 1e-3)
                    else art_raw
                )
                for sid, tpls in svt_pool:
                    for tpl_bgr, tpl_msk, orig_w in tpls:
                        if tpl_msk is not None and art_1080.size > 0:
                            for target_w in (260.0, 290.0, 320.0):
                                sc = target_w / orig_w
                                tw = max(8, round(tpl_bgr.shape[1] * sc))
                                th = max(8, round(tpl_bgr.shape[0] * sc))
                                if th > art_1080.shape[0] or tw > art_1080.shape[1]:
                                    continue
                                rb = cv2.resize(tpl_bgr, (tw, th), interpolation=cv2.INTER_AREA)
                                rm = cv2.resize(
                                    tpl_msk, (tw, th), interpolation=cv2.INTER_NEAREST
                                )
                                res = cv2.matchTemplate(
                                    art_1080, rb, cv2.TM_SQDIFF_NORMED, mask=rm
                                )
                                if not np.all(np.isfinite(res)):
                                    res = np.where(np.isfinite(res), res, 1.0)
                                mn, _, _, _ = cv2.minMaxLoc(res)
                                score = 1.0 - float(mn)
                                if score >= 0.62 and score > best_svt_score:
                                    best_svt_score = score
                                    best_svt_id = sid
                        else:
                            hit = match_template(
                                card_roi,
                                tpl_bgr,
                                threshold=0.45,
                                scale=scale * (290.0 / orig_w if orig_w >= 220 else 1.0),
                            )
                            if hit is not None and hit[0] > best_svt_score:
                                best_svt_score = hit[0]
                                best_svt_id = sid

            if best_svt_id is not None:
                candidate_slots = svt_slots_map.get(best_svt_id, [])
                if len(candidate_slots) == 1:
                    best_slot = candidate_slots[0]
                elif len(candidate_slots) > 1:
                    if resolved_support_slot is not None and resolved_support_slot in candidate_slots:
                        if is_support_card:
                            best_slot = resolved_support_slot
                        else:
                            non_sup = [s for s in candidate_slots if s != resolved_support_slot]
                            best_slot = non_sup[0] if non_sup else candidate_slots[0]
                    else:
                        best_slot = candidate_slots[0]

            # If card explicitly has +SUPPORT badge and support_slot is known, trust it as fallback
            if best_slot is None and is_support_card and resolved_support_slot is not None:
                best_slot = resolved_support_slot
                if frontline_svt_ids and 0 <= resolved_support_slot < len(frontline_svt_ids):
                    best_svt_id = frontline_svt_ids[resolved_support_slot]

            info = CommandCardInfo(
                index=idx,
                color=best_color,
                servant_slot=best_slot,
                svt_id=best_svt_id,
                is_support_card=is_support_card,
                affinity=affinity,
                sealed=sealed,
                crit_rate=crit_rate,
                servant_score=max(0.0, best_svt_score),
            )
            cards.append(info)

            color_bgr = (
                COLOR_CARD_B
                if best_color == "B"
                else COLOR_CARD_A
                if best_color == "A"
                else COLOR_CARD_Q
                if best_color == "Q"
                else COLOR_STAGE
            )
            slot_tag = f"S{(best_slot + 1)}" if best_slot is not None else "?"
            sup_tag = " SUP" if is_support_card else ""
            aff_tag = " WK" if affinity == "weak" else (" RS" if affinity == "resist" else "")
            crit_tag = f" {crit_rate}%" if crit_rate > 0 else ""
            boxes.append(
                DetectionBox(
                    label=f"C{idx + 1}:{slot_tag}{best_color or '?'}{sup_tag}{aff_tag}{crit_tag}",
                    rect=card_rect,
                    score=max(best_color_score, best_svt_score, 0.0),
                    category="card",
                    color_bgr=color_bgr,
                    extra=info.to_dict(),
                )
            )

        return cards, boxes

    def _load_servant_card_templates(
        self, svt_id: int
    ) -> list[tuple[np.ndarray, np.ndarray | None, float]]:
        if self.atlas_cache is None:
            return []
        paths = self.atlas_cache.list_entity_assets("servant", svt_id, "commands")
        if not paths:
            paths = self.atlas_cache.list_entity_assets("servant", svt_id, "faces")
        loaded: list[tuple[np.ndarray, np.ndarray | None, float]] = []
        for path in paths.values():
            if not path.is_file():
                continue
            raw = np.fromfile(str(path), dtype=np.uint8)
            if raw.size == 0:
                continue
            img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3:
                continue
            h, w = img.shape[:2]
            if h >= 220 and w >= 220:
                # Atlas 256x256 command sprites have alpha backgrounds; crop torso/head & extract opaque mask
                y1, y2 = int(h * 0.22), int(h * 0.64)
                x1, x2 = int(w * 0.20), int(w * 0.80)
                bgr = img[y1:y2, x1:x2, :3]
                if img.shape[2] == 4:
                    msk = (img[y1:y2, x1:x2, 3] > 210).astype(np.uint8) * 255
                    msk = cv2.erode(msk, np.ones((3, 3), np.uint8), iterations=1)
                    if int((msk > 0).sum()) < 40:
                        msk = None
                else:
                    msk = None
                loaded.append((bgr, msk, float(w)))
            else:
                loaded.append((img[:, :, :3], None, float(w)))
        return loaded

    # ------------------------------------------------------------------
    # 6. Full Frame Analysis (used by BattleEngine & Live Debug UI)
    # ------------------------------------------------------------------

    def analyze_frame(
        self,
        frame: np.ndarray,
        *,
        frontline_svt_ids: list[int | None] | None = None,
        support_slot: int | None = None,
        include_skills: bool = True,
        include_cards: bool = True,
        include_post_battle: bool = True,
    ) -> FrameAnalysis:
        h, w = frame.shape[:2]
        if (w, h) != (self.mapper.metrics.width, self.mapper.metrics.height):
            self.mapper.update_screen_size(w, h)

        stage, boxes = self.detect_stage(frame, include_post_battle=include_post_battle)
        analysis = FrameAnalysis(stage=stage, boxes=boxes)

        if stage == "battle_main":
            wave, total, wave_boxes = self.detect_wave(frame)
            nps, np_boxes = self.detect_np_gauges(frame)
            sup_slot = (
                support_slot
                if support_slot is not None
                else self.detect_support_slot(frame, stage="battle_main")
            )
            analysis.wave = wave
            analysis.total_waves = total
            analysis.np_gauges = nps
            analysis.support_slot = sup_slot
            analysis.boxes.extend(wave_boxes)
            analysis.boxes.extend(np_boxes)
            if include_skills:
                skills, skill_boxes = self.detect_skills_available(frame)
                analysis.skills_available = skills
                analysis.boxes.extend(skill_boxes)
        elif stage == "battle_cards":
            wave, total, wave_boxes = self.detect_wave(frame)
            nps, np_boxes = self.detect_np_gauges(frame)
            sup_slot = (
                support_slot
                if support_slot is not None
                else self.detect_support_slot(frame, stage="battle_cards")
            )
            analysis.wave = wave
            analysis.total_waves = total
            analysis.np_gauges = nps
            analysis.support_slot = sup_slot
            analysis.boxes.extend(wave_boxes)
            analysis.boxes.extend(np_boxes)
            if include_cards:
                cards, card_boxes = self.recognize_command_cards(
                    frame,
                    frontline_svt_ids,
                    support_slot=sup_slot,
                )
                analysis.cards = cards
                analysis.boxes.extend(card_boxes)

        return analysis
