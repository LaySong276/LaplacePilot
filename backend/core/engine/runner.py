"""Event-driven 5-stage FGO BattleRunner state machine with watchdog recovery."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.driver import DeviceDriver
from backend.core.engine.append_skills import append_differences
from backend.core.engine.assist import CLASS_TAB_LABELS_CN, AssistMatcher
from backend.core.engine.cards import CardPicker
from backend.core.laplace.models import (
    BattlePlan,
    CardMissPolicy,
    CardSelectionPlan,
    CardSlotRule,
    EnemyTargetAction,
    OrderChangeAction,
    SkillAction,
    TurnPlan,
)
from backend.core.skill_choices import skill_choice_error
from backend.core.vision.append_skills import detect_team_append_levels
from backend.core.vision.matcher import DetectionBox, crop_roi, load_image, match_template
from backend.core.vision.recognizer import BattleStage, BattleVision
from backend.core.vision.skill_choice import read_skill_modal

logger = logging.getLogger(__name__)

RunnerState = Literal["idle", "running", "stopping", "finished", "paused_alert", "error"]


@dataclass(slots=True)
class RunConfig:
    target_runs: int = 10
    apple_priority: list[str] = field(default_factory=lambda: ["gold", "silver", "blue", "copper"])
    allow_other_apple: bool = True
    clear_ap_after_target: bool = False
    stop_on_full_bond: bool = True
    on_card_miss: CardMissPolicy | None = None
    action_delay_sec: float = 0.25
    stuck_timeout_sec: float = 45.0
    auto_restart_on_stuck: bool = False
    check_first_battle_settings: bool = True
    max_assist_scrolls: int = 20


@dataclass(slots=True)
class EngineStatus:
    state: RunnerState = "idle"
    plan_id: str | None = None
    plan_name: str | None = None
    runs_completed: int = 0
    target_runs: int = 0
    current_stage: str = "unknown"
    current_wave: int | None = None
    current_turn: int = 0
    current_action_index: int = 0
    current_turn_actions: int = 0
    current_action_label: str | None = None
    current_card_index: int = 0
    current_card_label: str | None = None
    current_turn_cards: list[str] = field(default_factory=list)
    avg_run_sec: float = 0.0
    stuck_restarts: int = 0
    last_message: str = "空闲"
    last_error: str | None = None
    alert_title: str | None = None
    alert_detail: str | None = None
    alert_reason: str | None = None
    notice_id: int = 0
    notice_reason: str | None = None
    notice_title: str | None = None
    notice_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BattleRunner:
    """Executes a compiled `BattlePlan` across all 5 farming stages in a background worker thread."""

    def __init__(
        self,
        device: DeviceDriver,
        atlas_cache: AtlasCacheStore,
        *,
        logs_dir: Path | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.device = device
        self.atlas_cache = atlas_cache
        self.logs_dir = logs_dir
        self._on_event = on_event

        self.read_own_append: Callable[[int], list[int | None]] | None = None
        self.vision = BattleVision(device.mapper, atlas_cache=atlas_cache)
        self.assist_matcher = AssistMatcher(device.mapper, atlas_cache)
        self.card_picker = CardPicker()

        self._lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._alert_triggered = False
        self._thread: threading.Thread | None = None
        self._status = EngineStatus()
        self._last_preview_boxes: list[DetectionBox] = []
        self._emitted_notice_reasons: set[str] = set()
        self._slow_capture_streak: int = 0
        self._slow_capture_samples: list[float] = []
        self._adb_degraded_streak: int = 0

        # Per-run dynamic state
        self._turn_counter = 0
        self._turn_actions_done = False
        self._live_frontline_ids: list[int | None] = [None, None, None]
        self._live_backline_ids: list[int | None] = [None, None, None]
        self._live_support_slot: int | None = None
        self._live_backline_support_idx: int | None = None
        self._last_np_gauges: list[int | None] = [None, None, None]
        self._assist_scroll_count = 0
        self._assist_tab_checked_extra = False
        self._assist_tab_checked_all = False
        self._assist_any_tap_streak = 0
        self._team_checked_once = False
        self._full_board_selected = False
        self._board_refresh_attempts = 0
        self._skill_confirm_checked = False
        self._battle_speed_checked = False
        self._saw_settlement = False
        self._last_known_stage: BattleStage = "unknown"
        self._last_logged_stage: BattleStage | None = None
        self._last_assist_log_key: str | None = None
        self._run_start_ts = 0.0
        self._run_durations: list[float] = []
        self._last_frame_sig: np.ndarray | None = None
        self._last_change_ts = 0.0
        self._loading_wait_since: float | None = None
        self._loading_wait_last_log = 0.0

    def status(self) -> EngineStatus:
        with self._lock:
            return EngineStatus(**asdict(self._status))

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def last_preview_boxes(self) -> list[DetectionBox]:
        with self._preview_lock:
            return list(self._last_preview_boxes)

    def _set_preview_boxes(self, boxes: list[DetectionBox]) -> None:
        with self._preview_lock:
            self._last_preview_boxes = list(boxes)

    def start(self, plan: BattlePlan, config: RunConfig | None = None) -> EngineStatus:
        if self.is_running():
            raise RuntimeError("刷本任务已在运行中")

        run_cfg = config or RunConfig()
        self._stop_event.clear()
        self._alert_triggered = False
        self._run_durations.clear()
        self._team_checked_once = False
        self._skill_confirm_checked = False
        self._battle_speed_checked = False
        self._loading_wait_since = None
        self._loading_wait_last_log = 0.0
        self._emitted_notice_reasons.clear()
        self._slow_capture_streak = 0
        self._slow_capture_samples.clear()
        self._adb_degraded_streak = 0
        self._set_preview_boxes([])
        self._reset_battle_state(plan)

        with self._lock:
            self._status = EngineStatus(
                state="running",
                plan_id=plan.plan_id,
                plan_name=plan.name,
                runs_completed=0,
                target_runs=run_cfg.target_runs,
                last_message=f"启动刷本：{plan.name}（目标 {run_cfg.target_runs} 次）",
            )
        self._emit("status", self._status.last_message)

        self._thread = threading.Thread(
            target=self._loop_entry,
            args=(plan, run_cfg),
            name="LaplaceBattleRunner",
            daemon=True,
        )
        self._thread.start()
        return self.status()

    def stop(self) -> EngineStatus:
        self._stop_event.set()
        with self._lock:
            if self._status.state == "running":
                self._status.state = "stopping"
                self._status.last_message = "正在停止刷本任务..."
        self._emit("status", "收到停止指令，正在安全退出...")
        return self.status()

    def _reset_battle_state(self, plan: BattlePlan) -> None:
        self._full_board_selected = False
        self._board_refresh_attempts = 0
        self._turn_counter = 0
        self._turn_actions_done = False
        self._assist_scroll_count = 0
        self._assist_tab_checked_extra = False
        self._assist_tab_checked_all = False
        self._assist_any_tap_streak = 0
        self._saw_settlement = False
        self._last_known_stage = "unknown"
        self._last_logged_stage = None
        self._last_assist_log_key = None
        self._run_start_ts = time.monotonic()
        self._live_frontline_ids = [None, None, None]
        self._live_backline_ids = [None, None, None]
        self._live_support_slot = None
        self._live_backline_support_idx = None
        self._last_np_gauges = [None, None, None]
        for m in plan.team:
            if 0 <= m.slot < 3:
                self._live_frontline_ids[m.slot] = m.svt_id
                if m.is_support:
                    self._live_support_slot = m.slot
            elif 3 <= m.slot < 6:
                self._live_backline_ids[m.slot - 3] = m.svt_id
                if m.is_support:
                    self._live_backline_support_idx = m.slot - 3

    def _emit(self, event_type: str, message: str, extra: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "type": event_type,
            "message": message,
            "status": self.status().to_dict(),
        }
        if extra:
            payload.update(extra)
        if self._on_event is not None:
            try:
                self._on_event(payload)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Event subscriber error: %s", exc)

    def _emit_debug(
        self,
        source: str,
        message: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Emit a verbose debug-only trace (captured by DebugLogStore, hidden from concise UI stream)."""
        if self._on_event is None:
            return
        payload: dict[str, Any] = {
            "type": "debug",
            "source": source,
            "message": message,
            "detail": detail or {},
        }
        try:
            self._on_event(payload)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Debug event subscriber error: %s", exc)

    def _update_status(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._status, k, v)

    def _emit_notice(self, *, reason: str, title: str, detail: str) -> bool:
        """Emit a non-blocking fallback notice modal without interrupting background farming."""
        if reason in self._emitted_notice_reasons:
            return False
        self._emitted_notice_reasons.add(reason)
        with self._lock:
            self._status.notice_id += 1
            nid = self._status.notice_id
            self._status.notice_reason = reason
            self._status.notice_title = title
            self._status.notice_detail = detail
        self._emit(
            "notice",
            title,
            extra={
                "notice_id": nid,
                "reason": reason,
                "title": title,
                "detail": detail,
                "non_blocking": True,
            },
        )
        return True

    def _check_runtime_health(self) -> None:
        """Detect degraded capture / persistent lag that cannot be auto-healed and notify non-blockingly."""
        stats_fn = getattr(self.device, "stats", None)
        if not callable(stats_fn):
            return
        stats = stats_fn()
        if stats is None:
            return
        prefer_dc = bool(getattr(self.device, "prefer_droidcast", False))

        if stats.capture_backend == "droidcast":
            self._adb_degraded_streak = 0
            if "droidcast_degraded" in self._emitted_notice_reasons:
                self._emitted_notice_reasons.discard("droidcast_degraded")
                with self._lock:
                    if self._status.notice_reason == "droidcast_degraded":
                        self._status.notice_reason = None
                        self._status.notice_title = None
                        self._status.notice_detail = None
                self._emit("log", "高速截屏通道（DroidCast）已自动恢复，刷本速度将恢复正常")
        elif prefer_dc and stats.capture_backend == "adb_screencap":
            self._adb_degraded_streak += 1
            degraded_reason = getattr(stats, "degraded_reason", None)
            if degraded_reason or self._adb_degraded_streak >= 2:
                res_txt = (
                    f"{stats.width}×{stats.height}"
                    if stats.width > 0 and stats.height > 0
                    else "当前分辨率"
                )
                ms_txt = f"（单帧约 {stats.last_capture_ms:.0f}ms）" if stats.last_capture_ms > 0 else ""
                err_line = f"\n诊断信息：{degraded_reason}" if degraded_reason else ""
                self._emit_notice(
                    reason="droidcast_degraded",
                    title="高速截屏（DroidCast）自动恢复失败，已降级兼容模式",
                    detail=(
                        "检测到高速截屏通道（DroidCast）断开且自动重连未能成功，"
                        "已自动降级为 ADB 兼容截屏继续运行。\n"
                        f"后台刷本不会被中断，但运行速度会明显变慢（当前 {res_txt}{ms_txt}）。\n\n"
                        "建议解决方案（可在当前周回结束后操作）：\n"
                        "1. 点击顶部「断开」再点「连接」重新拉起 DroidCast；\n"
                        "2. 若仍无法恢复，建议重启模拟器或重启 LaplacePilot；\n"
                        "3. 若当前为 2K/4K 高分辨率，调至 1920×1080 可显著提速。"
                        f"{err_line}"
                    ),
                )
            self._slow_capture_streak = 0
            self._slow_capture_samples.clear()
            return

        # General persistent slow-capture fallback (e.g. simulator/ADB hung or severe lag)
        cap_ms = float(stats.last_capture_ms or 0.0)
        if cap_ms >= 1500.0:
            self._slow_capture_streak += 1
            self._slow_capture_samples.append(cap_ms)
            if self._slow_capture_streak >= 8:
                avg_ms = sum(self._slow_capture_samples[-8:]) / 8.0
                self._emit_notice(
                    reason="slow_capture_persistent",
                    title="检测到画面截屏持续过慢，建议稍后重启恢复",
                    detail=(
                        f"连续 {self._slow_capture_streak} 次截屏耗时超过 1.5 秒"
                        f"（近期均值约 {avg_ms:.0f}ms），脚本难以在运行中自主修复。\n"
                        "后台刷本将继续执行，不会被中断。\n\n"
                        "建议解决方案：\n"
                        "1. 在本轮刷本结束后重启模拟器，清理长时间挂机累积的图形/ADB 卡顿；\n"
                        "2. 重启 LaplacePilot 或重新断开/连接设备；\n"
                        "3. 建议将模拟器分辨率设为 1920×1080 以获得最佳效率。"
                    ),
                )
        else:
            self._slow_capture_streak = 0
            if self._slow_capture_samples:
                self._slow_capture_samples.clear()

    def _sleep(self, sec: float) -> None:
        self._stop_event.wait(timeout=max(0.0, sec))

    # ------------------------------------------------------------------
    # Main 5-Stage Loop
    # ------------------------------------------------------------------

    def _loop_entry(self, plan: BattlePlan, cfg: RunConfig) -> None:
        self._last_change_ts = time.monotonic()
        self._last_frame_sig = None

        try:
            while not self._stop_event.is_set():
                frame = self.device.capture()
                self._check_runtime_health()

                include_post_battle = self._last_known_stage not in (
                    "assist",
                    "team",
                    "loading",
                    "apple",
                    "quest_confirm",
                )
                analysis = self.vision.analyze_frame(
                    frame,
                    frontline_svt_ids=self._live_frontline_ids,
                    support_slot=self._live_support_slot,
                    include_skills=False,
                    include_cards=False,
                    include_post_battle=include_post_battle,
                )
                self._set_preview_boxes(analysis.boxes)
                stage: BattleStage = analysis.stage
                stage_changed = stage != self._last_logged_stage
                if stage_changed:
                    self._last_logged_stage = stage
                    self._emit_debug(
                        "engine.stage",
                        f"画面阶段切换 -> {stage}",
                        {
                            "stage": stage,
                            "wave": analysis.wave,
                            "total_waves": analysis.total_waves,
                            "np_gauges": analysis.np_gauges,
                            "boxes": [b.to_dict() for b in analysis.boxes],
                            "frame_size": [frame.shape[1], frame.shape[0]],
                        },
                    )
                if stage != "unknown":
                    self._last_known_stage = stage
                if stage not in ("assist", "unknown"):
                    self._assist_any_tap_streak = 0
                # Only trust NP gauges read on battle_main (battle_cards hides the bottom NP bar);
                # replace rather than preserving stale <100% values from earlier turns.
                if stage == "battle_main" and analysis.np_gauges:
                    self._last_np_gauges = list(analysis.np_gauges[:3])
                if self._live_support_slot is None and analysis.support_slot is not None:
                    self._live_support_slot = analysis.support_slot
                self._update_status(
                    current_stage=stage,
                    current_wave=analysis.wave,
                )
                if stage_changed:
                    self._emit("progress", "")

                # Evaluate watchdog AFTER stage detection so connecting/loading/reconnect dialogs
                # are handled first and never falsely force-restart the game to Title Screen.
                if self._check_stuck_watchdog(frame, stage, cfg):
                    break

                if stage == "data_update":
                    self._handle_data_update()
                    break
                if stage == "connecting":
                    self._handle_connecting(frame)
                elif stage == "apple":
                    if self._handle_apple(frame, cfg):
                        break
                elif stage == "quest_confirm":
                    self._handle_quest_confirm(frame)
                elif stage == "assist":
                    if self._saw_settlement and self._record_completed_run(plan, cfg):
                        break
                    self._handle_assist(frame, plan, cfg)
                elif stage == "team":
                    if self._handle_team(frame, plan):
                        break
                elif stage == "battle_main":
                    if self._dismiss_stray_popup(frame, context="战斗界面"):
                        continue
                    self._handle_battle_main(
                        plan,
                        analysis.wave,
                        self._last_np_gauges,
                        cfg,
                        frame=frame,
                    )
                elif stage == "battle_cards":
                    if self._handle_battle_cards(frame, plan, self._last_np_gauges, cfg):
                        break
                elif stage == "settlement":
                    if self._handle_settlement(frame, plan, cfg):
                        break
                elif stage == "loading":
                    self._sleep(0.35)
                else:
                    # Detect party-wipe "Continue / 续关" dialog immediately so we pause cleanly
                    # without touching Command Spells / SQ or waiting 45s for screen_stuck!
                    if self.vision.detect_battle_defeat_continue(frame):
                        self._handle_battle_defeat(frame)
                        break
                    # Check for Bond 10 CE obtain / detail screen ('< 閉じる') or stray popup ('X') first!
                    top_close_pt = self.vision.detect_top_left_close(frame)
                    close_pt = (
                        None if top_close_pt is not None else self.vision.detect_stray_popup_close(frame)
                    )
                    if top_close_pt is not None:
                        self._emit("log", "检测到详情/羁绊10礼装弹窗（閉じる），已自动点击左上角关闭")
                        self.device.tap(*top_close_pt)
                        self._sleep(0.8)
                    elif close_pt is not None:
                        self._emit("log", "检测到意外详情弹窗，已自动点击关闭")
                        self.device.tap(*close_pt)
                        self._sleep(0.5)
                    elif self._last_known_stage in ("battle_main", "battle_cards", "settlement"):
                        # ONLY tap empty-sky skip during combat / post-battle settlement transitions!
                        # Never blind-tap (1160, 340) during Assist/Team/Connecting transitions,
                        # because (1160, 340) lands directly on Row 1 of the Assist List!
                        x, y = self.device.mapper.get_point("settle_skip_tap")
                        self.device.tap(x, y)
                        self._sleep(0.35)
                    else:
                        self._sleep(0.25)

            if self._alert_triggered:
                # Already emitted paused_alert status & popup alert payload
                return
            if self._stop_event.is_set():
                self._update_status(state="idle", last_message="任务已手动停止")
                self._emit("status", "刷本任务已停止")
            else:
                self._update_status(state="finished", last_message="刷本任务已完成")
                self._emit("status", "刷本任务已完成！")
        except Exception as exc:
            logger.exception("BattleRunner stopped with error")
            self._update_status(state="error", last_error=str(exc), last_message=f"异常中止: {exc}")
            self._emit("error", f"刷本异常中止: {exc}")

    def _save_stuck_snapshot(self, frame: np.ndarray) -> Path | None:
        if not self.logs_dir:
            return None
        stuck_dir = self.logs_dir / "stuck"
        stuck_dir.mkdir(parents=True, exist_ok=True)
        out_path = stuck_dir / f"stuck_{int(time.time())}.png"
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            out_path.write_bytes(buf.tobytes())
            return out_path
        return None

    def _check_stuck_watchdog(
        self, frame: np.ndarray, stage: BattleStage, cfg: RunConfig
    ) -> bool:
        now = time.monotonic()
        tiny = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)

        # Never force-restart during active network loading / connecting / data update screens:
        # JP server loading & timeout-to-reconnect commonly exceed 45s while only tiny Fou animates.
        if stage in ("connecting", "loading", "data_update"):
            self._last_frame_sig = tiny
            self._last_change_ts = now
            if stage in ("connecting", "loading"):
                if self._loading_wait_since is None:
                    self._loading_wait_since = now
                    self._loading_wait_last_log = now
                elif (now - self._loading_wait_last_log) >= max(15.0, cfg.stuck_timeout_sec):
                    waited = int(now - self._loading_wait_since)
                    self._emit(
                        "log",
                        f"画面持续处于加载/通信中（已等待 {waited}s），继续等待网络恢复或「やり直す / 重试」弹窗...",
                    )
                    self._loading_wait_last_log = now
            return False

        self._loading_wait_since = None

        if self._last_frame_sig is None:
            self._last_frame_sig = tiny
            self._last_change_ts = now
            return False

        diff = float(np.mean(np.abs(tiny.astype(np.float32) - self._last_frame_sig.astype(np.float32))))
        if diff > 2.0:
            self._last_frame_sig = tiny
            self._last_change_ts = now
            return False

        if (now - self._last_change_ts) <= cfg.stuck_timeout_sec:
            return False

        # Final safeguard: if a 'やり直す / 重试' dialog is visible, click it instead of treating as stuck!
        reconn_hit = self.vision.detect_reconnect_button(frame)
        if reconn_hit is not None:
            _, rect = reconn_hit
            x, y = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
            self.device.tap(x, y)
            self._last_change_ts = now
            self._emit("log", "检测到网络重连提示，已点击「やり直す / 重试」")
            self._sleep(1.5)
            return False

        self._save_stuck_snapshot(frame)

        if cfg.auto_restart_on_stuck:
            self._emit("log", f"画面超过 {cfg.stuck_timeout_sec:.0f}s 无变化，按设置尝试重启恢复...")
            self.device.restart_game()
            with self._lock:
                self._status.stuck_restarts += 1
            self._last_change_ts = time.monotonic()
            self._sleep(8.0)
            return False

        # Safe default: pause with alert instead of force-restarting FGO into Title Screen loop
        title = "画面长时间无变化，已自动暂停"
        detail = (
            f"画面已超过 {cfg.stuck_timeout_sec:.0f} 秒无变化（当前阶段：{stage}）。\n"
            "为避免强制重启游戏退回标题画面导致卡死，已自动暂停并保存诊断截图。\n"
            "请检查游戏画面（如网络弹窗、公告或意外界面）后重新启动刷本。"
        )
        self._alert_triggered = True
        self._stop_event.set()
        self._update_status(
            state="paused_alert",
            last_message=title,
            last_error=f"画面超过 {cfg.stuck_timeout_sec:.0f}s 无变化（stage={stage}）",
            alert_title=title,
            alert_detail=detail,
            alert_reason="screen_stuck",
        )
        self._emit(
            "alert",
            title,
            extra={
                "title": title,
                "detail": detail,
                "reason": "screen_stuck",
                "stage": stage,
            },
        )
        return True

    def _handle_data_update(self) -> None:
        title = "检测到游戏数据更新，已自动暂停"
        detail = (
            "游戏弹出「データ更新 / 数据更新」提示，下载更新后将返回标题画面。\n"
            "已自动暂停刷本（未执行任何点击），请手动完成数据更新并重新进入副本后再继续。"
        )
        self._alert_triggered = True
        self._stop_event.set()
        self._update_status(
            state="paused_alert",
            last_message=title,
            last_error="游戏检测到新数据更新",
            alert_title=title,
            alert_detail=detail,
            alert_reason="data_update",
        )
        self._emit(
            "alert",
            title,
            extra={
                "title": title,
                "detail": detail,
                "reason": "data_update",
            },
        )

    def _handle_battle_defeat(self, frame: np.ndarray) -> None:
        self._save_stuck_snapshot(frame)
        title = "检测到战斗失败（续关界面），已自动暂停"
        detail = (
            "当前战斗已全灭并弹出「コンティニュー / 续关」选择弹窗。\n"
            "为避免误消耗令咒或圣晶石，已自动暂停（未点击任何按钮）并保存诊断截图。\n"
            "请在设备上手动选择撤退或续关，检查编队/剧本后再重新启动刷本。"
        )
        self._alert_triggered = True
        self._stop_event.set()
        self._update_status(
            state="paused_alert",
            last_message=title,
            last_error="战斗失败并弹出续关界面",
            alert_title=title,
            alert_detail=detail,
            alert_reason="battle_defeat",
        )
        self._emit(
            "alert",
            title,
            extra={
                "title": title,
                "detail": detail,
                "reason": "battle_defeat",
                "turn": self._turn_counter,
            },
        )

    def _handle_connecting(self, frame: np.ndarray) -> None:
        # Tap exact matched 'やり直す / 重试' button repeatedly until reconnected (never 'タイトルへ');
        # reset stuck watchdog timer so prolonged JP network retries don't force-restart the app.
        hit = self.vision.detect_reconnect_button(frame)
        if hit is not None:
            _, rect = hit
            x, y = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
            self.device.tap(x, y)
            self._last_change_ts = time.monotonic()
            self._emit("log", "检测到网络重连提示，已点击「やり直す / 重试」")
        else:
            self._last_change_ts = time.monotonic()
        self._sleep(1.5)

    def _handle_quest_confirm(self, frame: np.ndarray) -> None:
        hit = self.vision._match_in_roi(
            frame, "quest_confirm_btn", "grantrwks.png", threshold=0.76
        )
        if hit is not None:
            _, rect = hit
            x, y = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        else:
            x, y = self.device.mapper.map_point((1258, 845), "center")
        self._emit("log", "检测到冠位战/风暴罐出击确认弹窗，已自动点击确认")
        self.device.tap(x, y)
        self._sleep(1.5)

    def _pause_board_check(self, detail: str) -> None:
        title = "无法确认助战普通满树，已暂停"
        reason = "support_board_unverified"
        self._alert_triggered = True
        self._stop_event.set()
        self._update_status(
            state="paused_alert",
            last_message=title,
            last_error=detail,
            alert_title=title,
            alert_detail=detail,
            alert_reason=reason,
        )
        self._emit("alert", title, extra={"title": title, "detail": detail, "reason": reason})

    def _handle_assist(self, frame: np.ndarray, plan: BattlePlan, cfg: RunConfig) -> None:
        self._full_board_selected = False
        check_board = plan.assist.check_full_class_board
        if check_board and (
            plan.server != "JP"
            or self.device.mapper.server != "JP"
            or frame.shape[0] < 720
            or frame.shape[1] * 9 != frame.shape[0] * 16
        ):
            self._pause_board_check("助战满树检测目前仅支持日服 16:9 画面（至少 1280×720）。")
            return
        # 0. Ensure we are on the right Assist class filter tab before searching!
        target_tab = (
            self.assist_matcher.resolve_class_tab(plan.assist.class_name)
            if plan.assist.mode in ("servant_ce", "servant_only")
            else None
        )
        desired_tab = (
            "all" if (target_tab and self._assist_tab_checked_all) else target_tab
        )
        if desired_tab is not None:
            active_tab = self.assist_matcher.detect_active_class_tab(frame)
            # In Grand Duel Extra I/II, MIX is the default tab and already lists Extra servants;
            # search MIX first before switching to Extra -> ALL.
            mix_compatible = (
                desired_tab == "extra"
                and active_tab == "mix"
                and not self._assist_tab_checked_extra
            )
            if active_tab is not None and active_tab != desired_tab and not mix_compatible:
                tx, ty = self.assist_matcher.get_class_tab_point(desired_tab)
                cur_lbl = CLASS_TAB_LABELS_CN.get(active_tab, active_tab)
                tgt_lbl = CLASS_TAB_LABELS_CN.get(desired_tab, desired_tab)
                self._emit("log", f"助战职阶栏当前在【{cur_lbl}】，自动切换至【{tgt_lbl}】")
                self.device.tap(tx, ty)
                self._assist_scroll_count = 0
                self._assist_any_tap_streak = 0
                self._sleep(0.75)
                return

        need_append = any(lv > 0 for lv in plan.assist.required_append_lvs)
        need_active_skills = (
            plan.assist.mode in ("servant_only", "servant_ce")
            and any(lv > 0 for lv in plan.assist.min_skill_lvs[:3])
        )
        match = None
        if self.assist_matcher.read_append is not None:
            match = self.assist_matcher.find_match(frame, plan.assist)
        elif need_append:
            skill_mode = self.assist_matcher.detect_skill_mode(frame)
            if not need_active_skills:
                if skill_mode == "active":
                    tx, ty = self.assist_matcher.get_skill_toggle_point()
                    self._emit("log", "助战列表切换至被动技能视图")
                    self.device.tap(tx, ty)
                    self._sleep(0.65)
                    return
                match = self.assist_matcher.find_match(frame, plan.assist)
            elif skill_mode == "active":
                pre_match = self.assist_matcher.find_match(frame, plan.assist, skip_append=True)
                if pre_match is not None:
                    tx, ty = self.assist_matcher.get_skill_toggle_point()
                    self._emit("log", "命中候选助战，切换至被动技能视图复核被动 1~5")
                    self.device.tap(tx, ty)
                    self._sleep(0.65)
                    append_frame = self.device.capture()
                    if self.assist_matcher.detect_skill_mode(append_frame) != "append":
                        self._sleep(0.45)
                        append_frame = self.device.capture()
                    match = self.assist_matcher.find_match(
                        frame, plan.assist, append_frame=append_frame
                    )
            elif skill_mode == "append":
                pre_match = self.assist_matcher.find_match(
                    frame, plan.assist, skip_active_skills=True
                )
                if pre_match is not None:
                    tx, ty = self.assist_matcher.get_skill_toggle_point()
                    self._emit("log", "助战被动校验通过，切回固有技能视图复核主动技能")
                    self.device.tap(tx, ty)
                    self._sleep(0.65)
                    active_frame = self.device.capture()
                    if self.assist_matcher.detect_skill_mode(active_frame) != "active":
                        self._sleep(0.45)
                        active_frame = self.device.capture()
                    match = self.assist_matcher.find_match(
                        active_frame, plan.assist, append_frame=frame
                    )
            else:
                match = self.assist_matcher.find_match(frame, plan.assist)
        else:
            if need_active_skills and self.assist_matcher.detect_skill_mode(frame) == "append":
                tx, ty = self.assist_matcher.get_skill_toggle_point()
                self._emit("log", "助战列表当前处于被动技能视图，自动切回固有技能视图")
                self.device.tap(tx, ty)
                self._sleep(0.65)
                return
            match = self.assist_matcher.find_match(frame, plan.assist)

        scan_report = self.assist_matcher.last_scan_report
        if scan_report and scan_report.append_unknown:
            name = plan.assist.svt_name or f"#{plan.assist.svt_id}"
            self._pause_append(
                "append_unknown", [f"助战 {name}：" + "、".join(scan_report.append_unknown)]
            )
            return
        list_empty = bool(scan_report and scan_report.list_empty)
        if scan_report is not None:
            self._emit_debug(
                "engine.assist",
                (
                    f"助战扫描第 {self._assist_scroll_count + 1} 页: "
                    f"{'命中' if match is not None else ('列表为空' if list_empty else '未命中')} "
                    f"(tab={scan_report.active_tab}, candidates={len(scan_report.candidates)})"
                ),
                {
                    "scroll_index": self._assist_scroll_count,
                    "report": scan_report.to_dict(),
                },
            )

        # Fail-safe for `mode == "any"`: if consecutive blind taps on Row 1 fail to leave
        # the Assist List screen, treat the current tab as empty/unselectable rather than looping.
        if (
            match is not None
            and plan.assist.mode == "any"
            and not plan.assist.require_grand
            and self._assist_any_tap_streak >= 2
        ):
            self._emit(
                "log",
                "连续点击助战首位仍停留在助战列表（当前列表可能为空），尝试切换职阶或刷新列表",
            )
            match = None
            list_empty = True
            self._assist_any_tap_streak = 0

        if match is not None:
            if match.ocr_text:
                ocr_part = f" / OCR「{match.ocr_text}」{match.ocr_score or 0.0:.2f}"
            else:
                ocr_part = ""
            grand_tag = "冠位" if match.is_grand else ""
            self._emit("log", f"命中目标{grand_tag}助战（图像 {match.score:.2f}{ocr_part}），点击选择")
            self.device.tap(*match.click_pos)
            self._full_board_selected = check_board
            self._board_refresh_attempts = 0
            if check_board:
                self._emit("log", "助战普通满树校验通过（+62）")
            self._assist_scroll_count = 0
            self._assist_tab_checked_extra = False
            self._assist_tab_checked_all = False
            self._last_assist_log_key = None
            if plan.assist.mode == "any" and not plan.assist.require_grand:
                self._assist_any_tap_streak += 1
            else:
                self._assist_any_tap_streak = 0
            self._sleep(0.9)
            return

        self._assist_any_tap_streak = 0
        active_tab = (
            scan_report.active_tab
            if scan_report is not None
            else self.assist_matcher.detect_active_class_tab(frame)
        )
        reject_summary = scan_report.concise_reject_summary() if scan_report is not None else None
        if reject_summary:
            log_key = f"{self._assist_scroll_count}:{active_tab or ''}:{reject_summary}"
            if log_key != self._last_assist_log_key:
                self._last_assist_log_key = log_key
                self._emit(
                    "log",
                    f"助战第 {self._assist_scroll_count + 1} 页未命中（{reject_summary}）",
                )

        if (
            list_empty
            or self._assist_scroll_count >= cfg.max_assist_scrolls
            or self.assist_matcher.is_scrolled_to_bottom(frame)
        ):
            # If we searched MIX first for an Extra-class servant, switch to Extra tab next
            if (
                target_tab == "extra"
                and not self._assist_tab_checked_extra
                and active_tab == "mix"
            ):
                self._assist_tab_checked_extra = True
                self._assist_scroll_count = 0
                tx, ty = self.assist_matcher.get_class_tab_point("extra")
                self._emit("log", "【MIX】栏未找到目标助战，切换至【Extra】栏继续查找")
                self.device.tap(tx, ty)
                self._sleep(0.75)
                return

            # Before refreshing list, also check the 'ALL' tab once if primary tab wasn't 'all'
            if target_tab is not None and target_tab != "all" and not self._assist_tab_checked_all:
                self._assist_tab_checked_all = True
                self._assist_scroll_count = 0
                tx, ty = self.assist_matcher.get_class_tab_point("all")
                self._emit("log", "当前职阶栏未找到目标助战，切换至【ALL】栏继续查找")
                self.device.tap(tx, ty)
                self._sleep(0.75)
                return

            # When assist filtering is disabled (`mode == "any"`) and the current tab is empty
            # or has no selectable row, switch to the 'ALL' tab before refreshing the list.
            if (
                plan.assist.mode == "any"
                and not self._assist_tab_checked_all
                and active_tab != "all"
            ):
                self._assist_tab_checked_all = True
                self._assist_scroll_count = 0
                tx, ty = self.assist_matcher.get_class_tab_point("all")
                if active_tab:
                    cur_lbl = CLASS_TAB_LABELS_CN.get(active_tab, active_tab)
                    msg = (
                        f"【{cur_lbl}】助战列表为空，已设置不筛选助战，自动切换至【ALL】栏"
                        if list_empty
                        else f"【{cur_lbl}】栏未找到符合条件的助战，自动切换至【ALL】栏"
                    )
                else:
                    msg = (
                        "当前助战列表为空，已设置不筛选助战，自动切换至【ALL】栏"
                        if list_empty
                        else "当前助战栏未找到符合条件的助战，自动切换至【ALL】栏"
                    )
                self._emit("log", msg)
                self.device.tap(tx, ty)
                self._sleep(0.75)
                return

            if check_board:
                # Count cooldowns too. An unsupported badge layout must not loop forever.
                if self._board_refresh_attempts >= 3:
                    self._pause_board_check("多次刷新后仍无法确认匹配助战的独立金色 +62 标记。")
                    return
                self._board_refresh_attempts += 1
            self._emit(
                "log",
                "当前助战列表为空，刷新助战列表" if list_empty else "当前助战列表未找到匹配项，刷新助战列表",
            )
            # Click exact matched 'リスト更新' button position when available
            btn_hit = self.vision._match_in_roi(
                frame, "list_update_btn", "listupdatebtn.png", threshold=0.68
            )
            if btn_hit is not None:
                _, rect = btn_hit
                x, y = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
            else:
                x, y = self.device.mapper.get_point("list_update_btn")
            self.device.tap(x, y)
            self._sleep(0.65)

            # SAFE REFRESH: ONLY tap confirm if the refresh dialog ('はい' / listupdate.png) actually appeared!
            # Prevents blindly clicking (1255, 845) onto a random support row during 10s refresh cooldown!
            confirm_frame = self.device.capture()
            scale = self.device.mapper.metrics.scale
            confirm_rect = self.device.mapper.map_rect((980, 740, 1540, 940), "center")
            confirm_tpl = load_image(self.vision.ui_dir / "listupdate.png")
            confirm_hit = (
                match_template(crop_roi(confirm_frame, confirm_rect), confirm_tpl, threshold=0.76, scale=scale)
                if confirm_tpl is not None
                else None
            )
            if confirm_hit is not None:
                _, lrect = confirm_hit
                cx = confirm_rect[0] + (lrect[0] + lrect[2]) // 2
                cy = confirm_rect[1] + (lrect[1] + lrect[3]) // 2
                self.device.tap(cx, cy)
                self._assist_scroll_count = 0
                self._assist_tab_checked_extra = False
                self._assist_tab_checked_all = False
                self._sleep(1.5)
                return

            # If cooldown dialog appeared ('閉じる' / close.png), dismiss it safely and wait
            close_tpl = load_image(self.vision.ui_dir / "close.png")
            close_rect = self.device.mapper.map_rect((650, 720, 1270, 950), "center")
            close_hit = (
                match_template(crop_roi(confirm_frame, close_rect), close_tpl, threshold=0.76, scale=scale)
                if close_tpl is not None
                else None
            )
            if close_hit is not None:
                _, lrect = close_hit
                self.device.tap(
                    close_rect[0] + (lrect[0] + lrect[2]) // 2,
                    close_rect[1] + (lrect[1] + lrect[3]) // 2,
                )
                self._emit("log", "助战刷新仍在冷却中，等待 2.5s 后重试")
                self._sleep(2.5)
            else:
                self._emit("log", "未检测到刷新确认弹窗，避免误点助战行，稍后重试")
                self._sleep(1.5)
            return

        # Scroll down smoothly (~1.5 rows per swipe with minimal inertia) so no edge row is skipped
        sx, sy1 = self.device.mapper.map_point((960, 820), "center")
        _, sy2 = self.device.mapper.map_point((960, 410), "center")
        self.device.swipe(sx, sy1, sx, sy2, duration_ms=520)
        self._assist_scroll_count += 1
        self._sleep(0.55)

    def _pause_append(self, reason: str, details: list[str]) -> None:
        title = "被动技能未满 10 级" if reason == "append_low" else "请人工核对被动技能"
        detail = "\n".join(details) + "\n核对后可关闭对应被动检查再启动。"
        self._alert_triggered = True
        self._stop_event.set()
        self._update_status(
            state="paused_alert", last_message=title, last_error=detail,
            alert_title=title, alert_detail=detail, alert_reason=reason,
        )
        self._emit("alert", title, extra={"title": title, "detail": detail, "reason": reason})

    def _handle_team(self, frame: np.ndarray, plan: BattlePlan) -> bool:
        if plan.assist.check_full_class_board and not self._full_board_selected:
            self._pause_board_check("本局未核对助战分数，请从助战选择页开始。")
            return True
        # 0. Dismiss any centered modal overlay (e.g. Grand Duel '編成制限' popup) before checking cards
        modal_close_pt = self.vision.detect_team_modal_close(frame)
        if modal_close_pt is not None:
            self._emit("log", "检测到编队界面提示弹窗（如编成限制），已自动关闭")
            self.device.tap(*modal_close_pt)
            self._sleep(0.9)
            return False

        tc = plan.team_check
        first_visit = not self._team_checked_once
        check_mc = tc.check_mystic_code == "always" or (
            first_visit and tc.check_mystic_code == "auto" and tc.script_uses_master_skill
        )
        check_sup = tc.check_support_servant == "always" or (
            first_visit
            and tc.check_support_servant == "auto"
            and (
                tc.script_uses_support_skill
                or tc.script_uses_support_np
                or tc.script_uses_support_cards
            )
        )
        check_own = tc.check_own_servants == "always" or (
            first_visit and tc.check_own_servants == "auto"
        )

        if first_visit or check_mc or check_sup or check_own:
            self._emit(
                "log",
                f"编队确认（御主校验:{'开' if check_mc else '跳过'} / "
                f"助战校验:{'开' if check_sup else '跳过'} / "
                f"己方编队:{'开' if check_own else '跳过'}）",
            )

            if check_mc and plan.mystic_code is not None:
                mc_ok, mc_score = self.vision.verify_mystic_code(frame, plan.mystic_code.mc_id)
                # Retry briefly in case Team Formation UI is still fading in
                if not mc_ok:
                    for _ in range(3):
                        if self._stop_event.is_set():
                            return True
                        self._sleep(0.45)
                        frame = self.device.capture()
                        mc_ok, mc_score = self.vision.verify_mystic_code(
                            frame, plan.mystic_code.mc_id
                        )
                        if mc_ok:
                            break
                mc_name = (
                    plan.mystic_code.name_cn
                    or plan.mystic_code.name
                    or f"ID {plan.mystic_code.mc_id}"
                )
                if not mc_ok:
                    title = "御主礼装与剧本不匹配，已自动停机"
                    detail = (
                        f"剧本要求佩戴御主礼装「{mc_name}」（ID {plan.mystic_code.mc_id}），"
                        f"但当前编队界面识别匹配度仅 {mc_score:.2f}。\n"
                        "已在开战前安全拦截（未消耗体力），请更换对应御主礼装后再开始刷本，"
                        "或在主控台将「御主礼装检测」切换为「跳过」。"
                    )
                    self._alert_triggered = True
                    self._stop_event.set()
                    self._update_status(
                        state="paused_alert",
                        last_message=title,
                        last_error=f"御主礼装不匹配（需要 {mc_name}，匹配度 {mc_score:.2f}）",
                        alert_title=title,
                        alert_detail=detail,
                        alert_reason="mystic_code_mismatch",
                    )
                    self._emit(
                        "alert",
                        title,
                        extra={
                            "title": title,
                            "detail": detail,
                            "reason": "mystic_code_mismatch",
                            "expected_mc_id": plan.mystic_code.mc_id,
                            "score": mc_score,
                        },
                    )
                    return True
                self._emit("log", f"御主礼装校验通过：{mc_name}（匹配度 {mc_score:.2f}）")

            if (
                check_sup
                and plan.assist.svt_id is not None
                and plan.assist.slot is not None
                and 0 <= plan.assist.slot < 6
            ):
                # Wait for the newly selected Support portrait to finish loading (avoid empty-slot false alert!)
                logged_wait = False
                load_deadline = time.monotonic() + 4.5
                while (
                    not self._stop_event.is_set()
                    and not self.vision.is_team_slot_loaded(frame, plan.assist.slot)
                    and time.monotonic() < load_deadline
                ):
                    if not logged_wait:
                        self._emit("log", "编队界面助战立绘加载中，等待渲染完成后再校验...")
                        logged_wait = True
                    self._sleep(0.4)
                    frame = self.device.capture()

                sup_ok, sup_score = self.vision.verify_team_servant(
                    frame, plan.assist.slot, plan.assist.svt_id
                )
                # Confirm across up to 3 additional frames if still mid-fade-in
                if not sup_ok:
                    for _ in range(3):
                        if self._stop_event.is_set():
                            return True
                        self._sleep(0.45)
                        frame = self.device.capture()
                        sup_ok, sup_score = self.vision.verify_team_servant(
                            frame, plan.assist.slot, plan.assist.svt_id
                        )
                        if sup_ok:
                            break

                sup_name = plan.assist.svt_name or f"ID {plan.assist.svt_id}"
                if not sup_ok:
                    title = "助战从者与剧本不匹配，已自动停机"
                    detail = (
                        f"剧本要求 {plan.assist.slot + 1} 号位助战为「{sup_name}」，"
                        f"但当前编队界面识别匹配度仅 {sup_score:.2f}。\n"
                        "已在开战前安全拦截（未消耗体力），请返回助战页重新选择正确助战，"
                        "或在主控台将「助战从者校验」切换为「跳过」。"
                    )
                    self._alert_triggered = True
                    self._stop_event.set()
                    self._update_status(
                        state="paused_alert",
                        last_message=title,
                        last_error=f"助战从者不匹配（需要 {sup_name}，匹配度 {sup_score:.2f}）",
                        alert_title=title,
                        alert_detail=detail,
                        alert_reason="support_servant_mismatch",
                    )
                    self._emit(
                        "alert",
                        title,
                        extra={
                            "title": title,
                            "detail": detail,
                            "reason": "support_servant_mismatch",
                            "expected_svt_id": plan.assist.svt_id,
                            "score": sup_score,
                        },
                    )
                    return True
                self._emit("log", f"助战从者校验通过：{sup_name}（匹配度 {sup_score:.2f}）")

                need_sup_grand = bool(plan.assist.require_grand)
                if need_sup_grand:
                    grand_ok, grand_score = self.vision.verify_team_grand(frame, plan.assist.slot)
                    if not grand_ok:
                        for _ in range(3):
                            if self._stop_event.is_set():
                                return True
                            self._sleep(0.45)
                            frame = self.device.capture()
                            grand_ok, grand_score = self.vision.verify_team_grand(
                                frame, plan.assist.slot
                            )
                            if grand_ok:
                                break
                    if not grand_ok:
                        title = "助战从者未设为冠位，已自动停机"
                        detail = (
                            f"剧本要求 {plan.assist.slot + 1} 号位助战「{sup_name}」为冠位从者，"
                            f"但当前编队界面未检测到冠位徽章光环（光环度 {grand_score:.2f}）。\n"
                            "已在开战前安全拦截（未消耗体力），请返回助战页选择冠位助战，"
                            "或在主控台关闭「仅限冠位」/将「助战从者校验」切换为「跳过」。"
                        )
                        self._alert_triggered = True
                        self._stop_event.set()
                        self._update_status(
                            state="paused_alert",
                            last_message=title,
                            last_error=f"助战非冠位（需要 {sup_name} 冠位，光环度 {grand_score:.2f}）",
                            alert_title=title,
                            alert_detail=detail,
                            alert_reason="support_grand_mismatch",
                        )
                        self._emit(
                            "alert",
                            title,
                            extra={
                                "title": title,
                                "detail": detail,
                                "reason": "support_grand_mismatch",
                                "expected_svt_id": plan.assist.svt_id,
                                "score": grand_score,
                            },
                        )
                        return True
                    self._emit("log", f"助战冠位校验通过：{sup_name}（光环度 {grand_score:.2f}）")

            if check_own:
                own_members = sorted(
                    (m for m in plan.team if not m.is_support and 0 <= m.slot < 6),
                    key=lambda m: m.slot,
                )
                checked_svt_count = 0
                checked_ce_count = 0
                for member in own_members:
                    need_svt = self.vision.has_team_servant_templates(member.svt_id)
                    required_ces: list[tuple[int, str]] = []
                    if (
                        member.check_ce
                        and member.ce_id is not None
                        and self.vision.has_team_ce_templates(member.ce_id)
                    ):
                        required_ces.append(
                            (member.ce_id, member.ce_name_cn or member.ce_name or f"ID {member.ce_id}")
                        )
                    if (
                        member.is_grand
                        and member.check_bond_ce
                        and member.bond_ce_id is not None
                        and self.vision.has_team_ce_templates(member.bond_ce_id)
                    ):
                        required_ces.append(
                            (
                                member.bond_ce_id,
                                member.bond_ce_name_cn
                                or member.bond_ce_name
                                or f"ID {member.bond_ce_id}",
                            )
                        )
                    if (
                        member.is_grand
                        and member.check_reward_ce
                        and member.reward_ce_id is not None
                        and self.vision.has_team_ce_templates(member.reward_ce_id)
                    ):
                        required_ces.append(
                            (
                                member.reward_ce_id,
                                member.reward_ce_name_cn
                                or member.reward_ce_name
                                or f"ID {member.reward_ce_id}",
                            )
                        )
                    need_grand = bool(member.is_grand)
                    if not need_svt and not required_ces and not need_grand:
                        continue

                    slot_label = (
                        f"前排 {member.slot + 1} 号位"
                        if member.slot < 3
                        else f"后排 {member.slot + 1} 号位"
                    )
                    svt_name = member.name_cn or member.name or f"ID {member.svt_id}"

                    if need_svt:
                        logged_wait = False
                        load_deadline = time.monotonic() + 4.5
                        while (
                            not self._stop_event.is_set()
                            and not self.vision.is_team_slot_loaded(frame, member.slot)
                            and time.monotonic() < load_deadline
                        ):
                            if not logged_wait:
                                self._emit(
                                    "log",
                                    f"编队界面 {slot_label} 立绘加载中，等待渲染完成后再校验...",
                                )
                                logged_wait = True
                            self._sleep(0.4)
                            frame = self.device.capture()

                        svt_ok, svt_score = self.vision.verify_team_servant(
                            frame, member.slot, member.svt_id
                        )
                        if not svt_ok:
                            for _ in range(3):
                                if self._stop_event.is_set():
                                    return True
                                self._sleep(0.45)
                                frame = self.device.capture()
                                svt_ok, svt_score = self.vision.verify_team_servant(
                                    frame, member.slot, member.svt_id
                                )
                                if svt_ok:
                                    break

                        if not svt_ok:
                            title = "己方编队从者与剧本不匹配，已自动停机"
                            detail = (
                                f"剧本要求 {slot_label} 为「{svt_name}」，"
                                f"但当前编队界面识别匹配度仅 {svt_score:.2f}。\n"
                                "已在开战前安全拦截（未消耗体力），请检查编队后再开始刷本，"
                                "或在主控台将「己方编队校验」切换为「跳过」。"
                            )
                            self._alert_triggered = True
                            self._stop_event.set()
                            self._update_status(
                                state="paused_alert",
                                last_message=title,
                                last_error=(
                                    f"己方从者不匹配（{slot_label} 需要 {svt_name}，"
                                    f"匹配度 {svt_score:.2f}）"
                                ),
                                alert_title=title,
                                alert_detail=detail,
                                alert_reason="own_servant_mismatch",
                            )
                            self._emit(
                                "alert",
                                title,
                                extra={
                                    "title": title,
                                    "detail": detail,
                                    "reason": "own_servant_mismatch",
                                    "slot": member.slot,
                                    "expected_svt_id": member.svt_id,
                                    "score": svt_score,
                                },
                            )
                            return True
                        checked_svt_count += 1

                    if member.is_grand:
                        grand_ok, grand_score = self.vision.verify_team_grand(frame, member.slot)
                        if not grand_ok:
                            for _ in range(3):
                                if self._stop_event.is_set():
                                    return True
                                self._sleep(0.45)
                                frame = self.device.capture()
                                grand_ok, grand_score = self.vision.verify_team_grand(
                                    frame, member.slot
                                )
                                if grand_ok:
                                    break
                        if not grand_ok:
                            title = "己方编队从者未设为冠位，已自动停机"
                            detail = (
                                f"剧本要求 {slot_label}「{svt_name}」为自出冠位从者，"
                                f"但当前编队界面未检测到冠位徽章光环（光环度 {grand_score:.2f}）。\n"
                                "已在开战前安全拦截（未消耗体力），请确认该角色已在冠位编成中戴冠，"
                                "或在主控台将「己方编队校验」切换为「跳过」。"
                            )
                            self._alert_triggered = True
                            self._stop_event.set()
                            self._update_status(
                                state="paused_alert",
                                last_message=title,
                                last_error=(
                                    f"己方非冠位（{slot_label} {svt_name} 需要冠位，"
                                    f"光环度 {grand_score:.2f}）"
                                ),
                                alert_title=title,
                                alert_detail=detail,
                                alert_reason="own_grand_mismatch",
                            )
                            self._emit(
                                "alert",
                                title,
                                extra={
                                    "title": title,
                                    "detail": detail,
                                    "reason": "own_grand_mismatch",
                                    "slot": member.slot,
                                    "expected_svt_id": member.svt_id,
                                    "score": grand_score,
                                },
                            )
                            return True
                        self._emit(
                            "log",
                            f"自出冠位校验通过：{slot_label} {svt_name}（光环度 {grand_score:.2f}）",
                        )

                    if required_ces:
                        # Single-pass verification across all enabled CEs (order-independent!).
                        # For Grand servants, sample across one full 3-CE carousel rotation (~7s).
                        remaining = list(required_ces)
                        best_scores: dict[int, float] = {}
                        max_ce_retries = 14 if member.is_grand else 3
                        retry_wait = 0.50 if member.is_grand else 0.45
                        for attempt in range(max_ce_retries + 1):
                            if attempt > 0:
                                if self._stop_event.is_set() or not remaining:
                                    break
                                self._sleep(retry_wait)
                                frame = self.device.capture()
                            still: list[tuple[int, str]] = []
                            for cid, cname in remaining:
                                ok, sc = self.vision.verify_team_ce(frame, member.slot, cid)
                                best_scores[cid] = max(best_scores.get(cid, 0.0), sc)
                                if not ok:
                                    still.append((cid, cname))
                            remaining = still
                            if not remaining:
                                break

                        if remaining:
                            miss_id, miss_name = remaining[0]
                            miss_score = best_scores.get(miss_id, 0.0)
                            miss_list = "、".join(f"「{name}」" for _, name in remaining)
                            title = "己方编队礼装与剧本不匹配，已自动停机"
                            detail = (
                                f"剧本要求 {slot_label}「{svt_name}」携带礼装{miss_list}"
                                f"{'（不限三槽位置）' if member.is_grand else ''}，"
                                f"但当前编队界面未识别到（最高匹配度 {miss_score:.2f}）。\n"
                                "已在开战前安全拦截（未消耗体力），请更换对应礼装后再开始刷本，"
                                "或在该角色对应礼装右侧单独关闭校验开关（也可将「己方编队校验」切换为「跳过」）。"
                            )
                            self._alert_triggered = True
                            self._stop_event.set()
                            self._update_status(
                                state="paused_alert",
                                last_message=title,
                                last_error=(
                                    f"己方礼装不匹配（{slot_label} {svt_name} 缺少 {miss_name}，"
                                    f"匹配度 {miss_score:.2f}）"
                                ),
                                alert_title=title,
                                alert_detail=detail,
                                alert_reason="own_ce_mismatch",
                            )
                            self._emit(
                                "alert",
                                title,
                                extra={
                                    "title": title,
                                    "detail": detail,
                                    "reason": "own_ce_mismatch",
                                    "slot": member.slot,
                                    "expected_svt_id": member.svt_id,
                                    "expected_ce_id": miss_id,
                                    "missing_ce_ids": [cid for cid, _ in remaining],
                                    "score": miss_score,
                                },
                            )
                            return True
                        checked_ce_count += len(required_ces)

                if checked_svt_count > 0 or checked_ce_count > 0:
                    self._emit(
                        "log",
                        f"己方编队校验通过（已核对 {checked_svt_count} 名从者 / "
                        f"{checked_ce_count} 张礼装）",
                    )

            if first_visit and check_own:
                own_append_members = [
                    m for m in plan.team if not m.is_support and any(m.min_append_lvs or [])
                ]
                if own_append_members:
                    detected_team_append: list[list[int | None]] = [[None] * 5 for _ in range(6)]
                    if self.read_own_append is None:
                        required_slots = {
                            m.slot for m in own_append_members if 0 <= m.slot < 6
                        }

                        def _merge_team_append(cur: np.ndarray) -> bool:
                            mode, levels = detect_team_append_levels(cur, self.device.mapper)
                            if mode != "append":
                                return False
                            for s_idx in required_slots:
                                for a_idx, val in enumerate(levels[s_idx][:5]):
                                    if val is not None:
                                        detected_team_append[s_idx][a_idx] = val
                            return all(
                                all(
                                    detected_team_append[m.slot][i] is not None
                                    for i, req_lv in enumerate((m.min_append_lvs or [])[:5])
                                    if req_lv > 0
                                )
                                for m in own_append_members
                                if 0 <= m.slot < 6
                            )

                        if not _merge_team_append(frame):
                            self._emit("log", "等待编队界面轮播至被动技能条以核对己方被动...")
                            for _ in range(14):
                                if self._stop_event.is_set():
                                    return True
                                self._sleep(0.35)
                                cur_frame = self.device.capture()
                                if not isinstance(cur_frame, np.ndarray):
                                    break
                                if _merge_team_append(cur_frame):
                                    break

                    issues = []
                    low = False
                    for member in own_append_members:
                        if self.read_own_append is not None:
                            read = partial(self.read_own_append, member.slot)
                        elif 0 <= member.slot < 6:
                            read = partial(list, detected_team_append[member.slot])
                        else:
                            read = None
                        failures, unknown = append_differences(member.min_append_lvs or [], read)
                        if failures or unknown:
                            low |= bool(failures)
                            name = member.name_cn or member.name or f"#{member.svt_id}"
                            issues.append(
                                f"{member.slot + 1} 号位 {name}：" + "、".join(failures + unknown)
                            )
                    if issues:
                        self._pause_append("append_low" if low else "append_unknown", issues)
                        return True
                    self._emit("log", f"己方被动技能校验通过（已核对 {len(own_append_members)} 名从者）")

            self._team_checked_once = True

        x, y = self.device.mapper.get_point("start_quest_btn")
        self.device.tap(x, y)
        self._sleep(1.2)
        return False

    def _dismiss_stray_popup(
        self,
        frame: np.ndarray | None = None,
        *,
        context: str = "",
    ) -> bool:
        """Detect & close enemy/servant 'Buff & Debuff' detail popup even when Attack btn is visible."""
        cur = frame if frame is not None else self.device.capture()
        close_pt = self.vision.detect_stray_popup_close(cur)
        if close_pt is None:
            return False
        prefix = f"{context}" if context else ""
        self._emit("log", f"{prefix}检测到详情弹窗（状态变化详细），已自动点击关闭")
        self.device.tap(*close_pt)
        self._sleep(0.35)
        return True

    @staticmethod
    def _format_action_label(act: Any, plan: BattlePlan) -> str:
        if isinstance(act, EnemyTargetAction):
            pos_hint = ("右/前", "中", "左/里")[max(0, min(2, act.enemy_index))]
            return f"切集火→敌方{act.enemy_index + 1}号({pos_hint})"
        if isinstance(act, OrderChangeAction):
            return f"换人 {act.front_slot + 1}号↔{act.back_slot + 1}号"
        if isinstance(act, SkillAction):
            target_suffix = (
                f"→{act.ally_target + 1}号"
                if (act.needs_ally_target and act.ally_target is not None)
                else ""
            )
            if act.source == "master":
                return f"御主S{act.skill_index + 1}{target_suffix}"
            slot = act.slot or 0
            member = next(
                (
                    m
                    for m in plan.team
                    if (act.svt_id is not None and m.svt_id == act.svt_id) or m.slot == slot
                ),
                None,
            )
            raw_name = (member.name_cn or member.name) if member is not None else None
            short_name = (raw_name[:6] + "…") if (raw_name and len(raw_name) > 7) else raw_name
            who = f"{slot + 1}号·{short_name}" if short_name else f"{slot + 1}号位"
            return f"{who} S{act.skill_index + 1}{target_suffix}"
        return "技能操作"

    def _ensure_battle_speed_fast(self, frame: np.ndarray) -> None:
        """Ensure top-right BATTLE SPEED toggle is set to fast-forward (`▶▶`) once per session."""
        if self._battle_speed_checked:
            return
        state, pt = self.vision.detect_battle_speed_state(frame)
        if state == "unknown":
            # Briefly retry once in case the top-right badge was still fading in
            self._sleep(0.12)
            if self._stop_event.is_set():
                return
            state, pt = self.vision.detect_battle_speed_state(self.device.capture())
            if state == "unknown":
                return
        if state == "normal":
            tx, ty = pt if pt is not None else self.device.mapper.get_point("battle_speed_btn")
            self._emit("log", "初次入战检测：「BATTLE SPEED」当前为等速（▶），自动切换为倍速快进（▶▶）")
            self.device.tap(tx, ty)
            self._sleep(0.16)
            if self._stop_event.is_set():
                return
            recheck = self.device.capture()
            state2, pt2 = self.vision.detect_battle_speed_state(recheck)
            if state2 == "normal":
                tx2, ty2 = pt2 if pt2 is not None else (tx, ty)
                self.device.tap(tx2, ty2)
                self._sleep(0.20)
            self._battle_speed_checked = True
            return
        self._emit("log", "初次入战检测：「BATTLE SPEED」已处于倍速快进（▶▶）")
        self._battle_speed_checked = True

    def _ensure_first_battle_settings(
        self,
        cfg: RunConfig,
        *,
        frame: np.ndarray | None = None,
    ) -> bool:
        """On first battle entry of a session, ensure 'スキル使用確認 / 技能使用确认' is OFF
        inside Battle Menu so skill taps never stall on confirmation modals.

        Returns True if the Battle Menu was opened/inspected (so entry animation has already
        settled), or False if skipped. Note: 'BATTLE SPEED' (`▶▶`) is checked piggybacked on
        the first `battle_cards` visit to eliminate an extra Attack -> Back round-trip.
        """
        if not cfg.check_first_battle_settings or self._skill_confirm_checked:
            return False

        cur = frame if frame is not None else self.device.capture()
        menu_already_open = self.vision.is_battle_menu_open(cur)
        menu_btn_pt = None if menu_already_open else self.vision.detect_battle_menu_button(cur)
        if not menu_already_open and menu_btn_pt is None:
            return False

        menu_frame = cur
        menu_open = menu_already_open
        if not menu_open and menu_btn_pt is not None:
            self._emit("log", "初次入战检测：打开战斗菜单检查「スキル使用確認 / 技能使用确认」")
            self.device.tap(*menu_btn_pt)
            open_deadline = time.monotonic() + 2.5
            self._sleep(0.12)
            while not self._stop_event.is_set() and time.monotonic() < open_deadline:
                menu_frame = self.device.capture()
                if self.vision.is_battle_menu_open(menu_frame):
                    menu_open = True
                    break
                self._sleep(0.10)

        if menu_open and not self._stop_event.is_set():
            sc_state, sc_pt = self.vision.detect_skill_confirm_state(menu_frame)
            if sc_state == "on":
                tx, ty = (
                    sc_pt
                    if sc_pt is not None
                    else self.device.mapper.get_point("skill_confirm_toggle")
                )
                self._emit(
                    "log",
                    "初次入战检测：「スキル使用確認 / 技能使用确认」当前为开启状态，自动点击关闭",
                )
                self.device.tap(tx, ty)
                self._sleep(0.16)
                if not self._stop_event.is_set():
                    recheck = self.device.capture()
                    sc_state2, sc_pt2 = self.vision.detect_skill_confirm_state(recheck)
                    if sc_state2 == "on":
                        tx2, ty2 = sc_pt2 if sc_pt2 is not None else (tx, ty)
                        self.device.tap(tx2, ty2)
                        self._sleep(0.20)
                        recheck = self.device.capture()
                    menu_frame = recheck
            elif sc_state == "off":
                self._emit("log", "初次入战检测：「スキル使用確認 / 技能使用确认」已处于关闭状态")

            close_pt = (
                self.vision.detect_battle_menu_close(menu_frame)
                or self.device.mapper.get_point("battle_menu_close")
            )
            self.device.tap(*close_pt)
            close_deadline = time.monotonic() + 2.5
            self._sleep(0.12)
            while not self._stop_event.is_set() and time.monotonic() < close_deadline:
                after_close = self.device.capture()
                if not self.vision.is_battle_menu_open(after_close):
                    break
                self._sleep(0.10)

        self._skill_confirm_checked = True
        return True

    def _handle_battle_main(
        self,
        plan: BattlePlan,
        wave: int | None,
        np_gauges: list[int | None],
        cfg: RunConfig,
        *,
        frame: np.ndarray | None = None,
    ) -> None:
        total_acts = 0
        if not self._turn_actions_done:
            did_menu_check = False
            if self._turn_counter == 0:
                did_menu_check = self._ensure_first_battle_settings(cfg, frame=frame)
                if self._stop_event.is_set():
                    return

            # Brief settle delay so Wave 2/3 entry animations unlock before tapping target/skills/Attack
            # (skip when Battle Menu check just ran, as the menu open/close already gave UI time to settle)
            if not did_menu_check:
                settle_sec = min(0.45, max(0.0, cfg.action_delay_sec * 1.4))
                if settle_sec > 0:
                    self._sleep(settle_sec)
                if self._stop_event.is_set():
                    return

            self._turn_counter += 1
            self._update_status(
                current_stage="battle_main",
                current_turn=self._turn_counter,
                current_card_index=0,
                current_card_label=None,
                current_turn_cards=[],
            )

            turn_plan = self._select_turn_plan(plan, self._turn_counter, wave)
            if turn_plan is not None:
                total_acts = len(turn_plan.actions)
                self._update_status(
                    current_action_index=0,
                    current_turn_actions=total_acts,
                    current_action_label=None,
                )
                self._emit(
                    "log",
                    f"执行 Turn {self._turn_counter}（第 {wave or '?'} 面，{total_acts} 步技能操作）",
                )
                for idx, act in enumerate(turn_plan.actions, start=1):
                    if self._stop_event.is_set():
                        return
                    action_label = self._format_action_label(act, plan)
                    self._update_status(
                        current_stage="battle_main",
                        current_action_index=idx,
                        current_turn_actions=total_acts,
                        current_action_label=action_label,
                    )
                    self._emit("progress", "")
                    self._execute_action(
                        act,
                        cfg,
                        step_index=idx,
                        total_steps=total_acts,
                        action_label=action_label,
                    )
                    if self._stop_event.is_set():
                        return
            else:
                self._update_status(
                    current_action_index=0,
                    current_turn_actions=0,
                    current_action_label="补刀回合",
                )
                self._emit(
                    "log",
                    f"进入补刀回合 Turn {self._turn_counter}（使用兜底策略 {plan.extra_turn_fallback}）",
                )
            self._turn_actions_done = True
        else:
            # Previous Attack tap did not reach battle_cards; retry Attack WITHOUT advancing turn!
            total_acts = self.status().current_turn_actions
            self._emit(
                "log",
                f"Turn {self._turn_counter} 尚未进入选卡界面，重试点击 Attack（不跳过当前回合）",
            )

        # Refresh post-skill NP gauges right before opening battle_cards
        post_frame = self.device.capture()
        if self._dismiss_stray_popup(post_frame, context="点击 Attack 前"):
            post_frame = self.device.capture()
        post_stage, _ = self.vision.detect_stage(post_frame)
        if post_stage == "battle_cards":
            return
        if post_stage == "battle_main":
            fresh_nps, _ = self.vision.detect_np_gauges(post_frame)
            if fresh_nps:
                self._last_np_gauges = list(fresh_nps[:3])

        self._update_status(
            current_action_index=total_acts,
            current_action_label="进入选卡",
        )
        self._emit("progress", "")

        # Open card selection screen with retry so a single swallowed Attack tap never skips a turn
        self._open_battle_cards(cfg)

    def _open_battle_cards(self, cfg: RunConfig, *, max_attempts: int = 4) -> bool:
        ax, ay = self.device.mapper.get_point("attack_btn")
        for attempt in range(max_attempts):
            if self._stop_event.is_set():
                return False
            if attempt > 0:
                check_frame = self.device.capture()
                cur_stage, _ = self.vision.detect_stage(check_frame)
                if cur_stage == "battle_cards":
                    return True
                close_pt = self.vision.detect_stray_popup_close(check_frame)
                if close_pt is not None:
                    self._emit("log", "点击 Attack 前检测到意外弹窗，已自动关闭并重试")
                    self.device.tap(*close_pt)
                    self._sleep(0.35)
                else:
                    self._emit(
                        "log",
                        f"Turn {self._turn_counter} 点击 Attack 未响应，第 {attempt + 1}/{max_attempts} 次重试",
                    )
            self.device.tap(ax, ay)
            self._sleep(0.12)
            if self._wait_for_stage("battle_cards", timeout=1.8):
                # Let NP & command cards finish sliding in so the 1st tap (usually NP) is never dropped
                card_settle = min(0.45, max(0.0, cfg.action_delay_sec * 1.6))
                if card_settle > 0:
                    self._sleep(card_settle)
                return True
        return False

    def _crop_master_skill_bar(self, frame: np.ndarray) -> np.ndarray | None:
        if "master_skill_bar" not in self.device.mapper.layout.get("rois", {}):
            return None
        roi = crop_roi(frame, self.device.mapper.get_roi("master_skill_bar"))
        if roi.size == 0:
            return None
        return cv2.resize(roi, (96, 28), interpolation=cv2.INTER_AREA)

    def _is_master_skill_bar_open(
        self,
        frame: np.ndarray,
        closed_bar_sig: np.ndarray | None,
    ) -> bool:
        if closed_bar_sig is None:
            return False
        cur_sig = self._crop_master_skill_bar(frame)
        if cur_sig is None or cur_sig.shape != closed_bar_sig.shape:
            return False
        diff = float(
            np.mean(np.abs(cur_sig.astype(np.float32) - closed_bar_sig.astype(np.float32)))
        )
        return diff >= 10.0

    def _open_master_skill_bar(
        self,
        closed_bar_sig: np.ndarray | None,
        *,
        step_prefix: str = "",
        max_attempts: int = 2,
    ) -> bool:
        """Tap the Master Skill toggle button and wait until the 3-skill bar visually slides open."""
        mx, my = self.device.mapper.get_point("master_skill_toggle")
        if closed_bar_sig is None:
            self.device.tap(mx, my)
            self._sleep(0.35)
            return True

        for attempt in range(max_attempts):
            if self._stop_event.is_set():
                return False
            if attempt > 0:
                self._emit(
                    "log",
                    f"{step_prefix} 御主技能栏未检测到展开，第 {attempt + 1}/{max_attempts} 次重试展开",
                )
            self.device.tap(mx, my)
            self._sleep(0.22)
            deadline = time.monotonic() + 1.3
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                cur = self.device.capture()
                if self._dismiss_stray_popup(cur, context="展开御主技能栏时"):
                    break
                if self._is_master_skill_bar_open(cur, closed_bar_sig):
                    # Brief settle so the slide-out animation completes before tapping a skill slot
                    self._sleep(0.12)
                    return True
                self._sleep(0.10)
        return False

    def _is_target_selector_open(self, frame: np.ndarray) -> bool:
        """Return True when an ally-target or order-change selector modal is open.

        Checks both the modal's diamond 'X' button (essential because the ally-target selector
        does NOT obscure the bottom-right Attack button!) and `not is_stage('battle_main')`
        (for full-screen order-change modals or dimmed states where Attack is hidden).
        """
        return self.vision.detect_target_selector_open(frame) or not self.vision.is_stage(
            frame, "battle_main"
        )

    def _wait_for_target_selector(self, *, timeout: float = 1.6) -> bool:
        """Wait until the ally/order-change target selector modal opens.

        Prevents blind-tapping `ally_targets[0]` on a still-active `battle_main` screen under
        device lag — which otherwise taps the frontline servant sprite and opens the Buff & Debuff
        detail popup, swallowing subsequent skills.
        """
        self._sleep(0.22)
        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            frame = self.device.capture()
            if self._is_target_selector_open(frame):
                return True
            self._sleep(0.10)
        return False

    def _pause_skill_choice(self, step: str, reason: str) -> None:
        if self._stop_event.is_set():
            return
        title = "特殊技能需要人工确认，已暂停"
        detail = f"{step}\n{reason}。请核对剧本选项和游戏画面。"
        self._alert_triggered = True
        self._stop_event.set()
        self._update_status(
            state="paused_alert", last_message=title, last_error=detail,
            alert_title=title, alert_detail=detail, alert_reason="skill_choice",
        )
        self._emit("alert", title, extra={
            "title": title, "detail": detail, "reason": "skill_choice",
        })

    def _resolve_skill_modals(
        self, act: SkillAction, target: tuple[int, int] | None, step: str,
    ) -> None:
        """Handle ally and option dialogs in either order. Never retry an ambiguous tap."""
        choice = act.special_choice_index
        choice_rect = None
        choice_image = None
        while choice is not None or target is not None:
            self._sleep(0.3)
            deadline = None
            previous: tuple[str, int, int] | None = None
            while not self._stop_event.is_set() and (
                deadline is None or time.monotonic() < deadline
            ):
                frame = self.device.capture()
                rects, ally = read_skill_modal(frame, self.device.mapper, act.special_options)
                # The first OCR invocation can include lazy ONNX model initialization.
                if deadline is None:
                    deadline = time.monotonic() + 5.0
                candidate = None
                if rects and choice is not None:
                    x1, y1, x2, y2 = rects[choice]
                    candidate = ("choice", (x1 + x2) // 2, (y1 + y2) // 2)
                elif ally and target is not None and self.vision.detect_target_selector_open(frame):
                    candidate = ("ally", *target)
                if (
                    candidate and previous and candidate[0] == previous[0]
                    and abs(candidate[1] - previous[1]) <= 5
                    and abs(candidate[2] - previous[2]) <= 5
                ):
                    if self._stop_event.is_set():
                        return
                    kind, x, y = candidate
                    if kind == "choice" and choice is not None:
                        label = act.special_options[choice]
                        choice_rect = rects[choice]
                        choice_image = crop_roi(frame, choice_rect).copy()
                        choice = None
                    else:
                        label = f"我方 {(act.ally_target or 0) + 1} 号"
                        target = None
                    self._emit_debug("engine.action", f"{step} 选择 {label}", {
                        "kind": kind, "tap": [x, y], "label": label,
                    })
                    self.device.tap(x, y)
                    break
                previous = candidate
                self._sleep(0.12)
            else:
                expected = " / ".join(act.special_options) if choice is not None else "我方目标"
                self._pause_skill_choice(step, f"未能稳定识别技能弹窗（等待 {expected}）")
                return

        # Attack can remain visible underneath a selector. Do not use _wait_for_stage
        # here: it auto-dismisses overlays and could silently cancel the skill.
        self._sleep(0.5)
        deadline = time.monotonic() + 10.0
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            frame = self.device.capture()
            if (
                choice_rect is not None and choice_image is not None
                and self.vision.is_stage(frame, "battle_main")
                and not self.vision.detect_target_selector_open(frame)
                and not self.vision.detect_stray_popup_close(frame)
            ):
                # A transient OCR miss alone is insufficient proof of dismissal.
                current = crop_roi(frame, choice_rect)
                if current.shape == choice_image.shape and (
                    cv2.absdiff(current, choice_image).mean() > 12
                ):
                    rects, ally = read_skill_modal(frame, self.device.mapper, act.special_options)
                    if not rects and not ally:
                        return
            self._sleep(0.2)
        self._pause_skill_choice(step, "特殊技能点击后未确认弹窗关闭")

    def _execute_action(
        self,
        act: Any,
        cfg: RunConfig,
        *,
        step_index: int = 0,
        total_steps: int = 0,
        action_label: str = "",
    ) -> None:
        step_prefix = (
            f"Turn {self._turn_counter} 动作 {step_index}/{total_steps}: {action_label}"
            if step_index > 0
            else f"Turn {self._turn_counter} 动作: {action_label or getattr(act, 'kind', 'action')}"
        )
        if isinstance(act, EnemyTargetAction):
            idx = max(0, min(2, act.enemy_index))
            x, y = self.device.mapper.get_point("enemy_targets", idx)
            self._emit_debug(
                "engine.action",
                step_prefix,
                {"kind": "enemy_target", "enemy_index": idx, "tap": [x, y]},
            )
            self.device.tap(x, y)
            self._sleep(cfg.action_delay_sec)
            # Tapping a single Raid Boss or already-targeted enemy HP bar opens FGO's
            # "Buff & Debuff" detail modal while leaving the Attack button visible — dismiss it!
            self._dismiss_stray_popup(context="切集火目标后")
            return

        if isinstance(act, OrderChangeAction):
            mx, my = self.device.mapper.get_point("master_skill_toggle")
            sx, sy = self.device.mapper.get_point("master_skills", act.master_skill_index)
            fx, fy = self.device.mapper.get_point("order_change_slots", act.front_slot)
            bx, by = self.device.mapper.get_point("order_change_slots", act.back_slot)
            cx, cy = self.device.mapper.get_point("order_change_confirm")
            self._emit_debug(
                "engine.action",
                step_prefix,
                {
                    "kind": "order_change",
                    "master_skill_index": act.master_skill_index,
                    "front_slot": act.front_slot,
                    "back_slot": act.back_slot,
                    "taps": [[mx, my], [sx, sy], [fx, fy], [bx, by], [cx, cy]],
                },
            )
            pre_frame = self.device.capture()
            if self._dismiss_stray_popup(pre_frame, context=f"{step_prefix}前"):
                pre_frame = self.device.capture()
            closed_bar_sig = self._crop_master_skill_bar(pre_frame)

            modal_opened = False
            for attempt in range(2):
                if self._stop_event.is_set():
                    return
                if attempt > 0:
                    cur = self.device.capture()
                    if self._is_target_selector_open(cur):
                        modal_opened = True
                        break
                    self._emit("log", f"{step_prefix} 未检测到换人界面，正在重试...")
                    self._dismiss_stray_popup(cur, context="换人重试前")
                    if not self._is_master_skill_bar_open(cur, closed_bar_sig):
                        self._open_master_skill_bar(closed_bar_sig, step_prefix=step_prefix)
                else:
                    self._open_master_skill_bar(closed_bar_sig, step_prefix=step_prefix)
                self.device.tap(sx, sy)
                if self._wait_for_target_selector(timeout=1.6):
                    modal_opened = True
                    break

            if not modal_opened:
                self._emit(
                    "log",
                    f"{step_prefix} 重试后仍未进入换人界面，跳过后续换人点击以避免误触",
                )
                return

            self._sleep(0.15)
            self.device.tap(fx, fy)
            self._sleep(0.25)
            self.device.tap(bx, by)
            self._sleep(0.25)
            self.device.tap(cx, cy)
            # Update tracked frontline/backline servant IDs & support slot for narrow-pool card matching
            back_idx = act.back_slot - 3
            if 0 <= act.front_slot < 3 and 0 <= back_idx < 3:
                self._live_frontline_ids[act.front_slot], self._live_backline_ids[back_idx] = (
                    self._live_backline_ids[back_idx],
                    self._live_frontline_ids[act.front_slot],
                )
                front_was_sup = self._live_support_slot == act.front_slot
                back_was_sup = self._live_backline_support_idx == back_idx
                if front_was_sup and not back_was_sup:
                    self._live_support_slot = None
                    self._live_backline_support_idx = back_idx
                elif back_was_sup and not front_was_sup:
                    self._live_support_slot = act.front_slot
                    self._live_backline_support_idx = None
            self._wait_for_stage("battle_main", timeout=12.0)
            return

        if isinstance(act, SkillAction):
            error = skill_choice_error(act)
            if error:
                self._pause_skill_choice(step_prefix, error)
                return
            pre_frame = self.device.capture()
            if self._dismiss_stray_popup(pre_frame, context=f"{step_prefix}前"):
                pre_frame = self.device.capture()

            target_pt: tuple[int, int] | None = None
            if act.needs_ally_target and act.ally_target is not None:
                group = "ally_targets"
                if act.svt_id == 506200 and act.skill_index == 0 and self.device.mapper.server == "JP":
                    group = "np_copy_targets"
                target_pt = self.device.mapper.get_point(group, act.ally_target)

            if act.source == "master":
                mx, my = self.device.mapper.get_point("master_skill_toggle")
                sx, sy = self.device.mapper.get_point("master_skills", act.skill_index)
                taps: list[list[int]] = [[mx, my], [sx, sy]]
                if target_pt is not None:
                    taps.append([target_pt[0], target_pt[1]])
                self._emit_debug(
                    "engine.action",
                    step_prefix,
                    {
                        "kind": "skill",
                        "source": "master",
                        "skill_index": act.skill_index,
                        "ally_target": act.ally_target if act.needs_ally_target else None,
                        "taps": taps,
                    },
                )
            else:
                slot = act.slot or 0
                flat_idx = slot * 3 + act.skill_index
                sx, sy = self.device.mapper.get_point("servant_skills", flat_idx)
                taps = [[sx, sy]]
                if target_pt is not None:
                    taps.append([target_pt[0], target_pt[1]])
                self._emit_debug(
                    "engine.action",
                    step_prefix,
                    {
                        "kind": "skill",
                        "source": "servant",
                        "slot": slot,
                        "skill_index": act.skill_index,
                        "ally_target": act.ally_target if act.needs_ally_target else None,
                        "taps": taps,
                    },
                )

            closed_bar_sig = (
                self._crop_master_skill_bar(pre_frame) if act.source == "master" else None
            )

            if act.special_kind or act.special_options:
                if act.needs_ally_target and target_pt is None:
                    self._pause_skill_choice(step_prefix, "缺少我方目标")
                    return
                if act.source == "master" and not self._open_master_skill_bar(
                    closed_bar_sig, step_prefix=step_prefix
                ):
                    self._pause_skill_choice(step_prefix, "未确认御主技能栏展开")
                    return
                self.device.tap(sx, sy)
                self._resolve_skill_modals(act, target_pt, step_prefix)
                self._sleep(cfg.action_delay_sec)
                return

            if target_pt is not None:
                # Targeted skills MUST confirm the target selector modal opened before tapping
                # `ally_targets`; otherwise tapping on battle_main opens the servant's detail modal.
                selector_opened = False
                for attempt in range(2):
                    if self._stop_event.is_set():
                        return
                    if attempt > 0:
                        cur = self.device.capture()
                        if self._is_target_selector_open(cur):
                            selector_opened = True
                            break
                        self._emit(
                            "log",
                            f"{step_prefix} 未检测到目标选择界面，正在重试触发技能...",
                        )
                        self._dismiss_stray_popup(cur, context="技能重试前")
                        if act.source == "master" and not self._is_master_skill_bar_open(
                            cur, closed_bar_sig
                        ):
                            self._open_master_skill_bar(closed_bar_sig, step_prefix=step_prefix)
                    elif act.source == "master":
                        self._open_master_skill_bar(closed_bar_sig, step_prefix=step_prefix)

                    self.device.tap(sx, sy)
                    if self._wait_for_target_selector(timeout=1.6):
                        selector_opened = True
                        break

                if not selector_opened:
                    self._emit(
                        "log",
                        f"{step_prefix} 重试后仍未进入目标选择界面，跳过目标点击以避免误触详情弹窗",
                    )
                    self._sleep(cfg.action_delay_sec)
                    return

                self._sleep(0.12)
                for tap_attempt in range(2):
                    if self._stop_event.is_set():
                        return
                    if tap_attempt > 0:
                        self._emit("log", f"{step_prefix} 目标选择界面未关闭，重试点击目标...")
                    self.device.tap(*target_pt)
                    self._sleep(0.22)
                    confirm_deadline = time.monotonic() + 0.75
                    selector_closed = False
                    while not self._stop_event.is_set() and time.monotonic() < confirm_deadline:
                        cur = self.device.capture()
                        if not self.vision.detect_target_selector_open(cur):
                            selector_closed = True
                            break
                        self._sleep(0.10)
                    if selector_closed:
                        break
            else:
                if act.source == "master":
                    self._open_master_skill_bar(closed_bar_sig, step_prefix=step_prefix)
                self.device.tap(sx, sy)
                self._sleep(0.35)

            # Tap screen lightly to speed up skill animation, then wait for Attack button
            self._sleep(0.4)
            skx, sky = self.device.mapper.get_point("skip_tap")
            self.device.tap(skx, sky)
            self._wait_for_stage("battle_main", timeout=10.0)
            self._sleep(cfg.action_delay_sec)

    def _handle_battle_cards(
        self,
        frame: np.ndarray,
        plan: BattlePlan,
        np_gauges: list[int | None],
        cfg: RunConfig,
    ) -> bool:
        if cfg.check_first_battle_settings and not self._battle_speed_checked:
            self._ensure_battle_speed_fast(frame)
        cards, card_boxes = self.vision.recognize_command_cards(
            frame,
            self._live_frontline_ids,
            support_slot=self._live_support_slot,
        )
        if card_boxes:
            self._set_preview_boxes([*self.last_preview_boxes(), *card_boxes])
        effective_turn = max(1, self._turn_counter)
        turn_plan = self._select_turn_plan(plan, effective_turn, self.status().current_wave)
        card_plan = (
            turn_plan.cards
            if turn_plan is not None
            else self._build_extra_turn_card_plan(plan, np_gauges)
        )
        pick_res = self.card_picker.evaluate_and_pick(card_plan, cards, np_gauges)
        self._emit_debug(
            "engine.cards",
            f"Turn {effective_turn} 发牌识别与选卡决策",
            {
                "turn": effective_turn,
                "np_gauges": list(np_gauges),
                "cards": [c.to_dict() for c in cards],
                "matched_required": pick_res.matched_required,
                "fallback_reason": pick_res.fallback_reason,
                "picks": [{"kind": p.kind, "index": p.index} for p in pick_res.picks],
            },
        )
        miss_policy: CardMissPolicy = cfg.on_card_miss or plan.on_card_miss

        if not pick_res.matched_required:
            reason = pick_res.fallback_reason or "未发到剧本指定的目标指令卡"
            if miss_policy == "stop_and_alert":
                title = f"Turn {effective_turn} 未发到目标指令卡，已自动停机"
                detail = (
                    f"{reason}\n"
                    f"当前 5 张手牌：{pick_res.dealt_summary}\n"
                    "画面已安全停留在选卡界面，可手动补救或切换为「随机伤害最大化选卡」策略。"
                )
                self._alert_triggered = True
                self._stop_event.set()
                self._update_status(
                    state="paused_alert",
                    last_message=title,
                    last_error=reason,
                    alert_title=title,
                    alert_detail=detail,
                    alert_reason="card_miss",
                )
                self._emit(
                    "alert",
                    title,
                    extra={
                        "title": title,
                        "detail": detail,
                        "reason": "card_miss",
                        "missing_rules": pick_res.missing_rules,
                        "dealt_summary": pick_res.dealt_summary,
                        "turn": self._turn_counter,
                    },
                )
                return True

            self._emit(
                "log",
                f"Turn {self._turn_counter} 缺卡降级（{reason}），已自动采用【伤害最大化】选卡",
            )

        picks = pick_res.picks
        card_labels = [
            f"{p.index + 1}号宝具" if p.kind == "np" else f"指令卡#{p.index + 1}"
            for p in picks
        ]
        self._update_status(
            current_stage="battle_cards",
            current_turn_cards=list(card_labels),
            current_card_index=0,
            current_card_label="准备出卡",
        )
        self._emit("log", "出卡选择：" + " → ".join(card_labels))
        for card_pos, pick in enumerate(picks, start=1):
            self._update_status(
                current_stage="battle_cards",
                current_card_index=card_pos,
                current_card_label=card_labels[card_pos - 1],
            )
            self._emit("progress", "")
            if pick.kind == "np":
                x, y = self.device.mapper.get_point("np_cards", pick.index)
            else:
                x, y = self.device.mapper.get_point("command_cards", pick.index)
            self.device.tap(x, y)
            self._sleep(0.22)

        # Wait briefly and verify card screen dismissed; retry planned NP first before command fallback
        self._sleep(1.0)
        next_frame = self.device.capture()
        stage, _ = self.vision.detect_stage(next_frame)
        if stage == "battle_cards":
            np_picks = [p for p in picks if p.kind == "np"]
            if np_picks:
                self._update_status(current_card_label="补点宝具卡")
                self._emit("log", "出卡未离开选卡界面，优先补点计划宝具卡")
                for np_pick in np_picks:
                    nx, ny = self.device.mapper.get_point("np_cards", np_pick.index)
                    self.device.tap(nx, ny)
                    self._sleep(0.25)
                self._sleep(0.9)
                next_frame = self.device.capture()
                stage, _ = self.vision.detect_stage(next_frame)

        if stage == "battle_cards":
            self._update_status(current_card_label="降级指令卡")
            self._emit("log", "出卡未离开选卡界面，触发降级重选 3 张指令卡")
            fallback_picks = self.card_picker.pick_cards(
                CardSelectionPlan(fallback_mode="max_damage"), cards, [0, 0, 0]
            )
            for fb_pos, pick in enumerate(fallback_picks, start=1):
                self._update_status(
                    current_card_index=fb_pos,
                    current_card_label=f"补选指令卡#{pick.index + 1}",
                )
                self._emit("progress", "")
                x, y = self.device.mapper.get_point("command_cards", pick.index)
                self.device.tap(x, y)
                self._sleep(0.22)
        else:
            has_np = any(p.kind == "np" for p in picks)
            self._sleep(4.5 if has_np else 2.0)

        self._turn_actions_done = False
        return False

    def _record_completed_run(self, plan: BattlePlan, cfg: RunConfig) -> bool:
        """Increment run counter once per finished battle; return True if target runs reached."""
        elapsed = time.monotonic() - self._run_start_ts
        self._run_durations.append(elapsed)
        avg_sec = round(sum(self._run_durations) / len(self._run_durations), 1)
        with self._lock:
            self._status.runs_completed += 1
            self._status.avg_run_sec = avg_sec
            self._status.current_turn = 0
            self._status.current_action_index = 0
            self._status.current_turn_actions = 0
            self._status.current_action_label = None
            self._status.current_card_index = 0
            self._status.current_card_label = None
            self._status.current_turn_cards = []
            done = self._status.runs_completed
        self._emit("log", f"完成第 {done}/{cfg.target_runs} 次周回（耗时 {elapsed:.1f}s）")
        self._reset_battle_state(plan)
        return done >= cfg.target_runs and not cfg.clear_ap_after_target

    def _handle_settlement(self, frame: np.ndarray, plan: BattlePlan, cfg: RunConfig) -> bool:
        self._saw_settlement = True
        scale = self.device.mapper.metrics.scale

        # 1. Check "Friend Request" (非好友助战好友申请) screen -> always click Reject ('終了する / 结束')
        friend_req = self.vision.detect_friend_request(frame)
        if friend_req is not None:
            score, rect, (fx, fy) = friend_req
            self._emit(
                "log",
                f"检测到非好友助战的好友申请界面（匹配度 {score:.2f}），已自动点击拒绝",
            )
            self._emit_debug(
                "engine.settlement",
                "自动拒绝好友申请界面",
                {"score": round(score, 3), "rect": list(rect), "tap": [fx, fy]},
            )
            self.device.tap(fx, fy)
            self._sleep(0.9)
            return False

        # 2. Full Bond Stop check
        if cfg.stop_on_full_bond:
            jb_tpl = load_image(self.vision.ui_dir / "jbMax.png")
            if jb_tpl is not None:
                jb_rect = self.device.mapper.map_rect((140, 720, 1740, 795), "center")
                jb_hit = match_template(
                    crop_roi(frame, jb_rect), jb_tpl, threshold=0.78, scale=scale
                )
                if jb_hit is not None:
                    score, rel_rect = jb_hit
                    title = "检测到有从者羁绊已满，已自动停机"
                    detail = (
                        f"在结算界面检测到从者羁绊已满（匹配度 {score:.2f}），"
                        "已按「满羁绊自动停机」设置停止继续周回。\n"
                        "请前往游戏更换编队或使用梦火提升羁绊上限后再继续刷本；"
                        "若无需拦截，可在主控台关闭「满羁绊自动停机」开关。"
                    )
                    self._alert_triggered = True
                    self._stop_event.set()
                    self._update_status(
                        state="paused_alert",
                        last_message=title,
                        last_error=title,
                        alert_title=title,
                        alert_detail=detail,
                        alert_reason="full_bond",
                    )
                    self._emit(
                        "alert",
                        title,
                        extra={
                            "title": title,
                            "detail": detail,
                            "reason": "full_bond",
                            "score": round(score, 3),
                            "rect": [
                                jb_rect[0] + rel_rect[0],
                                jb_rect[1] + rel_rect[1],
                                jb_rect[0] + rel_rect[2],
                                jb_rect[1] + rel_rect[3],
                            ],
                        },
                    )
                    return True

        # 3. Check "Run Again" (连续出击) prompt via multi-scale matcher
        again_hit = self.vision.detect_run_again(frame)
        if again_hit is not None:
            if self._record_completed_run(plan, cfg):
                return True

            # Tap "Run Again" button
            _, rect = again_hit
            rx = (rect[0] + rect[2]) // 2
            ry = (rect[1] + rect[3]) // 2
            self.device.tap(rx, ry)
            self._sleep(1.2)
            return False

        # 4. Tap Next button if visible; otherwise tap safe bottom-center margin to advance Bond/EXP
        if self.vision._match_in_roi(frame, "next_btn", "next.png", threshold=0.74):
            nx, ny = self.device.mapper.get_point("next_btn")
        else:
            nx, ny = self.device.mapper.get_point("settle_skip_tap")
        self.device.tap(nx, ny)
        self._sleep(0.55)
        return False

    def _handle_apple(self, frame: np.ndarray, cfg: RunConfig) -> bool:
        with self._lock:
            done = self._status.runs_completed
        if done >= cfg.target_runs:
            # Target runs already finished; AP ran out while clearing natural AP -> stop cleanly
            self._emit("status", "目标次数已完成且自然体力已清空，自动停止")
            return True

        scale = self.device.mapper.metrics.scale
        apple_file_map = {
            "gold": "gold.png",
            "silver": "silver.png",
            "blue": "blue.png",
            "copper": "copper.png",
            "rainbow": "colorful.png",
        }
        search_rect = self.device.mapper.map_rect((420, 130, 720, 880), "center")
        roi = crop_roi(frame, search_rect)

        for apple_key in cfg.apple_priority:
            fname = apple_file_map.get(apple_key)
            if not fname:
                continue
            tpl = load_image(self.vision.ui_dir / fname)
            if tpl is None:
                continue
            hit = match_template(roi, tpl, threshold=0.76, scale=scale)
            if hit is not None:
                ax = search_rect[0] + (hit[1][0] + hit[1][2]) // 2
                ay = search_rect[1] + (hit[1][1] + hit[1][3]) // 2
                self.device.tap(ax, ay)
                self._sleep(0.5)
                dx, dy = self.device.mapper.map_point((1260, 860), "center")
                self.device.tap(dx, dy)
                self._emit("log", f"体力不足，已使用 {apple_key} 苹果补充体力")
                self._sleep(1.2)
                return False

        raise RuntimeError("设定种类的苹果已耗尽或未找到可用苹果")

    def _wait_for_stage(self, expected: BattleStage, *, timeout: float = 10.0) -> bool:
        start_ts = time.monotonic()
        deadline = start_ts + timeout
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            frame = self.device.capture()
            if self.vision.is_stage(frame, expected):
                # Never treat battle_main as ready while a detail popup ('X') sits on top of it!
                if expected == "battle_main" and self._dismiss_stray_popup(frame, context="战斗界面"):
                    continue
                return True
            # If a stray detail popup obscures the Attack button after normal skill animation window,
            # dismiss it immediately instead of stalling the full 10s timeout.
            if (
                expected == "battle_main"
                and (time.monotonic() - start_ts) >= 1.8
                and self._dismiss_stray_popup(frame, context="等待返回战斗界面时")
            ):
                continue
            self._sleep(0.10)
        return False

    @staticmethod
    def _build_extra_turn_card_plan(
        plan: BattlePlan,
        np_gauges: list[int | None] | None,
    ) -> CardSelectionPlan:
        """Build a fallback-turn card plan that automatically casts any frontline NP >= 100%.

        Uses `required=False` so an occluded/sealed NP never triggers a `card_miss` stop alert
        (existing battle_cards retry/command fallback handles sealed NPs cleanly).
        """
        ready_np_slots: list[CardSlotRule] = []
        if np_gauges:
            for slot in range(min(3, len(np_gauges))):
                gauge = np_gauges[slot]
                if gauge is not None and gauge >= 100:
                    ready_np_slots.append(
                        CardSlotRule(kind="np", servant_slot=slot, required=False)
                    )
        return CardSelectionPlan(
            slots=ready_np_slots[:3],
            fallback_mode=plan.extra_turn_fallback,
        )

    @staticmethod
    def _select_turn_plan(
        plan: BattlePlan,
        turn_counter: int,
        wave: int | None,
    ) -> TurnPlan | None:
        # First match by exact 1-based turn index
        for t in plan.turns:
            if t.turn_index == turn_counter:
                return t
        return None
