"""Shared backend state and asset URL rewriting helpers for FastAPI routes."""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import WebSocket

from backend.config import AppSettings
from backend.core.atlas import AtlasService
from backend.core.chaldea_browser import ChaldeaBrowserManager
from backend.core.debug_log import DebugLogStore
from backend.core.device import AdbDeviceDriver, DeviceStats
from backend.core.engine import (
    BattleRunner,
    EngineStatus,
    RunConfig,
    TeamFormationBuilder,
    TeamSyncConfig,
    TeamSyncStatus,
)
from backend.core.laplace.models import (
    BattlePlan,
    EnemyTargetAction,
    OrderChangeAction,
    SkillAction,
)
from backend.core.plan_store import PersistedSettings, PlanStore, SettingsStore
from backend.core.skill_choices import check_plan_skill_choices
from backend.core.updater import AppUpdater
from backend.core.vision import BattleVision


class MonitorHub:
    """Thread-safe WebSocket broadcaster delivering BattleRunner events to UI clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def add(self, ws: WebSocket) -> None:
        self._clients.add(ws)

    def remove(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    def publish_from_thread(self, payload: dict[str, Any]) -> None:
        if self._loop is None or not self._clients:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(payload), self._loop)

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(payload)
            except Exception:  # noqa: BLE001
                stale.append(ws)
        for ws in stale:
            self._clients.discard(ws)


class AppContext:
    """Holds singleton stores and builds runtime AppSettings merged with saved user prefs."""

    def __init__(self, base_settings: AppSettings | None = None) -> None:
        self.base_settings = base_settings or AppSettings()
        self.base_settings.ensure_dirs()
        self.plan_store = PlanStore(self.base_settings.plans_dir)
        self.settings_store = SettingsStore(self.base_settings.data_dir / "settings.json")
        self.device: AdbDeviceDriver | None = None
        self.runner: BattleRunner | None = None
        self.team_builder: TeamFormationBuilder | None = None
        self._auto_battle_lock = threading.Lock()
        self._pending_auto_battle: tuple[BattlePlan, RunConfig] | None = None
        self.monitor_hub = MonitorHub()
        self.debug_logs = DebugLogStore(logs_dir=self.base_settings.logs_dir)
        self.debug_logs.attach_python_logger("backend")
        self.updater = AppUpdater(app_dir=self.base_settings.data_dir.parent)
        self.chaldea_browser = ChaldeaBrowserManager(
            on_share_captured=self.monitor_hub.publish_from_thread,
            profile_dir=self.base_settings.data_dir / "chaldea_browser_profile",
        )

    def engine_status(self) -> EngineStatus:
        if self.runner is None:
            return EngineStatus()
        return self.runner.status()

    def is_farming_running(self) -> bool:
        return self.runner is not None and self.runner.is_running()

    def team_sync_status(self) -> TeamSyncStatus:
        if self.team_builder is None:
            return TeamSyncStatus()
        return self.team_builder.status()

    def is_team_sync_running(self) -> bool:
        return self.team_builder is not None and self.team_builder.is_running()

    def _run_deferred_chaldea_preload_if_idle(self) -> None:
        if self.is_farming_running():
            return
        pending = self.chaldea_browser.take_deferred_preload()
        if pending is None:
            return
        if not self.current_persisted_settings().preload_chaldea_browser:
            return
        site, share_url = pending

        def _worker() -> None:
            if self.is_farming_running():
                self.chaldea_browser.defer_preload(site=site, share_url=share_url)
                return
            try:
                self.chaldea_browser.preload_window(site=site, share_url=share_url)
            except Exception:
                logging.getLogger(__name__).debug(
                    "Deferred Chaldea background preload failed", exc_info=True
                )

        threading.Thread(
            target=_worker,
            name="chaldea-deferred-preload",
            daemon=True,
        ).start()

    def _handle_runner_event(self, payload: dict[str, Any]) -> None:
        self.debug_logs.record_runner_event(payload)
        if payload.get("type") != "debug":
            self.monitor_hub.publish_from_thread(payload)
        if payload.get("type") == "status":
            st = payload.get("status")
            state = st.get("state") if isinstance(st, dict) else None
            if state in ("finished", "idle", "paused_alert", "error"):
                self._run_deferred_chaldea_preload_if_idle()

    def _handle_team_sync_event(self, payload: dict[str, Any]) -> None:
        self.debug_logs.record_runner_event(payload)
        if payload.get("type") != "debug":
            self.monitor_hub.publish_from_thread(payload)
        ts = payload.get("team_sync_status")
        if not isinstance(ts, dict):
            return
        state = ts.get("state")
        if state in ("paused_alert", "error", "idle"):
            with self._auto_battle_lock:
                self._pending_auto_battle = None
            return
        if state == "finished":
            with self._auto_battle_lock:
                pending = self._pending_auto_battle
                self._pending_auto_battle = None
            if pending is not None:
                plan, run_cfg = pending
                builder_ref = self.team_builder

                def _handoff_to_battle() -> None:
                    if builder_ref is not None and builder_ref._thread is not None:
                        builder_ref._thread.join(timeout=3.0)
                    if builder_ref is not None and builder_ref.status().state != "finished":
                        return
                    if self.is_farming_running():
                        return
                    try:
                        self.start_battle(plan, run_cfg)
                    except Exception as exc:  # noqa: BLE001
                        msg = f"自动配队已完成，但自动进入战斗失败：{exc}"
                        self.debug_logs.record("WARNING", "api.team_sync", msg)
                        self.monitor_hub.publish_from_thread(
                            {
                                "type": "alert",
                                "title": "自动进入战斗失败，已停机",
                                "detail": msg,
                                "reason": "auto_team_auto_battle_failed",
                                "message": msg,
                            }
                        )

                threading.Thread(
                    target=_handoff_to_battle,
                    name="LaplaceAutoBattleHandoff",
                    daemon=True,
                ).start()

    def start_battle(self, plan: BattlePlan, run_cfg: RunConfig) -> EngineStatus:
        check_plan_skill_choices(plan)
        if self.device is None or not self.device.stats().connected:
            raise RuntimeError("请先在顶部连接 ADB 设备后再启动刷本")
        if self.runner is not None and self.runner.is_running():
            raise RuntimeError("已有刷本任务正在运行中")
        if self.is_team_sync_running():
            raise RuntimeError("自动配队正在执行中，请等待完成或停止后再启动刷本")
        self.debug_logs.record(
            "INFO",
            "api.engine",
            f"启动刷本请求: plan={plan.name} (id={plan.plan_id}, server={plan.server})",
            detail={
                "run_config": asdict(run_cfg),
                "assist_filter": plan.assist.model_dump(),
                "team_check": plan.team_check.model_dump(),
            },
        )
        self.runner = BattleRunner(
            self.device,
            self.atlas_service().cache,
            logs_dir=self.base_settings.logs_dir,
            on_event=self._handle_runner_event,
        )
        return self.runner.start(plan, run_cfg)

    def start_team_sync(
        self,
        plan: BattlePlan,
        cfg: TeamSyncConfig,
        *,
        auto_battle_run_cfg: RunConfig | None = None,
    ) -> TeamSyncStatus:
        if cfg.post_sync_action == "start_battle":
            check_plan_skill_choices(plan)
        if self.device is None or not self.device.stats().connected:
            raise RuntimeError("请先在顶部连接 ADB 设备后再启动自动配队")
        if self.is_farming_running():
            raise RuntimeError("当前正在运行刷本任务，请先停止刷本后再使用自动配队")
        if self.is_team_sync_running():
            raise RuntimeError("自动配队任务已在运行中")
        self.debug_logs.record(
            "INFO",
            "api.team_sync",
            f"启动自动配队请求: plan={plan.name} (id={plan.plan_id}, server={plan.server})",
            detail={"team_sync_config": asdict(cfg)},
        )
        with self._auto_battle_lock:
            self._pending_auto_battle = (
                (plan, auto_battle_run_cfg)
                if (cfg.post_sync_action == "start_battle" and auto_battle_run_cfg is not None)
                else None
            )
        atlas_svc = self.atlas_service()
        self.team_builder = TeamFormationBuilder(
            self.device,
            atlas_svc.cache,
            on_event=self._handle_team_sync_event,
            atlas_service=atlas_svc,
        )
        return self.team_builder.start(plan, cfg)

    def stop_team_sync(self) -> TeamSyncStatus:
        with self._auto_battle_lock:
            self._pending_auto_battle = None
        if self.team_builder is None:
            return TeamSyncStatus()
        return self.team_builder.stop()

    def build_plan_debug_snapshot(self, plan_id: str | None) -> dict[str, Any] | None:
        target_id = plan_id or self.engine_status().plan_id
        if not target_id:
            return None
        plan = self.plan_store.get(target_id)
        if plan is None:
            return None
        return {
            "plan_id": plan.plan_id,
            "name": plan.name,
            "server": plan.server,
            "quest": plan.quest.model_dump() if plan.quest else None,
            "mystic_code": (
                {
                    "mc_id": plan.mystic_code.mc_id,
                    "level": plan.mystic_code.level,
                    "name": plan.mystic_code.name_cn or plan.mystic_code.name,
                }
                if plan.mystic_code
                else None
            ),
            "team": [
                {
                    "slot": m.slot,
                    "svt_id": m.svt_id,
                    "name": m.name_cn or m.name,
                    "class_name": m.class_name,
                    "is_support": m.is_support,
                    "is_grand": m.is_grand,
                    "ce_id": m.ce_id,
                    "ce_name": m.ce_name_cn or m.ce_name,
                    "check_ce": m.check_ce,
                    "bond_ce_id": m.bond_ce_id,
                    "bond_ce_name": m.bond_ce_name_cn or m.bond_ce_name,
                    "check_bond_ce": m.check_bond_ce,
                    "grand_bond_np50": m.grand_bond_np50,
                    "reward_ce_id": m.reward_ce_id,
                    "reward_ce_name": m.reward_ce_name_cn or m.reward_ce_name,
                    "check_reward_ce": m.check_reward_ce,
                }
                for m in plan.team
            ],
            "assist": plan.assist.model_dump(),
            "team_check": plan.team_check.model_dump(),
            "turns_count": len(plan.turns),
            "turns": [
                {
                    "turn_index": t.turn_index,
                    "expected_wave": t.expected_wave,
                    "actions": [
                        (
                            {"kind": "enemy_target", "enemy_index": a.enemy_index}
                            if isinstance(a, EnemyTargetAction)
                            else (
                                {
                                    "kind": "order_change",
                                    "front_slot": a.front_slot,
                                    "back_slot": a.back_slot,
                                }
                                if isinstance(a, OrderChangeAction)
                                else {
                                    "kind": "skill",
                                    "source": a.source,
                                    "slot": a.slot,
                                    "skill_index": a.skill_index,
                                    "ally_target": a.ally_target if a.needs_ally_target else None,
                                    "special_kind": a.special_kind,
                                    "special_choice_index": a.special_choice_index,
                                    "special_choice": a.special_choice,
                                }
                            )
                        )
                        for a in t.actions
                    ],
                }
                for t in plan.turns
            ],
            "on_card_miss": plan.on_card_miss,
        }

    def export_debug_log(
        self, plan_id: str | None = None
    ) -> tuple[str, Path | None, str, int]:
        stats = self.device_stats()
        device_info = {
            "connected": stats.connected,
            "model": stats.model,
            "server": stats.server,
            "capture_backend": stats.capture_backend,
            "resolution": f"{stats.width}x{stats.height}",
            "last_capture_ms": stats.last_capture_ms,
            "error": stats.error,
        }
        mapper_info: dict[str, Any] | None = None
        if self.device is not None:
            m = self.device.mapper.metrics
            mapper_info = {
                "server": self.device.mapper.server,
                "width": m.width,
                "height": m.height,
                "scale": round(m.scale, 5),
                "dx": round(m.dx, 2),
                "dy": round(m.dy, 2),
                "extra_wide_px": round(m.extra_wide_px, 2),
            }
        return self.debug_logs.export_to_file(
            server=self.current_persisted_settings().server,
            device_info=device_info,
            mapper_info=mapper_info,
            engine_status=self.engine_status().to_dict(),
            plan_snapshot=self.build_plan_debug_snapshot(plan_id),
        )

    def stop_battle(self) -> EngineStatus:
        if self.runner is None:
            return EngineStatus()
        return self.runner.stop()

    def device_stats(self) -> DeviceStats:
        if self.device is None:
            saved = self.current_persisted_settings()
            return DeviceStats(
                connected=False,
                serial=saved.last_device_serial,
                server=saved.server,
            )
        return self.device.stats()

    def build_vision(self) -> BattleVision:
        if self.device is None:
            raise RuntimeError("No device connected")
        return BattleVision(
            self.device.mapper,
            atlas_cache=self.atlas_service().cache,
        )

    def current_persisted_settings(self) -> PersistedSettings:
        saved = self.settings_store.load()
        if saved.proxy is None and self.base_settings.proxy:
            saved.proxy = self.base_settings.proxy
        return saved

    def runtime_settings(self) -> AppSettings:
        saved = self.current_persisted_settings()
        return self.base_settings.model_copy(
            update={
                "server": saved.server,
                "proxy": saved.proxy or None,
            }
        )

    def atlas_service(self) -> AtlasService:
        return AtlasService(self.runtime_settings())

    def to_asset_url(self, local_path: str | None) -> str | None:
        """Convert an absolute cached asset path under `data/cache/assets/` to `/api/assets/...`."""
        if not local_path:
            return None
        if local_path.startswith(("/api/assets/", "http")):
            return local_path
        try:
            rel = Path(local_path).resolve().relative_to(
                self.base_settings.assets_cache_dir.resolve()
            )
            return "/api/assets/" + rel.as_posix()
        except ValueError:
            return None

    def rewrite_plan_assets_for_web(self, plan: BattlePlan) -> BattlePlan:
        """Return a copy of `BattlePlan` whose local asset file paths are web-accessible URLs."""
        cloned = plan.model_copy(deep=True)
        if cloned.mystic_code:
            cloned.mystic_code.figure_asset = self.to_asset_url(cloned.mystic_code.figure_asset)
            cloned.mystic_code.skill_icons = [
                self.to_asset_url(icon) for icon in cloned.mystic_code.skill_icons
            ]
        for member in cloned.team:
            member.face_asset = self.to_asset_url(member.face_asset)
            member.ce_asset = self.to_asset_url(member.ce_asset)
            member.bond_ce_asset = self.to_asset_url(member.bond_ce_asset)
            member.reward_ce_asset = self.to_asset_url(member.reward_ce_asset)
        for turn in cloned.turns:
            for action in turn.actions:
                if isinstance(action, (SkillAction, OrderChangeAction)):
                    action.skill_icon = self.to_asset_url(action.skill_icon)
        return cloned
