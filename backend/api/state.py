"""Shared backend state and asset URL rewriting helpers for FastAPI routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import WebSocket

from backend.config import AppSettings
from backend.core.atlas import AtlasService
from backend.core.chaldea_browser import ChaldeaBrowserManager
from backend.core.device import AdbDeviceDriver, DeviceStats
from backend.core.engine import BattleRunner, EngineStatus, RunConfig
from backend.core.laplace.models import BattlePlan, OrderChangeAction, SkillAction
from backend.core.plan_store import PersistedSettings, PlanStore, SettingsStore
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
        self.monitor_hub = MonitorHub()
        self.updater = AppUpdater(app_dir=self.base_settings.data_dir.parent)
        self.chaldea_browser = ChaldeaBrowserManager(
            on_share_captured=self.monitor_hub.publish_from_thread,
            profile_dir=self.base_settings.data_dir / "chaldea_browser_profile",
        )

    def engine_status(self) -> EngineStatus:
        if self.runner is None:
            return EngineStatus()
        return self.runner.status()

    def start_battle(self, plan: BattlePlan, run_cfg: RunConfig) -> EngineStatus:
        if self.device is None or not self.device.stats().connected:
            raise RuntimeError("请先在顶部连接 ADB 设备后再启动刷本")
        if self.runner is not None and self.runner.is_running():
            raise RuntimeError("已有刷本任务正在运行中")
        self.runner = BattleRunner(
            self.device,
            self.atlas_service().cache,
            logs_dir=self.base_settings.logs_dir,
            on_event=self.monitor_hub.publish_from_thread,
        )
        return self.runner.start(plan, run_cfg)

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
