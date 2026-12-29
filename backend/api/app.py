"""FastAPI application factory serving REST API, WebSocket events, cached assets, and frontend."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import __version__
from backend.api.state import AppContext
from backend.config import PROJECT_ROOT, AppSettings, ServerRegion
from backend.core.atlas import import_laplace_share
from backend.core.chaldea_browser import ChaldeaSite, detect_default_chaldea_site
from backend.core.device import AdbClient, AdbDeviceDriver, AdbError, resolve_adb_path
from backend.core.engine import PostSyncAction, RunConfig, SupportPolicy, TeamSyncConfig
from backend.core.engine.bond_ce import (
    build_preview_owned_pool,
    build_servant_profiles,
    estimate_plan_fixed_cost,
    load_bond_ce_catalog,
    load_servant_directory,
    optimize_bond_ces,
    resolve_plan_base_bond,
)
from backend.core.laplace import (
    LaplaceDecodeError,
    normalize_grand_duel_support_slot,
    recompute_assist_and_team_check,
)
from backend.core.laplace.models import BattlePlan, CardMissPolicy
from backend.core.plan_store import PersistedSettings, PlanSummary
from backend.core.updater import check_github_update
from backend.core.vision import encode_jpeg, render_overlay


class ImportShareRequest(BaseModel):
    share_input: str = Field(min_length=1, description="Chaldea Laplace URL or raw data payload")
    server: ServerRegion | None = None
    download_assets: bool = True
    force_refresh: bool = False
    auto_save: bool = True


class ImportShareResponse(BaseModel):
    plan: BattlePlan
    sync: dict[str, Any]


class AliasUpdateRequest(BaseModel):
    entity_type: str
    entity_id: int
    alias_name: str


class SetSupportRequest(BaseModel):
    slot: int | None = Field(default=None, ge=0, le=5)
    mode: str | None = None


class DeviceScanRequest(BaseModel):
    probe_emulators: bool = True


class DeviceConnectRequest(BaseModel):
    serial: str = Field(min_length=1)
    server: ServerRegion | None = None
    prefer_droidcast: bool = True


class DeviceAnalyzeRequest(BaseModel):
    plan_id: str | None = None


class StartEngineRequest(BaseModel):
    plan_id: str = Field(min_length=1)
    target_runs: int = Field(default=10, ge=1, le=9999)
    apple_priority: list[str] = Field(default_factory=lambda: ["gold", "silver", "blue", "copper"])
    allow_other_apple: bool = True
    clear_ap_after_target: bool = False
    stop_on_full_bond: bool = True
    on_card_miss: CardMissPolicy | None = None


class StartTeamSyncRequest(BaseModel):
    plan_id: str = Field(min_length=1)
    support_policy: SupportPolicy | None = None
    sync_ce: bool | None = None
    respect_member_ce_toggle: bool | None = None
    require_mlb_ce: bool | None = None
    sync_mystic_code: bool | None = None
    keep_empty_slot_servants: bool | None = None
    use_box_filter: bool = True
    auto_bond_ce: bool | None = None
    bond_ce_slots: list[int] | None = None
    bond_grand_reward_slots: list[int] | None = None
    bond_full_slots: list[int] | None = None
    bond_atk_priority_slots: list[int] | None = None
    bond_excluded_ce_ids: list[int] | None = None
    bond_prefer_frontline_atk: bool | None = None
    bond_include_4star: bool | None = None
    bond_base_points: int | None = None
    post_sync_action: PostSyncAction | None = None


class BondCePreviewRequest(BaseModel):
    plan_id: str = Field(min_length=1)
    bond_ce_slots: list[int] = Field(default_factory=list)
    bond_grand_reward_slots: list[int] = Field(default_factory=list)
    bond_full_slots: list[int] = Field(default_factory=list)
    bond_atk_priority_slots: list[int] = Field(default_factory=list)
    bond_excluded_ce_ids: list[int] = Field(default_factory=list)
    bond_prefer_frontline_atk: bool = True
    bond_include_4star: bool = True
    bond_base_points: int | None = Field(default=None, ge=0, le=50000)
    max_cost: int | None = Field(default=None, ge=20, le=200)


class ApplyUpdateRequest(BaseModel):
    download_url: str = Field(min_length=1)
    latest_version: str = Field(min_length=1)


class ChaldeaOpenRequest(BaseModel):
    site: ChaldeaSite | None = None
    share_url: str | None = None
    plan_id: str | None = None


class ChaldeaPreloadRequest(BaseModel):
    site: ChaldeaSite | None = None
    share_url: str | None = None
    plan_id: str | None = None


class ChaldeaSwitchSiteRequest(BaseModel):
    site: ChaldeaSite
    share_url: str | None = None
    plan_id: str | None = None


class ChaldeaDismissShareRequest(BaseModel):
    capture_id: str | None = None


class ExportDebugLogRequest(BaseModel):
    plan_id: str | None = None


def create_app(
    base_settings: AppSettings | None = None,
    *,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    ctx = AppContext(base_settings)

    app = FastAPI(
        title="LaplacePilot API",
        version=__version__,
        description="Backend API for LaplacePilot modern FGO automation framework",
    )
    app.state.ctx = ctx

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Serve locally cached Atlas Academy image assets cleanly
    assets_dir = ctx.base_settings.assets_cache_dir
    assets_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/api/assets", StaticFiles(directory=str(assets_dir)), name="atlas_assets")

    # ------------------------------------------------------------------
    # Health & Settings
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "server": ctx.current_persisted_settings().server,
        }

    @app.get("/api/settings", response_model=PersistedSettings)
    async def get_settings() -> PersistedSettings:
        return ctx.current_persisted_settings()

    @app.put("/api/settings", response_model=PersistedSettings)
    async def update_settings(payload: PersistedSettings) -> PersistedSettings:
        saved = ctx.settings_store.save(payload)
        if not saved.preload_chaldea_browser:
            await asyncio.to_thread(ctx.chaldea_browser.release_hidden_preload)
        return saved

    # ------------------------------------------------------------------
    # Chaldea Laplace Import & BattlePlan CRUD
    # ------------------------------------------------------------------

    @app.post("/api/laplace/import", response_model=ImportShareResponse)
    async def import_share(req: ImportShareRequest) -> ImportShareResponse:
        runtime_cfg = ctx.runtime_settings()
        target_server: ServerRegion = req.server or runtime_cfg.server
        try:
            plan, sync = await import_laplace_share(
                req.share_input,
                settings=runtime_cfg,
                server=target_server,
                download_assets=req.download_assets,
                force_refresh=req.force_refresh,
            )
        except LaplaceDecodeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.auto_save:
            plan = ctx.plan_store.save(plan)

        web_plan = ctx.rewrite_plan_assets_for_web(plan)
        return ImportShareResponse(
            plan=web_plan,
            sync={
                "server": sync.server,
                "servants_synced": sync.servants_synced,
                "equips_synced": sync.equips_synced,
                "mc_synced": sync.mc_synced,
                "quest_synced": list(sync.quest_synced) if sync.quest_synced else None,
                "assets_downloaded": sync.assets_downloaded,
                "assets_from_cache": sync.assets_from_cache,
                "errors": sync.errors,
            },
        )

    @app.get("/api/plans", response_model=list[PlanSummary])
    async def list_plans() -> list[PlanSummary]:
        summaries = ctx.plan_store.list_summaries()
        for item in summaries:
            item.servant_faces = [ctx.to_asset_url(p) for p in item.servant_faces]
        return summaries

    @app.get("/api/plans/{plan_id}", response_model=BattlePlan)
    async def get_plan(plan_id: str) -> BattlePlan:
        plan = ctx.plan_store.get(plan_id)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found")
        return ctx.rewrite_plan_assets_for_web(plan)

    @app.put("/api/plans/{plan_id}", response_model=BattlePlan)
    async def save_plan(plan_id: str, plan: BattlePlan) -> BattlePlan:
        plan.plan_id = plan_id
        saved = ctx.plan_store.save(plan)
        return ctx.rewrite_plan_assets_for_web(saved)

    @app.post("/api/plans/{plan_id}/support", response_model=BattlePlan)
    async def set_plan_support(plan_id: str, req: SetSupportRequest) -> BattlePlan:
        plan = ctx.plan_store.get(plan_id)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found")

        for m in plan.team:
            m.is_support = req.slot is not None and m.slot == req.slot
            m.support_type = "friend" if m.is_support else "none"

        plan = recompute_assist_and_team_check(
            plan,
            mode_override=req.mode,
            inferred_from_share=False,
            preserve_policies=True,
        )

        saved = ctx.plan_store.save(plan)
        return ctx.rewrite_plan_assets_for_web(saved)

    @app.delete("/api/plans/{plan_id}")
    async def delete_plan(plan_id: str) -> dict[str, bool]:
        deleted = ctx.plan_store.delete(plan_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found")
        return {"deleted": True}

    # ------------------------------------------------------------------
    # Atlas Cache Management
    # ------------------------------------------------------------------

    @app.get("/api/cache/entities")
    async def list_cache_entities() -> list[dict[str, Any]]:
        atlas = ctx.atlas_service()
        rows = atlas.cache.list_cached_entities()
        enriched: list[dict[str, Any]] = []
        for row in rows:
            etype = row["entity_type"]
            eid = row["entity_id"]
            thumb: str | None = None
            if etype == "servant":
                faces = atlas.cache.list_entity_assets("servant", eid, "faces")
                p = faces.get("asc_4") or faces.get("asc_1") or next(iter(faces.values()), None)
                thumb = ctx.to_asset_url(str(p)) if p else None
            elif etype == "equip":
                faces = atlas.cache.list_entity_assets("equip", eid, "equip_face")
                p = next(iter(faces.values()), None)
                thumb = ctx.to_asset_url(str(p)) if p else None
            elif etype == "mc":
                figs = atlas.cache.list_entity_assets("mc", eid, "figure")
                p = figs.get("male") or next(iter(figs.values()), None)
                thumb = ctx.to_asset_url(str(p)) if p else None
            enriched.append({**row, "thumbnail": thumb})
        return enriched

    @app.post("/api/cache/alias")
    async def set_entity_alias(req: AliasUpdateRequest) -> dict[str, Any]:
        atlas = ctx.atlas_service()
        atlas.cache.set_alias(req.entity_type, req.entity_id, req.alias_name.strip())
        return {"ok": True}

    @app.delete("/api/cache/{entity_type}/{entity_id}")
    async def delete_cache_entity(entity_type: str, entity_id: int) -> dict[str, bool]:
        atlas = ctx.atlas_service()
        atlas.cache.delete_entity_cache(entity_type, entity_id)
        return {"deleted": True}

    # ------------------------------------------------------------------
    # ADB / DroidCast Device & Live Vision Debug Endpoints (M3)
    # ------------------------------------------------------------------

    @app.get("/api/devices/status")
    async def device_status() -> dict[str, Any]:
        saved = ctx.current_persisted_settings()
        adb_resolved: str | None = None
        adb_error: str | None = None
        try:
            adb_resolved = resolve_adb_path(saved.adb_path)
        except AdbError as exc:
            adb_error = str(exc)
        return {
            **asdict(ctx.device_stats()),
            "adb_path": adb_resolved,
            "adb_error": adb_error,
        }

    @app.post("/api/devices/scan")
    async def scan_devices(req: DeviceScanRequest | None = None) -> dict[str, Any]:
        saved = ctx.current_persisted_settings()
        probe = True if req is None else req.probe_emulators
        try:
            adb = AdbClient(saved.adb_path)
            devices = adb.probe_common_emulators() if probe else adb.list_devices()
        except AdbError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "adb_path": adb.adb_path,
            "devices": [asdict(d) for d in devices],
        }

    @app.post("/api/devices/connect")
    async def connect_device(req: DeviceConnectRequest) -> dict[str, Any]:
        saved = ctx.current_persisted_settings()
        target_server: ServerRegion = req.server or saved.server
        if ctx.device is not None:
            ctx.device.disconnect()
            ctx.device = None

        try:
            driver = AdbDeviceDriver(
                req.serial.strip(),
                server=target_server,
                adb_path=saved.adb_path,
                prefer_droidcast=req.prefer_droidcast,
            )
            stats = driver.connect()
        except AdbError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ctx.device = driver
        saved.last_device_serial = req.serial.strip()
        saved.server = target_server
        ctx.settings_store.save(saved)
        ctx.debug_logs.record(
            "INFO",
            "api.device",
            f"已连接设备 ({target_server}, {stats.capture_backend}, {stats.width}x{stats.height})",
            detail={
                "model": stats.model,
                "server": target_server,
                "capture_backend": stats.capture_backend,
                "width": stats.width,
                "height": stats.height,
            },
        )
        return {**asdict(stats), "adb_path": driver.adb.adb_path}

    @app.post("/api/devices/disconnect")
    async def disconnect_device() -> dict[str, Any]:
        if ctx.device is not None:
            ctx.device.disconnect()
            ctx.device = None
        return asdict(ctx.device_stats())

    def _frontline_context_for_plan(
        plan_id: str | None,
    ) -> tuple[list[int | None] | None, int | None]:
        if not plan_id:
            return None, None
        plan = ctx.plan_store.get(plan_id)
        if plan is None:
            return None, None
        ids: list[int | None] = [None, None, None]
        sup_slot: int | None = None
        for m in plan.team:
            if 0 <= m.slot < 3:
                ids[m.slot] = m.svt_id
                if m.is_support:
                    sup_slot = m.slot
        return ids, sup_slot

    @app.get("/api/devices/screenshot")
    async def device_screenshot(
        overlay: bool = False,
        plan_id: str | None = None,
    ) -> Response:
        if ctx.device is None or not ctx.device.stats().connected:
            raise HTTPException(status_code=400, detail="当前未连接任何 ADB 设备")

        def _render_preview() -> bytes:
            dev = ctx.device
            if dev is None or not dev.stats().connected:
                raise RuntimeError("当前未连接任何 ADB 设备")
            runner = ctx.runner
            runner_active = runner is not None and runner.is_running()
            builder = ctx.team_builder
            builder_active = builder is not None and builder.is_running()
            if runner_active or builder_active:
                frame = dev.last_frame()
                if frame is None:
                    frame = dev.capture()
                if overlay:
                    boxes = (
                        runner.last_preview_boxes()
                        if runner_active and runner is not None
                        else (builder.last_preview_boxes() if builder is not None else [])
                    )
                    if boxes:
                        frame = render_overlay(frame, boxes)
            else:
                frame = dev.capture()
                if overlay:
                    vision = ctx.build_vision()
                    front_ids, sup_slot = _frontline_context_for_plan(plan_id)
                    analysis = vision.analyze_frame(
                        frame,
                        frontline_svt_ids=front_ids,
                        support_slot=sup_slot,
                    )
                    frame = render_overlay(frame, analysis.boxes)
            return encode_jpeg(frame, quality=80, max_width=1280)

        try:
            jpeg = await asyncio.to_thread(_render_preview)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"截屏失败: {exc}") from exc
        return Response(content=jpeg, media_type="image/jpeg")

    @app.post("/api/devices/analyze")
    async def analyze_device_screen(req: DeviceAnalyzeRequest | None = None) -> dict[str, Any]:
        if ctx.device is None or not ctx.device.stats().connected:
            raise HTTPException(status_code=400, detail="当前未连接任何 ADB 设备")
        plan_id = req.plan_id if req else None

        def _run_analyze() -> dict[str, Any]:
            dev = ctx.device
            if dev is None or not dev.stats().connected:
                raise RuntimeError("当前未连接任何 ADB 设备")
            frame = dev.capture()
            vision = ctx.build_vision()
            front_ids, sup_slot = _frontline_context_for_plan(plan_id)
            analysis = vision.analyze_frame(
                frame,
                frontline_svt_ids=front_ids,
                support_slot=sup_slot,
            )
            stats = dev.stats()
            return {
                "stats": asdict(stats),
                "analysis": analysis.to_dict(),
            }

        try:
            return await asyncio.to_thread(_run_analyze)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"画面识别失败: {exc}") from exc

    # ------------------------------------------------------------------
    # BattleEngine Start / Stop / Status & Live WebSocket Broadcast (M4)
    # ------------------------------------------------------------------

    @app.get("/api/engine/status")
    async def get_engine_status() -> dict[str, Any]:
        return ctx.engine_status().to_dict()

    @app.post("/api/engine/start")
    async def start_engine(req: StartEngineRequest) -> dict[str, Any]:
        plan = ctx.plan_store.get(req.plan_id)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"未找到剧本 '{req.plan_id}'")
        plan, swapped_from = normalize_grand_duel_support_slot(plan)
        if swapped_from is not None:
            plan = ctx.plan_store.save(plan)
        ctx.monitor_hub.bind_loop(asyncio.get_running_loop())
        run_cfg = RunConfig(
            target_runs=req.target_runs,
            apple_priority=req.apple_priority,
            allow_other_apple=req.allow_other_apple,
            clear_ap_after_target=req.clear_ap_after_target,
            stop_on_full_bond=req.stop_on_full_bond,
            on_card_miss=req.on_card_miss,
        )
        try:
            status = ctx.start_battle(plan, run_cfg)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return status.to_dict()

    @app.post("/api/engine/stop")
    async def stop_engine() -> dict[str, Any]:
        return ctx.stop_battle().to_dict()

    @app.get("/api/engine/team-sync/status")
    async def get_team_sync_status() -> dict[str, Any]:
        return ctx.team_sync_status().to_dict()

    @app.post("/api/engine/team-sync/start")
    async def start_team_sync(req: StartTeamSyncRequest) -> dict[str, Any]:
        plan = ctx.plan_store.get(req.plan_id)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"未找到剧本 '{req.plan_id}'")

        plan, swapped_from = normalize_grand_duel_support_slot(plan)
        swap_map = {0: swapped_from, swapped_from: 0} if swapped_from is not None else {}

        def _remap_req_slots(vals: list[int] | None) -> list[int] | None:
            if vals is None or not swap_map:
                return vals
            return [swap_map.get(s, s) for s in vals]

        req_bond_slots = _remap_req_slots(req.bond_ce_slots)
        req_bond_grand_reward_slots = _remap_req_slots(req.bond_grand_reward_slots)
        req_bond_full_slots = _remap_req_slots(req.bond_full_slots)
        req_bond_atk_prio_slots = _remap_req_slots(req.bond_atk_priority_slots)

        # Merge request overrides onto the plan's persisted auto_team config and save back locally
        stored_cfg = plan.auto_team
        eff_support_policy: SupportPolicy = (
            req.support_policy if req.support_policy is not None else stored_cfg.support_policy
        )
        eff_sync_ce = req.sync_ce if req.sync_ce is not None else stored_cfg.sync_ce
        eff_respect_toggle = (
            req.respect_member_ce_toggle
            if req.respect_member_ce_toggle is not None
            else stored_cfg.respect_member_ce_toggle
        )
        eff_require_mlb = (
            req.require_mlb_ce if req.require_mlb_ce is not None else stored_cfg.require_mlb_ce
        )
        eff_sync_mc = (
            req.sync_mystic_code
            if req.sync_mystic_code is not None
            else stored_cfg.sync_mystic_code
        )
        eff_keep_empty = (
            req.keep_empty_slot_servants
            if req.keep_empty_slot_servants is not None
            else stored_cfg.keep_empty_slot_servants
        )
        eff_auto_bond_ce = (
            req.auto_bond_ce if req.auto_bond_ce is not None else stored_cfg.auto_bond_ce
        )
        eff_bond_slots = sorted(
            {
                s
                for s in (
                    req_bond_slots if req_bond_slots is not None else stored_cfg.bond_ce_slots
                )
                if 0 <= s < 6
            }
        )
        eff_bond_grand_reward_slots = sorted(
            {
                s
                for s in (
                    req_bond_grand_reward_slots
                    if req_bond_grand_reward_slots is not None
                    else stored_cfg.bond_grand_reward_slots
                )
                if 0 <= s < 6
            }
        )
        eff_bond_full = sorted(
            {
                s
                for s in (
                    req_bond_full_slots
                    if req_bond_full_slots is not None
                    else stored_cfg.bond_full_slots
                )
                if 0 <= s < 6
            }
        )
        eff_bond_atk_prio = sorted(
            {
                s
                for s in (
                    req_bond_atk_prio_slots
                    if req_bond_atk_prio_slots is not None
                    else stored_cfg.bond_atk_priority_slots
                )
                if 0 <= s < 6
            }
        )
        eff_bond_excluded_ce_ids = sorted(
            {
                int(cid)
                for cid in (
                    req.bond_excluded_ce_ids
                    if req.bond_excluded_ce_ids is not None
                    else stored_cfg.bond_excluded_ce_ids
                )
                if int(cid) > 0
            }
        )
        eff_bond_frontline_atk = (
            req.bond_prefer_frontline_atk
            if req.bond_prefer_frontline_atk is not None
            else stored_cfg.bond_prefer_frontline_atk
        )
        eff_bond_include_4star = (
            req.bond_include_4star
            if req.bond_include_4star is not None
            else stored_cfg.bond_include_4star
        )
        eff_bond_base = (
            req.bond_base_points
            if req.bond_base_points is not None
            else stored_cfg.bond_base_points
        )
        eff_post_sync_action: PostSyncAction = (
            req.post_sync_action
            if req.post_sync_action is not None
            else stored_cfg.post_sync_action
        )

        # If user switched this plan to self_replace ("取消助战"), clear is_support on the plan so
        # subsequent farming pre-battle checks stay consistent with the synced self-party formation.
        if eff_support_policy == "self_replace" and any(m.is_support for m in plan.team):
            for m in plan.team:
                m.is_support = False
                m.support_type = "none"
            plan = recompute_assist_and_team_check(
                plan,
                inferred_from_share=False,
                preserve_policies=True,
            )

        # Keep pre-battle CE check consistent for non-grand slots explicitly slated for bond CE replacement
        if eff_auto_bond_ce and eff_bond_slots:
            bond_slot_set = set(eff_bond_slots)
            for m in plan.team:
                if not m.is_support and not m.is_grand and m.slot in bond_slot_set and m.check_ce:
                    m.check_ce = False

        plan.auto_team = plan.auto_team.model_copy(
            update={
                "support_policy": eff_support_policy,
                "sync_ce": eff_sync_ce,
                "respect_member_ce_toggle": eff_respect_toggle,
                "require_mlb_ce": eff_require_mlb,
                "sync_mystic_code": eff_sync_mc,
                "keep_empty_slot_servants": eff_keep_empty,
                "auto_bond_ce": eff_auto_bond_ce,
                "bond_ce_slots": eff_bond_slots,
                "bond_grand_reward_slots": eff_bond_grand_reward_slots,
                "bond_full_slots": eff_bond_full,
                "bond_atk_priority_slots": eff_bond_atk_prio,
                "bond_excluded_ce_ids": eff_bond_excluded_ce_ids,
                "bond_prefer_frontline_atk": eff_bond_frontline_atk,
                "bond_include_4star": eff_bond_include_4star,
                "bond_base_points": eff_bond_base,
                "post_sync_action": eff_post_sync_action,
            }
        )
        plan = ctx.plan_store.save(plan)

        # Ensure permanent bond CE catalog, equip_face templates & servant directory are cached
        if eff_auto_bond_ce and (eff_bond_slots or eff_bond_grand_reward_slots):
            atlas_svc = ctx.atlas_service()
            try:
                await asyncio.gather(
                    atlas_svc.sync_bond_ce_catalog(
                        server=plan.server,
                        include_4star=eff_bond_include_4star,
                        download_assets=True,
                    ),
                    atlas_svc.sync_servant_directory(server=plan.server),
                )
            except Exception as exc:  # noqa: BLE001
                ctx.debug_logs.record(
                    "WARNING",
                    "api.team_sync",
                    f"同步羁绊礼装或从者目录失败，将使用本地缓存/内置目录：{exc}",
                )

        ctx.monitor_hub.bind_loop(asyncio.get_running_loop())
        sync_cfg = TeamSyncConfig(
            support_policy=eff_support_policy,
            sync_ce=eff_sync_ce,
            respect_member_ce_toggle=eff_respect_toggle,
            require_mlb_ce=eff_require_mlb,
            sync_mystic_code=eff_sync_mc,
            keep_empty_slot_servants=eff_keep_empty,
            use_box_filter=req.use_box_filter,
            auto_bond_ce=eff_auto_bond_ce,
            bond_ce_slots=eff_bond_slots,
            bond_grand_reward_slots=eff_bond_grand_reward_slots,
            bond_full_slots=eff_bond_full,
            bond_atk_priority_slots=eff_bond_atk_prio,
            bond_excluded_ce_ids=eff_bond_excluded_ce_ids,
            bond_prefer_frontline_atk=eff_bond_frontline_atk,
            bond_include_4star=eff_bond_include_4star,
            bond_base_points=eff_bond_base,
            post_sync_action=eff_post_sync_action,
        )
        auto_battle_run_cfg: RunConfig | None = None
        if eff_post_sync_action == "start_battle":
            cur_settings = ctx.current_persisted_settings()
            auto_battle_run_cfg = RunConfig(
                target_runs=cur_settings.target_runs,
                apple_priority=list(cur_settings.apple_priority),
                allow_other_apple=cur_settings.allow_other_apple,
                clear_ap_after_target=cur_settings.clear_ap_after_target,
                stop_on_full_bond=cur_settings.stop_on_full_bond,
                on_card_miss=cur_settings.on_card_miss,
            )
        try:
            status = ctx.start_team_sync(
                plan,
                sync_cfg,
                auto_battle_run_cfg=auto_battle_run_cfg,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return status.to_dict()

    @app.post("/api/engine/bond-ce/preview")
    async def preview_bond_ce_optimization(req: BondCePreviewRequest) -> dict[str, Any]:
        plan = ctx.plan_store.get(req.plan_id)
        if plan is None:
            raise HTTPException(status_code=404, detail=f"未找到剧本 '{req.plan_id}'")

        atlas = ctx.atlas_service()
        cache_root = atlas.settings.cache_db_path.parent
        catalog = load_bond_ce_catalog(cache_root, plan.server)
        directory = load_servant_directory(cache_root, plan.server)
        support_slot = next((m.slot for m in plan.team if m.is_support), None)
        if support_slot is None and plan.auto_team.support_policy == "keep":
            support_slot = plan.assist.slot
        # In self_replace mode, FGO still reserves 1 game SUPPORT slot in an empty slot (usually the
        # last empty slot), so exclude 1 empty slot from generic bond-farming count if none marked.
        preview_sup_slot = support_slot
        if preview_sup_slot is None:
            occupied_plan_slots = {m.slot for m in plan.team if 0 <= m.slot < 6}
            empty_plan_slots = [s for s in range(6) if s not in occupied_plan_slots]
            if empty_plan_slots:
                preview_sup_slot = empty_plan_slots[-1]

        servants = build_servant_profiles(
            plan,
            atlas.cache,
            full_bond_slots=set(req.bond_full_slots),
            support_slot=preview_sup_slot,
            directory=directory,
            include_uninspected_empty_slots=plan.auto_team.keep_empty_slot_servants,
        )
        grand_slot_set = {m.slot for m in plan.team if m.is_grand and not m.is_support}
        replaced_set = {
            s for s in req.bond_ce_slots if 0 <= s < 6 and s != support_slot
        }
        grand_reward_set = {
            s
            for s in req.bond_grand_reward_slots
            if 0 <= s < 6 and s != support_slot and s in grand_slot_set
        }
        excluded_ce_ids: list[int] = []
        for m in plan.team:
            if m.is_support:
                continue
            if m.slot not in replaced_set and m.ce_id is not None:
                excluded_ce_ids.append(m.ce_id)
            if m.is_grand:
                if m.bond_ce_id is not None:
                    excluded_ce_ids.append(m.bond_ce_id)
                if m.slot not in grand_reward_set and m.reward_ce_id is not None:
                    excluded_ce_ids.append(m.reward_ce_id)

        base_bond = resolve_plan_base_bond(
            plan,
            atlas.cache,
            override=req.bond_base_points,
        )

        available_budget: int | None = None
        if req.max_cost is not None:
            fixed_cost = estimate_plan_fixed_cost(
                plan,
                atlas.cache,
                replaced_slots=replaced_set,
                support_slot=support_slot,
            )
            available_budget = req.max_cost - fixed_cost

        owned_pool = build_preview_owned_pool(catalog, include_4star=req.bond_include_4star)
        result = optimize_bond_ces(
            servants,
            sorted(replaced_set),
            owned_pool,
            catalog,
            grand_reward_slots=sorted(grand_reward_set),
            excluded_ce_ids=excluded_ce_ids,
            blacklisted_ce_ids=req.bond_excluded_ce_ids,
            available_cost_budget=available_budget,
            base_bond=base_bond,
            atk_priority_slots=req.bond_atk_priority_slots,
            prefer_frontline_atk=req.bond_prefer_frontline_atk,
            include_4star=req.bond_include_4star,
        )
        payload = result.to_dict()
        # Attach cached equipFace URLs where already present on disk
        for item in payload["assignments"]:
            faces = atlas.cache.list_entity_assets("equip", int(item["ce_id"]), "equip_face")
            face_path = next(iter(faces.values()), None)
            item["ce_asset"] = ctx.to_asset_url(str(face_path)) if face_path else None
        payload["excluded_ces"] = [
            {
                "ce_id": int(cid),
                "ce_name": catalog[int(cid)].display_name if int(cid) in catalog else f"#{cid}",
            }
            for cid in sorted({int(c) for c in req.bond_excluded_ce_ids if int(c) > 0})
        ]
        payload["quest_bond"] = plan.quest.bond if plan.quest else None
        return payload

    @app.post("/api/engine/team-sync/stop")
    async def stop_team_sync() -> dict[str, Any]:
        return ctx.stop_team_sync().to_dict()

    @app.get("/api/logs/summary")
    async def get_logs_summary() -> dict[str, Any]:
        return {"entry_count": ctx.debug_logs.count()}

    @app.post("/api/logs/export")
    async def export_debug_logs_post(
        req: ExportDebugLogRequest | None = None,
    ) -> dict[str, Any]:
        plan_id = req.plan_id if req is not None else None
        filename, saved_path, content, entry_count = ctx.export_debug_log(plan_id)
        return {
            "filename": filename,
            "saved_rel_path": f"data/logs/{filename}" if saved_path is not None else None,
            "entry_count": entry_count,
            "content": content,
        }

    @app.get("/api/logs/export")
    async def export_debug_logs_download(plan_id: str | None = None) -> Response:
        filename, _, content, _ = ctx.export_debug_log(plan_id)
        return Response(
            content=content.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
            },
        )

    @app.websocket("/ws/monitor")
    async def monitor_ws(ws: WebSocket) -> None:
        await ws.accept()
        ctx.monitor_hub.bind_loop(asyncio.get_running_loop())
        ctx.monitor_hub.add(ws)
        await ws.send_json(
            {
                "type": "status",
                "message": "实时监控通道已连接",
                "status": ctx.engine_status().to_dict(),
                "team_sync_status": ctx.team_sync_status().to_dict(),
            }
        )
        try:
            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            ctx.monitor_hub.remove(ws)
            return

    # ------------------------------------------------------------------
    # Auto-Updater (GitHub Releases)
    # ------------------------------------------------------------------

    @app.get("/api/updater/check")
    async def updater_check() -> dict[str, Any]:
        rt = ctx.runtime_settings()
        try:
            res = await check_github_update(
                rt.github_repo,
                current_version=__version__,
                proxy=rt.proxy,
            )
            ctx.updater.set_last_check(res)
            return res.to_dict()
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=502, detail="检查更新失败：连接 GitHub 超时，请检查网络或代理"
            ) from exc
        except httpx.ProxyError as exc:
            raise HTTPException(
                status_code=502, detail="检查更新失败：代理连接失败，请检查代理配置"
            ) from exc
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=502, detail="检查更新失败：无法连接 GitHub，请检查网络或代理"
            ) from exc
        except Exception as exc:
            reason = str(exc).strip() or exc.__class__.__name__
            raise HTTPException(status_code=502, detail=f"检查更新失败：{reason}") from exc

    @app.get("/api/updater/status")
    async def updater_status() -> dict[str, Any]:
        last = ctx.updater.last_check()
        return {
            "check": last.to_dict() if last is not None else None,
            "progress": ctx.updater.progress().to_dict(),
        }

    @app.post("/api/updater/download")
    async def updater_download(req: ApplyUpdateRequest) -> dict[str, Any]:
        rt = ctx.runtime_settings()
        try:
            prog = ctx.updater.start_download(
                req.download_url,
                req.latest_version,
                proxy=rt.proxy,
            )
            return prog.to_dict()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/updater/apply")
    async def updater_apply(req: ApplyUpdateRequest) -> dict[str, Any]:
        if (ctx.runner is not None and ctx.runner.is_running()) or ctx.is_team_sync_running():
            raise HTTPException(
                status_code=400, detail="请先停止正在运行的刷本或自动配队任务后再执行更新"
            )
        rt = ctx.runtime_settings()
        try:
            prog = ctx.updater.start_apply(
                req.download_url,
                req.latest_version,
                proxy=rt.proxy,
            )
            return prog.to_dict()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/updater/progress")
    async def updater_progress() -> dict[str, Any]:
        return ctx.updater.progress().to_dict()

    # ------------------------------------------------------------------
    # Embedded Chaldea Web Simulator Subwindow & Share Link Capture
    # ------------------------------------------------------------------

    @app.get("/api/chaldea/status")
    async def chaldea_status() -> dict[str, Any]:
        return ctx.chaldea_browser.status()

    @app.get("/api/chaldea/detect-site")
    async def chaldea_detect_site(force: bool = False) -> dict[str, Any]:
        if force or ctx.chaldea_browser.ip_region() is None:
            rt = ctx.runtime_settings()
            region = await detect_default_chaldea_site(proxy=rt.proxy)
            ctx.chaldea_browser.set_ip_region(region)
            if not ctx.chaldea_browser.status()["is_open"]:
                ctx.chaldea_browser.switch_site(region.default_site)
        return ctx.chaldea_browser.status()

    def _resolve_requested_chaldea_share_url(
        req: ChaldeaOpenRequest | ChaldeaPreloadRequest | ChaldeaSwitchSiteRequest | None,
    ) -> tuple[bool, str | None]:
        """Return (explicitly_provided, resolved_share_url) for Chaldea open/preload/switch."""
        if req is None:
            return False, None
        fields_set = req.model_fields_set
        has_explicit = "share_url" in fields_set or "plan_id" in fields_set
        if not has_explicit:
            return False, None
        if req.share_url:
            return True, req.share_url
        if req.plan_id:
            plan = ctx.plan_store.get(req.plan_id)
            if plan is not None and plan.source_url:
                return True, plan.source_url
        return True, None

    @app.post("/api/chaldea/preload")
    async def chaldea_preload(req: ChaldeaPreloadRequest | None = None) -> dict[str, Any]:
        if not ctx.current_persisted_settings().preload_chaldea_browser:
            return ctx.chaldea_browser.status()

        requested_site = req.site if req is not None else None
        if requested_site is None and ctx.chaldea_browser.ip_region() is None:
            rt = ctx.runtime_settings()
            region = await detect_default_chaldea_site(proxy=rt.proxy)
            ctx.chaldea_browser.set_ip_region(region)
            requested_site = region.default_site

        has_share, share_url = _resolve_requested_chaldea_share_url(req)
        if ctx.is_farming_running():
            if has_share:
                return ctx.chaldea_browser.defer_preload(
                    site=requested_site,
                    share_url=share_url,
                )
            return ctx.chaldea_browser.defer_preload(site=requested_site)

        try:
            if has_share:
                return await asyncio.to_thread(
                    ctx.chaldea_browser.preload_window,
                    site=requested_site,
                    share_url=share_url,
                )
            return await asyncio.to_thread(
                ctx.chaldea_browser.preload_window,
                site=requested_site,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"后台预载 Chaldea 失败：{exc}") from exc

    @app.post("/api/chaldea/open")
    async def chaldea_open(req: ChaldeaOpenRequest | None = None) -> dict[str, Any]:
        ctx.monitor_hub.bind_loop(asyncio.get_running_loop())
        requested_site = req.site if req is not None else None
        if requested_site is None and ctx.chaldea_browser.ip_region() is None:
            rt = ctx.runtime_settings()
            region = await detect_default_chaldea_site(proxy=rt.proxy)
            ctx.chaldea_browser.set_ip_region(region)
            requested_site = region.default_site
        has_share, share_url = _resolve_requested_chaldea_share_url(req)
        try:
            if has_share:
                return ctx.chaldea_browser.open_window(
                    site=requested_site,
                    share_url=share_url,
                )
            return ctx.chaldea_browser.open_window(site=requested_site)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"打开 Chaldea 模拟器失败：{exc}") from exc

    @app.post("/api/chaldea/switch-site")
    async def chaldea_switch_site(req: ChaldeaSwitchSiteRequest) -> dict[str, Any]:
        ctx.monitor_hub.bind_loop(asyncio.get_running_loop())
        has_share, share_url = _resolve_requested_chaldea_share_url(req)
        try:
            if has_share:
                status = ctx.chaldea_browser.switch_site(req.site, share_url=share_url)
            else:
                status = ctx.chaldea_browser.switch_site(req.site)
            if (
                not status["is_open"]
                and status["mode"] == "webview"
                and status.get("preloaded_url") is not None
                and ctx.current_persisted_settings().preload_chaldea_browser
            ):
                if ctx.is_farming_running():
                    status = (
                        ctx.chaldea_browser.defer_preload(site=req.site, share_url=share_url)
                        if has_share
                        else ctx.chaldea_browser.defer_preload(site=req.site)
                    )
                else:
                    status = await asyncio.to_thread(
                        ctx.chaldea_browser.preload_window,
                        site=req.site,
                        **({"share_url": share_url} if has_share else {}),
                    )
            return status
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"切换 Chaldea 节点失败：{exc}") from exc

    @app.post("/api/chaldea/close")
    async def chaldea_close() -> dict[str, Any]:
        return ctx.chaldea_browser.close_window()

    @app.post("/api/chaldea/dismiss-share")
    async def chaldea_dismiss_share(req: ChaldeaDismissShareRequest | None = None) -> dict[str, Any]:
        capture_id = req.capture_id if req is not None else None
        return ctx.chaldea_browser.dismiss_pending_share(capture_id)

    # ------------------------------------------------------------------
    # Built React Frontend Static Hosting (Production Desktop Mode)
    # ------------------------------------------------------------------

    dist_dir = frontend_dist_dir or (PROJECT_ROOT / "frontend" / "dist")
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_sub = dist_dir / "assets"
        if assets_sub.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_sub)), name="frontend_assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> FileResponse:
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
