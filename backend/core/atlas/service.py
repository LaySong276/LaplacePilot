"""High-level on-demand Atlas Academy sync service and Laplace metadata provider."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.config import AppSettings, ServerRegion
from backend.core.atlas.analyzer import (
    AssetDownloadSpec,
    analyze_skill_functions,
    extract_equip_assets,
    extract_mc_assets,
    extract_quest_summary,
    extract_servant_assets,
    select_servant_skill_json,
)
from backend.core.atlas.cache import AtlasCacheStore, CachedEntity
from backend.core.atlas.client import AtlasAPIError, AtlasClient, AtlasNotFoundError
from backend.core.laplace.compiler import EntityDisplayHint, LaplaceCompiler, SkillMetaHint
from backend.core.laplace.decoder import resolve_laplace_share_async
from backend.core.laplace.models import BattlePlan, LaplaceShareData


@dataclass(slots=True)
class AtlasSyncResult:
    """Summary of on-demand metadata & asset synchronization for a BattlePlan."""

    server: ServerRegion
    servants_synced: list[int] = field(default_factory=list)
    equips_synced: list[int] = field(default_factory=list)
    mc_synced: int | None = None
    quest_synced: tuple[int, int] | None = None
    assets_downloaded: int = 0
    assets_from_cache: int = 0
    errors: list[str] = field(default_factory=list)


class AtlasMetadataProvider:
    """Synchronous metadata view over cached Atlas entities, implementing SkillMetadataProvider."""

    def __init__(
        self,
        cache: AtlasCacheStore,
        *,
        primary_region: ServerRegion = "JP",
    ) -> None:
        self.cache = cache
        self.primary_region = primary_region
        self._meta_cache: dict[tuple[str, int], tuple[CachedEntity, dict[str, Any]]] = {}

    def _load(self, entity_type: str, entity_id: int) -> tuple[CachedEntity, dict[str, Any]] | None:
        key = (entity_type, entity_id)
        if key in self._meta_cache:
            return self._meta_cache[key]

        regions: list[ServerRegion] = (
            ["CN", "JP"] if self.primary_region == "CN" else ["JP", "CN"]
        )
        for reg in regions:
            ent = self.cache.get_entity(entity_type, entity_id, reg)
            if ent is not None:
                pair = (ent, ent.load_meta())
                self._meta_cache[key] = pair
                return pair
        return None

    def _resolve_cn_name(self, entity_type: str, entity_id: int, ent: CachedEntity) -> str | None:
        alias = self.cache.get_alias(entity_type, entity_id)
        if alias:
            return alias
        if ent.name_cn:
            return ent.name_cn
        if ent.region == "CN":
            return ent.name
        cn_ent = self.cache.get_entity(entity_type, entity_id, "CN")
        if cn_ent and cn_ent.name:
            return cn_ent.name
        return None

    def get_servant_display(self, svt_id: int) -> EntityDisplayHint | None:
        loaded = self._load("servant", svt_id)
        if loaded is None:
            return None
        ent, meta = loaded
        faces = self.cache.list_entity_assets("servant", svt_id, "faces")
        face_path = (
            faces.get("asc_4")
            or faces.get("asc_3")
            or faces.get("asc_1")
            or next(iter(faces.values()), None)
        )
        return EntityDisplayHint(
            name=meta.get("name"),
            name_cn=self._resolve_cn_name("servant", svt_id, ent),
            class_name=meta.get("className"),
            icon_or_face=str(face_path) if face_path else None,
        )

    def get_equip_display(self, ce_id: int) -> EntityDisplayHint | None:
        loaded = self._load("equip", ce_id)
        if loaded is None:
            return None
        ent, meta = loaded
        faces = self.cache.list_entity_assets("equip", ce_id, "equip_face")
        face_path = next(iter(faces.values()), None)
        return EntityDisplayHint(
            name=meta.get("name"),
            name_cn=self._resolve_cn_name("equip", ce_id, ent),
            icon_or_face=str(face_path) if face_path else None,
        )

    def get_mc_display(self, mc_id: int) -> EntityDisplayHint | None:
        loaded = self._load("mc", mc_id)
        if loaded is None:
            return None
        ent, meta = loaded
        figures = self.cache.list_entity_assets("mc", mc_id, "figure")
        items = self.cache.list_entity_assets("mc", mc_id, "item")
        skills = self.cache.list_entity_assets("mc", mc_id, "skills")
        fig = figures.get("male") or figures.get("female") or next(iter(items.values()), None)
        skill_icons = [
            str(skills[f"skill_{i}"]) if f"skill_{i}" in skills else None
            for i in range(3)
        ]
        return EntityDisplayHint(
            name=meta.get("name"),
            name_cn=self._resolve_cn_name("mc", mc_id, ent),
            icon_or_face=str(fig) if fig else None,
            extra_icons=skill_icons,
        )

    def get_quest_display(self, quest_id: int, phase: int) -> EntityDisplayHint | None:
        loaded = self._load("quest", quest_id)
        if loaded is None:
            return None
        ent, meta = loaded
        summary = extract_quest_summary(meta)
        return EntityDisplayHint(
            name=summary["name"],
            name_cn=self._resolve_cn_name("quest", quest_id, ent),
            spot_name=summary["spot_name"],
            war_name=summary["war_name"],
            waves=summary["waves"],
            bond=summary["bond"],
            stage_enemy_counts=list(summary.get("stage_enemy_counts") or []),
            stage_default_enemy_targets=list(summary.get("stage_default_enemy_targets") or []),
        )

    def get_servant_skill_hint(
        self,
        svt_id: int,
        skill_index: int,
        skill_id: int | None = None,
    ) -> SkillMetaHint | None:
        loaded = self._load("servant", svt_id)
        if loaded is None:
            return None
        _, meta = loaded
        skill_json = select_servant_skill_json(meta, skill_index, skill_id)
        if skill_json is None:
            return None
        hint = analyze_skill_functions(skill_json)
        local_icon = self.cache.get_asset_path("servant", svt_id, "skills", f"skill_{skill_index}")
        if local_icon:
            hint.icon = str(local_icon)
        return hint

    def get_mc_skill_hint(self, mc_id: int, skill_index: int) -> SkillMetaHint | None:
        loaded = self._load("mc", mc_id)
        if loaded is None:
            return None
        _, meta = loaded
        skills = meta.get("skills") or []
        if not (0 <= skill_index < len(skills)):
            return None
        hint = analyze_skill_functions(skills[skill_index])
        local_icon = self.cache.get_asset_path("mc", mc_id, "skills", f"skill_{skill_index}")
        if local_icon:
            hint.icon = str(local_icon)
        return hint


class AtlasService:
    """Coordinates on-demand Atlas Academy fetching, JP/CN cross-naming, and local caching."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or AppSettings()
        self.settings.ensure_dirs()
        self.cache = AtlasCacheStore(
            db_path=self.settings.cache_db_path,
            assets_dir=self.settings.assets_cache_dir,
        )

    def build_client(self) -> AtlasClient:
        return AtlasClient(
            base_url=self.settings.atlas_api_base,
            proxy=self.settings.proxy,
            timeout=self.settings.http_timeout,
        )

    def metadata_provider(self, server: ServerRegion | None = None) -> AtlasMetadataProvider:
        return AtlasMetadataProvider(
            self.cache,
            primary_region=server or self.settings.server,
        )

    async def prepare_for_share(
        self,
        share: LaplaceShareData,
        *,
        server: ServerRegion | None = None,
        download_assets: bool = True,
        force_refresh: bool = False,
        fetch_cn_names: bool = True,
    ) -> AtlasSyncResult:
        """Fetch only the servants, CEs, mystic code, and quest referenced by a Laplace share."""
        region: ServerRegion = server or self.settings.server
        result = AtlasSyncResult(server=region)

        svt_ids: list[int] = []
        ce_ids: list[int] = []
        for svt in (*share.team.onFieldSvts, *share.team.backupSvts):
            if svt is None:
                continue
            if svt.svtId not in svt_ids:
                svt_ids.append(svt.svtId)
            for cid in (
                svt.resolved_ce_id,
                svt.resolved_bond_ce_id,
                svt.resolved_reward_ce_id,
            ):
                if cid is not None and cid not in ce_ids:
                    ce_ids.append(cid)

        mc_id = share.team.mysticCode.mysticCodeId if share.team.mysticCode else None
        quest_pair = (share.quest.id, share.quest.phase) if share.quest else None

        sem = asyncio.Semaphore(self.settings.asset_concurrency)

        async with self.build_client() as client:
            download_jobs: list[tuple[str, int, AssetDownloadSpec]] = []

            async def sync_servant(sid: int) -> None:
                try:
                    _, meta = await self._ensure_entity(
                        client,
                        "servant",
                        sid,
                        region,
                        force_refresh=force_refresh,
                        fetch_cn_name=fetch_cn_names,
                    )
                    result.servants_synced.append(sid)
                    if download_assets:
                        for spec in extract_servant_assets(meta):
                            download_jobs.append(("servant", sid, spec))
                except AtlasAPIError as exc:
                    result.errors.append(f"servant {sid}: {exc}")

            async def sync_equip(cid: int) -> None:
                try:
                    _, meta = await self._ensure_entity(
                        client,
                        "equip",
                        cid,
                        region,
                        force_refresh=force_refresh,
                        fetch_cn_name=fetch_cn_names,
                    )
                    result.equips_synced.append(cid)
                    if download_assets:
                        for spec in extract_equip_assets(meta):
                            download_jobs.append(("equip", cid, spec))
                except AtlasAPIError as exc:
                    result.errors.append(f"equip {cid}: {exc}")

            async def sync_mc(mid: int) -> None:
                try:
                    _, meta = await self._ensure_entity(
                        client,
                        "mc",
                        mid,
                        region,
                        force_refresh=force_refresh,
                        fetch_cn_name=fetch_cn_names,
                    )
                    result.mc_synced = mid
                    if download_assets:
                        for spec in extract_mc_assets(meta):
                            download_jobs.append(("mc", mid, spec))
                except AtlasAPIError as exc:
                    result.errors.append(f"mc {mid}: {exc}")

            async def sync_quest(qid: int, phase: int) -> None:
                try:
                    await self._ensure_entity(
                        client,
                        "quest",
                        qid,
                        region,
                        phase=phase,
                        force_refresh=force_refresh,
                        fetch_cn_name=fetch_cn_names,
                    )
                    result.quest_synced = (qid, phase)
                except AtlasAPIError as exc:
                    result.errors.append(f"quest {qid}/{phase}: {exc}")

            tasks: list[asyncio.Future[Any] | Any] = [
                *(sync_servant(sid) for sid in svt_ids),
                *(sync_equip(cid) for cid in ce_ids),
            ]
            if mc_id is not None:
                tasks.append(sync_mc(mc_id))
            if quest_pair is not None:
                tasks.append(sync_quest(*quest_pair))

            await asyncio.gather(*tasks)

            if download_assets and download_jobs:
                await asyncio.gather(
                    *(
                        self._ensure_asset(
                            client,
                            sem,
                            etype,
                            eid,
                            spec,
                            result,
                            force_refresh=force_refresh,
                        )
                        for etype, eid, spec in download_jobs
                    )
                )

        return result

    async def sync_bond_ce_catalog(
        self,
        *,
        server: ServerRegion | None = None,
        include_4star: bool = True,
        download_assets: bool = True,
        force_refresh: bool = False,
        catalog_ttl_seconds: float = 7 * 24 * 3600,
    ) -> dict[int, Any]:
        """Ensure the permanent bond-CE catalog & `equip_face` templates are cached locally.

        Fetches `export/{region}/nice_equip.json` at most once per `catalog_ttl_seconds` (7d),
        enriches CN names when running on JP, downloads missing `equip_face` thumbnails so
        `TeamVision` can match every bond CE in the live CE Box, and falls back gracefully to
        `BUILTIN_BOND_CE_SPECS` when offline.
        """
        from backend.core.engine.bond_ce import (
            BondCeSpec,
            load_bond_ce_catalog,
            parse_bond_ce_from_atlas,
            save_bond_ce_catalog,
        )

        region: ServerRegion = server or self.settings.server
        cache_root = self.settings.cache_db_path.parent
        specs: dict[int, BondCeSpec] = {}
        need_export_fetch = force_refresh

        if not force_refresh:
            from backend.core.engine.bond_ce import (
                BOND_CE_CATALOG_SCHEMA_VERSION,
                catalog_cache_path,
            )

            cpath = catalog_cache_path(cache_root, region)
            if cpath.is_file():
                try:
                    import json

                    raw_meta = json.loads(cpath.read_text(encoding="utf-8"))
                    schema_ok = (
                        int(raw_meta.get("schema_version") or 1) >= BOND_CE_CATALOG_SCHEMA_VERSION
                    )
                except (OSError, ValueError):
                    schema_ok = False
                cached = (
                    load_bond_ce_catalog(
                        cache_root, region, max_age_seconds=catalog_ttl_seconds
                    )
                    if schema_ok
                    else {}
                )
                if schema_ok and cached:
                    specs = cached
                else:
                    need_export_fetch = True
            else:
                need_export_fetch = True

        if need_export_fetch:
            try:
                async with self.build_client() as client:
                    raw_equips = await client.fetch_nice_equip_export(region)
                    cn_names: dict[int, str] = {}
                    if region == "JP":
                        try:
                            cn_equips = await client.fetch_nice_equip_export("CN")
                            cn_names = {
                                int(e["id"]): str(e["name"])
                                for e in cn_equips
                                if isinstance(e, dict)
                                and isinstance(e.get("id"), int)
                                and e.get("name")
                            }
                        except AtlasAPIError:
                            pass
                    parsed: dict[int, BondCeSpec] = {}
                    for eq in raw_equips:
                        if not isinstance(eq, dict):
                            continue
                        cid = eq.get("id")
                        spec = parse_bond_ce_from_atlas(
                            eq,
                            cn_name=(
                                str(eq.get("name"))
                                if region == "CN" and eq.get("name")
                                else cn_names.get(int(cid)) if isinstance(cid, int) else None
                            ),
                        )
                        if spec is not None:
                            parsed[spec.ce_id] = spec
                    if parsed:
                        specs = parsed
                        save_bond_ce_catalog(cache_root, region, specs)
            except AtlasAPIError:
                specs = load_bond_ce_catalog(cache_root, region)

        if not specs:
            specs = load_bond_ce_catalog(cache_root, region)

        if download_assets:
            target_specs = [
                s for s in specs.values() if include_4star or s.rarity >= 5
            ]
            missing_url_ids = [
                s.ce_id
                for s in target_specs
                if (
                    not self.cache.list_entity_assets("equip", s.ce_id, "equip_face")
                    or not self.cache.list_entity_assets("equip", s.ce_id, "box_face")
                )
            ]
            if missing_url_ids:
                sem = asyncio.Semaphore(self.settings.asset_concurrency)
                dummy_result = AtlasSyncResult(server=region)
                async with self.build_client() as client:

                    async def _ensure_bond_face(cid: int) -> None:
                        spec = specs[cid]
                        eq_url = spec.equip_face_url
                        box_url = spec.box_face_url
                        need_eq = not self.cache.list_entity_assets("equip", cid, "equip_face")
                        need_box = not self.cache.list_entity_assets("equip", cid, "box_face")
                        if (need_eq and not eq_url) or (need_box and not box_url):
                            try:
                                _, meta = await self._ensure_entity(
                                    client,
                                    "equip",
                                    cid,
                                    region,
                                    fetch_cn_name=False,
                                )
                                for a_spec in extract_equip_assets(meta):
                                    if a_spec.category == "equip_face" and not eq_url:
                                        eq_url = a_spec.url
                                    elif a_spec.category == "box_face" and not box_url:
                                        box_url = a_spec.url
                            except AtlasAPIError:
                                return
                        if need_eq and eq_url:
                            await self._ensure_asset(
                                client,
                                sem,
                                "equip",
                                cid,
                                AssetDownloadSpec(
                                    category="equip_face",
                                    variant_key=f"equip_{cid}",
                                    url=eq_url,
                                ),
                                dummy_result,
                            )
                        if need_box and box_url:
                            await self._ensure_asset(
                                client,
                                sem,
                                "equip",
                                cid,
                                AssetDownloadSpec(
                                    category="box_face",
                                    variant_key=f"box_{cid}",
                                    url=box_url,
                                ),
                                dummy_result,
                            )

                    await asyncio.gather(*(_ensure_bond_face(cid) for cid in missing_url_ids))

        return specs

    async def sync_servant_directory(
        self,
        *,
        server: ServerRegion | None = None,
        force_refresh: bool = False,
        ttl_seconds: float = 7 * 24 * 3600,
    ) -> dict[int, Any]:
        """Cache compact `basic_servant.json` directory (names + traits) for identifying empty-slot servants."""
        from backend.core.engine.bond_ce import (
            SUPPLEMENTAL_TRAIT_ADD_IDS,
            ServantDirectoryEntry,
            load_servant_directory,
            parse_servant_directory_entry,
            save_servant_directory,
            servant_directory_cache_path,
        )

        region: ServerRegion = server or self.settings.server
        cache_root = self.settings.cache_db_path.parent
        if not force_refresh and servant_directory_cache_path(cache_root, region).is_file():
            cached = load_servant_directory(cache_root, region, max_age_seconds=ttl_seconds)
            if cached:
                return cached

        try:
            async with self.build_client() as client:
                raw_list = await client.fetch_basic_servant_export(region)
                cn_names: dict[int, str] = {}
                if region == "JP":
                    try:
                        cn_list = await client.fetch_basic_servant_export("CN")
                        cn_names = {
                            int(s["id"]): str(s["name"])
                            for s in cn_list
                            if isinstance(s, dict)
                            and isinstance(s.get("id"), int)
                            and s.get("name")
                        }
                    except AtlasAPIError:
                        pass

                # Atlas `basic_servant.json` omits `traitAdd` (which holds retroactive traits such
                # as 2821 Beast-like on 37 older servants and 2654 Living Human). Enrich via compact
                # `basic/{region}/servant/search?trait={tid}` calls (~10-77 KB each).
                extra_traits_by_svt: dict[int, set[int]] = {}
                for tid in SUPPLEMENTAL_TRAIT_ADD_IDS:
                    try:
                        matched = await client.fetch_basic_servant_search_by_trait(tid, region)
                        for s in matched:
                            if isinstance(s, dict) and isinstance(s.get("id"), int):
                                extra_traits_by_svt.setdefault(int(s["id"]), set()).add(tid)
                    except AtlasAPIError:
                        pass

                entries: dict[int, ServantDirectoryEntry] = {}
                for raw in raw_list:
                    if not isinstance(raw, dict):
                        continue
                    sid = raw.get("id")
                    entry = parse_servant_directory_entry(
                        raw,
                        cn_name=(
                            str(raw.get("name"))
                            if region == "CN" and raw.get("name")
                            else cn_names.get(int(sid)) if isinstance(sid, int) else None
                        ),
                    )
                    if entry is not None:
                        extra_tids = extra_traits_by_svt.get(entry.svt_id)
                        if extra_tids:
                            merged_tids = tuple(sorted(set(entry.trait_ids) | extra_tids))
                            entry = ServantDirectoryEntry(
                                svt_id=entry.svt_id,
                                name=entry.name,
                                name_cn=entry.name_cn,
                                original_name=entry.original_name,
                                class_name=entry.class_name,
                                rarity=entry.rarity,
                                cost=entry.cost,
                                trait_ids=merged_tids,
                                costume_names=entry.costume_names,
                            )
                        entries[entry.svt_id] = entry
                if entries:
                    save_servant_directory(cache_root, region, entries)
                    return entries
        except AtlasAPIError:
            pass

        return load_servant_directory(cache_root, region)

    async def ensure_servant_meta(
        self,
        svt_id: int,
        *,
        server: ServerRegion | None = None,
    ) -> dict[str, Any] | None:
        """Ensure authoritative `nice/{region}/servant/{svt_id}` JSON is cached in SQLite."""
        region: ServerRegion = server or self.settings.server
        cached = self.cache.get_entity("servant", svt_id, region)
        if cached is not None:
            return cached.load_meta()
        try:
            async with self.build_client() as client:
                _, meta = await self._ensure_entity(
                    client,
                    "servant",
                    svt_id,
                    region,
                    fetch_cn_name=(region == "JP"),
                )
                return meta
        except AtlasAPIError:
            return None

    async def _ensure_entity(
        self,
        client: AtlasClient,
        entity_type: str,
        entity_id: int,
        region: ServerRegion,
        *,
        phase: int = 1,
        force_refresh: bool = False,
        fetch_cn_name: bool = True,
    ) -> tuple[CachedEntity, dict[str, Any]]:
        ttl = None if force_refresh else self.settings.meta_ttl_seconds
        if not force_refresh:
            cached = self.cache.get_entity(entity_type, entity_id, region, max_age_seconds=ttl)
            if cached is not None:
                return cached, cached.load_meta()

        # Fetch from primary region; if CN misses (JP-only content), fall back to JP
        actual_region: ServerRegion = region
        try:
            meta = await self._fetch_raw(client, entity_type, entity_id, region, phase=phase)
        except AtlasNotFoundError:
            if region == "CN":
                actual_region = "JP"
                meta = await self._fetch_raw(client, entity_type, entity_id, "JP", phase=phase)
            else:
                raise

        name_cn: str | None = meta.get("name") if actual_region == "CN" else None

        # Best-effort CN localized name enrichment when running on JP server
        if actual_region == "JP" and fetch_cn_name:
            cn_cached = self.cache.get_entity(entity_type, entity_id, "CN", max_age_seconds=ttl)
            if cn_cached is not None:
                name_cn = cn_cached.name
            else:
                try:
                    cn_meta = await self._fetch_raw(
                        client, entity_type, entity_id, "CN", phase=phase
                    )
                    self.cache.upsert_entity(
                        entity_type,
                        entity_id,
                        "CN",
                        cn_meta,
                        name=cn_meta.get("name"),
                        name_cn=cn_meta.get("name"),
                    )
                    name_cn = cn_meta.get("name")
                except AtlasAPIError:
                    pass

        ent = self.cache.upsert_entity(
            entity_type,
            entity_id,
            actual_region,
            meta,
            name=meta.get("name"),
            name_cn=name_cn,
        )
        return ent, meta

    @staticmethod
    async def _fetch_raw(
        client: AtlasClient,
        entity_type: str,
        entity_id: int,
        region: ServerRegion,
        *,
        phase: int = 1,
    ) -> dict[str, Any]:
        if entity_type == "servant":
            return await client.fetch_servant(entity_id, region)
        if entity_type == "equip":
            return await client.fetch_equip(entity_id, region)
        if entity_type == "mc":
            return await client.fetch_mystic_code(entity_id, region)
        if entity_type == "quest":
            return await client.fetch_quest(entity_id, phase, region)
        raise ValueError(f"Unsupported entity_type: {entity_type}")

    async def _ensure_asset(
        self,
        client: AtlasClient,
        sem: asyncio.Semaphore,
        entity_type: str,
        entity_id: int,
        spec: AssetDownloadSpec,
        result: AtlasSyncResult,
        *,
        force_refresh: bool = False,
    ) -> None:
        if not force_refresh:
            existing = self.cache.get_asset_path(
                entity_type, entity_id, spec.category, spec.variant_key
            )
            if existing is not None:
                result.assets_from_cache += 1
                return

        ext = Path(urlparse(spec.url).path).suffix or ".png"
        dest = self.cache.asset_file_path(
            entity_type, entity_id, spec.category, spec.variant_key, ext=ext
        )
        async with sem:
            try:
                await client.download_asset(spec.url, dest)
                self.cache.upsert_asset(
                    entity_type,
                    entity_id,
                    spec.category,
                    spec.variant_key,
                    spec.url,
                    dest,
                )
                result.assets_downloaded += 1
            except AtlasAPIError as exc:
                result.errors.append(
                    f"asset {entity_type}/{entity_id}/{spec.category}/{spec.variant_key}: {exc}"
                )


def _extract_source_url(url_or_data: str) -> str | None:
    cleaned = url_or_data.strip()
    if "://" not in cleaned:
        return None
    if cleaned.startswith(("http://", "https://")) and not any(ch.isspace() for ch in cleaned):
        return cleaned
    match = re.search(r"https?://[^\s\"'<>]+", cleaned)
    return match.group(0).rstrip(".,;:!?)]}>\"'") if match else None


async def import_laplace_share(
    url_or_data: str,
    *,
    settings: AppSettings | None = None,
    server: ServerRegion | None = None,
    download_assets: bool = True,
    force_refresh: bool = False,
) -> tuple[BattlePlan, AtlasSyncResult]:
    """One-shot convenience pipeline: decode Chaldea link -> sync Atlas assets -> compile BattlePlan."""
    cfg = settings or AppSettings()
    target_server: ServerRegion = server or cfg.server

    share = await resolve_laplace_share_async(
        url_or_data,
        proxy=cfg.proxy,
        timeout=cfg.http_timeout,
    )
    atlas = AtlasService(cfg)
    sync_result = await atlas.prepare_for_share(
        share,
        server=target_server,
        download_assets=download_assets,
        force_refresh=force_refresh,
    )
    compiler = LaplaceCompiler()
    plan = compiler.compile(
        share,
        metadata=atlas.metadata_provider(target_server),
        server=target_server,
        source_url=_extract_source_url(url_or_data),
    )
    return plan, sync_result
