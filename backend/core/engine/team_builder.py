"""Automatic party formation builder syncing in-game FGO Team screen to a compiled BattlePlan."""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from backend.config import PROJECT_ROOT, ServerRegion
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.driver import DeviceDriver
from backend.core.device.mapper import CoordinateMapper, Rect
from backend.core.engine.assist import EXTRA_CLASSES
from backend.core.engine.bond_ce import (
    BondCeSpec,
    BondServantProfile,
    ScannedOwnedCe,
    ServantDirectoryEntry,
    build_servant_profiles,
    extract_servant_bond_forms,
    extract_servant_trait_ids,
    load_bond_ce_catalog,
    load_servant_directory,
    match_servant_in_directory,
    optimize_bond_ces,
    resolve_plan_base_bond,
)
from backend.core.laplace.models import BattlePlan, TeamMember
from backend.core.vision.matcher import (
    DetectionBox,
    ce_color_similarity,
    crop_roi,
    load_image,
    match_template,
    match_template_all,
)
from backend.core.vision.ocr import LocalOcrEngine
from backend.core.vision.recognizer import BattleVision

logger = logging.getLogger(__name__)

SupportPolicy = Literal["keep", "self_replace"]
PostSyncAction = Literal["stop_and_notify", "start_battle"]
TeamSyncState = Literal["idle", "running", "stopping", "finished", "paused_alert", "error"]
BoxKind = Literal["servant", "ce", "mc", "unknown"]
GrandCeSubSlot = Literal["normal", "bond", "reward"]

CLASS_FILTER_LABELS_CN: dict[str, str] = {
    "saber": "剑阶",
    "archer": "弓阶",
    "lancer": "枪阶",
    "rider": "骑阶",
    "caster": "术阶",
    "assassin": "杀阶",
    "berserker": "狂阶",
    "shielder": "盾阶",
    "ruler": "尺阶",
    "avenger": "仇阶",
    "mooncancer": "月癌",
    "alterego": "丑阶",
    "foreigner": "降临者",
    "pretender": "伪阶",
    "beast": "兽阶",
    "extra": "Extra",
}

# Bilingual JP/CN button text labels inside FGO Servant Box Filter modal
CLASS_FILTER_OCR_LABELS: dict[str, tuple[str, ...]] = {
    "saber": ("セイバー", "剑士", "劍士"),
    "archer": ("アーチャー", "弓兵"),
    "lancer": ("ランサー", "枪兵", "槍兵"),
    "rider": ("ライダー", "骑兵", "騎兵"),
    "caster": ("キャスター", "魔术师", "魔術師"),
    "assassin": ("アサシン", "暗匿者"),
    "berserker": ("バーサーカー", "狂战士", "狂戰士"),
    "shielder": ("シールダー", "盾兵"),
    "ruler": ("ルーラー", "裁定者"),
    "avenger": ("アヴェンジャー", "复仇者", "復仇者"),
    "mooncancer": ("ムーンキャンサー", "月之癌"),
    "alterego": ("アルターエゴ", "他人格"),
    "foreigner": ("フォーリナー", "降临者", "降臨者"),
    "pretender": ("プリテンダー", "身披角色者"),
    "beast": ("ビースト", "兽", "獸"),
}

# Fixed 3x5 class grid inside FGO Servant Box Filter modal (row 0..2, col 0..4)
CLASS_FILTER_GRID_POS: dict[str, tuple[int, int]] = {
    "saber": (0, 0),
    "archer": (0, 1),
    "lancer": (0, 2),
    "rider": (0, 3),
    "caster": (0, 4),
    "assassin": (1, 0),
    "berserker": (1, 1),
    "shielder": (1, 2),
    "ruler": (1, 3),
    "avenger": (1, 4),
    "mooncancer": (2, 0),
    "alterego": (2, 1),
    "foreigner": (2, 2),
    "pretender": (2, 3),
    "beast": (2, 4),
}
FILTER_GRID_COL_XS: tuple[int, ...] = (397, 680, 961, 1243, 1524)
FILTER_RARITY_COL_IDX: dict[int, int] = {5: 0, 4: 1, 3: 2, 2: 3, 1: 4}

COLOR_BOX_MATCH = (110, 231, 183)
COLOR_SUPPORT_BADGE = (80, 200, 255)


def normalize_filter_class(class_name: str | None) -> str | None:
    """Normalize an Atlas servant className into FGO Box Filter class key."""
    if not class_name:
        return None
    key = class_name.strip().lower().replace("_", "").replace(" ", "")
    if key in CLASS_FILTER_LABELS_CN:
        return key
    if "beast" in key:
        return "beast"
    if key in EXTRA_CLASSES:
        return "extra"
    return None


@dataclass(slots=True)
class TeamSyncConfig:
    """User-configurable strategy for automatic party formation synchronization."""

    support_policy: SupportPolicy = "keep"
    sync_ce: bool = True
    respect_member_ce_toggle: bool = True
    require_mlb_ce: bool = True
    sync_mystic_code: bool = True
    keep_empty_slot_servants: bool = True
    use_box_filter: bool = True
    max_box_scrolls: int = 24
    max_ce_box_scrolls: int = 80
    action_delay_sec: float = 0.35
    screen_wait_timeout_sec: float = 5.0
    # Automatic optimal bond CE replacement settings
    auto_bond_ce: bool = False
    bond_ce_slots: list[int] = field(default_factory=list)
    bond_grand_reward_slots: list[int] = field(default_factory=list)
    bond_full_slots: list[int] = field(default_factory=list)
    bond_atk_priority_slots: list[int] = field(default_factory=list)
    bond_excluded_ce_ids: list[int] = field(default_factory=list)
    bond_prefer_frontline_atk: bool = True
    bond_include_4star: bool = True
    bond_base_points: int | None = None
    post_sync_action: PostSyncAction = "stop_and_notify"


@dataclass(slots=True)
class TeamSyncStatus:
    state: TeamSyncState = "idle"
    plan_id: str | None = None
    plan_name: str | None = None
    step_index: int = 0
    total_steps: int = 0
    current_step_label: str | None = None
    slots_updated: list[int] = field(default_factory=list)
    ces_updated: list[int] = field(default_factory=list)
    mc_updated: bool = False
    last_message: str = "空闲"
    last_error: str | None = None
    alert_title: str | None = None
    alert_detail: str | None = None
    alert_reason: str | None = None
    bond_optimization: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BoxMatch:
    click_pos: tuple[int, int]
    rect: Rect
    score: float
    variant_key: str
    is_in_party: bool = False
    is_mlb: bool = False


@dataclass(slots=True)
class BoxSearchOutcome:
    match: BoxMatch | None = None
    found_non_mlb: bool = False
    best_raw_score: float = 0.0
    boxes: list[DetectionBox] = field(default_factory=list)


@dataclass(slots=True)
class TeamSyncPrecheckError:
    reason: str
    title: str
    detail: str


@dataclass(slots=True)
class TeamSyncPlan:
    """Deterministic action plan produced by diffing current in-game team vs BattlePlan."""

    locked_support_slot: int | None
    slots_to_remove: list[int] = field(default_factory=list)
    party_swaps: list[tuple[int, int]] = field(default_factory=list)
    servants_to_pick: list[tuple[int, TeamMember]] = field(default_factory=list)
    ces_to_pick: list[tuple[int, TeamMember]] = field(default_factory=list)
    grand_ces_to_pick: list[tuple[int, GrandCeSubSlot, int, str, bool]] = field(
        default_factory=list
    )
    unmatched_grand_ces: list[tuple[int, TeamMember]] = field(default_factory=list)
    need_mc_sync: bool = False

    @property
    def total_operations(self) -> int:
        return (
            len(self.slots_to_remove)
            + len(self.party_swaps)
            + len(self.servants_to_pick)
            + len(self.ces_to_pick)
            + len(self.grand_ces_to_pick)
            + (1 if self.need_mc_sync else 0)
        )


def resolve_target_own_members(
    plan: BattlePlan, support_policy: SupportPolicy
) -> tuple[int | None, dict[int, TeamMember]]:
    """Return `(expected_support_slot, own_members_by_slot)` according to `support_policy`."""
    plan_support_slot: int | None = None
    for m in plan.team:
        if m.is_support and 0 <= m.slot < 6:
            plan_support_slot = m.slot
            break
    if plan_support_slot is None and plan.assist.slot is not None and 0 <= plan.assist.slot < 6:
        plan_support_slot = plan.assist.slot

    own_by_slot: dict[int, TeamMember] = {}
    for m in plan.team:
        if not (0 <= m.slot < 6):
            continue
        if support_policy == "keep" and m.slot == plan_support_slot:
            continue
        own_by_slot[m.slot] = m

    expected_sup = plan_support_slot if support_policy == "keep" else None
    return expected_sup, own_by_slot


def validate_support_slot_precheck(
    plan: BattlePlan,
    cfg: TeamSyncConfig,
    game_support_slot: int | None,
) -> TeamSyncPrecheckError | None:
    """Validate that the in-game SUPPORT slot on Team screen matches user configuration."""
    expected_sup, own_by_slot = resolve_target_own_members(plan, cfg.support_policy)

    if cfg.support_policy == "keep":
        if expected_sup is None:
            return TeamSyncPrecheckError(
                reason="auto_team_no_plan_support",
                title="剧本未指定助战位，无法按「保留助战」配队",
                detail=(
                    "当前设置为「保留助战」，但该剧本尚未指定任何槽位为助战。\n"
                    "请先在编队卡片右上角点击「设助战」标记助战位，"
                    "或将助战策略切换为「取消助战（全部自出）」。"
                ),
            )
        if game_support_slot is None:
            return TeamSyncPrecheckError(
                reason="auto_team_support_slot_not_found",
                title="未识别到游戏编队中的助战栏，已停机",
                detail=(
                    "未能从当前编队确认页识别出「SUPPORT / 助战」槽位。\n"
                    "请确认已进入副本选完助战后的编队确认页（且界面加载完成），"
                    "并将助战栏调整至目标位置后再重试。"
                ),
            )
        if game_support_slot != expected_sup:
            return TeamSyncPrecheckError(
                reason="auto_team_support_slot_mismatch",
                title="助战栏位置与剧本不一致，请先调整助战栏",
                detail=(
                    f"剧本要求助战位于【{expected_sup + 1} 号位】，"
                    f"但当前游戏编队中的助战栏位于【{game_support_slot + 1} 号位】。\n"
                    "为避免误覆盖队伍，请先在游戏内点击「配置变更 / 位置变更」将助战栏移至 "
                    f"{expected_sup + 1} 号位，再重新点击「自动配队」。"
                ),
            )
        return None

    # cfg.support_policy == "self_replace"
    if len(own_by_slot) >= 6:
        return TeamSyncPrecheckError(
            reason="auto_team_support_slot_conflict",
            title="6 人满编剧本无法在出击确认页取消助战",
            detail=(
                "FGO 副本出击确认页强制保留 1 个助战栏（SUPPORT），无法同时自出 6 名从者。\n"
                "若希望将原助战位改为自出，请使用含空位的 3~5 人剧本，"
                "或将另一位非核心后排槽位改设为助战后使用「保留助战」模式。"
            ),
        )
    if game_support_slot is None:
        return TeamSyncPrecheckError(
            reason="auto_team_support_slot_not_found",
            title="未识别到游戏编队中的助战栏，已停机",
            detail=(
                "未能从当前编队确认页识别出「SUPPORT / 助战」槽位。\n"
                "请确认已进入副本出击确认页，并将助战栏移至剧本空位后再重试。"
            ),
        )
    if game_support_slot in own_by_slot:
        empty_slots = [s + 1 for s in range(6) if s not in own_by_slot]
        empty_hint = "、".join(f"{s} 号位" for s in empty_slots) or "空位"
        target_member = own_by_slot[game_support_slot]
        svt_name = target_member.name_cn or target_member.name or f"ID {target_member.svt_id}"
        return TeamSyncPrecheckError(
            reason="auto_team_support_slot_conflict",
            title="助战栏占用了需要自出的目标槽位，请先调整位置",
            detail=(
                f"当前已设为「取消助战（改为自出）」，剧本要求在【{game_support_slot + 1} 号位】"
                f"上阵自出从者「{svt_name}」，但游戏助战栏正占用该槽位。\n"
                f"请先在游戏编队页通过「配置变更」把助战栏移至剧本空位（推荐：{empty_hint}），"
                "再重新执行自动配队。"
            ),
        )
    return None


def build_team_sync_plan(
    plan: BattlePlan,
    cfg: TeamSyncConfig,
    *,
    game_support_slot: int | None,
    current_slots_svt: dict[int, int | None],
    current_slots_loaded: dict[int, bool],
    current_ce_ok: dict[int, bool],
    current_mc_ok: bool,
    grand_slots: set[int] | None = None,
    current_grand_sub_ces: dict[int, dict[GrandCeSubSlot, int | None]] | None = None,
) -> TeamSyncPlan | TeamSyncPrecheckError:
    """Compute minimal, conflict-free operations to transform the live team into `plan`."""
    precheck_err = validate_support_slot_precheck(plan, cfg, game_support_slot)
    if precheck_err is not None:
        return precheck_err

    _, own_by_slot = resolve_target_own_members(plan, cfg.support_policy)
    locked_sup = game_support_slot
    if grand_slots is not None:
        grand_slot_set: set[int] = {
            s for s in grand_slots if 0 <= s < 6 and s != locked_sup
        }
    else:
        grand_slot_set = {s for s, m in own_by_slot.items() if m.is_grand and s != locked_sup}

    # Simulated mutable view of in-game slot servant IDs while planning swaps & removals
    sim_svt: dict[int, int | None] = {s: current_slots_svt.get(s) for s in range(6)}
    sim_loaded: dict[int, bool] = {s: bool(current_slots_loaded.get(s, False)) for s in range(6)}

    # 1) Plan swaps for target servants that are ALREADY present in another non-support slot
    party_swaps: list[tuple[int, int]] = []
    for target_slot in sorted(own_by_slot.keys()):
        target_svt = own_by_slot[target_slot].svt_id
        if sim_svt.get(target_slot) == target_svt:
            continue
        donor_slot: int | None = None
        for cand_slot in range(6):
            if cand_slot == target_slot or cand_slot == locked_sup:
                continue
            if sim_svt.get(cand_slot) == target_svt:
                # Don't steal a servant that is already sitting in its own correct target slot
                cand_req = own_by_slot.get(cand_slot)
                if cand_req is not None and cand_req.svt_id == target_svt:
                    continue
                donor_slot = cand_slot
                break
        if donor_slot is not None:
            party_swaps.append((donor_slot, target_slot))
            sim_svt[donor_slot], sim_svt[target_slot] = sim_svt[target_slot], sim_svt[donor_slot]
            sim_loaded[donor_slot], sim_loaded[target_slot] = (
                sim_loaded[target_slot],
                sim_loaded[donor_slot],
            )
            # Track live Grand Servant slot if swapped
            in_d = donor_slot in grand_slot_set
            in_t = target_slot in grand_slot_set
            if in_d != in_t:
                if in_d:
                    grand_slot_set.discard(donor_slot)
                    grand_slot_set.add(target_slot)
                else:
                    grand_slot_set.discard(target_slot)
                    grand_slot_set.add(donor_slot)

    # 1.5) Grand Duel safe relocation: if a live mandatory Grand Servant sits in a slot needed by
    # a different plan servant, swap the Grand Servant into a safe non-plan backline slot first
    # so Servant Box picking never attempts to remove/overwrite the mandatory Grand Servant!
    for g_slot in sorted(grand_slot_set):
        req_member = own_by_slot.get(g_slot)
        if req_member is None or sim_svt.get(g_slot) == req_member.svt_id:
            continue
        park_candidates = [
            s
            for s in range(6)
            if s != locked_sup and s not in own_by_slot and s not in grand_slot_set
        ]
        if not park_candidates:
            svt_name = req_member.name_cn or req_member.name or f"ID {req_member.svt_id}"
            return TeamSyncPrecheckError(
                reason="auto_team_grand_slot_conflict",
                title="冠位从者占用目标槽位且无后排空位可避让",
                detail=(
                    f"当前账号的冠位从者正位于 {g_slot + 1} 号位（戴冠战队伍必须保留自出冠位从者），\n"
                    f"但剧本同时指定了 1~5 号位全部由其他从者占满（{g_slot + 1} 号位要求「{svt_name}」），"
                    "没有多余后排槽位可安全停放本账号冠位从者。\n"
                    "请先在游戏内调整冠位人选，或留出 1 个非剧本槽位后再试。"
                ),
            )
        # Prefer an empty slot first, otherwise the rightmost backline slot
        park_candidates.sort(key=lambda s: (sim_loaded.get(s, False), -s))
        park_slot = park_candidates[0]
        party_swaps.append((g_slot, park_slot))
        sim_svt[g_slot], sim_svt[park_slot] = sim_svt[park_slot], sim_svt[g_slot]
        sim_loaded[g_slot], sim_loaded[park_slot] = sim_loaded[park_slot], sim_loaded[g_slot]
        grand_slot_set.discard(g_slot)
        grand_slot_set.add(park_slot)

    # 2) By default preserve servants occupying plan-empty slots (commonly used for bond farming);
    # only remove them if the caller explicitly disables `keep_empty_slot_servants`.
    # Never attempt to remove a live Grand Servant (required in Grand Duel parties).
    slots_to_remove: list[int] = []
    if not cfg.keep_empty_slot_servants:
        for slot in range(6):
            if slot == locked_sup or slot in grand_slot_set:
                continue
            if slot not in own_by_slot and sim_loaded.get(slot, False):
                slots_to_remove.append(slot)
                sim_svt[slot] = None
                sim_loaded[slot] = False

    # 3) Pick missing servants from local Box
    servants_to_pick: list[tuple[int, TeamMember]] = []
    swapped_slots = {s for pair in party_swaps for s in pair}
    for slot in sorted(own_by_slot.keys()):
        member = own_by_slot[slot]
        if sim_svt.get(slot) != member.svt_id:
            servants_to_pick.append((slot, member))

    # 4) Sync Craft Essences (if enabled); skip slots slated for automatic bond CE optimization.
    # Normal slots use `ces_to_pick`; Grand 3-CE slots use `grand_ces_to_pick` (normal/bond/reward).
    bond_target_set: set[int] = (
        {s for s in cfg.bond_ce_slots if 0 <= s < 6 and s != locked_sup}
        if cfg.auto_bond_ce
        else set()
    )
    grand_reward_target_set: set[int] = (
        {s for s in cfg.bond_grand_reward_slots if 0 <= s < 6 and s != locked_sup}
        if cfg.auto_bond_ce
        else set()
    )
    ces_to_pick: list[tuple[int, TeamMember]] = []
    grand_ces_to_pick: list[tuple[int, GrandCeSubSlot, int, str, bool]] = []
    unmatched_grand_ces: list[tuple[int, TeamMember]] = []
    if cfg.sync_ce:
        picked_svt_slots = {s for s, _ in servants_to_pick}
        for slot in sorted(own_by_slot.keys()):
            member = own_by_slot[slot]
            if slot in grand_slot_set:
                sub_map = (current_grand_sub_ces or {}).get(slot, {})
                # 4a) Grand Normal CE (`通常礼装`)
                if (
                    slot not in bond_target_set
                    and member.ce_id is not None
                    and (not cfg.respect_member_ce_toggle or member.check_ce)
                ):
                    norm_ok = (
                        slot not in swapped_slots
                        and slot not in picked_svt_slots
                        and (
                            sub_map.get("normal") == member.ce_id
                            if "normal" in sub_map
                            else current_ce_ok.get(slot, False)
                        )
                    )
                    if not norm_ok:
                        ce_name = member.ce_name_cn or member.ce_name or f"ID {member.ce_id}"
                        grand_ces_to_pick.append(
                            (
                                slot,
                                "normal",
                                member.ce_id,
                                ce_name,
                                bool(cfg.require_mlb_ce and member.ce_limit_break),
                            )
                        )
                # 4b) Grand Bond 10 CE (`絆礼装`)
                if (
                    member.bond_ce_id is not None
                    and (not cfg.respect_member_ce_toggle or member.check_bond_ce)
                ):
                    bond_ok = (
                        slot not in swapped_slots
                        and slot not in picked_svt_slots
                        and sub_map.get("bond") == member.bond_ce_id
                    )
                    if not bond_ok:
                        bond_name = (
                            member.bond_ce_name_cn
                            or member.bond_ce_name
                            or f"ID {member.bond_ce_id}"
                        )
                        grand_ces_to_pick.append((slot, "bond", member.bond_ce_id, bond_name, False))
                # 4c) Grand Reward-Up CE (`報酬アップ礼装`)
                if (
                    slot not in grand_reward_target_set
                    and member.reward_ce_id is not None
                    and (not cfg.respect_member_ce_toggle or member.check_reward_ce)
                ):
                    rew_ok = (
                        slot not in swapped_slots
                        and slot not in picked_svt_slots
                        and sub_map.get("reward") == member.reward_ce_id
                    )
                    if not rew_ok:
                        rew_name = (
                            member.reward_ce_name_cn
                            or member.reward_ce_name
                            or f"ID {member.reward_ce_id}"
                        )
                        grand_ces_to_pick.append(
                            (
                                slot,
                                "reward",
                                member.reward_ce_id,
                                rew_name,
                                bool(cfg.require_mlb_ce and member.reward_ce_limit_break),
                            )
                        )
                continue

            if slot in bond_target_set:
                continue
            if member.ce_id is None:
                continue
            if cfg.respect_member_ce_toggle and not member.check_ce:
                continue
            # If slot was neither swapped nor newly replaced AND current CE already matches, skip
            if (
                slot not in swapped_slots
                and slot not in picked_svt_slots
                and current_ce_ok.get(slot, False)
            ):
                continue
            ces_to_pick.append((slot, member))
        # Prioritize slots that require MLB CEs FIRST so non-MLB slots never consume
        # the user's only MLB copy ahead of an MLB-requiring slot.
        ces_to_pick.sort(
            key=lambda item: (
                0 if (cfg.require_mlb_ce and item[1].ce_limit_break) else 1,
                item[0],
            )
        )

    need_mc_sync = bool(cfg.sync_mystic_code and plan.mystic_code is not None and not current_mc_ok)

    return TeamSyncPlan(
        locked_support_slot=locked_sup,
        slots_to_remove=slots_to_remove,
        party_swaps=party_swaps,
        servants_to_pick=servants_to_pick,
        ces_to_pick=ces_to_pick,
        grand_ces_to_pick=grand_ces_to_pick,
        unmatched_grand_ces=unmatched_grand_ces,
        need_mc_sync=need_mc_sync,
    )


def _offset_rect(roi_rect: Rect, local_rect: Rect) -> Rect:
    return (
        roi_rect[0] + local_rect[0],
        roi_rect[1] + local_rect[1],
        roi_rect[0] + local_rect[2],
        roi_rect[1] + local_rect[3],
    )


class TeamVision:
    """Visual recognizers for the FGO Team Formation screen, Servant/CE Box, and MC selector."""

    def __init__(
        self,
        mapper: CoordinateMapper,
        atlas_cache: AtlasCacheStore,
        *,
        battle_vision: BattleVision | None = None,
        ui_assets_dir: Path | None = None,
    ) -> None:
        self.mapper = mapper
        self.server: ServerRegion = mapper.server
        self.atlas_cache = atlas_cache
        self.battle_vision = battle_vision or BattleVision(
            mapper, atlas_cache=atlas_cache, ui_assets_dir=ui_assets_dir
        )
        base_ui = ui_assets_dir or (PROJECT_ROOT / "backend" / "assets" / "ui")
        self.ui_dir = base_ui / self.server.lower()
        self.shared_dir = base_ui / "shared"

    def _ui_tpl(self, rel_path: str) -> np.ndarray | None:
        return load_image(self.ui_dir / rel_path)

    def resolve_entity_filter_meta(
        self, entity_type: Literal["servant", "equip"], entity_id: int
    ) -> tuple[str | None, int | None]:
        """Read `(normalized_class_key, rarity)` from locally cached Atlas entity metadata."""
        regions: tuple[ServerRegion, ServerRegion] = (
            ("CN", "JP") if self.server == "CN" else ("JP", "CN")
        )
        for reg in regions:
            ent = self.atlas_cache.get_entity(entity_type, entity_id, reg)
            if ent is None:
                continue
            meta = ent.load_meta()
            cls_key = (
                normalize_filter_class(meta.get("className"))
                if entity_type == "servant"
                else None
            )
            rarity_raw = meta.get("rarity")
            rarity = (
                int(rarity_raw)
                if isinstance(rarity_raw, int) and 1 <= rarity_raw <= 5
                else None
            )
            return cls_key, rarity
        return None, None

    # ------------------------------------------------------------------
    # 1. Team Screen: Support Slot & Slot Content Inspection
    # ------------------------------------------------------------------

    def detect_team_support_slot(
        self, frame: np.ndarray
    ) -> tuple[int | None, list[DetectionBox]]:
        """Locate which slot `0..5` on the Team Formation screen is the SUPPORT slot."""
        scale = self.mapper.metrics.scale
        if scale <= 0:
            return None, []

        tpls = [
            tpl
            for name in ("team_support_badge.png", "assist.png", "assist1.png")
            if (tpl := self._ui_tpl(name)) is not None
        ]
        best_slot: int | None = None
        best_score = 0.0
        best_rect: Rect | None = None

        for slot in range(6):
            roi_rect = self.mapper.get_roi("team_support_badges", slot)
            roi = crop_roi(frame, roi_rect)
            if roi.size == 0:
                continue
            for tpl in tpls:
                for mul in (1.0, 0.88, 1.12):
                    hit = match_template(roi, tpl, threshold=0.66, scale=scale * mul)
                    if hit is not None and hit[0] > best_score:
                        best_score = hit[0]
                        best_slot = slot
                        best_rect = _offset_rect(roi_rect, hit[1])

        if best_slot is not None and best_rect is not None:
            return best_slot, [
                DetectionBox(
                    label=f"SUPPORT S{best_slot + 1}",
                    rect=best_rect,
                    score=best_score,
                    category="assist",
                    color_bgr=COLOR_SUPPORT_BADGE,
                )
            ]

        # Fallback: detect bright white-with-red '+SUPPORT' badge or orange stripe in slot header
        badge_best_slot: int | None = None
        badge_best_score = 0.0
        for slot in range(6):
            roi_rect = self.mapper.get_roi("team_support_badges", slot)
            patch = crop_roi(frame, roi_rect)
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            white_ratio = float(((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 215)).mean())
            red_ratio = float(
                (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 120)).mean()
            )
            if white_ratio >= 0.35 and red_ratio >= 0.03:
                sc = min(1.0, white_ratio + red_ratio * 3.0)
                if sc > badge_best_score:
                    badge_best_score = sc
                    badge_best_slot = slot

        if badge_best_slot is not None:
            rect = self.mapper.get_roi("team_support_badges", badge_best_slot)
            return badge_best_slot, [
                DetectionBox(
                    label=f"SUPPORT S{badge_best_slot + 1}",
                    rect=rect,
                    score=badge_best_score,
                    category="assist",
                    color_bgr=COLOR_SUPPORT_BADGE,
                )
            ]

        return None, []

    def inspect_team_slots(
        self,
        frame: np.ndarray,
        candidate_svt_ids: list[int],
        expected_ce_by_slot: dict[int, int],
    ) -> tuple[dict[int, int | None], dict[int, bool], dict[int, bool]]:
        """Inspect all 6 Team slots against candidate plan servant IDs and expected CEs."""
        unique_ids = list(dict.fromkeys(candidate_svt_ids))
        slot_svt: dict[int, int | None] = {}
        slot_loaded: dict[int, bool] = {}
        slot_ce_ok: dict[int, bool] = {}

        for slot in range(6):
            loaded = self.battle_vision.is_team_slot_loaded(frame, slot)
            slot_loaded[slot] = loaded
            if not loaded:
                slot_svt[slot] = None
                slot_ce_ok[slot] = False
                continue

            best_sid: int | None = None
            best_score = 0.0
            for sid in unique_ids:
                if not self.battle_vision.has_team_servant_templates(sid):
                    continue
                ok, sc = self.battle_vision.verify_team_servant(frame, slot, sid)
                if ok and sc > best_score:
                    best_score = sc
                    best_sid = sid
            slot_svt[slot] = best_sid

            exp_ce = expected_ce_by_slot.get(slot)
            if exp_ce is not None and self.battle_vision.has_team_ce_templates(exp_ce):
                ce_ok, _ = self.battle_vision.verify_team_ce(frame, slot, exp_ce)
                slot_ce_ok[slot] = ce_ok
            else:
                slot_ce_ok[slot] = False

        return slot_svt, slot_loaded, slot_ce_ok

    # ------------------------------------------------------------------
    # 2. Box / Selector Screen Detection (Template + Bilingual OCR Fallback)
    # ------------------------------------------------------------------

    def detect_box_kind(self, frame: np.ndarray) -> BoxKind:
        """Identify whether the current screen is Servant Box, CE Box, or Mystic Code selector."""
        scale = self.mapper.metrics.scale
        tpl_checks: tuple[tuple[BoxKind, str, str], ...] = (
            ("servant", "box_header_title", "team_box_servant.png"),
            ("ce", "box_header_title", "team_box_ce.png"),
            ("mc", "box_header_title", "team_mc_select.png"),
        )
        for kind, roi_name, tpl_name in tpl_checks:
            tpl = self._ui_tpl(tpl_name)
            if tpl is None:
                continue
            roi = crop_roi(frame, self.mapper.get_roi(roi_name))
            if match_template(roi, tpl, threshold=0.76, scale=scale) is not None:
                return kind

        # Bilingual offline RapidOCR on top-left screen header title
        if LocalOcrEngine.is_available(self.server):
            title_roi = crop_roi(frame, self.mapper.get_roi("box_header_title"))
            text, _ = LocalOcrEngine.read_line(title_roi, server=self.server)
            low = text.strip().lower()
            if any(k in low for k in ("魔術礼装", "魔术礼装", "mystic")):
                return "mc"
            if any(k in low for k in ("概念礼装", "概念禮裝", "礼装選択", "礼装选择")):
                return "ce"
            if any(k in low for k in ("サーヴァント", "从者", "從者")):
                return "servant"

        return "unknown"

    def is_servant_box_screen(self, frame: np.ndarray) -> bool:
        """Return True strictly for Servant Box ('サーヴァント選択 / 从者选择'), NOT Servant Detail."""
        scale = self.mapper.metrics.scale
        tpl = self._ui_tpl("team_box_servant.png")
        if tpl is not None:
            roi = crop_roi(frame, self.mapper.get_roi("box_header_title"))
            if match_template(roi, tpl, threshold=0.76, scale=scale) is not None:
                return True
        filter_tpl = self._ui_tpl("box_filter.png")
        if filter_tpl is not None and scale > 0:
            f_roi = crop_roi(frame, self.mapper.get_roi("box_filter_btn"))
            if match_template(f_roi, filter_tpl, threshold=0.74, scale=scale) is not None:
                return True
        if not LocalOcrEngine.is_available(self.server):
            return False
        title_roi = crop_roi(frame, self.mapper.get_roi("box_header_title"))
        title_txt, _ = LocalOcrEngine.read_line(title_roi, server=self.server)
        if any(k in title_txt for k in ("詳細", "详情", "詳情")):
            return False
        if any(k in title_txt for k in ("選択", "选择", "選擇")):
            return True
        # Also check det+rec boxes on header title (catches 'サーヴァン卜選択' / multi-line headers)
        title_boxes = LocalOcrEngine.read_boxes(title_roi, server=self.server)
        joined_title = "".join(t for t, _, _ in title_boxes)
        if any(k in joined_title for k in ("詳細", "详情", "詳情")):
            return False
        if any(k in joined_title for k in ("選択", "选择", "選擇")):
            return True
        filter_roi = crop_roi(frame, self.mapper.get_roi("box_filter_btn"))
        filter_txt, _ = LocalOcrEngine.read_line(filter_roi, server=self.server)
        return any(k in filter_txt for k in ("フィルター", "筛选", "篩選"))

    def is_filter_modal_open(self, frame: np.ndarray) -> bool:
        """Detect whether the Box Filter modal ('フィルター / 筛选') is currently open."""
        scale = self.mapper.metrics.scale
        tpl = self._ui_tpl("box_filter_reset.png")
        if tpl is not None:
            roi = crop_roi(frame, self.mapper.get_roi("box_filter_reset_btn"))
            if match_template(roi, tpl, threshold=0.76, scale=scale) is not None:
                return True

        if LocalOcrEngine.is_available(self.server):
            reset_roi = crop_roi(frame, self.mapper.get_roi("box_filter_reset_btn"))
            txt, _ = LocalOcrEngine.read_line(reset_roi, server=self.server)
            if any(k in txt for k in ("初期", "重置", "全部解除", "解除", "リセット")):
                return True
        return False

    def detect_button_point(
        self,
        frame: np.ndarray,
        roi_name: str,
        fallback_point_name: str,
        *,
        tpl_names: tuple[str, ...] = (),
        ocr_keywords: tuple[str, ...] = (),
    ) -> tuple[int, int]:
        """Locate a UI button via optional template, OCR verify, or YAML fallback point."""
        scale = self.mapper.metrics.scale
        roi_rect = self.mapper.get_roi(roi_name)
        roi = crop_roi(frame, roi_rect)
        for tpl_name in tpl_names:
            tpl = self._ui_tpl(tpl_name)
            if tpl is None:
                continue
            hit = match_template(roi, tpl, threshold=0.74, scale=scale)
            if hit is not None:
                abs_rect = _offset_rect(roi_rect, hit[1])
                return ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
        if ocr_keywords and LocalOcrEngine.is_available(self.server):
            txt, _ = LocalOcrEngine.read_line(roi, server=self.server)
            if any(kw in txt for kw in ocr_keywords):
                return ((roi_rect[0] + roi_rect[2]) // 2, (roi_rect[1] + roi_rect[3]) // 2)
        return self.mapper.get_point(fallback_point_name)

    # ------------------------------------------------------------------
    # 3. Box Grid Matching (Adaptive Scale for Servant Faces & CE Icons)
    # ------------------------------------------------------------------

    @staticmethod
    def _is_dimmed_in_party(card_patch: np.ndarray) -> bool:
        """Detect darkened '編成中 / 编队中' servant icons in the Box grid."""
        if card_patch.size == 0:
            return False
        hsv = cv2.cvtColor(card_patch, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        return mean_v < 92.0

    def _check_ce_mlb_star(
        self,
        frame: np.ndarray,
        ce_rect: Rect,
        *,
        matched_top_band: bool = False,
        matched_box_band: bool = False,
    ) -> bool:
        """Check whether a Craft Essence icon in Box is Max Limit Broken (MLB)."""
        return bool(
            self._check_ce_mlb_status(
                frame,
                ce_rect,
                matched_top_band=matched_top_band,
                matched_box_band=matched_box_band,
            )
        )

    def _check_ce_mlb_status(
        self,
        frame: np.ndarray,
        ce_rect: Rect,
        *,
        matched_top_band: bool = False,
        matched_box_band: bool = False,
    ) -> bool | None:
        """Return True (MLB), False (non-MLB), or None if the MLB diamond row is clipped off-screen.

        Supports:
        1. `matched_box_band=True`: true 128x128 `box_face` clean band `[y=0.22..0.54, x=0.14..0.88]`
           -> inspects the exact 4th limit-break diamond (`x=78%..97%, y=62%..79%`) for bright
           lime-yellow MLB glow, returning `None` when the card's diamond row is clipped at bottom.
        2. FGO CE Box 4 bright yellow-green limit-break diamonds in the card's lower-right band;
        3. Classic golden MLB star icon in the bottom-right corner (fallback & synthetic tests).
        """
        h, w = frame.shape[:2]
        cw = max(1, ce_rect[2] - ce_rect[0])
        ch = max(1, ce_rect[3] - ce_rect[1])

        if matched_box_band:
            card_w = cw / 0.74
            card_h = ch / 0.32
            card_x1 = round(ce_rect[0] - 0.14 * card_w)
            card_y1 = round(ce_rect[1] - 0.22 * card_h)
            if card_y1 + round(card_h * 0.77) > h - 4:
                return None  # Bottom-clipped card; MLB diamond row is cut off on this page
            d4_x1 = max(0, min(w - 1, card_x1 + round(card_w * 0.78)))
            d4_x2 = max(d4_x1 + 1, min(w, card_x1 + round(card_w * 0.97)))
            d4_y1 = max(0, min(h - 1, card_y1 + round(card_h * 0.62)))
            d4_y2 = max(d4_y1 + 1, min(h, card_y1 + round(card_h * 0.79)))
            d4 = frame[d4_y1:d4_y2, d4_x1:d4_x2]
            if d4.size > 0:
                hsv4 = cv2.cvtColor(d4, cv2.COLOR_BGR2HSV)
                lime4 = (
                    (hsv4[:, :, 0] >= 24)
                    & (hsv4[:, :, 0] <= 68)
                    & (hsv4[:, :, 1] >= 80)
                    & (hsv4[:, :, 2] >= 180)
                )
                if float(lime4.mean()) >= 0.045:
                    return True
            # Fallback for synthetic golden MLB dot (only when NOT a 5★ rarity star row)
            c_x1 = max(0, min(w - 1, card_x1 + round(card_w * 0.74)))
            c_x2 = max(c_x1 + 1, min(w, card_x1 + round(card_w * 1.02)))
            c_y1 = max(0, min(h - 1, card_y1 + round(card_h * 0.74)))
            c_y2 = max(c_y1 + 1, min(h, card_y1 + round(card_h * 1.02)))
            corner = frame[c_y1:c_y2, c_x1:c_x2]
            if corner.size > 0:
                star_tpl = self._ui_tpl("full_equip_star.png")
                if star_tpl is not None:
                    for mul in (0.75, 0.9, 1.05, 1.2):
                        if (
                            match_template(
                                corner,
                                star_tpl,
                                threshold=0.72,
                                scale=self.mapper.metrics.scale * mul,
                            )
                            is not None
                        ):
                            return True
                l_x1 = max(0, min(w - 1, card_x1 + round(card_w * 0.42)))
                l_x2 = max(l_x1 + 1, min(w, card_x1 + round(card_w * 0.72)))
                l_y1 = max(0, min(h - 1, card_y1 + round(card_h * 0.78)))
                l_y2 = max(l_y1 + 1, min(h, card_y1 + round(card_h * 0.94)))
                star_row = frame[l_y1:l_y2, l_x1:l_x2]
                has_rarity_stars = False
                if star_row.size > 0:
                    shsv = cv2.cvtColor(star_row, cv2.COLOR_BGR2HSV)
                    sgold = (
                        (shsv[:, :, 0] >= 14)
                        & (shsv[:, :, 0] <= 34)
                        & (shsv[:, :, 1] >= 140)
                        & (shsv[:, :, 2] >= 180)
                    )
                    has_rarity_stars = float(sgold.mean()) >= 0.08
                if not has_rarity_stars:
                    chsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
                    gold = (
                        (chsv[:, :, 0] >= 16)
                        & (chsv[:, :, 0] <= 34)
                        & (chsv[:, :, 1] >= 150)
                        & (chsv[:, :, 2] >= 200)
                    )
                    if float(gold.mean()) >= 0.045:
                        return True
            return False

        # 1) 4-diamond yellow-green MLB band in FGO CE Box card (sits below the art crop)
        if matched_top_band:
            dy1 = max(0, min(h - 1, ce_rect[3] + round(cw * 0.15)))
            dy2 = max(dy1 + 1, min(h, ce_rect[3] + round(cw * 0.46)))
            dx1 = max(0, min(w - 1, ce_rect[0] + round(cw * 0.22)))
            dx2 = max(dx1 + 1, min(w, ce_rect[2] + round(cw * 0.04)))
        else:
            dy1 = max(0, min(h - 1, ce_rect[1] + round(ch * 0.72)))
            dy2 = max(dy1 + 1, min(h, ce_rect[3] + round(ch * 0.60)))
            dx1 = max(0, min(w - 1, ce_rect[0] + round(cw * 0.22)))
            dx2 = max(dx1 + 1, min(w, ce_rect[2] + round(cw * 0.15)))

        d_patch = frame[dy1:dy2, dx1:dx2]
        if d_patch.size > 0:
            hsv_d = cv2.cvtColor(d_patch, cv2.COLOR_BGR2HSV)
            # Calibrated on live JP MLB (dens 0.076..0.088, span 0.72) vs non-MLB (0.0, 0.0)
            green_mlb = (
                (hsv_d[:, :, 0] >= 30)
                & (hsv_d[:, :, 0] <= 75)
                & (hsv_d[:, :, 1] >= 75)
                & (hsv_d[:, :, 2] >= 180)
            )
            density = float(green_mlb.mean())
            col_hits = np.where(green_mlb.any(axis=0))[0]
            span_ratio = (
                float(col_hits[-1] - col_hits[0]) / max(1, d_patch.shape[1])
                if len(col_hits) >= 2
                else 0.0
            )
            if density >= 0.035 and span_ratio >= 0.50:
                return True

        # 2) Fallback: golden MLB star badge in bottom-right corner
        sx1 = max(0, min(w - 1, ce_rect[0] + round(cw * 0.55)))
        sy1 = max(0, min(h - 1, ce_rect[1] + round(ch * 0.65)))
        sx2 = max(sx1 + 1, min(w, ce_rect[2] + round(cw * 0.35)))
        sy2 = max(sy1 + 1, min(h, ce_rect[3] + round(ch * 0.35)))
        corner = frame[sy1:sy2, sx1:sx2]
        if corner.size == 0:
            return False

        star_tpl = self._ui_tpl("full_equip_star.png")
        if star_tpl is not None:
            for mul in (0.75, 0.9, 1.05, 1.2):
                if (
                    match_template(
                        corner,
                        star_tpl,
                        threshold=0.72,
                        scale=self.mapper.metrics.scale * mul,
                    )
                    is not None
                ):
                    return True

        hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 16)
            & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 200)
        )
        return float(gold.mean()) >= 0.045

    def find_servant_in_box(
        self,
        frame: np.ndarray,
        svt_id: int,
        *,
        exclude_in_party: bool = False,
        threshold: float = 0.72,
    ) -> BoxSearchOutcome:
        """Search all cached ascension/costume faces of `svt_id` across the Box grid."""
        outcome = BoxSearchOutcome()
        face_paths = self.atlas_cache.list_entity_assets("servant", svt_id, "faces")
        if not face_paths:
            return outcome

        grid_rect = self.mapper.get_roi("box_grid")
        grid_roi = crop_roi(frame, grid_rect)
        if grid_roi.size == 0 or self.mapper.metrics.scale <= 0:
            return outcome

        base_scale = self.mapper.metrics.scale
        # 1.85 = 6-column JP/CN large grid (237px card on 1080p); 1.55/1.30 = 7/8-col; 1.0 = native
        scale_candidates = (1.85, 1.55, 1.30, 1.0, 2.05)

        best_match: BoxMatch | None = None
        for variant_key, path in face_paths.items():
            tpl = load_image(path)
            if tpl is None:
                continue
            th, tw = tpl.shape[:2]
            # Upper-middle face crop avoids top 'NEW! Lv.xx' and bottom 'COST / はずす' overlays
            crop = tpl[int(th * 0.18) : int(th * 0.64), int(tw * 0.16) : int(tw * 0.84)]
            for sc in scale_candidates:
                hits = match_template_all(
                    grid_roi,
                    crop,
                    threshold=max(0.45, threshold - 0.15),
                    scale=base_scale * sc,
                    max_hits=6,
                )
                for score, local_rect in hits:
                    outcome.best_raw_score = max(outcome.best_raw_score, score)
                    if score < threshold:
                        continue
                    abs_rect = _offset_rect(grid_rect, local_rect)
                    dimmed = self._is_dimmed_in_party(crop_roi(frame, abs_rect))
                    if exclude_in_party and dimmed:
                        continue
                    cx = (abs_rect[0] + abs_rect[2]) // 2
                    cy = (abs_rect[1] + abs_rect[3]) // 2
                    cand = BoxMatch(
                        click_pos=(cx, cy),
                        rect=abs_rect,
                        score=score,
                        variant_key=variant_key,
                        is_in_party=dimmed,
                    )
                    if best_match is None or cand.score > best_match.score:
                        best_match = cand
            if best_match is not None and best_match.score >= 0.85:
                break

        if best_match is not None:
            outcome.match = best_match
            outcome.boxes.append(
                DetectionBox(
                    label=f"SVT #{svt_id} ({best_match.variant_key})",
                    rect=best_match.rect,
                    score=best_match.score,
                    category="ui",
                    color_bgr=COLOR_BOX_MATCH,
                )
            )
        return outcome

    def _is_ce_equipped_in_box(
        self, frame: np.ndarray, ce_rect: Rect, *, matched_top_band: bool = False
    ) -> bool:
        """Detect whether a CE card in CE Box is already equipped on another servant ('装備中')."""
        card_patch = crop_roi(frame, ce_rect)
        if self._is_dimmed_in_party(card_patch):
            return True

        h, w = frame.shape[:2]
        cw = max(1, ce_rect[2] - ce_rect[0])
        ch = max(1, ce_rect[3] - ce_rect[1])
        if matched_top_band:
            ry1 = max(0, min(h - 1, ce_rect[3] - round(cw * 0.05)))
            ry2 = max(ry1 + 1, min(h, ce_rect[3] + round(cw * 0.34)))
        else:
            ry1 = max(0, min(h - 1, ce_rect[1] + round(ch * 0.38)))
            ry2 = max(ry1 + 1, min(h, ce_rect[1] + round(ch * 0.80)))
        rx1 = max(0, min(w - 1, ce_rect[0]))
        rx2 = max(rx1 + 1, min(w, ce_rect[2]))
        ribbon = frame[ry1:ry2, rx1:rx2]
        if ribbon.size == 0:
            return False

        hsv = cv2.cvtColor(ribbon, cv2.COLOR_BGR2HSV)
        dark_mask = hsv[:, :, 2] < 55
        max_row_dark = float(dark_mask.mean(axis=1).max()) if dark_mask.shape[0] > 0 else 0.0
        dark_ratio = float((hsv[:, :, 2] < 45).mean())
        white_ratio = float(((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 45)).mean())
        if max_row_dark >= 0.55 and dark_ratio >= 0.24 and white_ratio >= 0.045:
            return True

        if max_row_dark >= 0.45 and LocalOcrEngine.is_available(self.server):
            txt, _ = LocalOcrEngine.read_line(ribbon, server=self.server)
            if any(k in txt for k in ("装備中", "装备中", "裝備中")):
                return True
        return False

    def _get_ce_box_template_paths(self, ce_id: int) -> tuple[dict[str, Path], bool]:
        """Return `(paths, is_box_face)` preferring true 128x128 `box_face` over `equip_face`."""
        box_paths = self.atlas_cache.list_entity_assets("equip", ce_id, "box_face")
        if box_paths:
            return box_paths, True
        return self.atlas_cache.list_entity_assets("equip", ce_id, "equip_face"), False

    @staticmethod
    def _build_ce_box_crops(
        tpl: np.ndarray, *, is_box_face: bool
    ) -> list[tuple[np.ndarray, Literal["box_band", "top_band", "full"]]]:
        """Build overlay-dodging crops for CE Box matching.

        For true 128x128 `box_face` icons, the clean upper-middle band `[y=0.22..0.54, x=0.14..0.88]`
        sits strictly below 'NEW! Lv.100/100' and strictly above 'COST 12 / 4 LB diamonds / ★★★★★',
        yielding 0.94..0.98 correlation on live FGO CE Box cards.
        """
        th, tw = tpl.shape[:2]
        if is_box_face and tw < int(th * 1.4):
            return [
                (
                    tpl[int(th * 0.22) : int(th * 0.54), int(tw * 0.14) : int(tw * 0.88)],
                    "box_band",
                ),
                (
                    tpl[int(th * 0.14) : int(th * 0.80), int(tw * 0.12) : int(tw * 0.78)],
                    "full",
                ),
            ]
        crops: list[tuple[np.ndarray, Literal["box_band", "top_band", "full"]]] = [
            (tpl[int(th * 0.14) : int(th * 0.80), int(tw * 0.12) : int(tw * 0.78)], "full"),
        ]
        if tw >= int(th * 1.4):
            crops.insert(
                0,
                (tpl[int(th * 0.10) : int(th * 0.52), int(tw * 0.10) : int(tw * 0.88)], "top_band"),
            )
        return crops

    def find_ce_in_box(
        self,
        frame: np.ndarray,
        ce_id: int,
        *,
        require_mlb: bool = False,
        exclude_in_party: bool = False,
        threshold: float = 0.76,
    ) -> BoxSearchOutcome:
        """Search cached `box_face` (128x128) or fallback `equip_face` templates across the CE Box grid."""
        outcome = BoxSearchOutcome()
        ce_paths, is_box_face = self._get_ce_box_template_paths(ce_id)
        if not ce_paths:
            return outcome

        rois_cfg = self.mapper.layout.get("rois", {})
        grid_roi_name = "ce_box_grid" if "ce_box_grid" in rois_cfg else "box_grid"
        grid_rect = self.mapper.get_roi(grid_roi_name)
        grid_roi = crop_roi(frame, grid_rect)
        if grid_roi.size == 0 or self.mapper.metrics.scale <= 0:
            return outcome

        base_scale = self.mapper.metrics.scale
        # 1.85 = 6-col large CE grid (237px card on 1080p); 1.65 = 7-col; 1.45/1.30 = 8-col
        scale_candidates = (1.85, 1.65, 2.00, 1.45, 1.30, 1.0)

        def _ce_rank(m: BoxMatch) -> tuple[bool, bool, float]:
            # Always prefer unequipped copies over equipped ones; when MLB is NOT required,
            # prefer non-MLB copies so any remaining MLB copy stays free for other slots.
            mlb_pref = m.is_mlb if require_mlb else (not m.is_mlb)
            return (not m.is_in_party, mlb_pref, m.score)

        best_match: BoxMatch | None = None
        for variant_key, path in ce_paths.items():
            tpl = load_image(path)
            if tpl is None:
                continue
            crops = self._build_ce_box_crops(tpl, is_box_face=is_box_face)

            for crop, crop_kind in crops:
                is_top_band = crop_kind == "top_band"
                is_box_band = crop_kind == "box_band"
                scales = (1.85, 2.05, 1.65, 1.35) if is_top_band else scale_candidates
                min_cc = max(threshold, 0.78) if is_top_band else threshold
                min_color = 0.72 if is_top_band else 0.70
                min_combined = 0.77 if is_top_band else 0.75
                for sc in scales:
                    hits = match_template_all(
                        grid_roi,
                        crop,
                        threshold=max(0.45, min_cc - 0.15),
                        scale=base_scale * sc,
                        max_hits=8,
                    )
                    for score, local_rect in hits:
                        abs_rect = _offset_rect(grid_rect, local_rect)
                        patch = crop_roi(frame, abs_rect)
                        color_sim = ce_color_similarity(patch, crop, allow_dimmed=True)
                        combined = 0.55 * float(score) + 0.45 * color_sim
                        outcome.best_raw_score = max(outcome.best_raw_score, combined)
                        if score < min_cc or color_sim < min_color or combined < min_combined:
                            continue
                        is_equipped = self._is_ce_equipped_in_box(
                            frame, abs_rect, matched_top_band=(is_top_band or is_box_band)
                        )
                        if exclude_in_party and is_equipped:
                            continue
                        mlb_status = self._check_ce_mlb_status(
                            frame,
                            abs_rect,
                            matched_top_band=is_top_band,
                            matched_box_band=is_box_band,
                        )
                        is_mlb = bool(mlb_status)
                        if require_mlb and not is_mlb:
                            if mlb_status is False:
                                outcome.found_non_mlb = True
                            continue
                        cx = (abs_rect[0] + abs_rect[2]) // 2
                        cy = (abs_rect[1] + abs_rect[3]) // 2
                        cand = BoxMatch(
                            click_pos=(cx, cy),
                            rect=abs_rect,
                            score=combined,
                            variant_key=variant_key,
                            is_in_party=is_equipped,
                            is_mlb=is_mlb,
                        )
                        if best_match is None or _ce_rank(cand) > _ce_rank(best_match):
                            best_match = cand
                if (
                    best_match is not None
                    and not best_match.is_in_party
                    and (require_mlb or not best_match.is_mlb)
                    and best_match.score >= 0.85
                ):
                    break
            if (
                best_match is not None
                and not best_match.is_in_party
                and (require_mlb or not best_match.is_mlb)
                and best_match.score >= 0.85
            ):
                break

        # Fallback for normal-slot transfers when an equipped CE's middle band is occluded by
        # FGO's black '装備中 <Servant>' banner (y=0.38..0.64): match the uncovered upper strip!
        if best_match is None and not exclude_in_party and is_box_face:
            for variant_key, path in ce_paths.items():
                tpl = load_image(path)
                if tpl is None:
                    continue
                th, tw = tpl.shape[:2]
                upper = tpl[int(th * 0.16) : int(th * 0.38), int(tw * 0.14) : int(tw * 0.88)]
                for sc in (1.85, 1.65, 2.00):
                    hits = match_template_all(
                        grid_roi,
                        upper,
                        threshold=max(0.76, threshold),
                        scale=base_scale * sc,
                        max_hits=4,
                    )
                    for score, local_rect in hits:
                        abs_rect = _offset_rect(grid_rect, local_rect)
                        patch = crop_roi(frame, abs_rect)
                        color_sim = ce_color_similarity(patch, upper, allow_dimmed=True)
                        combined = 0.55 * float(score) + 0.45 * color_sim
                        outcome.best_raw_score = max(outcome.best_raw_score, combined)
                        if color_sim < 0.72 or combined < 0.78:
                            continue
                        # Reconstruct card center below the upper strip
                        cw = max(1, abs_rect[2] - abs_rect[0])
                        ch = max(1, abs_rect[3] - abs_rect[1])
                        card_w = cw / 0.74
                        card_h = ch / 0.22
                        card_x1 = round(abs_rect[0] - 0.14 * card_w)
                        card_y1 = round(abs_rect[1] - 0.16 * card_h)
                        cx = card_x1 + round(card_w * 0.50)
                        cy = card_y1 + round(card_h * 0.50)
                        cand = BoxMatch(
                            click_pos=(cx, cy),
                            rect=abs_rect,
                            score=combined,
                            variant_key=variant_key,
                            is_in_party=True,
                            is_mlb=True,
                        )
                        if best_match is None or cand.score > best_match.score:
                            best_match = cand
                    if best_match is not None and best_match.score >= 0.86:
                        break
                if best_match is not None and best_match.score >= 0.86:
                    break

        if best_match is not None:
            outcome.match = best_match
            tag = " MLB" if best_match.is_mlb else ""
            outcome.boxes.append(
                DetectionBox(
                    label=f"CE #{ce_id}{tag}",
                    rect=best_match.rect,
                    score=best_match.score,
                    category="ui",
                    color_bgr=COLOR_BOX_MATCH,
                )
            )
        return outcome

    def _match_mc_in_roi(
        self,
        frame: np.ndarray,
        roi_name: str,
        mc_id: int,
        *,
        scales: tuple[float, ...],
        crop_bottom_ratio: float = 1.0,
        threshold: float = 0.68,
    ) -> BoxSearchOutcome:
        outcome = BoxSearchOutcome()
        item_paths = self.atlas_cache.list_entity_assets("mc", mc_id, "item")
        if not item_paths or roi_name not in self.mapper.layout.get("rois", {}):
            return outcome

        roi_rect = self.mapper.get_roi(roi_name)
        roi_raw = crop_roi(frame, roi_rect)
        base_scale = self.mapper.metrics.scale
        if roi_raw.size == 0 or base_scale <= 0:
            return outcome

        if abs(base_scale - 1.0) > 1e-3:
            roi = cv2.resize(
                roi_raw,
                (
                    max(8, round(roi_raw.shape[1] / base_scale)),
                    max(8, round(roi_raw.shape[0] / base_scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw

        best_match: BoxMatch | None = None
        for variant_key, path in item_paths.items():
            raw_bytes = np.fromfile(str(path), dtype=np.uint8)
            if raw_bytes.size == 0:
                continue
            rgba = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.ndim != 3:
                continue
            if rgba.shape[2] == 4:
                alpha = rgba[:, :, 3]
                ys, xs = np.where(alpha > 20)
                if ys.size == 0:
                    continue
                bgr = rgba[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1, :3]
                msk = (
                    alpha[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                    > 180
                ).astype(np.uint8) * 255
                msk = cv2.erode(msk, np.ones((5, 5), np.uint8), iterations=1)
                if int((msk > 0).sum()) < 40:
                    msk = None
            else:
                bgr = rgba[:, :, :3]
                msk = None

            if crop_bottom_ratio < 0.99:
                cut_h = max(12, round(bgr.shape[0] * crop_bottom_ratio))
                bgr = bgr[:cut_h, :]
                if msk is not None:
                    msk = msk[:cut_h, :]

            for sc in scales:
                hit = match_template(
                    roi,
                    bgr,
                    mask=msk,
                    threshold=max(0.45, threshold - 0.15),
                    scale=sc,
                )
                if hit is None:
                    continue
                score, local_rect = hit
                outcome.best_raw_score = max(outcome.best_raw_score, score)
                if score < threshold:
                    continue
                lx1 = round(local_rect[0] * base_scale)
                ly1 = round(local_rect[1] * base_scale)
                lx2 = round(local_rect[2] * base_scale)
                ly2 = round(local_rect[3] * base_scale)
                abs_rect = _offset_rect(roi_rect, (lx1, ly1, lx2, ly2))
                cand = BoxMatch(
                    click_pos=(
                        (abs_rect[0] + abs_rect[2]) // 2,
                        (abs_rect[1] + abs_rect[3]) // 2,
                    ),
                    rect=abs_rect,
                    score=score,
                    variant_key=variant_key,
                )
                if best_match is None or cand.score > best_match.score:
                    best_match = cand
            if best_match is not None and best_match.score >= 0.90:
                break

        if best_match is not None:
            outcome.match = best_match
            outcome.boxes.append(
                DetectionBox(
                    label=f"MC #{mc_id}",
                    rect=best_match.rect,
                    score=best_match.score,
                    category="ui",
                    color_bgr=COLOR_BOX_MATCH,
                )
            )
        return outcome

    def is_mystic_code_preview_selected(self, frame: np.ndarray, mc_id: int) -> tuple[bool, float]:
        """Check whether the large preview box on the Mystic Code screen already shows `mc_id`."""
        outcome = self._match_mc_in_roi(
            frame,
            "mc_preview_icon",
            mc_id,
            scales=(1.35, 1.25, 1.45, 1.15),
            crop_bottom_ratio=1.0,
            threshold=0.76,
        )
        return outcome.match is not None, round(outcome.best_raw_score, 3)

    def find_mystic_code_in_selector(
        self, frame: np.ndarray, mc_id: int, *, threshold: float = 0.78
    ) -> BoxSearchOutcome:
        """Search cached Mystic Code `item` icons inside the bottom Mystic Code carousel strip."""
        return self._match_mc_in_roi(
            frame,
            "mc_select_list",
            mc_id,
            scales=(0.72, 0.78, 0.65, 0.85),
            crop_bottom_ratio=0.78,
            threshold=threshold,
        )

    def is_total_cost_exceeded(self, frame: np.ndarray, *, on_box_screen: bool = False) -> bool:
        """Detect red over-limit TOTAL COST digits on either Team screen or Box screen."""
        vrect = (330, 150, 660, 230) if on_box_screen else (1360, 1000, 1620, 1075)
        anchor = "left" if on_box_screen else "start"
        patch = crop_roi(frame, self.mapper.map_rect(vrect, anchor))
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        # FGO turns the TOTAL COST numerator bright red/crimson when over party cost limit
        red = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 175)
        )
        return float(red.mean()) >= 0.015

    def read_total_cost(
        self, frame: np.ndarray, *, on_box_screen: bool = False
    ) -> tuple[int, int] | None:
        """OCR `(current_cost, max_cost)` from Team Confirmation screen or CE Box screen."""
        roi_name = "box_total_cost" if on_box_screen else "team_total_cost"
        rois_cfg = self.mapper.layout.get("rois", {})
        if roi_name in rois_cfg:
            roi_rect = self.mapper.get_roi(roi_name)
        else:
            vrect = (345, 145, 705, 235) if on_box_screen else (1355, 992, 1625, 1076)
            anchor = "left" if on_box_screen else "start"
            roi_rect = self.mapper.map_rect(vrect, anchor)
        patch = crop_roi(frame, roi_rect)
        if patch.size == 0:
            return None
        return LocalOcrEngine.read_cost_fraction(patch, server=self.server)

    @staticmethod
    def _merge_filter_modal_button_boxes(
        boxes: list[tuple[str, Rect, float]], scale: float
    ) -> list[tuple[str, Rect, float]]:
        """Merge stacked 2-line OCR boxes inside the same FGO filter button before classification.

        In FGO's 4-column filter modal, long effect labels wrap onto 2 lines (e.g. '強化成功' +
        '率アップ' or '絆ポイント' + '獲得量アップ'). Merging lines inside the same button
        prevents wrapped Line-2 fragments ('率アップ', '量アップ', '件アップ') from masquerading
        as standalone 4-char '<kanji>アップ' labels, and centers the tap coordinate on the button.
        """
        if len(boxes) <= 1:
            return list(boxes)
        ordered = sorted(boxes, key=lambda b: (b[1][1], b[1][0]))
        max_dx = max(24, round(125 * scale))
        max_gap_y = max(10, round(28 * scale))
        max_cy_dist = max(20, round(58 * scale))

        merged: list[tuple[str, Rect, float]] = []
        used = [False] * len(ordered)
        for i, (txt_i, rect_i, sc_i) in enumerate(ordered):
            if used[i]:
                continue
            used[i] = True
            cur_txt = txt_i
            x1, y1, x2, y2 = rect_i
            cur_sc = sc_i
            # Iteratively attach at most 1-2 directly-below stacked lines in the same button
            for _ in range(2):
                cx_cur = (x1 + x2) // 2
                cy_cur = (y1 + y2) // 2
                best_j: int | None = None
                best_dy = 10**9
                for j in range(i + 1, len(ordered)):
                    if used[j]:
                        continue
                    _txt_j, rj, _sc_j = ordered[j]
                    cx_j = (rj[0] + rj[2]) // 2
                    cy_j = (rj[1] + rj[3]) // 2
                    gap_y = rj[1] - y2
                    dy_c = cy_j - cy_cur
                    if (
                        abs(cx_j - cx_cur) <= max_dx
                        and -round(10 * scale) <= gap_y <= max_gap_y
                        and 0 < dy_c <= max_cy_dist
                        and dy_c < best_dy
                    ):
                        best_dy = dy_c
                        best_j = j
                if best_j is None:
                    break
                used[best_j] = True
                txt_j, rj, sc_j = ordered[best_j]
                cur_txt = f"{cur_txt}{txt_j}"
                x1 = min(x1, rj[0])
                y1 = min(y1, rj[1])
                x2 = max(x2, rj[2])
                y2 = max(y2, rj[3])
                cur_sc = min(cur_sc, sc_j)
            merged.append((cur_txt, (x1, y1, x2, y2), cur_sc))
        return merged

    @staticmethod
    def _is_reward_bonus_anchor(text: str) -> bool:
        """Return True for sibling reward-bonus buttons next to '絆アップ' in FGO's CE Filter."""
        cleaned = (
            unicodedata.normalize("NFKC", text or "")
            .strip()
            .replace(" ", "")
            .replace("\u3000", "")
            .lower()
        )
        if not cleaned:
            return False
        return any(
            kw in cleaned
            for kw in (
                "qp",
                "マスターexp",
                "マスタexp",
                "魔術礼装exp",
                "魔術礼装",
                "フレンドポイント",
                "フレンドp",
                "fpアップ",
                "fp獲得",
                "ドロップ",
                "御主经验",
                "魔术礼装经验",
                "友情点",
                "掉落",
            )
        )

    @staticmethod
    def _is_bond_up_filter_label(
        text: str, *, allow_jp_oov_kanji: bool = False
    ) -> bool:
        """Return True for FGO CE filter '絆アップ / 牵绊提升' (excluding servant '絆礼装').

        Note: `japan_PP-OCRv3_rec_infer.onnx` omits the kanji '絆' from its character dictionary,
        so callers query both `CN` (ch_PP-OCRv4, which includes '绊') and `JP` models, gating
        JP OOV single-kanji fallback strictly on reward-bonus sibling anchors.
        """
        cleaned = (
            unicodedata.normalize("NFKC", text or "")
            .strip()
            .replace(" ", "")
            .replace("\u3000", "")
            .lower()
        )
        if not cleaned:
            return False
        # Explicitly reject '絆礼装 / 羁绊礼装 / 牵绊礼装' (Lv10 servant-exclusive CEs) & headers
        if any(
            bad in cleaned
            for bad in ("礼装", "禮裝", "礼裝", "装備", "装备", "種別", "种类", "所持", "持有")
        ):
            return False
        has_bond = any(k in cleaned for k in ("絆", "绊", "羁绊", "牵绊", "羈絆", "牽絆"))
        if has_bond:
            # In FGO's CE filter modal, once '絆礼装' (under 種別) is excluded, any '絆/绊'
            # label inside the '効果' section is the Bond-Up CE filter (even if CN OCR mangles
            # trailing katakana 'アップ' into 'アッブ' / '7ッブ').
            if cleaned in ("絆", "绊", "羁绊", "牵绊", "羈絆", "牽絆"):
                return True
            if len(cleaned) <= 12:
                return True
            return any(
                k in cleaned
                for k in (
                    "アップ",
                    "アッブ",
                    "up",
                    "ポイント",
                    "獲得",
                    "ボーナス",
                    "bonus",
                    "exp",
                    "増",
                    "增",
                    "提升",
                    "加成",
                    "获得",
                    "点数",
                    "增加",
                    "量",
                    "值",
                    "经验",
                    "經驗",
                )
            )

        # Fallback for JP PP-OCRv3 where '絆' is OOV and substituted by 1 visually-similar kanji
        # (e.g. '絆アップ' -> '綿アップ' / '紳アップ' / '件アップ', or '絆ポイント獲得量アップ').
        # Callers MUST only enable `allow_jp_oov_kanji` when a Reward-Bonus sibling button
        # ('QP', 'マスターEXP', '魔術礼装EXP', 'フレンドポイント', 'ドロップ') is nearby!
        if allow_jp_oov_kanji:
            combat_stat_kanji = frozenset(
                "攻防体命星宝毒呪焼率量性力度数値能効威耐特倍強弱条無必回復即死毎被与自味敵獲得増減全装礼"
            )
            for suffix in (
                "ポイント獲得量アップ",
                "ポイントアップ",
                "獲得量アップ",
                "獲得アップ",
                "ポイント",
                "アップ",
            ):
                if cleaned.endswith(suffix):
                    prefix = cleaned[: -len(suffix)]
                    if (
                        len(prefix) == 1
                        and "\u4e00" <= prefix <= "\u9fff"
                        and prefix not in combat_stat_kanji
                    ):
                        return True
        return False

    def is_filter_button_blue(self, frame: np.ndarray, pt: tuple[int, int]) -> bool:
        """Return True if the FGO filter toggle around `pt` shows the unselected blue button fill."""
        scale = max(0.2, self.mapper.metrics.scale)
        rx = max(8, round(46 * scale))
        ry = max(6, round(24 * scale))
        patch = crop_roi(frame, (pt[0] - rx, pt[1] - ry, pt[0] + rx, pt[1] + ry))
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        blue = (
            (hsv[:, :, 0] >= 92)
            & (hsv[:, :, 0] <= 132)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 70)
        )
        return float(blue.mean()) >= 0.25

    def is_filter_button_selected(self, frame: np.ndarray, pt: tuple[int, int]) -> bool:
        """Return True if the FGO filter toggle around `pt` shows selected bright-white or orange/gold fill."""
        scale = max(0.2, self.mapper.metrics.scale)
        rx = max(8, round(46 * scale))
        ry = max(6, round(24 * scale))
        patch = crop_roi(frame, (pt[0] - rx, pt[1] - ry, pt[0] + rx, pt[1] + ry))
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] <= 68) & (hsv[:, :, 2] >= 180)
        orange_gold = (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 170)
        return float((white | orange_gold).mean()) >= 0.25

    def is_filter_button_toggled_from_blue(
        self, before_frame: np.ndarray, after_frame: np.ndarray, pt: tuple[int, int]
    ) -> bool:
        """Return True if tapping an unselected blue filter pill visibly toggled it ON."""
        if self.is_filter_button_selected(after_frame, pt):
            return True
        if self.is_filter_button_blue(after_frame, pt):
            return False
        scale = max(0.2, self.mapper.metrics.scale)
        rx = max(8, round(46 * scale))
        ry = max(6, round(24 * scale))
        rect = (pt[0] - rx, pt[1] - ry, pt[0] + rx, pt[1] + ry)
        b_patch = crop_roi(before_frame, rect)
        a_patch = crop_roi(after_frame, rect)
        if b_patch.size == 0 or a_patch.size != b_patch.size:
            return False
        diff = float(np.abs(a_patch.astype(np.float32) - b_patch.astype(np.float32)).mean())
        return diff >= 15.0

    def is_bottom_right_loading_or_connecting(self, frame: np.ndarray) -> bool:
        """Return True if bottom-right FGO 'Loading...' / 'Connecting...' or TIPS loading is visible."""
        if self.battle_vision.is_stage(frame, "connecting") or self.battle_vision.is_stage(
            frame, "loading"
        ):
            return True
        if not LocalOcrEngine.is_available(self.server):
            return False
        br_rect = self.mapper.map_rect((1260, 955, 1915, 1078), "connecting")
        br_roi = crop_roi(frame, br_rect)
        if br_roi.size == 0:
            return False
        # Fast gate: bottom-right Loading/Connecting text always contains bright white glyphs
        hsv = cv2.cvtColor(br_roi, cv2.COLOR_BGR2HSV)
        if int(((hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 195)).sum()) < 20:
            return False
        keywords = ("loading", "connecting", "通信中", "読み込み", "加载", "连接中", "载入")
        for text, _rect, _score in LocalOcrEngine.read_boxes(br_roi, server=self.server):
            low = unicodedata.normalize("NFKC", text or "").strip().lower()
            if any(kw in low for kw in keywords):
                return True
        return False

    @staticmethod
    def is_transition_dark_frame(frame: np.ndarray) -> bool:
        """Return True if the frame is a black/dim fade transition screen between FGO views."""
        if frame is None or frame.size == 0:
            return True
        return float(frame.mean()) < 22.0

    def detect_party_edit_button(self, frame: np.ndarray) -> tuple[int, int]:
        """Locate the magenta 'パーティ編集 / 队伍编辑' button on Team Confirmation or Edit screen.

        Automatically handles its horizontal shift between saved 'パーティ確認' (x≈561) and
        unsaved 'パーティ編成' after servant edits (x≈518), while staying right of 'キャンセル'.
        """
        scale = max(0.2, self.mapper.metrics.scale)
        # 1) OCR inside bottom toolbar right of 'キャンセル' (x=390..660, y=955..1075)
        bar_rect = self.mapper.map_rect((390, 955, 660, 1075), "left")
        bar_roi = crop_roi(frame, bar_rect)
        if bar_roi.size > 0 and LocalOcrEngine.is_available(self.server):
            for text, rect, _score in LocalOcrEngine.read_boxes(bar_roi, server=self.server):
                cleaned = self._clean_filter_ocr_text(text)
                if any(
                    kw in cleaned
                    for kw in ("パーティ編集", "編集", "队伍编辑", "编队编辑", "编成编辑")
                ):
                    abs_rect = _offset_rect(bar_rect, rect)
                    return (
                        (abs_rect[0] + abs_rect[2]) // 2,
                        (abs_rect[1] + abs_rect[3]) // 2,
                    )

        # 2) Unique magenta/pink button contour inside (400, 960, 650, 1072)
        pink_rect = self.mapper.map_rect((400, 960, 650, 1072), "left")
        pink_roi = crop_roi(frame, pink_rect)
        if pink_roi.size > 0:
            hsv = cv2.cvtColor(pink_roi, cv2.COLOR_BGR2HSV)
            pink_mask = (
                ((hsv[:, :, 0] >= 150) | (hsv[:, :, 0] <= 5))
                & (hsv[:, :, 1] >= 120)
                & (hsv[:, :, 2] >= 120)
            ).astype(np.uint8) * 255
            contours, _ = cv2.findContours(pink_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_box: tuple[int, int, int, int] | None = None
            best_area = 0
            min_w = max(24, round(68 * scale))
            min_h = max(20, round(50 * scale))
            for cnt in contours:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if bw >= min_w and bh >= min_h and (bw * bh) > best_area:
                    best_area = bw * bh
                    best_box = (bx, by, bw, bh)
            if best_box is not None:
                bx, by, bw, bh = best_box
                return (
                    pink_rect[0] + bx + bw // 2,
                    pink_rect[1] + by + bh // 2,
                )

        # 3) State-aware calibrated YAML fallback
        if self.is_team_edit_pending_decide(frame):
            if "team_party_edit_btn_unsaved" in self.mapper.layout.get("points", {}):
                return self.mapper.get_point("team_party_edit_btn_unsaved")
            return self.mapper.map_point((518, 1017), "left")
        if "team_party_edit_btn" in self.mapper.layout.get("points", {}):
            return self.mapper.get_point("team_party_edit_btn")
        return self.mapper.map_point((561, 1017), "left")

    def detect_party_edit_clear_ces_button(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate 'パーティの概念礼装をすべて解除' inside the open 'パーティ編集' modal.

        Strictly rejects '解散' buttons so it can never accidentally disband a party.
        """
        modal_rect = self.mapper.map_rect((240, 100, 1680, 940), "center")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None
        scale = max(0.2, self.mapper.metrics.scale)

        # 1) OCR verification on the modal body (supports 2-line wrapped JP/CN labels)
        if LocalOcrEngine.is_available(self.server):
            raw_boxes = LocalOcrEngine.read_boxes(modal_roi, server=self.server)
            if raw_boxes:
                merged = self._merge_filter_modal_button_boxes(raw_boxes, scale)
                for text, rect, _score in merged:
                    cleaned = self._clean_filter_ocr_text(text)
                    if "解散" in cleaned:
                        continue
                    if (
                        ("概念礼装" in cleaned and "解除" in cleaned)
                        or ("礼装" in cleaned and ("解除" in cleaned or "卸除" in cleaned))
                        or "すべて解除" in cleaned
                        or "全部解除" in cleaned
                    ):
                        abs_rect = _offset_rect(modal_rect, rect)
                        return (
                            (abs_rect[0] + abs_rect[2]) // 2,
                            (abs_rect[1] + abs_rect[3]) // 2,
                        )

        # 2) Structural fallback: confirm the 5-pill Party Edit modal layout (including mid-right
        # white pill at (991..1493, 541..633) and bottom-center Cancel at (775..1146, 808..890))
        hsv = cv2.cvtColor(modal_roi, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] <= 35) & (hsv[:, :, 2] >= 205)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(white)
        mid_right_hit = False
        bottom_cancel_hit = False
        wide_pills = 0
        for i in range(1, n_lbl):
            x, y, w, h, _ = stats[i]
            if w < round(220 * scale) or h < round(45 * scale):
                continue
            wide_pills += 1
            acx = modal_rect[0] + x + w // 2
            acy = modal_rect[1] + y + h // 2
            mr_pt = self.mapper.map_point((1242, 587), "center")
            cn_pt = self.mapper.map_point((960, 849), "center")
            if abs(acx - mr_pt[0]) <= round(90 * scale) and abs(acy - mr_pt[1]) <= round(
                45 * scale
            ):
                mid_right_hit = True
            if abs(acx - cn_pt[0]) <= round(90 * scale) and abs(acy - cn_pt[1]) <= round(
                55 * scale
            ):
                bottom_cancel_hit = True
        if wide_pills >= 5 and mid_right_hit and bottom_cancel_hit:
            if "party_edit_clear_ces_btn" in self.mapper.layout.get("points", {}):
                return self.mapper.get_point("party_edit_clear_ces_btn")
            return self.mapper.map_point((1242, 587), "center")
        return None

    def detect_party_clear_ces_confirm_button(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate '決定 / 确定' on the '概念礼装選択解除' confirmation dialog (strictly rejects '解散')."""
        modal_rect = self.mapper.map_rect((240, 100, 1680, 980), "center")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None
        scale = max(0.2, self.mapper.metrics.scale)

        if LocalOcrEngine.is_available(self.server):
            boxes = LocalOcrEngine.read_boxes(modal_roi, server=self.server)
            if boxes:
                all_text = "".join(self._clean_filter_ocr_text(t) for t, _, _ in boxes)
                # Safety guard: NEVER confirm if the dialog mentions disbanding the party!
                if "解散" in all_text:
                    return None
                is_clear_ce_dialog = (
                    ("概念礼装" in all_text and "解除" in all_text)
                    or "すべて解除" in all_text
                    or "全部解除" in all_text
                )
                if is_clear_ce_dialog:
                    mid_x, y_split = self.mapper.map_point((960, 760), "center")
                    for text, rect, _score in boxes:
                        cleaned = self._clean_filter_ocr_text(text)
                        cy = modal_rect[1] + (rect[1] + rect[3]) // 2
                        cx = modal_rect[0] + (rect[0] + rect[2]) // 2
                        if (
                            cy >= y_split
                            and cx >= mid_x
                            and cleaned in ("決定", "决定", "确定", "確定", "はい", "是")
                        ):
                            abs_rect = _offset_rect(modal_rect, rect)
                            return (
                                (abs_rect[0] + abs_rect[2]) // 2,
                                (abs_rect[1] + abs_rect[3]) // 2,
                            )
                    if "party_clear_ces_confirm_btn" in self.mapper.layout.get("points", {}):
                        return self.mapper.get_point("party_clear_ces_confirm_btn")
                    return self.mapper.map_point((1256, 900), "center")

        # Structural fallback (when OCR unavailable): two symmetric bottom white pills at y≈900
        # (Cancel left x≈664, Decide right x≈1256) and no 5-pill Party Edit grid above
        hsv = cv2.cvtColor(modal_roi, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] <= 35) & (hsv[:, :, 2] >= 205)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(white)
        left_ok = False
        right_ok = False
        upper_pills = 0
        l_ref = self.mapper.map_point((664, 900), "center")
        r_ref = self.mapper.map_point((1256, 900), "center")
        y_split = self.mapper.map_point((960, 760), "center")[1]
        for i in range(1, n_lbl):
            x, y, w, h, _ = stats[i]
            if w < round(220 * scale) or h < round(45 * scale):
                continue
            acx = modal_rect[0] + x + w // 2
            acy = modal_rect[1] + y + h // 2
            if acy < y_split:
                upper_pills += 1
            elif abs(acx - l_ref[0]) <= round(90 * scale) and abs(acy - l_ref[1]) <= round(
                55 * scale
            ):
                left_ok = True
            elif abs(acx - r_ref[0]) <= round(90 * scale) and abs(acy - r_ref[1]) <= round(
                55 * scale
            ):
                right_ok = True
        if left_ok and right_ok and upper_pills == 0:
            if "party_clear_ces_confirm_btn" in self.mapper.layout.get("points", {}):
                return self.mapper.get_point("party_clear_ces_confirm_btn")
            return self.mapper.map_point((1256, 900), "center")
        return None

    def detect_starting_member_shortage_confirm(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate '決定 / 确定' on FGO's 'スターティングメンバー不足' popup after Party Swap."""
        modal_rect = self.mapper.map_rect((240, 60, 1680, 960), "center")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0 or not LocalOcrEngine.is_available(self.server):
            return None
        boxes = LocalOcrEngine.read_boxes(modal_roi, server=self.server)
        if not boxes:
            return None
        all_text = "".join(self._clean_filter_ocr_text(t) for t, _, _ in boxes)
        if "解散" in all_text:
            return None
        is_shortage = any(
            kw in all_text
            for kw in (
                "スターティングメンバー不足",
                "スターティングメンバーが不足",
                "首发成员不足",
                "首发从者不足",
                "前排成员不足",
            )
        )
        if not is_shortage:
            return None
        mid_x, y_split = self.mapper.map_point((960, 720), "center")
        for text, rect, _score in boxes:
            cleaned = self._clean_filter_ocr_text(text)
            cx = modal_rect[0] + (rect[0] + rect[2]) // 2
            cy = modal_rect[1] + (rect[1] + rect[3]) // 2
            if cy >= y_split and cx >= mid_x and cleaned in ("決定", "决定", "确定", "確定"):
                return (cx, cy)
        return self.mapper.map_point((1255, 901), "center")

    def detect_party_modal_cancel_button(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate the 'キャンセル / 取消' pill on any open Party Edit or confirmation modal."""
        modal_rect = self.mapper.map_rect((240, 100, 1680, 980), "center")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None
        scale = max(0.2, self.mapper.metrics.scale)
        y_split = self.mapper.map_point((960, 740), "center")[1]

        if LocalOcrEngine.is_available(self.server):
            boxes = LocalOcrEngine.read_boxes(modal_roi, server=self.server)
            for text, rect, _score in boxes:
                cleaned = self._clean_filter_ocr_text(text)
                cy = modal_rect[1] + (rect[1] + rect[3]) // 2
                cx = modal_rect[0] + (rect[0] + rect[2]) // 2
                if cy >= y_split and any(kw in cleaned for kw in ("キャンセル", "取消", "戻る")):
                    return (cx, cy)

        # Structural fallback: bottom-center pill (960, 849) on 'パーティ編集' OR
        # bottom-left pill (664, 900) on 2-button confirmation modals
        hsv = cv2.cvtColor(modal_roi, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] <= 35) & (hsv[:, :, 2] >= 205)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(white)
        c_edit = self.mapper.map_point((960, 849), "center")
        c_conf = self.mapper.map_point((664, 900), "center")
        r_conf = self.mapper.map_point((1256, 900), "center")
        found_center: tuple[int, int] | None = None
        found_left: tuple[int, int] | None = None
        found_right = False
        upper_pills = 0
        for i in range(1, n_lbl):
            x, y, w, h, _ = stats[i]
            if w < round(220 * scale) or h < round(45 * scale):
                continue
            acx = modal_rect[0] + x + w // 2
            acy = modal_rect[1] + y + h // 2
            if acy < y_split:
                upper_pills += 1
            elif abs(acx - c_edit[0]) <= round(90 * scale) and abs(acy - c_edit[1]) <= round(
                55 * scale
            ):
                found_center = (acx, acy)
            elif abs(acx - c_conf[0]) <= round(90 * scale) and abs(acy - c_conf[1]) <= round(
                55 * scale
            ):
                found_left = (acx, acy)
            elif abs(acx - r_conf[0]) <= round(90 * scale) and abs(acy - r_conf[1]) <= round(
                55 * scale
            ):
                found_right = True
        if upper_pills >= 4 and found_center is not None:
            return found_center
        if found_left is not None and found_right:
            return found_left
        return None

    def find_filter_checkbox_left_of_rect(
        self, frame: np.ndarray, text_abs_rect: Rect
    ) -> tuple[tuple[int, int], Rect] | None:
        """Locate the small hollow checkbox square `[ ]` directly to the left of an effect label.

        FGO's CE Filter modal renders '効果' entries as `[☐] 絆アップ` checkboxes where clicking
        the label text does nothing; only tapping the square checkbox on the left toggles it.
        """
        modal_rect = self.mapper.get_roi("box_filter_modal")
        scale = max(0.2, self.mapper.metrics.scale)
        tx1, ty1, _tx2, ty2 = text_abs_rect
        cy = (ty1 + ty2) // 2

        sx1 = max(modal_rect[0] + round(10 * scale), tx1 - round(130 * scale))
        sx2 = max(sx1 + 4, tx1 - round(2 * scale))
        sy1 = max(modal_rect[1] + round(10 * scale), cy - round(42 * scale))
        sy2 = min(modal_rect[3] - round(10 * scale), cy + round(42 * scale))
        strip = crop_roi(frame, (sx1, sy1, sx2, sy2))
        if strip.size == 0 or strip.shape[0] < 12 or strip.shape[1] < 12:
            return None

        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        edges = cv2.Canny(gray, 40, 120)
        kernel = np.ones((3, 3), np.uint8)
        masks = [
            cv2.dilate(edges, kernel, iterations=1),
            (hsv[:, :, 2] >= 125).astype(np.uint8) * 255,
        ]

        min_side = max(12, round(18 * scale))
        max_side = max(24, round(70 * scale))
        max_dy = max(12, round(26 * scale))
        rel_cy = cy - sy1

        best: tuple[tuple[int, int, int], tuple[int, int], Rect] | None = None
        for mask in masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if not (min_side <= bw <= max_side and min_side <= bh <= max_side):
                    continue
                ratio = bw / float(max(1, bh))
                if not (0.68 <= ratio <= 1.48):
                    continue
                if abs((by + bh / 2.0) - rel_cy) > max_dy:
                    continue

                patch_v = hsv[by : by + bh, bx : bx + bw, 2].astype(np.float32)
                if patch_v.size == 0:
                    continue
                iy1 = max(1, round(bh * 0.25))
                iy2 = max(iy1 + 1, round(bh * 0.75))
                ix1 = max(1, round(bw * 0.25))
                ix2 = max(ix1 + 1, round(bw * 0.75))
                inner_v = float(patch_v[iy1:iy2, ix1:ix2].mean())
                border_mask = np.ones_like(patch_v, dtype=bool)
                border_mask[iy1:iy2, ix1:ix2] = False
                border_v = float(patch_v[border_mask].mean()) if border_mask.any() else inner_v
                is_hollow = 1 if (border_v >= 105.0 and (border_v - inner_v) >= 18.0) else 0
                # Prefer hollow checkbox squares, then closest to the label (rightmost bx+bw)
                rank = (is_hollow, bx + bw, -abs(bw - bh))
                abs_rect = (sx1 + bx, sy1 + by, sx1 + bx + bw, sy1 + by + bh)
                center = ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)
                if best is None or rank > best[0]:
                    best = (rank, center, abs_rect)

        return None if best is None else (best[1], best[2])

    @staticmethod
    def is_checkbox_region_changed(
        before_strip: np.ndarray, after_strip: np.ndarray, *, scale: float = 1.0
    ) -> bool:
        """Return True if tapping the checkbox visibly toggled its checkmark/fill state."""
        if (
            before_strip.size == 0
            or after_strip.size == 0
            or before_strip.shape != after_strip.shape
        ):
            return False
        diff = np.abs(after_strip.astype(np.float32) - before_strip.astype(np.float32)).max(axis=2)
        changed_px = int((diff >= 38.0).sum())
        changed_ratio = changed_px / float(max(1, diff.size))
        min_px = max(30, round(45 * scale * scale))
        return (changed_px >= min_px and changed_ratio >= 0.006) or float(diff.mean()) >= 5.0

    def find_ce_filter_bond_target(
        self, frame: np.ndarray
    ) -> tuple[tuple[int, int], str, Rect] | None:
        """Locate the '絆アップ / 牵绊提升' label inside the CE Filter modal, returning `(center, label, text_rect)`."""
        modal_rect = self.mapper.get_roi("box_filter_modal")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None

        # 1) Optional UI template if provided
        tpl = self._ui_tpl("ce_filter_bond.png")
        if tpl is not None:
            hit = match_template(
                modal_roi, tpl, threshold=0.76, scale=self.mapper.metrics.scale
            )
            if hit is not None:
                abs_rect = _offset_rect(modal_rect, hit[1])
                return (
                    ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2),
                    "template:ce_filter_bond",
                    abs_rect,
                )

        # 2) Bilingual offline RapidOCR text box detection inside the filter modal body.
        # Merge 2-line wrapped button texts before classification, enforce a safe clickable Y band
        # (avoiding clipped top/bottom modal borders), and strictly gate JP OOV kanji fallback on
        # visible Reward-Bonus sibling buttons ('QP', 'マスターEXP', '魔術礼装EXP', 'FP', 'ドロップ').
        mh = modal_roi.shape[0]
        body_y1 = int(mh * 0.14)
        body_y2 = int(mh * 0.84)
        body_roi = modal_roi[body_y1:body_y2, :]
        if body_roi.size > 0:
            scale = max(0.2, self.mapper.metrics.scale)
            safe_y1 = modal_rect[1] + round(168 * scale)
            safe_y2 = modal_rect[3] - round(192 * scale)
            ocr_servers: tuple[ServerRegion, ...] = (
                ("CN", "JP") if self.server == "JP" else ("CN",)
            )
            cached_merged: dict[ServerRegion, list[tuple[str, Rect, float]]] = {}
            kind_header_cy: int | None = None
            reward_anchors: list[tuple[int, str]] = []

            for ocr_srv in ocr_servers:
                raw_boxes = LocalOcrEngine.read_boxes(body_roi, server=ocr_srv)
                if not raw_boxes:
                    continue
                merged_boxes = self._merge_filter_modal_button_boxes(raw_boxes, scale)
                cached_merged[ocr_srv] = merged_boxes

                for text, rect, _score in merged_boxes:
                    cy = modal_rect[1] + body_y1 + (rect[1] + rect[3]) // 2
                    cleaned = self._clean_filter_ocr_text(text)
                    if cleaned in ("種別", "种别", "种类", "種類", "礼装种类"):
                        kind_header_cy = cy
                    if self._is_reward_bonus_anchor(text):
                        reward_anchors.append((cy, text))

                # Pass 1: exact '絆 / 绊 / 牵绊 / 羁绊' match (safe across both CN & JP models)
                for text, rect, _score in merged_boxes:
                    abs_rect: Rect = (
                        modal_rect[0] + rect[0],
                        modal_rect[1] + body_y1 + rect[1],
                        modal_rect[0] + rect[2],
                        modal_rect[1] + body_y1 + rect[3],
                    )
                    cx = (abs_rect[0] + abs_rect[2]) // 2
                    cy = (abs_rect[1] + abs_rect[3]) // 2
                    if not (safe_y1 <= cy <= safe_y2):
                        continue
                    if (
                        kind_header_cy is not None
                        and kind_header_cy < cy <= kind_header_cy + round(260 * scale)
                    ):
                        continue
                    if self._is_bond_up_filter_label(text, allow_jp_oov_kanji=False):
                        return (cx, cy), f"{ocr_srv}:{text}", abs_rect

            # Pass 2: JP OOV fallback ONLY when a Reward-Bonus sibling anchor is visible nearby
            if self.server == "JP" and reward_anchors and "JP" in cached_merged:
                max_anchor_dy = round(260 * scale)
                for text, rect, _score in cached_merged["JP"]:
                    abs_rect = (
                        modal_rect[0] + rect[0],
                        modal_rect[1] + body_y1 + rect[1],
                        modal_rect[0] + rect[2],
                        modal_rect[1] + body_y1 + rect[3],
                    )
                    cx = (abs_rect[0] + abs_rect[2]) // 2
                    cy = (abs_rect[1] + abs_rect[3]) // 2
                    if not (safe_y1 <= cy <= safe_y2):
                        continue
                    if (
                        kind_header_cy is not None
                        and kind_header_cy < cy <= kind_header_cy + round(260 * scale)
                    ):
                        continue
                    near_anchor = next(
                        (lbl for ay, lbl in reward_anchors if abs(cy - ay) <= max_anchor_dy),
                        None,
                    )
                    if near_anchor is None:
                        continue
                    if self._is_bond_up_filter_label(text, allow_jp_oov_kanji=True):
                        return (cx, cy), f"JP:{text} [邻近:{near_anchor}]", abs_rect

        # 3) Optional explicit YAML fallback point if configured
        if "ce_filter_bond_btn" in self.mapper.layout.get("points", {}):
            pt = self.mapper.get_point("ce_filter_bond_btn")
            return pt, "yaml:ce_filter_bond_btn", (pt[0] - 20, pt[1] - 15, pt[0] + 20, pt[1] + 15)
        return None

    def find_ce_filter_bond_button(
        self, frame: np.ndarray
    ) -> tuple[tuple[int, int], str] | None:
        """Locate the clickable '絆アップ / 牵绊提升' control (checkbox square when present, else label)."""
        target = self.find_ce_filter_bond_target(frame)
        if target is None:
            return None
        text_pt, label, text_abs_rect = target
        if not self.is_filter_button_blue(frame, text_pt):
            cb_hit = self.find_filter_checkbox_left_of_rect(frame, text_abs_rect)
            if cb_hit is not None:
                return cb_hit[0], label
        return text_pt, label

    def sample_filter_modal_ocr_texts(self, frame: np.ndarray, *, limit: int = 12) -> list[str]:
        """Return a short diagnostic list of OCR texts visible in the Filter modal body."""
        modal_rect = self.mapper.get_roi("box_filter_modal")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return []
        mh = modal_roi.shape[0]
        body_roi = modal_roi[int(mh * 0.14) : int(mh * 0.84), :]
        if body_roi.size == 0:
            return []
        seen: list[str] = []
        for text, _rect, _score in LocalOcrEngine.read_boxes(body_roi, server=self.server):
            t = (text or "").strip()
            if t and t not in seen:
                seen.append(t)
                if len(seen) >= limit:
                    break
        return seen

    def is_box_filter_active(self, frame: np.ndarray) -> bool:
        """Return True if the Box 'フィルター / 筛选' button is highlighted bright orange (active)."""
        roi_rect = self.mapper.get_roi("box_filter_btn")
        patch = crop_roi(frame, roi_rect)
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        orange = (
            (hsv[:, :, 0] >= 8)
            & (hsv[:, :, 0] <= 26)
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 170)
        )
        return float(orange.mean()) >= 0.18

    def detect_scrollbar_thumb(
        self,
        frame: np.ndarray,
        kind: Literal["filter_modal", "servant_box", "ce_box"],
    ) -> tuple[int, int, int, int, int, bool] | None:
        """Locate the white FGO scrollbar thumb for Filter modal, Servant Box, or CE Box.

        Returns `(thumb_y1, thumb_y2, thumb_cx, track_top_y, track_bottom_y, is_at_top)` in
        frame coordinates, or `None` when no scrollbar thumb is rendered (e.g. short 1-page list).
        """
        scale = self.mapper.metrics.scale
        if scale <= 0:
            return None
        if kind == "filter_modal":
            vrect: Rect = (1682, 154, 1726, 865)
            anchor = "center"
            v_top, v_bot, v_tol = 158, 860, 22
        elif kind == "ce_box":
            vrect = (1838, 542, 1882, 1055)
            anchor = "slideBar"
            v_top, v_bot, v_tol = 545, 1045, 26
        else:
            vrect = (1838, 274, 1882, 1055)
            anchor = "slideBar"
            v_top, v_bot, v_tol = 278, 1045, 26

        track_rect = self.mapper.map_rect(vrect, anchor)
        strip = crop_roi(frame, track_rect)
        if strip.size == 0:
            return None

        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 205)
        min_row_px = max(6, round(12 * scale))
        row_hits = np.where(white.sum(axis=1) >= min_row_px)[0]
        if row_hits.size == 0:
            return None

        # Pick the longest contiguous vertical run (filters out isolated specular noise)
        best_start = int(row_hits[0])
        best_end = int(row_hits[0])
        cur_start = int(row_hits[0])
        cur_end = int(row_hits[0])
        for y in row_hits[1:]:
            yi = int(y)
            if yi <= cur_end + max(3, round(4 * scale)):
                cur_end = yi
            else:
                if (cur_end - cur_start) > (best_end - best_start):
                    best_start, best_end = cur_start, cur_end
                cur_start = cur_end = yi
        if (cur_end - cur_start) > (best_end - best_start):
            best_start, best_end = cur_start, cur_end

        if (best_end - best_start + 1) < max(10, round(18 * scale)):
            return None

        thumb_y1 = track_rect[1] + best_start
        thumb_y2 = track_rect[1] + best_end
        thumb_cx = (track_rect[0] + track_rect[2]) // 2
        _, track_top_y = self.mapper.map_point((vrect[0] + 22, v_top), anchor)
        _, track_bottom_y = self.mapper.map_point((vrect[0] + 22, v_bot), anchor)
        is_at_top = thumb_y1 <= track_top_y + max(8, round(v_tol * scale))
        return (thumb_y1, thumb_y2, thumb_cx, track_top_y, track_bottom_y, is_at_top)

    def is_filter_modal_at_top(self, frame: np.ndarray) -> bool:
        """Return True if the Filter modal's internal scrollbar thumb sits at the very top."""
        thumb = self.detect_scrollbar_thumb(frame, "filter_modal")
        return True if thumb is None else thumb[5]

    def is_filter_modal_at_bottom(self, frame: np.ndarray) -> bool:
        """Return True if the Filter modal's internal scrollbar thumb sits at the very bottom."""
        thumb = self.detect_scrollbar_thumb(frame, "filter_modal")
        if thumb is None:
            return True
        _, thumb_y2, _, _, track_bottom_y, _ = thumb
        tol = max(10, round(24 * self.mapper.metrics.scale))
        return thumb_y2 >= track_bottom_y - tol

    def is_box_scrolled_to_top(self, frame: np.ndarray, *, is_ce: bool = False) -> bool:
        """Return True if Servant Box or CE Box is already at the top (or has no scrollbar)."""
        thumb = self.detect_scrollbar_thumb(frame, "ce_box" if is_ce else "servant_box")
        return True if thumb is None else thumb[5]

    def is_box_scrolled_to_bottom(self, frame: np.ndarray, *, is_ce: bool = False) -> bool | None:
        """Return True/False if a Box scrollbar thumb is visible and at bottom, or None."""
        thumb = self.detect_scrollbar_thumb(frame, "ce_box" if is_ce else "servant_box")
        if thumb is None:
            return None
        _, thumb_y2, _, _, track_bottom_y, _ = thumb
        tol = max(12, round(28 * self.mapper.metrics.scale))
        return thumb_y2 >= track_bottom_y - tol

    @staticmethod
    def _clean_filter_ocr_text(text: str) -> str:
        norm = unicodedata.normalize("NFKC", text or "").strip()
        for ch in (" ", "\u3000", "・", "･", "·"):
            norm = norm.replace(ch, "")
        return norm

    @classmethod
    def _canonical_jp_class_ocr(cls, text: str) -> str:
        """Normalize common PP-OCR katakana long-vowel substitutions (一/—/- -> ー)."""
        cleaned = cls._clean_filter_ocr_text(text)
        # Only normalize dash-like glyphs when Japanese katakana is present
        if any("\u30a0" <= ch <= "\u30ff" for ch in cleaned):
            for dash in ("一", "―", "—", "–", "-", "－", "ｰ"):
                cleaned = cleaned.replace(dash, "ー")
        return cleaned

    def find_filter_rarity_button(
        self, frame: np.ndarray, rarity: int
    ) -> tuple[tuple[int, int], str] | None:
        """Locate the '★5'..'★1' rarity toggle inside the open Filter modal via OCR + header anchor."""
        if rarity not in FILTER_RARITY_COL_IDX or not LocalOcrEngine.is_available(self.server):
            return None
        modal_rect = self.mapper.get_roi("box_filter_modal")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None
        scale = max(0.2, self.mapper.metrics.scale)
        mh = modal_roi.shape[0]
        body_y1 = int(mh * 0.14)
        body_y2 = int(mh * 0.85)
        body_roi = modal_roi[body_y1:body_y2, :]
        if body_roi.size == 0:
            return None

        boxes = LocalOcrEngine.read_boxes(body_roi, server=self.server)
        if not boxes:
            return None

        # 1) Locate 'レアリティ / 稀有度' header if visible to anchor the exact rarity row Y band
        header_cy: int | None = None
        for text, rect, _score in boxes:
            cleaned = self._clean_filter_ocr_text(text)
            if any(kw in cleaned for kw in ("レアリティ", "稀有度", "稀有")):
                header_cy = modal_rect[1] + body_y1 + (rect[1] + rect[3]) // 2
                break

        target = str(rarity)
        star_tokens = {f"★{target}", f"☆{target}", f"*{target}", f"+{target}", f"★{target}★"}
        sibling_ys: list[int] = []

        # 2) Direct OCR hit on '★5'..'★1' (reject bare digits outside the rarity band!)
        for text, rect, _score in boxes:
            cleaned = self._clean_filter_ocr_text(text)
            cx = modal_rect[0] + (rect[0] + rect[2]) // 2
            cy = modal_rect[1] + body_y1 + (rect[1] + rect[3]) // 2
            in_header_band = (
                header_cy is not None
                and (header_cy + round(25 * scale)) <= cy <= (header_cy + round(165 * scale))
            )
            in_top_band = header_cy is None and cy <= modal_rect[1] + round(440 * scale)

            if cleaned in star_tokens and (header_cy is None or in_header_band):
                return (cx, cy), text
            if cleaned == target and (in_header_band or in_top_band):
                return (cx, cy), text
            # Collect sibling rarity buttons (e.g. ★4 / ★3) to derive exact row Y if ★5 OCR dropped
            for sib in ("1", "2", "3", "4", "5"):
                if cleaned in {f"★{sib}", f"☆{sib}", f"*{sib}"} and (
                    header_cy is None or in_header_band
                ):
                    sibling_ys.append(cy)

        # 3) Geometric anchor fallback from sibling rarity button or 'レアリティ / 稀有度' header
        row_y: int | None = None
        anchor_tag = ""
        if sibling_ys:
            row_y = round(sum(sibling_ys) / len(sibling_ys))
            anchor_tag = f"锚定行★{rarity}"
        elif header_cy is not None:
            row_y = header_cy + round(97 * scale)
            anchor_tag = f"稀有度锚定★{rarity}"

        if row_y is not None:
            vis_y1 = modal_rect[1] + round(165 * scale)
            vis_y2 = modal_rect[3] - round(190 * scale)
            if vis_y1 <= row_y <= vis_y2:
                col_x, _ = self.mapper.map_point(
                    (FILTER_GRID_COL_XS[FILTER_RARITY_COL_IDX[rarity]], 362), "center"
                )
                return (col_x, row_y), anchor_tag
        return None

    def find_filter_class_button(
        self, frame: np.ndarray, class_key: str
    ) -> tuple[tuple[int, int], str] | None:
        """Locate a Servant class toggle inside the open Filter modal via OCR + class-grid anchor."""
        labels = CLASS_FILTER_OCR_LABELS.get(class_key)
        if not labels or not LocalOcrEngine.is_available(self.server):
            return None
        modal_rect = self.mapper.get_roi("box_filter_modal")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None
        scale = max(0.2, self.mapper.metrics.scale)
        mh = modal_roi.shape[0]
        body_y1 = int(mh * 0.14)
        body_y2 = int(mh * 0.85)
        body_roi = modal_roi[body_y1:body_y2, :]
        if body_roi.size == 0:
            return None

        boxes = LocalOcrEngine.read_boxes(body_roi, server=self.server)
        if not boxes:
            return None

        # Precompute normalized label lookup across ALL 15 classes for both exact hit & grid anchors
        norm_by_class: dict[str, set[str]] = {
            ck: {self._canonical_jp_class_ocr(lbl) for lbl in lbls}
            for ck, lbls in CLASS_FILTER_OCR_LABELS.items()
        }
        target_exact = norm_by_class[class_key]
        target_long = tuple(lbl for lbl in target_exact if len(lbl) >= 3)

        fallback_hit: tuple[tuple[int, int], str] | None = None
        class_header_cy: int | None = None
        anchor_row_ys: list[int] = []  # inferred Y of class grid row 0

        for text, rect, _score in boxes:
            cleaned = self._canonical_jp_class_ocr(text)
            if not cleaned:
                continue
            cx = modal_rect[0] + (rect[0] + rect[2]) // 2
            cy = modal_rect[1] + body_y1 + (rect[1] + rect[3]) // 2

            if cleaned in ("クラス", "职阶", "職階"):
                class_header_cy = cy
                continue

            if cleaned in target_exact:
                return (cx, cy), text

            # Check if this box matches ANY known class (for safe collision check & grid anchor)
            matched_other: str | None = None
            for other_ck, other_set in norm_by_class.items():
                if other_ck == class_key:
                    continue
                if cleaned in other_set:
                    matched_other = other_ck
                    break
            if matched_other is not None:
                ref_row, _ = CLASS_FILTER_GRID_POS[matched_other]
                anchor_row_ys.append(cy - round(ref_row * 120 * scale))
                continue

            if (
                fallback_hit is None
                and any(lbl in cleaned for lbl in target_long)
                and len(cleaned) <= max(len(lbl) for lbl in target_long) + 2
            ):
                fallback_hit = ((cx, cy), text)

        if fallback_hit is not None:
            return fallback_hit

        # Anchor fallback: derive exact target button center from sibling class buttons or header
        target_pos = CLASS_FILTER_GRID_POS.get(class_key)
        if target_pos is None:
            return None
        target_row, target_col = target_pos
        row0_y: int | None = None
        anchor_tag = ""
        if anchor_row_ys:
            row0_y = round(sum(anchor_row_ys) / len(anchor_row_ys))
            anchor_tag = f"职阶网格锚定:{CLASS_FILTER_LABELS_CN.get(class_key, class_key)}"
        elif class_header_cy is not None:
            row0_y = class_header_cy + round(100 * scale)
            anchor_tag = f"职阶标题锚定:{CLASS_FILTER_LABELS_CN.get(class_key, class_key)}"

        if row0_y is not None:
            target_y = row0_y + round(target_row * 120 * scale)
            vis_y1 = modal_rect[1] + round(165 * scale)
            vis_y2 = modal_rect[3] - round(190 * scale)
            if vis_y1 <= target_y <= vis_y2:
                col_x, _ = self.mapper.map_point((FILTER_GRID_COL_XS[target_col], 600), "center")
                return (col_x, target_y), anchor_tag
        return None

    def find_ce_filter_mlb_button(
        self, frame: np.ndarray
    ) -> tuple[tuple[int, int], str] | None:
        """Locate '最大進化済み / 已最大进化' under '強化状況 / 强化状况' in the CE Filter modal.

        Strictly avoids the lower '所持状況' buttons ('最大進化済み未所持', '1枚以上所持', etc.).
        """
        if not LocalOcrEngine.is_available(self.server):
            return None
        modal_rect = self.mapper.get_roi("box_filter_modal")
        modal_roi = crop_roi(frame, modal_rect)
        if modal_roi.size == 0:
            return None
        scale = max(0.2, self.mapper.metrics.scale)
        mh = modal_roi.shape[0]
        body_y1 = int(mh * 0.14)
        body_y2 = int(mh * 0.85)
        body_roi = modal_roi[body_y1:body_y2, :]
        if body_roi.size == 0:
            return None

        boxes = LocalOcrEngine.read_boxes(body_roi, server=self.server)
        if not boxes:
            return None

        enh_header_cy: int | None = None
        own_header_cy: int | None = None
        for text, rect, _score in boxes:
            cleaned = self._clean_filter_ocr_text(text)
            cy = modal_rect[1] + body_y1 + (rect[1] + rect[3]) // 2
            if any(kw in cleaned for kw in ("強化状況", "强化状况", "強化狀況")):
                enh_header_cy = cy
            elif any(kw in cleaned for kw in ("所持状況", "持有状况", "所持狀況")):
                own_header_cy = cy

        exact_mlb = {
            "最大進化済み",
            "最大進化済",
            "最大進化のみ",
            "最大进化済み",
            "最大进化済",
            "已最大进化",
            "已最大進化",
            "最大解放済み",
            "最大解放済",
            "已最大解放",
            "最大解放",
        }
        reject_substrings = (
            "所持",
            "持有",
            "枚",
            "张",
            "張",
            "以上",
            "可能",
            "未進化",
            "未进化",
            "未解放",
            "強化",
            "强化",
            "未",
        )
        sibling_row1 = {
            "最大進化可能",
            "進化可能",
            "未進化",
            "能最大进化",
            "能进化",
            "未进化",
            "可最大进化",
            "可进化",
        }

        sibling_ys: list[int] = []
        for text, rect, _score in boxes:
            cleaned = self._clean_filter_ocr_text(text)
            if not cleaned:
                continue
            cx = modal_rect[0] + (rect[0] + rect[2]) // 2
            cy = modal_rect[1] + body_y1 + (rect[1] + rect[3]) // 2

            # Never touch buttons below the '所持状況 / 持有状况' section divider
            if own_header_cy is not None and cy >= own_header_cy - round(10 * scale):
                continue
            if enh_header_cy is not None and not (
                enh_header_cy < cy <= enh_header_cy + round(190 * scale)
            ):
                continue

            if cleaned in exact_mlb and not any(bad in cleaned for bad in reject_substrings):
                return (cx, cy), text

            if cleaned in sibling_row1:
                sibling_ys.append(cy)

        # Geometric anchor fallback from '強化状況' header or sibling Row-1 buttons (x=537, +100px)
        row_y: int | None = None
        anchor_tag = ""
        if sibling_ys:
            row_y = round(sum(sibling_ys) / len(sibling_ys))
            anchor_tag = "强化行锚定:最大進化済み"
        elif enh_header_cy is not None:
            row_y = enh_header_cy + round(100 * scale)
            anchor_tag = "强化标题锚定:最大進化済み"

        if row_y is not None:
            vis_y1 = modal_rect[1] + round(165 * scale)
            vis_y2 = modal_rect[3] - round(190 * scale)
            above_own = own_header_cy is None or row_y < own_header_cy - round(25 * scale)
            if vis_y1 <= row_y <= vis_y2 and above_own:
                col_x, _ = self.mapper.map_point((537, 503), "center")
                return (col_x, row_y), anchor_tag
        return None

    def detect_team_slot_ce_id(
        self, frame: np.ndarray, slot: int, candidate_ce_ids: list[int]
    ) -> int | None:
        """Identify which CE from `candidate_ce_ids` is currently equipped on Team `slot`."""
        best_cid: int | None = None
        best_score = 0.0
        for cid in dict.fromkeys(candidate_ce_ids):
            if not self.battle_vision.has_team_ce_templates(cid):
                continue
            ok, sc = self.battle_vision.verify_team_ce(frame, slot, cid)
            if ok and sc > best_score:
                best_score = sc
                best_cid = cid
        return best_cid

    def read_team_slot_cost_pair(self, frame: np.ndarray, slot: int) -> tuple[int, int] | None:
        """OCR `(svt_cost, ce_cost)` from Team slot `slot`'s bottom COST row ('COST 16+12')."""
        if not (0 <= slot < 6) or self.mapper.metrics.scale <= 0:
            return None
        vx1 = max(0, self.battle_vision.TEAM_SLOT_X[slot] - 4)
        vx2 = min(1920, self.battle_vision.TEAM_SLOT_X[slot] + 292)
        roi_rect = self.mapper.map_rect((vx1, 875, vx2, 932), "center")
        patch = crop_roi(frame, roi_rect)
        if patch.size == 0:
            return None
        return LocalOcrEngine.read_slot_cost_pair(patch, server=self.server)

    def read_team_slot_ce_cost(self, frame: np.ndarray, slot: int) -> int | None:
        """OCR the equipped CE's COST from Team slot `slot`'s bottom COST row ('COST 16+12')."""
        pair = self.read_team_slot_cost_pair(frame, slot)
        return None if pair is None else pair[1]

    def is_team_ce_slot_equipped(self, frame: np.ndarray, slot: int) -> bool:
        """Return True if Team slot `slot`'s CE box shows equipped CE art (not empty placeholder)."""
        if not (0 <= slot < 6) or self.mapper.metrics.scale <= 0:
            return False
        vx1 = max(0, self.battle_vision.TEAM_SLOT_X[slot] + 15)
        vx2 = min(1920, self.battle_vision.TEAM_SLOT_X[slot] + 270)
        roi_rect = self.mapper.map_rect((vx1, 650, vx2, 780), "center")
        roi_raw = crop_roi(frame, roi_rect)
        if roi_raw.size == 0:
            return False
        scale = self.mapper.metrics.scale
        if abs(scale - 1.0) > 1e-3:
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
        return sat_mean >= 24.0 and edge_mean >= 18.0

    def is_team_ce_slot_mlb(self, frame: np.ndarray, slot: int) -> bool:
        """Detect the golden MLB diamond star at the bottom-right corner of Team CE banner `slot`."""
        if not (0 <= slot < 6) or self.mapper.metrics.scale <= 0:
            return True
        vx1 = self.battle_vision.TEAM_SLOT_X[slot] + 228
        vx2 = self.battle_vision.TEAM_SLOT_X[slot] + 276
        roi = crop_roi(frame, self.mapper.map_rect((vx1, 735, vx2, 782), "center"))
        if roi.size == 0:
            return True
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 16)
            & (hsv[:, :, 0] <= 38)
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 200)
        )
        return float(gold.mean()) >= 0.035

    def _grand_modal_card_rect(self, sub_slot: GrandCeSubSlot) -> Rect:
        roi_key = f"grand_ce_{sub_slot}_card"
        rois_cfg = self.mapper.layout.get("rois", {})
        if roi_key in rois_cfg:
            return self.mapper.get_roi(roi_key)
        defaults: dict[GrandCeSubSlot, Rect] = {
            "normal": (445, 402, 728, 528),
            "bond": (819, 402, 1102, 528),
            "reward": (1193, 402, 1476, 528),
        }
        return self.mapper.map_rect(defaults[sub_slot], "center")

    def is_grand_ce_modal_open(self, frame: np.ndarray) -> bool:
        """Detect FGO's centered Grand Servant 3-CE selector modal ('概念礼装選択': 通常/絆/報酬アップ)."""
        if self.mapper.metrics.scale <= 0:
            return False
        if not LocalOcrEngine.is_available(self.server):
            return False
        label_strip = crop_roi(frame, self.mapper.map_rect((420, 325, 1520, 415), "center"))
        if label_strip.size == 0:
            return False
        boxes = LocalOcrEngine.read_boxes(label_strip, server=self.server)
        joined = "".join(unicodedata.normalize("NFKC", t or "") for t, _, _ in boxes)
        has_normal = any(k in joined for k in ("通常礼装", "通常禮裝", "常规礼装"))
        has_bond = any(k in joined for k in ("絆礼装", "件礼装", "绊礼装", "羈絆"))
        has_reward = any(k in joined for k in ("報酬", "報動", "报酬", "アップ礼装"))
        if sum((has_normal, has_bond, has_reward)) >= 2:
            return True
        # Fallback: title + at least one sub-slot label
        title_roi = crop_roi(frame, self.mapper.map_rect((700, 125, 1220, 225), "center"))
        title_txt, _ = LocalOcrEngine.read_line(title_roi, server=self.server)
        return ("概念礼装" in title_txt or "概念禮裝" in title_txt) and (
            has_normal or has_bond or has_reward
        )

    def is_grand_modal_slot_equipped(self, frame: np.ndarray, sub_slot: GrandCeSubSlot) -> bool:
        """Return True if a sub-slot inside the Grand 3-CE modal shows an equipped CE."""
        roi = crop_roi(frame, self._grand_modal_card_rect(sub_slot))
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return float(hsv[:, :, 1].mean()) >= 24.0 and float(cv2.Canny(gray, 50, 150).mean()) >= 18.0

    def is_grand_modal_slot_mlb(self, frame: np.ndarray, sub_slot: GrandCeSubSlot) -> bool:
        """Detect the golden MLB star in the bottom-right corner of a Grand 3-CE modal slot."""
        rect = self._grand_modal_card_rect(sub_slot)
        roi = crop_roi(frame, rect)
        if roi.size == 0:
            return True
        h, w = roi.shape[:2]
        corner = roi[max(0, int(h * 0.65)) : max(1, int(h * 0.92)), max(0, int(w * 0.84)) : w]
        if corner.size == 0:
            return True
        hsv = cv2.cvtColor(corner, cv2.COLOR_BGR2HSV)
        gold = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] >= 100)
            & (hsv[:, :, 2] >= 180)
        )
        return float(gold.mean()) >= 0.030

    def is_grand_modal_bond_np50_active(self, frame: np.ndarray) -> bool:
        """Return True if the Grand Bond CE slot shows the cyan NP50% Grand-exclusive badge."""
        rect = self._grand_modal_card_rect("bond")
        roi = crop_roi(frame, rect)
        if roi.size == 0:
            return False
        h, w = roi.shape[:2]
        badge = roi[0 : max(1, int(h * 0.56)), 0 : max(1, int(w * 0.28))]
        if badge.size == 0:
            return False
        hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
        cyan_blue = (
            (hsv[:, :, 0] >= 82)
            & (hsv[:, :, 0] <= 132)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 150)
        )
        return float(cyan_blue.mean()) >= 0.06

    def detect_grand_modal_ce_id(
        self,
        frame: np.ndarray,
        sub_slot: GrandCeSubSlot,
        candidate_ce_ids: list[int],
    ) -> int | None:
        """Identify the exact CE equipped in `sub_slot` inside the open Grand 3-CE modal (~15ms)."""
        if not self.is_grand_modal_slot_equipped(frame, sub_slot):
            return None
        scale = self.mapper.metrics.scale
        if scale <= 0:
            return None
        roi_raw = crop_roi(frame, self._grand_modal_card_rect(sub_slot))
        if roi_raw.size == 0:
            return None
        if abs(scale - 1.0) > 1e-3:
            roi = cv2.resize(
                roi_raw,
                (max(16, round(roi_raw.shape[1] / scale)), max(16, round(roi_raw.shape[0] / scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw

        best_cid: int | None = None
        best_score = 0.0
        for cid in dict.fromkeys(candidate_ce_ids):
            eq_paths = self.atlas_cache.list_entity_assets("equip", cid, "equip_face")
            if not eq_paths:
                continue
            for path in eq_paths.values():
                tpl = load_image(path)
                if tpl is None:
                    continue
                th, tw = tpl.shape[:2]
                # Central 76% width x 76% height avoids the top-left NP50% icon & bottom-right MLB star
                crop = tpl[int(th * 0.12) : int(th * 0.88), int(tw * 0.16) : int(tw * 0.88)]
                for sc in (1.85, 1.75, 1.95, 1.65):
                    hit = match_template(roi, crop, threshold=0.68, scale=sc)
                    if hit is None:
                        continue
                    cc, local_rect = hit
                    patch = crop_roi(roi, local_rect)
                    color_sim = ce_color_similarity(patch, crop, allow_dimmed=False)
                    combined = 0.55 * float(cc) + 0.45 * color_sim
                    if color_sim >= 0.72 and combined >= 0.76 and combined > best_score:
                        best_score = combined
                        best_cid = cid
                if best_score >= 0.90:
                    break
            if best_score >= 0.92:
                break
        return best_cid

    def read_team_slot_servant_name_candidates(
        self, frame: np.ndarray, slot: int
    ) -> list[str]:
        """OCR candidate servant name strings from Team Formation card `slot` (0..5)."""
        if not (0 <= slot < 6):
            return []
        scale = self.mapper.metrics.scale
        if scale <= 0:
            return []

        vx1 = max(0, self.battle_vision.TEAM_SLOT_X[slot] - 6)
        vx2 = min(1920, self.battle_vision.TEAM_SLOT_X[slot] + 292)
        roi_rect = self.mapper.map_rect((vx1, 520, vx2, 655), "center")
        roi_raw = crop_roi(frame, roi_rect)
        if roi_raw.size == 0:
            return []
        if abs(scale - 1.0) > 1e-3:
            roi = cv2.resize(
                roi_raw,
                (
                    max(16, round(roi_raw.shape[1] / scale)),
                    max(16, round(roi_raw.shape[0] / scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )
        else:
            roi = roi_raw

        noise_tokens = ("support", "cost", "lv.", "lv", "hp", "atk", "np")
        ocr_servers: tuple[ServerRegion, ...] = (
            ("JP", "CN") if self.server == "JP" else ("CN",)
        )
        candidates: list[str] = []
        for ocr_srv in ocr_servers:
            boxes = LocalOcrEngine.read_boxes(roi, server=ocr_srv)
            if not boxes:
                continue
            # Sort top-to-bottom, left-to-right so wrapped 2-line servant names concatenate naturally
            boxes.sort(key=lambda item: (item[1][1] // 18, item[1][0]))
            lines: list[str] = []
            for text, _rect, _score in boxes:
                cleaned = unicodedata.normalize("NFKC", text or "").strip()
                low = cleaned.lower()
                if not cleaned or cleaned.isdigit():
                    continue
                if any(low.startswith(tok) for tok in noise_tokens):
                    continue
                lines.append(cleaned)
                if cleaned not in candidates:
                    candidates.append(cleaned)
            if len(lines) >= 2:
                joined = "".join(lines)
                if joined not in candidates:
                    candidates.insert(0, joined)
        return candidates

    def _learned_portraits_dir(self) -> Path:
        return self.atlas_cache.db_path.parent / "team_portraits" / self.server.lower()

    def _extract_team_portrait_crop(self, frame: np.ndarray, slot: int) -> np.ndarray | None:
        """Extract a normalized 118x155 portrait interior crop for Team slot `0..5`."""
        if not (0 <= slot < 6) or self.mapper.metrics.scale <= 0:
            return None
        vx1 = max(0, self.battle_vision.TEAM_SLOT_X[slot] + 24)
        vx2 = min(1920, self.battle_vision.TEAM_SLOT_X[slot] + 260)
        roi_rect = self.mapper.map_rect((vx1, 265, vx2, 575), "center")
        crop = crop_roi(frame, roi_rect)
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return None
        return cv2.resize(crop, (118, 155), interpolation=cv2.INTER_AREA)

    def save_learned_team_portrait(self, frame: np.ndarray, slot: int, svt_id: int) -> Path | None:
        """Persist a Team card portrait crop for `svt_id` so future runs recognize it in ~5ms."""
        crop = self._extract_team_portrait_crop(frame, slot)
        if crop is None or svt_id <= 0:
            return None
        out_dir = self._learned_portraits_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"svt_{svt_id}.png"
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            return None
        out_path.write_bytes(buf.tobytes())
        return out_path

    def match_learned_team_portrait(
        self,
        frame: np.ndarray,
        slot: int,
        *,
        excluded_svt_ids: set[int] | None = None,
    ) -> tuple[int, float] | None:
        """Match Team slot `slot` against previously learned Team card portraits (0 taps, ~5ms)."""
        pdir = self._learned_portraits_dir()
        if not pdir.is_dir():
            return None
        crop = self._extract_team_portrait_crop(frame, slot)
        if crop is None:
            return None
        exclude_set = excluded_svt_ids or set()
        # Use central 96x130 sub-patch for slight ±10px shift tolerance
        tpl_w, tpl_h = 96, 130
        best_sid: int | None = None
        best_score = 0.0
        for png in pdir.glob("svt_*.png"):
            stem = png.stem
            if not stem.startswith("svt_") or not stem[4:].isdigit():
                continue
            sid = int(stem[4:])
            if sid in exclude_set:
                continue
            raw = np.fromfile(str(png), dtype=np.uint8)
            if raw.size == 0:
                continue
            ref = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if ref is None or ref.shape[:2] != (155, 118):
                continue
            sub = ref[12 : 12 + tpl_h, 11 : 11 + tpl_w]
            res = cv2.matchTemplate(crop, sub, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if not np.isfinite(max_val) or float(max_val) < 0.86:
                continue
            x, y = max_loc
            patch = crop[y : y + tpl_h, x : x + tpl_w]
            color_sim = ce_color_similarity(patch, sub, allow_dimmed=False)
            if color_sim < 0.82:
                continue
            combined = 0.55 * float(max_val) + 0.45 * color_sim
            if combined > best_score:
                best_score = combined
                best_sid = sid
                if best_score >= 0.96:
                    break
        return None if best_sid is None else (best_sid, round(best_score, 3))

    @classmethod
    def _detect_class_from_ocr_text(cls, text: str) -> str | None:
        """Extract normalized FGO servant class key from JP/CN/EN OCR text if present."""
        cleaned = cls._canonical_jp_class_ocr(text).lower()
        if not cleaned:
            return None
        en_map = {
            "saber": "saber",
            "archer": "archer",
            "lancer": "lancer",
            "rider": "rider",
            "caster": "caster",
            "assassin": "assassin",
            "berserker": "berserker",
            "shielder": "shielder",
            "ruler": "ruler",
            "avenger": "avenger",
            "mooncancer": "mooncancer",
            "alterego": "alterego",
            "foreigner": "foreigner",
            "pretender": "pretender",
            "beast": "beast",
        }
        for en_tok, ck in en_map.items():
            if cleaned == en_tok or (len(en_tok) >= 5 and en_tok in cleaned):
                return ck
        for ck, labels in CLASS_FILTER_OCR_LABELS.items():
            for lbl in labels:
                norm_lbl = cls._canonical_jp_class_ocr(lbl).lower()
                if cleaned == norm_lbl or (len(norm_lbl) >= 2 and norm_lbl in cleaned):
                    return ck
        return None

    def read_team_slot_class_hint(self, frame: np.ndarray, slot: int) -> str | None:
        """Best-effort OCR of the top-left class label on Team card `slot` (e.g. '騎兵', 'キャスター')."""
        if not (0 <= slot < 6) or self.mapper.metrics.scale <= 0:
            return None
        if not LocalOcrEngine.is_available(self.server):
            return None
        vx1 = max(0, self.battle_vision.TEAM_SLOT_X[slot] - 4)
        vx2 = min(1920, self.battle_vision.TEAM_SLOT_X[slot] + 155)
        roi_rect = self.mapper.map_rect((vx1, 240, vx2, 330), "center")
        patch = crop_roi(frame, roi_rect)
        if patch.size == 0:
            return None
        for text, _rect, _score in LocalOcrEngine.read_boxes(patch, server=self.server):
            ck = self._detect_class_from_ocr_text(text)
            if ck is not None:
                return ck
        txt, _ = LocalOcrEngine.read_line(patch, server=self.server)
        return self._detect_class_from_ocr_text(txt)

    @staticmethod
    def _extract_detail_white_name_strip(band_bgr: np.ndarray) -> np.ndarray | None:
        """Tight-crop black-outlined white servant name glyphs (ignoring bright sky glow)."""
        if band_bgr is None or band_bgr.size == 0:
            return None
        hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)
        # FGO detail header text is crisp pure white bordered by a dark drop-shadow;
        # requiring nearby dark pixels cleanly excludes bright sky/lens-flare background.
        white = ((hsv[:, :, 2] >= 220) & (hsv[:, :, 1] <= 40)).astype(np.uint8)
        dark = (hsv[:, :, 2] <= 120).astype(np.uint8)
        k_shadow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        near_dark = cv2.dilate(dark, k_shadow, iterations=1)
        glyph_mask = (white & near_dark) * 255
        if int(glyph_mask.sum() // 255) < 25:
            # Fallback for flat synthetic test images without drop shadow
            wmask = (hsv[:, :, 2] > 205) & (hsv[:, :, 1] < 60)
            if int(wmask.sum()) < 40:
                return None
            glyph_mask = wmask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7))
        dil = cv2.dilate(glyph_mask, kernel, iterations=1)
        ys, xs = np.where(dil > 0)
        if xs.size < 20:
            return None
        x1 = max(0, int(xs.min()) - 14)
        x2 = min(band_bgr.shape[1], int(xs.max()) + 16)
        y1 = max(0, int(ys.min()) - 8)
        y2 = min(band_bgr.shape[0], int(ys.max()) + 8)
        if x2 - x1 < 16 or y2 - y1 < 14:
            return None
        crop = band_bgr[y1:y2, x1:x2]
        return cv2.copyMakeBorder(crop, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(30, 20, 15))

    def _crop_1080_roi(self, frame: np.ndarray, vrect: Rect, anchor: str = "center") -> np.ndarray:
        roi_rect = self.mapper.map_rect(vrect, anchor)
        roi_raw = crop_roi(frame, roi_rect)
        scale = self.mapper.metrics.scale
        if roi_raw.size == 0 or scale <= 0:
            return roi_raw
        if abs(scale - 1.0) > 1e-3:
            return cv2.resize(
                roi_raw,
                (
                    max(16, round(roi_raw.shape[1] / scale)),
                    max(16, round(roi_raw.shape[0] / scale)),
                ),
                interpolation=cv2.INTER_AREA,
            )
        return roi_raw

    def _collect_name_candidates_from_strip(
        self, strip_bgr: np.ndarray, ocr_server: ServerRegion
    ) -> list[str]:
        """Extract cleaned servant name strings from a dedicated name band using both det+rec and rec-only."""
        if strip_bgr is None or strip_bgr.size == 0:
            return []
        noise_substrings = (
            "サーヴァント詳細",
            "サーヴァント",
            "从者详情",
            "從者詳情",
            "ステータス",
            "プロフィール",
            "バトルキャラ",
            "ボイス",
            "スキル",
            "宝具",
            "寶具",
            "能力",
            "资料",
            "資料",
            "战斗形象",
            "戰鬥形象",
            "语音",
            "語音",
            "new!",
            "new",
            "新!",
        )
        noise_prefixes = ("lv.", "lv", "hp", "atk", "cost", "exp", "next", "np", "★", "☆")

        def _accept(raw: str) -> str | None:
            cleaned = unicodedata.normalize("NFKC", raw or "").strip()
            if not cleaned:
                return None
            low = cleaned.lower()
            if cleaned.isdigit() or re.fullmatch(r"[\d,/.\-+★☆%\s!！]+", cleaned):
                return None
            if any(low.startswith(tok) for tok in noise_prefixes):
                return None
            if any(bad in low for bad in noise_substrings):
                return None
            if self._detect_class_from_ocr_text(cleaned) is not None and len(cleaned) <= 12:
                return None
            return cleaned

        out: list[str] = []
        # Pad thin wide strips vertically so PP-OCR's DBNet detector preserves full character height
        det_input = (
            cv2.copyMakeBorder(strip_bgr, 80, 80, 20, 20, cv2.BORDER_CONSTANT, value=(30, 20, 15))
            if strip_bgr.shape[0] < 160 and strip_bgr.shape[1] >= 400
            else strip_bgr
        )
        boxes = LocalOcrEngine.read_boxes(det_input, server=ocr_server)
        if boxes:
            boxes.sort(key=lambda item: (item[1][1] // 26, item[1][0]))
            parts: list[str] = []
            for text, _rect, _score in boxes:
                c = _accept(text)
                if c is None:
                    continue
                parts.append(c)
                if c not in out:
                    out.append(c)
            if len(parts) >= 2:
                joined = "".join(parts)
                if joined not in out:
                    out.insert(0, joined)

        # Also run fast rec-only line OCR on tight-cropped white name text (handles short/split names)
        tight = self._extract_detail_white_name_strip(strip_bgr)
        if tight is not None:
            line_txt, _ = LocalOcrEngine.read_line(tight, server=ocr_server)
            c_line = _accept(line_txt)
            if c_line and c_line not in out:
                out.insert(0, c_line)

        return out

    def read_servant_detail_identity(
        self,
        frame: np.ndarray,
        *,
        include_secondary_server: bool = True,
        include_card_nameplate: bool = False,
    ) -> tuple[list[str], str | None, int | None]:
        """OCR `(name_candidates, detected_class, detected_cost)` from FGO's Servant Detail screen.

        Calibrated on live 1920x1080 JP & CN Servant Detail screenshots:
        - Top-right Servant Name sits at y = 12..83 (`(680, 0, 1915, 96)`), cleanly above tabs.
        - Right-aligned Class Label sits at y = 98..126 (`(1420, 90, 1910, 134)`), strictly right of
          the 'NEW! / 新!' badge (x<=1340) and strictly above the tab strip (y>=140).
        - Right-panel COST ('COST 16' / '消耗 16') sits at `(1480, 435, 1890, 520)`.
        - Left Saint Graph card bottom nameplate sits at `(115, 916, 665, 976)`.
        """
        if self.mapper.metrics.scale <= 0:
            return [], None, None

        name_band = self._crop_1080_roi(frame, (680, 0, 1915, 96), "center")
        class_band = self._crop_1080_roi(frame, (1420, 90, 1910, 134), "center")
        cost_band = self._crop_1080_roi(frame, (1480, 435, 1890, 520), "center")

        ocr_servers: tuple[ServerRegion, ...] = (
            ("JP", "CN")
            if (self.server == "JP" and include_secondary_server)
            else (self.server,)
        )

        candidates: list[str] = []
        for ocr_srv in ocr_servers:
            for c in self._collect_name_candidates_from_strip(name_band, ocr_srv):
                if c not in candidates:
                    candidates.append(c)

        if include_card_nameplate:
            card_name_band = self._crop_1080_roi(frame, (115, 916, 665, 976), "center")
            for ocr_srv in ocr_servers:
                for c in self._collect_name_candidates_from_strip(card_name_band, ocr_srv):
                    if c not in candidates:
                        candidates.append(c)

        # Class label strictly below servant name and strictly above 'NEW!' / tabs
        detected_class: str | None = None
        if class_band.size > 0:
            cls_padded = cv2.copyMakeBorder(
                class_band, 40, 40, 20, 20, cv2.BORDER_CONSTANT, value=(30, 20, 15)
            )
            for text, _rect, _score in LocalOcrEngine.read_boxes(cls_padded, server=self.server):
                ck = self._detect_class_from_ocr_text(text)
                if ck is not None:
                    detected_class = ck
                    break
            if detected_class is None:
                cls_tight = self._extract_detail_white_name_strip(class_band)
                cls_line, _ = LocalOcrEngine.read_line(
                    cls_tight if cls_tight is not None else class_band, server=self.server
                )
                detected_class = self._detect_class_from_ocr_text(cls_line)

        # COST 16 on the status panel
        detected_cost: int | None = None
        if cost_band.size > 0:
            cost_texts = [t for t, _, _ in LocalOcrEngine.read_boxes(cost_band, server=self.server)]
            if not cost_texts:
                ct, _ = LocalOcrEngine.read_line(cost_band, server=self.server)
                if ct:
                    cost_texts.append(ct)
            for ct in cost_texts:
                norm_ct = unicodedata.normalize("NFKC", ct).strip().lower()
                m_cost = re.search(r"(?:cost|消耗値?|消耗)\s*[:：]?\s*(\d{1,2})\b", norm_ct)
                if m_cost:
                    c_val = int(m_cost.group(1))
                    if 0 <= c_val <= 20:
                        detected_cost = c_val
                        break

        return candidates, detected_class, detected_cost

    def identify_servant_from_detail_screen(
        self,
        frame: np.ndarray,
        slot: int,
        *,
        directory: dict[int, ServantDirectoryEntry],
        preferred_class: str | None = None,
        preferred_cost: int | None = None,
        excluded_svt_ids: set[int] | None = None,
    ) -> tuple[BondServantProfile | None, list[str]]:
        """Identify the servant shown on FGO's Servant Detail screen against `directory`."""
        # Fast pass: primary server OCR on top-right Name + Class + COST bands
        cands, det_cls, det_cost = self.read_servant_detail_identity(
            frame,
            include_secondary_server=False,
            include_card_nameplate=False,
        )
        eff_cls = det_cls or preferred_class
        eff_cost = det_cost if det_cost is not None else preferred_cost
        matched = match_servant_in_directory(
            cands,
            directory,
            min_ratio=0.68,
            preferred_class=eff_cls,
            preferred_cost=eff_cost,
            excluded_svt_ids=excluded_svt_ids,
        )

        # Fallback pass (rare-kanji JP names or bright glow): also query CN model + left card nameplate
        if matched is None or matched[1] < 0.80:
            cands2, det_cls2, det_cost2 = self.read_servant_detail_identity(
                frame,
                include_secondary_server=(self.server == "JP"),
                include_card_nameplate=True,
            )
            for c in cands2:
                if c not in cands:
                    cands.append(c)
            eff_cls = det_cls or det_cls2 or preferred_class
            eff_cost = (
                det_cost
                if det_cost is not None
                else (det_cost2 if det_cost2 is not None else preferred_cost)
            )
            matched2 = match_servant_in_directory(
                cands,
                directory,
                min_ratio=0.68,
                preferred_class=eff_cls,
                preferred_cost=eff_cost,
                excluded_svt_ids=excluded_svt_ids,
            )
            if matched2 is not None and (matched is None or matched2[1] > matched[1]):
                matched = matched2

        if matched is None:
            return None, cands
        entry, _sim = matched
        return self._build_profile_from_svt_id(slot, entry.svt_id, directory=directory), cands

    def _build_profile_from_svt_id(
        self,
        slot: int,
        svt_id: int,
        *,
        directory: dict[int, ServantDirectoryEntry] | None = None,
    ) -> BondServantProfile:
        regions: tuple[ServerRegion, ServerRegion] = (
            ("CN", "JP") if self.server == "CN" else ("JP", "CN")
        )
        meta: dict[str, Any] = {}
        svt_name = f"#{svt_id}"
        for reg in regions:
            ent = self.atlas_cache.get_entity("servant", svt_id, reg)
            if ent is not None:
                meta = ent.load_meta()
                svt_name = ent.name_cn or ent.name or svt_name
                break
        entry = directory.get(svt_id) if directory else None
        if entry is not None and svt_name == f"#{svt_id}":
            svt_name = entry.display_name
        trait_ids = (
            extract_servant_trait_ids(meta, limit_count=4)
            if meta
            else (frozenset(entry.trait_ids) if entry else frozenset())
        )
        forms = (
            extract_servant_bond_forms(
                meta,
                default_limit_count=4,
                costume_names=entry.costume_names if entry else None,
            )
            if meta
            else ()
        )
        raw_cost = meta.get("cost")
        cost = (
            int(raw_cost)
            if isinstance(raw_cost, int) and raw_cost >= 0
            else (entry.cost if entry else 16)
        )
        return BondServantProfile(
            slot=slot,
            svt_id=svt_id,
            name=svt_name,
            cost=cost,
            trait_ids=trait_ids,
            is_support=False,
            from_empty_slot=True,
            identified=True,
            forms=forms,
        )

    def identify_live_empty_slot_servant(
        self,
        frame: np.ndarray,
        slot: int,
        *,
        directory: dict[int, ServantDirectoryEntry] | None = None,
        excluded_svt_ids: set[int] | None = None,
    ) -> BondServantProfile | None:
        """Fast zero-tap identification of a live servant in a plan-empty Team slot.

        1) Matches against previously learned Team card portraits (`team_portraits/{server}/`)
           covering any ascension/costume in ~5ms.
        2) Falls back to locally cached Atlas servant portraits in `AtlasCacheStore`.
        (For completely unseen servants, callers open Servant Detail via long-press.)
        """
        if not (0 <= slot < 6):
            return None
        exclude_set = excluded_svt_ids or set()

        # 1) Fast exact-ascension match against learned Team card portraits
        learned = self.match_learned_team_portrait(frame, slot, excluded_svt_ids=exclude_set)
        if learned is not None:
            sid, _sc = learned
            return self._build_profile_from_svt_id(slot, sid, directory=directory)

        # 2) Fallback: match portrait against locally cached servants in AtlasCacheStore
        cached_rows = self.atlas_cache.list_cached_entities()
        seen_ids: set[int] = set()
        best_sid: int | None = None
        best_score = 0.0
        for row in cached_rows:
            if row.get("entity_type") != "servant":
                continue
            sid = int(row["entity_id"])
            if sid in seen_ids or sid in exclude_set:
                continue
            seen_ids.add(sid)
            if not self.battle_vision.has_team_servant_templates(sid):
                continue
            ok, sc = self.battle_vision.verify_team_servant(frame, slot, sid)
            if ok and sc > best_score:
                best_score = sc
                best_sid = sid
                if best_score >= 0.86:
                    break

        if best_sid is not None:
            return self._build_profile_from_svt_id(slot, best_sid, directory=directory)

        return None

    def scan_bond_ces_on_page(
        self,
        frame: np.ndarray,
        candidate_ce_ids: list[int],
        *,
        threshold: float = 0.78,
    ) -> tuple[list[ScannedOwnedCe], list[DetectionBox]]:
        """Scan one filtered CE Box grid page and return all visible bond CE copies.

        Enforces both template correlation (`TM_CCOEFF_NORMED`) AND BGR color/MAE similarity
        plus cross-CE spatial NMS so each physical CE card matches at most one true bond CE.
        """
        rois_cfg = self.mapper.layout.get("rois", {})
        grid_roi_name = "ce_box_grid" if "ce_box_grid" in rois_cfg else "box_grid"
        grid_rect = self.mapper.get_roi(grid_roi_name)
        grid_roi = crop_roi(frame, grid_rect)
        base_scale = self.mapper.metrics.scale
        if grid_roi.size == 0 or base_scale <= 0:
            return [], []

        # Put exact 1080p CE Box equipFace scale (~1.65) first for faster & sharper matching
        # 1.85 = 6-col large CE grid (237px card on 1080p); 1.65 = 7-col; 1.45/1.30 = 8-col
        scale_candidates = (1.85, 1.65, 2.00, 1.45, 1.30, 1.0)
        # Collect per-CE hits, then run global cross-CE spatial NMS so one card cannot match 2 CEs
        # Tuple: (score, ce_id, abs_rect, mlb_status, is_equipped) where mlb_status is bool | None
        all_candidates: list[tuple[float, int, Rect, bool | None, bool]] = []

        for ce_id in candidate_ce_ids:
            ce_paths, is_box_face = self._get_ce_box_template_paths(ce_id)
            if not ce_paths:
                continue

            # Collect non-overlapping hits across scales for this CE ID on this page
            ce_hits: list[tuple[float, Rect, bool | None, bool]] = []
            for path in ce_paths.values():
                tpl = load_image(path)
                if tpl is None:
                    continue
                crops = self._build_ce_box_crops(tpl, is_box_face=is_box_face)
                for crop, crop_kind in crops:
                    is_top_band = crop_kind == "top_band"
                    is_box_band = crop_kind == "box_band"
                    scales = (1.85, 2.05, 1.65, 1.35) if is_top_band else scale_candidates
                    min_cc = max(threshold, 0.78) if is_top_band else threshold
                    min_color = 0.74 if is_top_band else 0.72
                    min_combined = 0.78 if is_top_band else 0.76
                    for sc in scales:
                        hits = match_template_all(
                            grid_roi,
                            crop,
                            threshold=min_cc,
                            scale=base_scale * sc,
                            max_hits=6,
                        )
                        for score, local_rect in hits:
                            abs_rect = _offset_rect(grid_rect, local_rect)
                            patch = crop_roi(frame, abs_rect)
                            color_sim = ce_color_similarity(patch, crop, allow_dimmed=True)
                            combined = 0.55 * float(score) + 0.45 * color_sim
                            if color_sim < min_color or combined < min_combined:
                                continue
                            # Deduplicate overlapping boxes from multiple scales/crops
                            cx = (abs_rect[0] + abs_rect[2]) // 2
                            cy = (abs_rect[1] + abs_rect[3]) // 2
                            dup_idx: int | None = None
                            for hi, (h_sc, h_rect, _, _) in enumerate(ce_hits):
                                hcx = (h_rect[0] + h_rect[2]) // 2
                                hcy = (h_rect[1] + h_rect[3]) // 2
                                if abs(cx - hcx) < max(36, (abs_rect[2] - abs_rect[0]) // 2) and abs(
                                    cy - hcy
                                ) < max(36, (abs_rect[3] - abs_rect[1]) // 2):
                                    dup_idx = hi
                                    if combined > h_sc:
                                        mlb_st = self._check_ce_mlb_status(
                                            frame,
                                            abs_rect,
                                            matched_top_band=is_top_band,
                                            matched_box_band=is_box_band,
                                        )
                                        is_eq = self._is_ce_equipped_in_box(
                                            frame,
                                            abs_rect,
                                            matched_top_band=(is_top_band or is_box_band),
                                        )
                                        ce_hits[hi] = (combined, abs_rect, mlb_st, is_eq)
                                    break
                            if dup_idx is None:
                                mlb_st = self._check_ce_mlb_status(
                                    frame,
                                    abs_rect,
                                    matched_top_band=is_top_band,
                                    matched_box_band=is_box_band,
                                )
                                is_eq = self._is_ce_equipped_in_box(
                                    frame,
                                    abs_rect,
                                    matched_top_band=(is_top_band or is_box_band),
                                )
                                ce_hits.append((combined, abs_rect, mlb_st, is_eq))
                    if ce_hits and max(h[0] for h in ce_hits) >= 0.88:
                        break
                if ce_hits and max(h[0] for h in ce_hits) >= 0.88:
                    break

            for combined, abs_rect, mlb_st, is_eq in ce_hits:
                all_candidates.append((combined, ce_id, abs_rect, mlb_st, is_eq))

        # Global cross-CE spatial NMS: keep only the best-matching bond CE per physical card slot
        all_candidates.sort(key=lambda item: item[0], reverse=True)
        accepted: list[tuple[float, int, Rect, bool | None, bool]] = []
        for cand in all_candidates:
            _sc, _cid, rect, _mlb, _eq = cand
            cx = (rect[0] + rect[2]) // 2
            cy = (rect[1] + rect[3]) // 2
            cw = max(1, rect[2] - rect[0])
            ch = max(1, rect[3] - rect[1])
            overlaps = False
            for _, _, a_rect, _, _ in accepted:
                acx = (a_rect[0] + a_rect[2]) // 2
                acy = (a_rect[1] + a_rect[3]) // 2
                if abs(cx - acx) < max(42, round(cw * 0.6)) and abs(cy - acy) < max(
                    42, round(ch * 0.6)
                ):
                    overlaps = True
                    break
            if not overlaps:
                accepted.append(cand)

        found: list[ScannedOwnedCe] = []
        boxes: list[DetectionBox] = []
        for score, ce_id, abs_rect, mlb_st, is_eq in accepted:
            is_mlb = bool(mlb_st)
            found.append(
                ScannedOwnedCe(
                    ce_id=ce_id,
                    is_mlb=is_mlb,
                    is_equipped=is_eq,
                    score=score,
                    page_index=-1 if mlb_st is None else 0,
                )
            )
            tag = " MLB" if is_mlb else (" (clipped)" if mlb_st is None else "")
            boxes.append(
                DetectionBox(
                    label=f"Bond CE #{ce_id}{tag}",
                    rect=abs_rect,
                    score=score,
                    category="ui",
                    color_bgr=COLOR_BOX_MATCH,
                )
            )

        return found, boxes

    def is_team_edit_pending_decide(self, frame: np.ndarray) -> bool:
        """Return True if Team screen bottom-right shows '決定' (unsaved edits) vs 'クエスト開始'."""
        return (
            self.battle_vision._match_in_roi(
                frame, "start_task_btn", "teamDecide.png", threshold=0.76
            )
            is not None
        )

    def detect_confirm_yes_button(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Detect the right-side 'はい / 是' confirmation button on FGO modal dialogs."""
        yes_tpl = self._ui_tpl("listupdate.png")
        if yes_tpl is None:
            return None
        roi_rect = self.mapper.map_rect((980, 740, 1540, 940), "center")
        roi = crop_roi(frame, roi_rect)
        hit = match_template(roi, yes_tpl, threshold=0.76, scale=self.mapper.metrics.scale)
        if hit is None:
            return None
        abs_rect = _offset_rect(roi_rect, hit[1])
        return ((abs_rect[0] + abs_rect[2]) // 2, (abs_rect[1] + abs_rect[3]) // 2)

    def grid_signature(self, frame: np.ndarray, *, roi_name: str = "box_grid") -> np.ndarray:
        """Downsampled thumbnail of a Box grid ROI used to detect scroll-to-bottom reliably."""
        rois_cfg = self.mapper.layout.get("rois", {})
        target_roi = roi_name if roi_name in rois_cfg else "box_grid"
        roi = crop_roi(frame, self.mapper.get_roi(target_roi))
        if roi.size == 0:
            return np.zeros((36, 64, 3), dtype=np.uint8)
        return cv2.resize(roi, (64, 36), interpolation=cv2.INTER_AREA)

    @staticmethod
    def is_grid_unchanged(prev_sig: np.ndarray | None, cur_sig: np.ndarray) -> bool:
        if prev_sig is None or prev_sig.shape != cur_sig.shape:
            return False
        diff = float(np.mean(np.abs(cur_sig.astype(np.float32) - prev_sig.astype(np.float32))))
        return diff < 1.5


class TeamFormationBuilder:
    """Executes one-shot automatic party setup on the pre-battle Team Confirmation screen."""

    def __init__(
        self,
        device: DeviceDriver,
        atlas_cache: AtlasCacheStore,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        atlas_service: Any | None = None,
    ) -> None:
        self.device = device
        self.atlas_cache = atlas_cache
        self._on_event = on_event
        self.atlas_service = atlas_service

        self.battle_vision = BattleVision(device.mapper, atlas_cache=atlas_cache)
        self.team_vision = TeamVision(
            device.mapper, atlas_cache, battle_vision=self.battle_vision
        )

        self._lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = TeamSyncStatus()
        self._last_preview_boxes: list[DetectionBox] = []

    def status(self) -> TeamSyncStatus:
        with self._lock:
            return TeamSyncStatus(**asdict(self._status))

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def last_preview_boxes(self) -> list[DetectionBox]:
        with self._preview_lock:
            return list(self._last_preview_boxes)

    def _set_preview_boxes(self, boxes: list[DetectionBox]) -> None:
        with self._preview_lock:
            self._last_preview_boxes = list(boxes)

    def _update_status(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                setattr(self._status, k, v)

    def _emit(
        self, event_type: str, message: str, extra: dict[str, Any] | None = None
    ) -> None:
        payload: dict[str, Any] = {
            "type": event_type,
            "message": message,
            "team_sync_status": self.status().to_dict(),
        }
        if extra:
            payload.update(extra)
        if self._on_event is not None:
            try:
                self._on_event(payload)
            except Exception as exc:  # noqa: BLE001
                logger.debug("TeamFormationBuilder event subscriber error: %s", exc)

    def _trigger_alert(self, *, reason: str, title: str, detail: str) -> None:
        self._stop_event.set()
        self._update_status(
            state="paused_alert",
            last_message=title,
            last_error=detail.splitlines()[0] if detail else title,
            alert_title=title,
            alert_detail=detail,
            alert_reason=reason,
        )
        self._emit(
            "alert",
            title,
            extra={
                "title": title,
                "detail": detail,
                "reason": reason,
                "source": "team_sync",
            },
        )

    def _sleep(self, sec: float) -> None:
        self._stop_event.wait(timeout=max(0.0, sec))

    def start(self, plan: BattlePlan, config: TeamSyncConfig | None = None) -> TeamSyncStatus:
        if self.is_running():
            raise RuntimeError("自动配队任务已在运行中")

        cfg = config or TeamSyncConfig()
        self._stop_event.clear()
        self._set_preview_boxes([])

        with self._lock:
            self._status = TeamSyncStatus(
                state="running",
                plan_id=plan.plan_id,
                plan_name=plan.name,
                step_index=0,
                total_steps=0,
                current_step_label="检查编队界面与助战栏",
                last_message=f"开始自动配队：{plan.name}",
            )
        self._emit("team_sync_status", self._status.last_message)

        self._thread = threading.Thread(
            target=self._run_entry,
            args=(plan, cfg),
            name="LaplaceTeamFormationBuilder",
            daemon=True,
        )
        self._thread.start()
        return self.status()

    def stop(self) -> TeamSyncStatus:
        self._stop_event.set()
        with self._lock:
            if self._status.state == "running":
                self._status.state = "stopping"
                self._status.last_message = "正在停止自动配队..."
        self._emit("team_sync_status", "收到停止指令，正在安全退出自动配队...")
        return self.status()

    def _detect_grand_slots(
        self,
        frame: np.ndarray,
        own_by_slot: dict[int, TeamMember],
        game_support_slot: int | None,
        *,
        loaded_slots: dict[int, bool] | None = None,
    ) -> set[int]:
        """Return own (non-support) Grand Servant slots detected on the live Team screen.

        Prefers live Grand-crown detection (`verify_team_grand`) so accounts whose Grand Servant
        differs from the Chaldea plan track the actual live Grand slot; falls back to plan
        `is_grand` flags only when the frame carries no detectable crown (e.g. unit-test mocks).
        """
        live_grand: set[int] = set()
        for slot in range(6):
            if slot == game_support_slot:
                continue
            if loaded_slots is not None and not loaded_slots.get(slot, False):
                continue
            ok, _sc = self.battle_vision.verify_team_grand(frame, slot)
            if ok:
                live_grand.add(slot)
        if live_grand:
            return live_grand
        return {
            s for s, m in own_by_slot.items() if m.is_grand and s != game_support_slot
        }

    def _wait_for_grand_ce_modal(self, timeout_sec: float) -> np.ndarray | None:
        deadline = time.monotonic() + max(4.5, timeout_sec)
        attempts = 0
        while not self._stop_event.is_set() and (attempts < 3 or time.monotonic() < deadline):
            attempts += 1
            frame = self.device.capture()
            if self.team_vision.is_grand_ce_modal_open(frame):
                return frame
            if attempts == 1:
                # Reset deadline after potential first-ever RapidOCR ONNX warm-up
                deadline = max(deadline, time.monotonic() + max(3.5, timeout_sec))
            self._sleep(0.22)
        return None

    def _open_grand_ce_modal(self, slot: int, cfg: TeamSyncConfig) -> np.ndarray | None:
        """Tap Grand Servant CE slot to open the centered 3-CE selector modal."""
        cx, cy = self.device.mapper.get_point("team_ce_slots", slot)
        self.device.tap(cx, cy)
        self._sleep(max(0.35, cfg.action_delay_sec))
        modal_frame = self._wait_for_grand_ce_modal(max(4.5, cfg.screen_wait_timeout_sec))
        if modal_frame is not None:
            self._sleep(max(0.20, cfg.action_delay_sec * 0.5))
            return self.device.capture()
        return None

    def _close_grand_ce_modal(
        self, cfg: TeamSyncConfig, *, commit: bool
    ) -> np.ndarray | None:
        """Close the Grand 3-CE modal via '決定' (commit=True) or 'キャンセル' (commit=False)."""
        pt_key = "grand_ce_modal_confirm" if commit else "grand_ce_modal_cancel"
        if pt_key in self.device.mapper.layout.get("points", {}):
            px, py = self.device.mapper.get_point(pt_key)
        else:
            px, py = self.device.mapper.map_point((1260, 845) if commit else (661, 845), "center")
        self.device.tap(px, py)
        deadline = time.monotonic() + max(6.0 if commit else 4.0, cfg.screen_wait_timeout_sec)
        retried = False
        tapped_at = time.monotonic()
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            self._sleep(0.25)
            cur = self.device.capture()
            if self.battle_vision.is_stage(cur, "connecting") or self.battle_vision.is_stage(
                cur, "loading"
            ):
                deadline = max(deadline, time.monotonic() + 8.0)
                continue
            if self.battle_vision.is_stage(cur, "team") and not self.team_vision.is_grand_ce_modal_open(cur):
                return cur
            if (
                not retried
                and (time.monotonic() - tapped_at) >= 1.4
                and self.team_vision.is_grand_ce_modal_open(cur)
            ):
                retried = True
                self.device.tap(px, py)
        return None

    def _inspect_grand_slot_via_modal(
        self,
        slot: int,
        candidate_ce_ids: list[int],
        cfg: TeamSyncConfig,
    ) -> tuple[dict[GrandCeSubSlot, tuple[int | None, bool, bool]], np.ndarray | None]:
        """Inspect all 3 static CE sub-slots inside the Grand 3-CE modal (~0.6s, non-destructive).

        Returns `({sub_slot: (ce_id, is_equipped, is_mlb)}, returned_team_frame)`.
        Returns `({}, None)` if the modal does not open so callers can fall back to carousel sampling.
        """
        modal_frame = self._open_grand_ce_modal(slot, cfg)
        if modal_frame is None:
            # If tapping opened a normal CE Box (e.g. slot wasn't actually Grand), back out cleanly
            cur = self.device.capture()
            if not self.battle_vision.is_stage(cur, "team"):
                bx, by = self.device.mapper.get_point("box_back_btn")
                self.device.tap(bx, by)
                self._wait_for_team_screen(min(3.5, cfg.screen_wait_timeout_sec))
            return {}, None

        info: dict[GrandCeSubSlot, tuple[int | None, bool, bool]] = {}
        for sub_slot in ("normal", "bond", "reward"):
            sub_k: GrandCeSubSlot = sub_slot
            equipped = self.team_vision.is_grand_modal_slot_equipped(modal_frame, sub_k)
            cid = (
                self.team_vision.detect_grand_modal_ce_id(modal_frame, sub_k, candidate_ce_ids)
                if equipped
                else None
            )
            is_mlb = self.team_vision.is_grand_modal_slot_mlb(modal_frame, sub_k) if equipped else False
            info[sub_k] = (cid, equipped, is_mlb)

        returned = self._close_grand_ce_modal(cfg, commit=False)
        return info, returned

    def _sample_grand_slot_ces(
        self,
        initial_frame: np.ndarray,
        slot: int,
        candidate_ce_ids: list[int],
        cfg: TeamSyncConfig,
        *,
        stop_on_all_found: bool = False,
        max_distinct: int = 3,
    ) -> tuple[set[int], np.ndarray]:
        """Sample across one full ~7s Grand Servant 3-CE carousel rotation to detect equipped CEs.

        - For small target sets (`<= 3`, e.g. verifying plan CEs), checks each frame inline for
          instant early-exit (~0.02s when visible on frame 0).
        - For large candidate pools (`> 3`, e.g. scanning all 60 bond CEs), captures the ~7s
          carousel burst first, deduplicates to the ~3-5 distinct static CE plateau frames, and
          runs template matching only on those distinct frames (~7.5s total instead of ~45s).
        """
        unique_ids = [
            cid
            for cid in dict.fromkeys(candidate_ce_ids)
            if self.battle_vision.has_team_ce_templates(cid)
        ]
        if not unique_ids:
            return set(), initial_frame

        retry_wait = min(0.50, max(0.01, cfg.action_delay_sec * 1.4))
        max_retries = 14

        # Fast inline path for targeted verification (1..3 CEs)
        if len(unique_ids) <= 3:
            matched: set[int] = set()
            remaining = list(unique_ids)
            cur_frame = initial_frame
            for attempt in range(max_retries + 1):
                if attempt > 0:
                    if self._stop_event.is_set():
                        break
                    self._sleep(retry_wait)
                    cur_frame = self.device.capture()
                still: list[int] = []
                for cid in remaining:
                    ok, _sc = self.battle_vision.verify_team_ce(cur_frame, slot, cid)
                    if ok:
                        matched.add(cid)
                    else:
                        still.append(cid)
                remaining = still
                if not remaining:
                    break
                if not stop_on_all_found and len(matched) >= max_distinct:
                    break
            return matched, cur_frame

        # Bulk scan path (> 3 CEs): capture the carousel burst, extract distinct static frames
        def _ce_thumb(frame: np.ndarray) -> np.ndarray:
            vx1 = max(0, self.battle_vision.TEAM_SLOT_X[slot] + 15)
            vx2 = min(1920, self.battle_vision.TEAM_SLOT_X[slot] + 270)
            patch = crop_roi(frame, self.device.mapper.map_rect((vx1, 650, vx2, 780), "center"))
            if patch.size == 0:
                return np.zeros((24, 48, 3), dtype=np.float32)
            return cv2.resize(patch, (48, 24), interpolation=cv2.INTER_AREA).astype(np.float32)

        frames: list[tuple[np.ndarray, np.ndarray]] = [(initial_frame, _ce_thumb(initial_frame))]
        cur_frame = initial_frame
        for _attempt in range(max_retries):
            if self._stop_event.is_set():
                break
            self._sleep(retry_wait)
            cur_frame = self.device.capture()
            frames.append((cur_frame, _ce_thumb(cur_frame)))

        # Prefer static plateau frames (low diff to adjacent frame -> sharp, non-fading CE)
        scored_frames: list[tuple[bool, int, np.ndarray, np.ndarray]] = []
        for idx, (fr, th) in enumerate(frames):
            adj_diffs: list[float] = []
            if idx > 0:
                adj_diffs.append(float(np.mean(np.abs(th - frames[idx - 1][1]))))
            if idx + 1 < len(frames):
                adj_diffs.append(float(np.mean(np.abs(th - frames[idx + 1][1]))))
            is_static = bool(adj_diffs) and min(adj_diffs) < 4.5
            scored_frames.append((not is_static, idx, fr, th))
        scored_frames.sort(key=lambda item: (item[0], item[1]))

        distinct_frames: list[tuple[np.ndarray, np.ndarray]] = []
        for _not_static, _idx, fr, th in scored_frames:
            if all(float(np.mean(np.abs(th - prev_th))) >= 10.0 for _, prev_th in distinct_frames):
                distinct_frames.append((fr, th))
                if len(distinct_frames) >= 6:
                    break
        if not distinct_frames:
            distinct_frames.append(frames[0])

        matched = set()
        remaining = list(unique_ids)
        for rep_frame, _ in distinct_frames:
            if self._stop_event.is_set() or not remaining:
                break
            still = []
            for cid in remaining:
                ok, _sc = self.battle_vision.verify_team_ce(rep_frame, slot, cid)
                if ok:
                    matched.add(cid)
                else:
                    still.append(cid)
            remaining = still
            if not stop_on_all_found and len(matched) >= max_distinct:
                break

        return matched, cur_frame

    # ------------------------------------------------------------------
    # Main Orchestration Flow
    # ------------------------------------------------------------------

    def _run_entry(self, plan: BattlePlan, cfg: TeamSyncConfig) -> None:
        try:
            frame = self.device.capture()

            # 1) Verify we are strictly on the pre-battle Team Confirmation screen
            if not self.battle_vision.is_stage(frame, "team"):
                stage, boxes = self.battle_vision.detect_stage(frame)
                self._set_preview_boxes(boxes)
                self._trigger_alert(
                    reason="auto_team_wrong_screen",
                    title="当前不在编队确认页，已自动停机",
                    detail=(
                        f"自动配队仅支持在进入副本后的「编队确认页」使用（当前识别阶段：{stage}）。\n"
                        "请先在游戏内选好助战进入编队确认页，切换到希望被覆盖的队伍并调好助战栏位置后，再重新执行。"
                    ),
                )
                return

            # Dismiss stray centered modal (e.g. Grand Duel restriction popup) if present
            modal_close = self.battle_vision.detect_team_modal_close(frame)
            if modal_close is not None:
                self._emit("log", "检测到编队界面提示弹窗，已自动关闭")
                self.device.tap(*modal_close)
                self._sleep(max(0.5, cfg.action_delay_sec))
                frame = self.device.capture()

            # 2) Detect game SUPPORT slot and run strict precheck
            game_support_slot, sup_boxes = self.team_vision.detect_team_support_slot(frame)
            self._set_preview_boxes(sup_boxes)

            _, own_by_slot = resolve_target_own_members(plan, cfg.support_policy)
            candidate_svt_ids = [m.svt_id for m in own_by_slot.values()]
            expected_ce_by_slot = {
                s: m.ce_id for s, m in own_by_slot.items() if m.ce_id is not None
            }

            current_slots_svt, current_slots_loaded, current_ce_ok = (
                self.team_vision.inspect_team_slots(frame, candidate_svt_ids, expected_ce_by_slot)
            )
            grand_slots = self._detect_grand_slots(
                frame,
                own_by_slot,
                game_support_slot,
                loaded_slots=current_slots_loaded,
            )
            # For own Grand Servants, inspect the 3-CE modal (~0.6s, fallback to carousel)
            # so fixed Normal/Bond/Reward CEs are checked accurately before diffing.
            current_grand_sub_ces: dict[int, dict[GrandCeSubSlot, int | None]] = {}
            for g_slot in sorted(grand_slots):
                member_g = own_by_slot.get(g_slot)
                if member_g is None or not cfg.sync_ce:
                    continue
                target_g_ces = [
                    cid
                    for cid in (member_g.ce_id, member_g.bond_ce_id, member_g.reward_ce_id)
                    if cid is not None
                ]
                if not target_g_ces:
                    continue
                sub_info, returned_fr = self._inspect_grand_slot_via_modal(
                    g_slot, target_g_ces, cfg
                )
                if sub_info:
                    current_grand_sub_ces[g_slot] = {k: v[0] for k, v in sub_info.items()}
                    if (
                        member_g.ce_id is not None
                        and sub_info.get("normal", (None, False, False))[0] == member_g.ce_id
                    ):
                        current_ce_ok[g_slot] = True
                    if returned_fr is not None:
                        frame = returned_fr
                elif (
                    member_g.ce_id is not None
                    and not current_ce_ok.get(g_slot, False)
                    and (not cfg.respect_member_ce_toggle or member_g.check_ce)
                ):
                    found_ces, frame = self._sample_grand_slot_ces(
                        frame, g_slot, target_g_ces, cfg, stop_on_all_found=True
                    )
                    if member_g.ce_id in found_ces:
                        current_ce_ok[g_slot] = True

            current_mc_ok = True
            if cfg.sync_mystic_code and plan.mystic_code is not None:
                current_mc_ok, _ = self.battle_vision.verify_mystic_code(
                    frame, plan.mystic_code.mc_id
                )

            plan_or_err = build_team_sync_plan(
                plan,
                cfg,
                game_support_slot=game_support_slot,
                current_slots_svt=current_slots_svt,
                current_slots_loaded=current_slots_loaded,
                current_ce_ok=current_ce_ok,
                current_mc_ok=current_mc_ok,
                grand_slots=grand_slots,
                current_grand_sub_ces=current_grand_sub_ces or None,
            )
            if isinstance(plan_or_err, TeamSyncPrecheckError):
                self._trigger_alert(
                    reason=plan_or_err.reason,
                    title=plan_or_err.title,
                    detail=plan_or_err.detail,
                )
                return

            sync_plan = plan_or_err

            # Track where live Grand slots will sit after planned party_swaps so bond slots
            # and step budgets match the post-swap party accurately.
            post_swap_grand_slots = set(grand_slots)
            swap_remap: dict[int, int] = {s: s for s in range(6)}
            for sa, sb in sync_plan.party_swaps:
                in_a = sa in post_swap_grand_slots
                in_b = sb in post_swap_grand_slots
                if in_a != in_b:
                    if in_a:
                        post_swap_grand_slots.discard(sa)
                        post_swap_grand_slots.add(sb)
                    else:
                        post_swap_grand_slots.discard(sb)
                        post_swap_grand_slots.add(sa)
                for orig_s, cur_s in list(swap_remap.items()):
                    if cur_s == sa:
                        swap_remap[orig_s] = sb
                    elif cur_s == sb:
                        swap_remap[orig_s] = sa

            effective_bond_slots = (
                sorted({s for s in cfg.bond_ce_slots if 0 <= s < 6 and s != game_support_slot})
                if cfg.auto_bond_ce
                else []
            )
            if cfg.auto_bond_ce:
                remapped_reward_slots: set[int] = set()
                for s in cfg.bond_grand_reward_slots:
                    if not (0 <= s < 6) or s == game_support_slot:
                        continue
                    mapped = swap_remap.get(s, s)
                    if mapped in post_swap_grand_slots:
                        remapped_reward_slots.add(mapped)
                    elif s in post_swap_grand_slots:
                        remapped_reward_slots.add(s)
                # If the user enabled Grand Reward optimization on the plan's Grand slot, but this
                # account's actual live Grand is on a different slot (e.g. parked backline), follow
                # the actual live Grand slot so its 0-COST Reward slot is still auto-optimized!
                if cfg.bond_grand_reward_slots and not remapped_reward_slots and post_swap_grand_slots:
                    remapped_reward_slots = set(post_swap_grand_slots)
                effective_grand_reward_slots = sorted(remapped_reward_slots)
            else:
                effective_grand_reward_slots = []
            has_bond_work = bool(effective_bond_slots or effective_grand_reward_slots)

            if sync_plan.total_operations == 0 and not has_bond_work:
                self._emit_sync_completed(
                    cfg,
                    total_steps=1,
                    already_matched=True,
                )
                return

            # +1 for bond scan + normal & grand_reward bond equips + 1 for final verify
            bond_step_budget = (
                (1 + len(effective_bond_slots) + len(effective_grand_reward_slots))
                if has_bond_work
                else 0
            )
            total_steps = sync_plan.total_operations + bond_step_budget + 1
            step_idx = 0
            self._update_status(total_steps=total_steps)
            self._emit(
                "log",
                f"编队差异分析完成：换位 {len(sync_plan.party_swaps)} 次 / "
                f"卸下 {len(sync_plan.slots_to_remove)} 槽 / "
                f"选从者 {len(sync_plan.servants_to_pick)} 名 / "
                f"选固定礼装 {len(sync_plan.ces_to_pick) + len(sync_plan.grand_ces_to_pick)} 张"
                f"{f' / 自动羁绊礼装 {len(effective_bond_slots)} 普通槽' if effective_bond_slots else ''}"
                f"{f' + {len(effective_grand_reward_slots)} 冠位奖励槽(0 COST)' if effective_grand_reward_slots else ''}"
                f"{' / 切御主礼装' if sync_plan.need_mc_sync else ''}",
            )

            # 3) Remove extra occupied non-support slots first (frees COST safely)
            for slot in sync_plan.slots_to_remove:
                if self._stop_event.is_set():
                    break
                step_idx += 1
                self._advance_step(step_idx, total_steps, f"卸下 {slot + 1} 号位多余从者")
                if not self._remove_slot_servant(slot, cfg):
                    return

            # 4) Execute in-party swaps via Party Swap mode
            if sync_plan.party_swaps and not self._stop_event.is_set():
                step_idx = self._execute_party_swaps(
                    sync_plan.party_swaps, step_idx, total_steps, cfg
                )
                if step_idx < 0:
                    return
                # Refresh Grand slot indices after party swaps
                post_swap_frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                if post_swap_frame is not None:
                    grand_slots = self._detect_grand_slots(
                        post_swap_frame, own_by_slot, game_support_slot
                    )

            # 5) Pick missing servants from local Servant Box
            for slot, member in sync_plan.servants_to_pick:
                if self._stop_event.is_set():
                    break
                step_idx += 1
                svt_name = member.name_cn or member.name or f"ID {member.svt_id}"
                self._advance_step(step_idx, total_steps, f"{slot + 1} 号位选择「{svt_name}」")
                if not self._pick_servant_for_slot(
                    slot, member, cfg, allow_temp_cost_exceeded=has_bond_work
                ):
                    return
                with self._lock:
                    self._status.slots_updated.append(slot)

            if sync_plan.servants_to_pick and not self._stop_event.is_set():
                post_pick_frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                if post_pick_frame is not None:
                    grand_slots = self._detect_grand_slots(
                        post_pick_frame, own_by_slot, game_support_slot
                    )
                    if cfg.auto_bond_ce and effective_grand_reward_slots:
                        aligned_rewards = [
                            s for s in effective_grand_reward_slots if s in grand_slots
                        ]
                        if not aligned_rewards and grand_slots:
                            aligned_rewards = sorted(grand_slots)
                        effective_grand_reward_slots = aligned_rewards

            # 5.5) If every currently-equipped CE belongs to a slot we are about to configure
            # (fixed CEs and/or auto bond CEs), clear all party CEs in one shot via
            # 'パーティ編集 -> パーティの概念礼装をすべて解除 -> 決定' so CE Box scanning and
            # equipping never suffer from '装備中' dimming, transfer popups, or temporary COST caps.
            # NEVER run party-wide CE clear when an own Grand Servant is present (protects 冠位編成!).
            bond_slot_set = set(effective_bond_slots)
            fixed_ce_members = [
                (s, m)
                for s, m in sorted(own_by_slot.items())
                if s not in bond_slot_set
                and s not in grand_slots
                and cfg.sync_ce
                and m.ce_id is not None
                and (not cfg.respect_member_ce_toggle or m.check_ce)
            ]
            fixed_ce_slots = {s for s, _ in fixed_ce_members}
            covered_ce_slots = fixed_ce_slots | bond_slot_set
            has_ce_work = (
                bool(sync_plan.ces_to_pick)
                or bool(sync_plan.grand_ces_to_pick)
                or has_bond_work
            )
            all_party_ces_cleared = False
            if has_ce_work and grand_slots:
                self._emit(
                    "log",
                    "检测到自出冠位从者（"
                    + "、".join(f"{s + 1}号位" for s in sorted(grand_slots))
                    + "），自动跳过一键解除全队礼装以保护冠位编成",
                )
            elif has_ce_work and not self._stop_event.is_set():
                pre_ce_frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                if pre_ce_frame is not None:
                    equipped_ce_slots: set[int] = set()
                    for s in range(6):
                        if s == game_support_slot:
                            continue
                        if self.team_vision.is_team_ce_slot_equipped(pre_ce_frame, s):
                            equipped_ce_slots.add(s)
                    if (
                        equipped_ce_slots
                        and equipped_ce_slots.issubset(covered_ce_slots)
                        and self._clear_all_party_ces(cfg)
                    ):
                        all_party_ces_cleared = True
                        # All CEs are now empty -> schedule every fixed CE slot (MLB-first)
                        for s in range(6):
                            current_ce_ok[s] = False
                        fixed_ce_members.sort(
                            key=lambda item: (
                                not (cfg.require_mlb_ce and item[1].ce_limit_break),
                                item[0],
                            )
                        )
                        sync_plan.ces_to_pick = list(fixed_ce_members)
                        total_steps = max(
                            total_steps,
                            step_idx
                            + len(sync_plan.ces_to_pick)
                            + len(sync_plan.grand_ces_to_pick)
                            + bond_step_budget
                            + 1,
                        )
                        self._update_status(total_steps=total_steps)

            # 6) Sync fixed Craft Essences (normal CE Box + Grand 3-CE modal)
            ce_slots_to_pick = {s for s, _ in sync_plan.ces_to_pick}
            grand_sub_to_pick = {(s, sub) for s, sub, *_ in sync_plan.grand_ces_to_pick}
            equipped_plan_ce_ids: set[int] = {
                m.ce_id
                for s, m in own_by_slot.items()
                if m.ce_id is not None
                and s not in ce_slots_to_pick
                and (s, "normal") not in grand_sub_to_pick
                and (current_ce_ok.get(s, False) or s in grand_slots)
            }
            for s in grand_slots:
                gm = own_by_slot.get(s)
                if gm is not None:
                    if gm.bond_ce_id is not None and (s, "bond") not in grand_sub_to_pick:
                        equipped_plan_ce_ids.add(gm.bond_ce_id)
                    if gm.reward_ce_id is not None and (s, "reward") not in grand_sub_to_pick:
                        equipped_plan_ce_ids.add(gm.reward_ce_id)

            for slot, member in sync_plan.ces_to_pick:
                if self._stop_event.is_set():
                    break
                step_idx += 1
                ce_name = member.ce_name_cn or member.ce_name or f"ID {member.ce_id}"
                self._advance_step(step_idx, total_steps, f"{slot + 1} 号位装备「{ce_name}」")
                avoid_steal = (
                    member.ce_id is not None and member.ce_id in equipped_plan_ce_ids
                )
                if not self._pick_ce_for_slot(
                    slot,
                    member,
                    cfg,
                    exclude_in_party=avoid_steal,
                    allow_steal_confirm=not avoid_steal,
                    allow_temp_cost_exceeded=has_bond_work,
                ):
                    return
                if member.ce_id is not None:
                    equipped_plan_ce_ids.add(member.ce_id)
                with self._lock:
                    self._status.ces_updated.append(slot)

            sub_labels: dict[GrandCeSubSlot, str] = {
                "normal": "通常礼装",
                "bond": "羁绊礼装",
                "reward": "奖励礼装",
            }
            grand_ces_equipped: list[tuple[int, GrandCeSubSlot, int, str]] = []
            for g_slot, sub_slot, ce_id, ce_name, req_mlb in sync_plan.grand_ces_to_pick:
                if self._stop_event.is_set():
                    break
                step_idx += 1
                self._advance_step(
                    step_idx,
                    total_steps,
                    f"{g_slot + 1} 号位冠位「{sub_labels[sub_slot]}」装备「{ce_name}」",
                )
                avoid_steal = ce_id in equipped_plan_ce_ids
                pick_res = self._pick_grand_sub_ce_by_id(
                    g_slot,
                    sub_slot,
                    ce_id,
                    ce_name,
                    require_mlb=req_mlb,
                    cfg=cfg,
                    skip_filter=False,
                    apply_bond_filter=False,
                    alert_on_missing=True,
                    exclude_in_party=avoid_steal,
                    allow_steal_confirm=not avoid_steal,
                )
                if pick_res != "ok":
                    return
                equipped_plan_ce_ids.add(ce_id)
                grand_ces_equipped.append((g_slot, sub_slot, ce_id, ce_name))
                with self._lock:
                    if g_slot not in self._status.ces_updated:
                        self._status.ces_updated.append(g_slot)

            # 6.2) Scan live CE Box (5★/4★ + 絆アップ) & equip globally optimal bond CEs
            assigned_bond_ces: dict[int, tuple[int, str]] = {}
            assigned_grand_reward_ces: dict[int, tuple[int, str]] = {}
            if has_bond_work and not self._stop_event.is_set():
                ok_bond, assigned_bond_ces, assigned_grand_reward_ces, step_idx = (
                    self._sync_optimal_bond_ces(
                        plan,
                        cfg,
                        game_support_slot=game_support_slot,
                        target_slots=effective_bond_slots,
                        grand_slots=grand_slots,
                        grand_reward_slots=effective_grand_reward_slots,
                        own_by_slot=own_by_slot,
                        step_idx=step_idx,
                        total_steps=total_steps,
                        all_party_ces_cleared=all_party_ces_cleared,
                    )
                )
                if not ok_bond:
                    return

            # 6.5) Commit pending party edits ('決定' -> 'クエスト開始') before Mystic Code / final verify
            if not self._stop_event.is_set() and not self._commit_team_edits_if_needed(cfg):
                return

            # 7) Sync Mystic Code (if enabled)
            if (
                sync_plan.need_mc_sync
                and plan.mystic_code is not None
                and not self._stop_event.is_set()
            ):
                step_idx += 1
                mc_name = (
                    plan.mystic_code.name_cn
                    or plan.mystic_code.name
                    or f"ID {plan.mystic_code.mc_id}"
                )
                self._advance_step(step_idx, total_steps, f"切换御主礼装「{mc_name}」")
                if not self._select_mystic_code(plan.mystic_code.mc_id, mc_name, cfg):
                    return
                self._update_status(mc_updated=True)

            if self._stop_event.is_set():
                self._update_status(state="idle", last_message="自动配队已手动停止")
                self._emit("team_sync_status", "自动配队已停止")
                return

            # 8) Final read-only verification on Team Confirmation screen
            step_idx += 1
            self._advance_step(step_idx, total_steps, "终态编队复核")
            if not self._final_verify(
                plan,
                cfg,
                own_by_slot,
                assigned_bond_ces=assigned_bond_ces,
                assigned_grand_reward_ces=assigned_grand_reward_ces,
                grand_ces_equipped=grand_ces_equipped,
                grand_slots=grand_slots,
            ):
                return

            self._emit_sync_completed(
                cfg,
                total_steps=total_steps,
                already_matched=False,
                assigned_bond_ces=assigned_bond_ces,
                assigned_grand_reward_ces=assigned_grand_reward_ces,
            )
        except Exception as exc:
            logger.exception("TeamFormationBuilder failed with unexpected error")
            self._update_status(
                state="error",
                last_error=str(exc),
                last_message=f"自动配队异常中止: {exc}",
            )
            self._emit("error", f"自动配队异常中止: {exc}")

    def _emit_sync_completed(
        self,
        cfg: TeamSyncConfig,
        *,
        total_steps: int,
        already_matched: bool,
        assigned_bond_ces: dict[int, tuple[int, str]] | None = None,
        assigned_grand_reward_ces: dict[int, tuple[int, str]] | None = None,
    ) -> None:
        """Finalize a verified sync run: either notify via completion modal or hand off to battle."""
        st = self.status()
        if already_matched:
            summary_lines = ["当前游戏内编队已完全符合剧本要求，无需额外调整。"]
        else:
            parts: list[str] = []
            if st.slots_updated:
                parts.append(f"从者 {len(st.slots_updated)} 名")
            if st.ces_updated:
                parts.append(f"礼装 {len(st.ces_updated)} 张")
            if st.mc_updated:
                parts.append("御主礼装已切换")
            summary_lines = [
                f"已完成编队同步并通过终态复核（{' / '.join(parts) if parts else '编队位置已对齐'}）。"
            ]
            if assigned_bond_ces:
                bond_desc = "、".join(
                    f"{slot + 1}号位「{name}」" for slot, (_cid, name) in sorted(assigned_bond_ces.items())
                )
                summary_lines.append(f"已装备最优羁绊礼装：{bond_desc}")
            if assigned_grand_reward_ces:
                rew_desc = "、".join(
                    f"{slot + 1}号位冠位奖励槽「{name}」(0 COST)"
                    for slot, (_cid, name) in sorted(assigned_grand_reward_ces.items())
                )
                summary_lines.append(f"👑 已自动装备冠位奖励礼装：{rew_desc}")
            raw_grand_hints = (
                st.bond_optimization.get("grand_reward_hints")
                if isinstance(st.bond_optimization, dict)
                else None
            )
            if isinstance(raw_grand_hints, list):
                pending_grand = [
                    gh
                    for gh in raw_grand_hints
                    if isinstance(gh, dict)
                    and not gh.get("already_equipped")
                    and not gh.get("auto_equipped")
                ]
                if pending_grand:
                    summary_lines.append(
                        "👑 冠位奖励槽（0 COST）未自动完成提示（可手动补充装备）："
                    )
                    for gh in pending_grand:
                        gh_slot = int(gh.get("slot", 0)) + 1
                        gh_name = str(gh.get("name") or "")
                        gh_ce = str(gh.get("ce_name") or "")
                        gh_atk = str(gh.get("atk_tier_label") or "")
                        gh_gain = float(gh.get("marginal_gain") or 0.0)
                        summary_lines.append(
                            f"  · {gh_slot}号位冠位「{gh_name}」→ 奖励槽「{gh_ce}」"
                            f"[{gh_atk}, +{gh_gain:.0f}]"
                        )
            raw_form_hints = (
                st.bond_optimization.get("form_hints")
                if isinstance(st.bond_optimization, dict)
                else None
            )
            if isinstance(raw_form_hints, list) and raw_form_hints:
                summary_lines.append("⚠️ 形态调整提示（请手动调整战斗形象以吃满本次羁绊加成）：")
                for fh in raw_form_hints:
                    if not isinstance(fh, dict):
                        continue
                    fh_slot = int(fh.get("slot", 0)) + 1
                    fh_name = str(fh.get("name") or "")
                    fh_form = str(fh.get("recommended_form") or "")
                    fh_ces = "、".join(f"「{c}」" for c in (fh.get("triggered_ces") or []))
                    fh_cos = "（若未解锁该灵衣则加成不生效）" if fh.get("is_costume") else ""
                    summary_lines.append(
                        f"  · {fh_slot}号位「{fh_name}」→ 【{fh_form}】{fh_cos}（触发 {fh_ces}）"
                    )
            summary_lines.append("当前已停留在编队确认页，确认无误后即可开始刷本。")

        if cfg.post_sync_action == "start_battle":
            msg = (
                "当前编队已完全匹配，正在按设置自动进入战斗..."
                if already_matched
                else "自动配队已完成并通过复核，正在按设置自动进入战斗..."
            )
            self._update_status(
                state="finished",
                step_index=total_steps,
                total_steps=total_steps,
                current_step_label="配队完成，自动进入战斗",
                last_message=msg,
                alert_title=None,
                alert_detail=None,
                alert_reason=None,
            )
            self._emit("team_sync_status", msg)
            return

        detail = "\n".join(summary_lines)
        title = "编队已完全匹配，可以开始刷本" if already_matched else "自动配队已完成"
        msg = (
            "当前编队已完全符合 Chaldea 配队，无需调整"
            if already_matched
            else "自动配队已完成并通过复核，请确认后点击开始刷本"
        )
        self._update_status(
            state="finished",
            step_index=total_steps,
            total_steps=total_steps,
            current_step_label="编队已完全匹配" if already_matched else "自动配队完成",
            last_message=msg,
            alert_title=title,
            alert_detail=detail,
            alert_reason="auto_team_completed",
        )
        self._emit(
            "team_sync_status",
            msg,
            extra={
                "completed_modal": {
                    "title": title,
                    "detail": detail,
                    "reason": "auto_team_completed",
                }
            },
        )

    def _advance_step(self, step_idx: int, total_steps: int, label: str) -> None:
        self._update_status(
            step_index=step_idx,
            total_steps=total_steps,
            current_step_label=label,
            last_message=f"[{step_idx}/{total_steps}] {label}",
        )
        self._emit("team_sync_status", f"[{step_idx}/{total_steps}] {label}")

    def _wait_for_team_screen(self, timeout_sec: float) -> np.ndarray | None:
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            frame = self.device.capture()
            if self.battle_vision.is_stage(frame, "team"):
                return frame
            self._sleep(0.25)
        return None

    def _wait_leave_team_screen(self, timeout_sec: float) -> np.ndarray | None:
        deadline = time.monotonic() + timeout_sec
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            frame = self.device.capture()
            if not self.battle_vision.is_stage(frame, "team"):
                return frame
            self._sleep(0.25)
        return None

    # ------------------------------------------------------------------
    # Atomic Actions
    # ------------------------------------------------------------------

    def _remove_slot_servant(self, slot: int, cfg: TeamSyncConfig) -> bool:
        sx, sy = self.device.mapper.get_point("team_servant_slots", slot)
        self.device.tap(sx, sy)
        frame = self._wait_leave_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            if not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title="未能进入从者选择界面，已停机",
                    detail=f"点击 {slot + 1} 号位后未检测到画面切换到从者列表，请检查游戏画面后重试。",
                )
            return False

        # In FGO Servant Box, the currently equipped servant card auto-scrolls into view
        # with an overlaid 'はずす / 卸下' pill button directly on that card.
        self._sleep(max(0.45, cfg.action_delay_sec))
        frame = self.device.capture()
        remove_tpl = self.team_vision._ui_tpl("box_remove.png")
        remove_pt: tuple[int, int] | None = None
        if remove_tpl is not None:
            grid_rect = self.device.mapper.get_roi("box_grid")
            grid_roi = crop_roi(frame, grid_rect)
            scale = self.device.mapper.metrics.scale
            for mul in (1.0, 0.85, 0.72, 1.15):
                hit = match_template(grid_roi, remove_tpl, threshold=0.72, scale=scale * mul)
                if hit is not None:
                    abs_rect = _offset_rect(grid_rect, hit[1])
                    remove_pt = (
                        (abs_rect[0] + abs_rect[2]) // 2,
                        (abs_rect[1] + abs_rect[3]) // 2,
                    )
                    self._set_preview_boxes(
                        [
                            DetectionBox(
                                label="はずす",
                                rect=abs_rect,
                                score=hit[0],
                                category="ui",
                                color_bgr=COLOR_BOX_MATCH,
                            )
                        ]
                    )
                    break

        if remove_pt is None:
            # Fallback: tap back so we don't blindly pick a wrong servant
            bx, by = self.device.mapper.get_point("box_back_btn")
            self.device.tap(bx, by)
            self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
            self._trigger_alert(
                reason="auto_team_remove_failed",
                title=f"未识别到 {slot + 1} 号位的卸下按钮，已停机",
                detail=(
                    f"进入 {slot + 1} 号位从者列表后未检测到「はずす / 卸下」按钮。\n"
                    "请先手动卸下该槽位多余从者，或重置从者筛选后再试。"
                ),
            )
            return False

        self.device.tap(*remove_pt)
        self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        return True

    def _execute_party_swaps(
        self,
        swaps: list[tuple[int, int]],
        step_idx: int,
        total_steps: int,
        cfg: TeamSyncConfig,
    ) -> int:
        frame = self.device.capture()
        btn_x, btn_y = self.team_vision.detect_button_point(
            frame,
            "team_party_swap_btn",
            "team_party_swap_btn",
            tpl_names=("team_party_swap.png",),
            ocr_keywords=("配置変更", "位置变更", "配置"),
        )
        self.device.tap(btn_x, btn_y)
        self._sleep(max(0.55, cfg.action_delay_sec))

        for slot_a, slot_b in swaps:
            if self._stop_event.is_set():
                return -1
            step_idx += 1
            self._advance_step(
                step_idx, total_steps, f"拖拽换位：{slot_a + 1} 号位 ↔ {slot_b + 1} 号位"
            )
            ax, ay = self.device.mapper.get_point("team_servant_slots", slot_a)
            bx, by = self.device.mapper.get_point("team_servant_slots", slot_b)
            # FGO Party Swap mode swaps servants via drag-and-drop
            self.device.swipe(ax, ay, bx, by, duration_ms=550)
            self._sleep(max(0.55, cfg.action_delay_sec))

        cx, cy = self.device.mapper.get_point("team_party_swap_confirm")
        self.device.tap(cx, cy)
        self._sleep(max(0.55, cfg.action_delay_sec))
        post_swap = self.device.capture()
        shortage_confirm = self.team_vision.detect_starting_member_shortage_confirm(post_swap)
        if shortage_confirm is not None:
            self._emit("log", "检测到「スターティングメンバー不足」换位确认弹窗，已自动点击決定完成换位")
            self.device.tap(*shortage_confirm)
            self._sleep(max(0.55, cfg.action_delay_sec))
        self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        return step_idx

    def _scroll_filter_modal_to_top(
        self, cfg: TeamSyncConfig, frame: np.ndarray
    ) -> np.ndarray:
        """Guarantee the open Filter modal's internal list is scrolled strictly back to top."""
        modal_frame = frame
        thumb = self.team_vision.detect_scrollbar_thumb(modal_frame, "filter_modal")
        if thumb is None or thumb[5]:
            return modal_frame

        # 1) Fast path: drag the modal scrollbar thumb straight to track top in a single gesture
        thumb_y1, thumb_y2, thumb_cx, track_top_y, _, _ = thumb
        thumb_cy = (thumb_y1 + thumb_y2) // 2
        self.device.swipe(thumb_cx, thumb_cy, thumb_cx, track_top_y, duration_ms=380)
        self._sleep(max(0.45, cfg.action_delay_sec))
        modal_frame = self.device.capture()
        if self.team_vision.is_filter_modal_at_top(modal_frame):
            return modal_frame

        # 2) Reliable fallback: downward-finger swipes inside modal body until top or unchanged
        prev_sig = self.team_vision.grid_signature(modal_frame, roi_name="box_filter_modal")
        for _ in range(6):
            if self._stop_event.is_set():
                break
            sx, sy1 = self.device.mapper.map_point((960, 290), "center")
            _, sy2 = self.device.mapper.map_point((960, 830), "center")
            self.device.swipe(sx, sy1, sx, sy2, duration_ms=360)
            self._sleep(max(0.40, cfg.action_delay_sec))
            modal_frame = self.device.capture()
            if self.team_vision.is_filter_modal_at_top(modal_frame):
                break
            cur_sig = self.team_vision.grid_signature(modal_frame, roi_name="box_filter_modal")
            if self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                break
            prev_sig = cur_sig
        return modal_frame

    def _scroll_filter_modal_to_bottom(
        self, cfg: TeamSyncConfig, frame: np.ndarray
    ) -> np.ndarray:
        """Jump the open Filter modal's internal list straight to the very bottom."""
        modal_frame = frame
        thumb = self.team_vision.detect_scrollbar_thumb(modal_frame, "filter_modal")
        if thumb is None or self.team_vision.is_filter_modal_at_bottom(modal_frame):
            return modal_frame

        # 1) Fast path: drag the modal scrollbar thumb straight to track bottom in one gesture
        thumb_y1, thumb_y2, thumb_cx, _, track_bottom_y, _ = thumb
        thumb_cy = (thumb_y1 + thumb_y2) // 2
        self.device.swipe(thumb_cx, thumb_cy, thumb_cx, track_bottom_y, duration_ms=420)
        self._sleep(max(0.45, cfg.action_delay_sec))
        modal_frame = self.device.capture()
        if self.team_vision.is_filter_modal_at_bottom(modal_frame):
            return modal_frame

        # 2) Fallback: large upward-finger swipes until scrollbar hits bottom or 2 unchanged frames
        prev_sig = self.team_vision.grid_signature(modal_frame, roi_name="box_filter_modal")
        unchanged_streak = 0
        for _ in range(10):
            if self._stop_event.is_set():
                break
            sx, sy1 = self.device.mapper.map_point((960, 825), "center")
            _, sy2 = self.device.mapper.map_point((960, 235), "center")
            self.device.swipe(sx, sy1, sx, sy2, duration_ms=340)
            self._sleep(max(0.40, cfg.action_delay_sec))
            modal_frame = self.device.capture()
            if self.team_vision.is_filter_modal_at_bottom(modal_frame):
                break
            cur_sig = self.team_vision.grid_signature(modal_frame, roi_name="box_filter_modal")
            if self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                unchanged_streak += 1
                if unchanged_streak >= 2:
                    break
            else:
                unchanged_streak = 0
            prev_sig = cur_sig
        return modal_frame

    def _scroll_box_to_top(self, cfg: TeamSyncConfig, *, is_ce: bool = False) -> None:
        """Ensure Servant Box or CE Box is scrolled back to Row 1 before downward scanning."""
        kind: Literal["ce_box", "servant_box"] = "ce_box" if is_ce else "servant_box"
        roi_name = "ce_box_grid" if is_ce else "box_grid"
        frame = self.device.capture()
        thumb = self.team_vision.detect_scrollbar_thumb(frame, kind)
        if thumb is None or thumb[5]:
            return

        label = "礼装" if is_ce else "从者"
        self._emit("log", f"检测到{label} Box 未位于顶部，正在拉回顶部后再扫描")

        # 1) Fast path: drag the right-side white scrollbar thumb directly to track top
        thumb_y1, thumb_y2, thumb_cx, track_top_y, _, _ = thumb
        thumb_cy = (thumb_y1 + thumb_y2) // 2
        self.device.swipe(thumb_cx, thumb_cy, thumb_cx, track_top_y, duration_ms=420)
        self._sleep(max(0.50, cfg.action_delay_sec))
        frame = self.device.capture()
        if self.team_vision.is_box_scrolled_to_top(frame, is_ce=is_ce):
            return

        # 2) Fallback: downward-finger swipes inside the Box grid until top or 2 unchanged frames
        prev_sig = self.team_vision.grid_signature(frame, roi_name=roi_name)
        unchanged_streak = 0
        for _ in range(15):
            if self._stop_event.is_set():
                return
            y_start = 575 if is_ce else 335
            y_end = 995 if is_ce else 950
            sx, sy1 = self.device.mapper.map_point((960, y_start), "center")
            _, sy2 = self.device.mapper.map_point((960, y_end), "center")
            self.device.swipe(sx, sy1, sx, sy2, duration_ms=340)
            self._sleep(max(0.45, cfg.action_delay_sec))
            frame = self.device.capture()
            if self.team_vision.is_box_scrolled_to_top(frame, is_ce=is_ce):
                return
            cur_sig = self.team_vision.grid_signature(frame, roi_name=roi_name)
            if self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                unchanged_streak += 1
                if unchanged_streak >= 2:
                    return
            else:
                unchanged_streak = 0
            prev_sig = cur_sig

    def _open_and_reset_filter_modal(self, cfg: TeamSyncConfig) -> np.ndarray | None:
        """Open Box Filter modal, wait until visible, tap Reset, and scroll modal back to top."""
        frame = self.device.capture()
        fx, fy = self.team_vision.detect_button_point(
            frame,
            "box_filter_btn",
            "box_filter_btn",
            tpl_names=("box_filter.png",),
            ocr_keywords=("フィルター", "筛选"),
        )
        self.device.tap(fx, fy)

        # Wait until the Filter modal actually finishes animating in
        modal_frame: np.ndarray | None = None
        deadline = time.monotonic() + min(3.5, cfg.screen_wait_timeout_sec)
        retried_open = False
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            self._sleep(0.25)
            cur = self.device.capture()
            if self.team_vision.is_filter_modal_open(cur):
                modal_frame = cur
                break
            if not retried_open and (deadline - time.monotonic()) < 1.8:
                retried_open = True
                self.device.tap(fx, fy)

        if modal_frame is None:
            # Proceed best-effort with current capture (e.g., synthetic tests without templates/OCR)
            modal_frame = self.device.capture()

        # Reset any pre-existing user filters (including leftover '絆アップ' or previous class)
        rx, ry = self.team_vision.detect_button_point(
            modal_frame,
            "box_filter_reset_btn",
            "box_filter_reset_btn",
            tpl_names=("box_filter_reset.png",),
            ocr_keywords=("初期", "重置", "全部解除"),
        )
        self.device.tap(rx, ry)
        self._sleep(max(0.45, cfg.action_delay_sec))

        # Scroll modal content strictly back to the very top so rarity/class rows are never shifted
        modal_frame = self.device.capture()
        return self._scroll_filter_modal_to_top(cfg, modal_frame)

    def _apply_box_filter(
        self,
        *,
        class_key: str | None,
        rarity: int | None,
        cfg: TeamSyncConfig,
        require_mlb: bool = False,
    ) -> bool:
        """Reset Box filter to top and apply rarity-first, OCR-verified rarity/class/MLB filters.

        Returns True if the CE MLB filter ('最大進化済み / 已最大进化') was applied in-game.
        """
        if not cfg.use_box_filter:
            return False
        cur_box = self.device.capture()
        has_active_filter = self.team_vision.is_box_filter_active(cur_box)
        if class_key is None and rarity is None and not require_mlb and not has_active_filter:
            return False

        modal_frame = self._open_and_reset_filter_modal(cfg)
        if modal_frame is None or self._stop_event.is_set():
            return False

        ocr_ready = LocalOcrEngine.is_available(self.team_vision.server)
        applied_parts: list[str] = []
        mlb_filter_applied = False

        # 1) Always select rarity FIRST (e.g. 5★) before class/enhancement/effect rows
        if rarity is not None:
            if ocr_ready:
                rar_hit = self.team_vision.find_filter_rarity_button(modal_frame, rarity)
                if rar_hit is not None:
                    (px, py), lbl = rar_hit
                    self.device.tap(px, py)
                    applied_parts.append(f"{rarity}★(OCR:{lbl})")
                    self._sleep(max(0.30, cfg.action_delay_sec * 0.8))
                elif self.team_vision.is_filter_modal_at_top(modal_frame):
                    # Modal was just reset & confirmed at top -> tap calibrated rarity coord directly
                    # without scrolling down and risking losing top position.
                    rar_pt = self.device.mapper.get_group_point(
                        "box_filter_rarities", str(rarity)
                    )
                    if rar_pt is not None:
                        self.device.tap(*rar_pt)
                        applied_parts.append(f"{rarity}★(顶部坐标)")
                        self._sleep(max(0.30, cfg.action_delay_sec * 0.8))
                else:
                    modal_frame = self._scroll_filter_modal_to_top(cfg, self.device.capture())
                    rar_hit2 = self.team_vision.find_filter_rarity_button(modal_frame, rarity)
                    if rar_hit2 is not None:
                        (px, py), lbl = rar_hit2
                        self.device.tap(px, py)
                        applied_parts.append(f"{rarity}★(OCR:{lbl})")
                        self._sleep(max(0.30, cfg.action_delay_sec * 0.8))
                    else:
                        rar_pt = self.device.mapper.get_group_point(
                            "box_filter_rarities", str(rarity)
                        )
                        if rar_pt is not None:
                            self.device.tap(*rar_pt)
                            applied_parts.append(f"{rarity}★(顶部坐标)")
                            self._sleep(max(0.30, cfg.action_delay_sec * 0.8))
            else:
                rar_pt = self.device.mapper.get_group_point("box_filter_rarities", str(rarity))
                if rar_pt is not None:
                    self.device.tap(*rar_pt)
                    applied_parts.append(f"{rarity}★(坐标)")
                    self._sleep(max(0.30, cfg.action_delay_sec * 0.8))

        # 2) For CE Box with MLB required, also tick '最大進化済み / 已最大进化' under '強化状況'
        if require_mlb and class_key is None and ocr_ready:
            prev_mlb_sig: np.ndarray | None = None
            mlb_unchanged_streak = 0
            for mlb_scroll in range(5):
                if self._stop_event.is_set():
                    return False
                cur_modal = self.device.capture() if mlb_scroll > 0 else modal_frame
                mlb_hit = self.team_vision.find_ce_filter_mlb_button(cur_modal)
                if mlb_hit is not None:
                    (px, py), lbl = mlb_hit
                    self.device.tap(px, py)
                    applied_parts.append(f"最大进化(OCR:{lbl})")
                    mlb_filter_applied = True
                    self._sleep(max(0.30, cfg.action_delay_sec * 0.8))
                    break
                cur_mlb_sig = self.team_vision.grid_signature(
                    cur_modal, roi_name="box_filter_modal"
                )
                if mlb_scroll > 0 and self.team_vision.is_grid_unchanged(
                    prev_mlb_sig, cur_mlb_sig
                ):
                    mlb_unchanged_streak += 1
                    if mlb_unchanged_streak >= 2:
                        break
                else:
                    mlb_unchanged_streak = 0
                prev_mlb_sig = cur_mlb_sig
                if mlb_scroll < 4:
                    sx, sy1 = self.device.mapper.map_point((960, 760), "center")
                    _, sy2 = self.device.mapper.map_point((960, 340), "center")
                    self.device.swipe(sx, sy1, sx, sy2, duration_ms=420)
                    self._sleep(max(0.45, cfg.action_delay_sec))

        # 3) Select Servant class via OCR + grid-anchor (scroll down modal if pushed down)
        if class_key is not None:
            cls_clicked = False
            if ocr_ready:
                prev_m_sig: np.ndarray | None = None
                for m_scroll in range(4):
                    if self._stop_event.is_set():
                        return False
                    cur_modal = self.device.capture() if m_scroll > 0 else modal_frame
                    cls_hit = self.team_vision.find_filter_class_button(cur_modal, class_key)
                    if cls_hit is not None:
                        (px, py), lbl = cls_hit
                        self.device.tap(px, py)
                        applied_parts.append(
                            f"{CLASS_FILTER_LABELS_CN.get(class_key, class_key)}(OCR:{lbl})"
                        )
                        cls_clicked = True
                        self._sleep(max(0.30, cfg.action_delay_sec * 0.8))
                        break
                    cur_m_sig = self.team_vision.grid_signature(
                        cur_modal, roi_name="box_filter_modal"
                    )
                    if m_scroll > 0 and self.team_vision.is_grid_unchanged(prev_m_sig, cur_m_sig):
                        break
                    prev_m_sig = cur_m_sig
                    if m_scroll < 3:
                        sx, sy1 = self.device.mapper.map_point((960, 740), "center")
                        _, sy2 = self.device.mapper.map_point((960, 440), "center")
                        self.device.swipe(sx, sy1, sx, sy2, duration_ms=380)
                        self._sleep(max(0.40, cfg.action_delay_sec))
            else:
                cls_pt = self.device.mapper.get_group_point("box_filter_classes", class_key)
                if cls_pt is not None:
                    self.device.tap(*cls_pt)
                    applied_parts.append(
                        f"{CLASS_FILTER_LABELS_CN.get(class_key, class_key)}(坐标)"
                    )
                    cls_clicked = True
                    self._sleep(max(0.30, cfg.action_delay_sec * 0.8))

            if not cls_clicked and ocr_ready:
                self._emit(
                    "log",
                    f"筛选弹窗未识别到「{CLASS_FILTER_LABELS_CN.get(class_key, class_key)}」"
                    "按钮，仅保留星级筛选以防误点其他职阶",
                )

        if applied_parts:
            self._emit("log", "Box 筛选已重置并应用：" + " / ".join(applied_parts))
        elif has_active_filter:
            self._emit("log", "已清除 Box 残留旧筛选条件")

        confirm_frame = self.device.capture()
        cx, cy = self.team_vision.detect_button_point(
            confirm_frame,
            "box_filter_confirm_btn",
            "box_filter_confirm_btn",
            tpl_names=("box_filter_confirm.png", "decide.png"),
            ocr_keywords=("決定", "确定"),
        )
        self.device.tap(cx, cy)
        self._sleep(max(0.70, cfg.action_delay_sec))
        return mlb_filter_applied

    def _scroll_box_down(
        self, cfg: TeamSyncConfig, *, is_ce: bool = False, firm: bool = False
    ) -> None:
        if is_ce:
            y1 = 975 if firm else 950
            y2 = 540 if firm else 565
            dur = 580 if firm else 520
        else:
            y1 = 910 if firm else 880
            y2 = 340 if firm else 380
            dur = 560 if firm else 520
        sx, sy1 = self.device.mapper.map_point((960, y1), "center")
        _, sy2 = self.device.mapper.map_point((960, y2), "center")
        self.device.swipe(sx, sy1, sx, sy2, duration_ms=dur)
        self._sleep(max(0.55 if is_ce else 0.50, cfg.action_delay_sec))

    def _pick_servant_for_slot(
        self,
        slot: int,
        member: TeamMember,
        cfg: TeamSyncConfig,
        *,
        allow_temp_cost_exceeded: bool = False,
    ) -> bool:
        svt_name = member.name_cn or member.name or f"ID {member.svt_id}"
        if not self.atlas_cache.list_entity_assets("servant", member.svt_id, "faces"):
            self._trigger_alert(
                reason="auto_team_missing_template",
                title="缺少目标从者头像缓存，已停机",
                detail=(
                    f"本地缓存中缺少「{svt_name}」（ID {member.svt_id}）的头像素材，无法在 Box 中识别。\n"
                    "请重新导入 Chaldea 链接或在「资料缓存」刷新该从者素材后再试。"
                ),
            )
            return False

        sx, sy = self.device.mapper.get_point("team_servant_slots", slot)
        self.device.tap(sx, sy)
        frame = self._wait_leave_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            if not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title="未能进入从者选择界面，已停机",
                    detail=f"点击 {slot + 1} 号位后未检测到画面离开编队确认页，请检查模拟器画面后重试。",
                )
            return False

        cls_key, rarity = self.team_vision.resolve_entity_filter_meta("servant", member.svt_id)
        if cls_key is None:
            cls_key = normalize_filter_class(member.class_name)
        self._apply_box_filter(class_key=cls_key, rarity=rarity, cfg=cfg)
        self._scroll_box_to_top(cfg, is_ce=False)

        prev_sig: np.ndarray | None = None
        unchanged_streak = 0
        best_seen_score = 0.0
        for scroll_idx in range(cfg.max_box_scrolls + 1):
            if self._stop_event.is_set():
                return False
            cur_frame = self.device.capture()
            outcome = self.team_vision.find_servant_in_box(
                cur_frame, member.svt_id, exclude_in_party=True
            )
            best_seen_score = max(best_seen_score, outcome.best_raw_score)
            self._set_preview_boxes(outcome.boxes)

            if outcome.match is not None:
                self._emit(
                    "log",
                    f"从者 Box 第 {scroll_idx + 1} 页命中「{svt_name}」"
                    f"（匹配度 {outcome.match.score:.2f}），点击选中",
                )
                # In FGO Servant Box, tapping the target servant card directly assigns and returns
                self.device.tap(*outcome.match.click_pos)
                returned = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                if returned is None:
                    post_frame = self.device.capture()
                    if self.team_vision.is_total_cost_exceeded(post_frame, on_box_screen=True):
                        self._trigger_alert(
                            reason="auto_team_cost_exceeded",
                            title="队伍总 COST 超出上限，已自动停机",
                            detail=(
                                f"为 {slot + 1} 号位上阵「{svt_name}」后队伍总 COST 超出上限。\n"
                                "由于剧本空余槽位默认保留原有蹭羁绊从者，请先在游戏内手动卸下或替换部分后排从者/礼装后再试。"
                            ),
                        )
                        return False
                    self._trigger_alert(
                        reason="auto_team_box_return_failed",
                        title=f"选中「{svt_name}」后未能返回编队页，已停机",
                        detail="请检查游戏是否弹出 COST 超限或编成限制提示窗口。",
                    )
                    return False
                if self.team_vision.is_total_cost_exceeded(returned, on_box_screen=False):
                    if allow_temp_cost_exceeded:
                        self._emit(
                            "log",
                            f"上阵「{svt_name}」后当前临时超 COST，将在后续羁绊礼装优化阶段自动释放旧礼装压回上限",
                        )
                        return True
                    self._trigger_alert(
                        reason="auto_team_cost_exceeded",
                        title="队伍总 COST 超出上限，已自动停机",
                        detail=(
                            f"为 {slot + 1} 号位上阵「{svt_name}」后队伍总 COST 超出上限。\n"
                            "由于剧本空余槽位默认保留原有蹭羁绊从者，请先在游戏内手动卸下或替换部分后排从者/礼装后再试。"
                        ),
                    )
                    return False
                return True

            cur_sig = self.team_vision.grid_signature(cur_frame, roi_name="box_grid")
            if scroll_idx > 0 and self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                unchanged_streak += 1
                if unchanged_streak >= 2:
                    break
            else:
                unchanged_streak = 0
            prev_sig = cur_sig
            if scroll_idx < cfg.max_box_scrolls:
                self._scroll_box_down(cfg, is_ce=False, firm=(unchanged_streak > 0))

        cls_label = CLASS_FILTER_LABELS_CN.get(cls_key or "", member.class_name or "未知职阶")
        rar_label = f"{rarity}★" if rarity else "未知星级"
        self._trigger_alert(
            reason="auto_team_servant_not_found",
            title=f"未在本地 Box 中识别到「{svt_name}」，已自动停机",
            detail=(
                f"剧本要求 {slot + 1} 号位上阵「{svt_name}」（{cls_label} · {rar_label}，ID {member.svt_id}），\n"
                f"已扫描本地从者 Box 到底仍未识别到匹配角色（最高相似度 {best_seen_score:.2f}）。\n"
                "请确认该从者是否在本地保管室外、是否已被灵衣/特殊筛选隐藏，或手动编队后再继续。"
            ),
        )
        return False

    def _pick_ce_for_slot(
        self,
        slot: int,
        member: TeamMember,
        cfg: TeamSyncConfig,
        *,
        exclude_in_party: bool = False,
        allow_steal_confirm: bool = True,
        allow_temp_cost_exceeded: bool = False,
    ) -> bool:
        assert member.ce_id is not None
        ce_name = member.ce_name_cn or member.ce_name or f"ID {member.ce_id}"
        need_mlb = bool(cfg.require_mlb_ce and member.ce_limit_break)
        res = self._pick_ce_by_id_for_slot(
            slot,
            member.ce_id,
            ce_name,
            require_mlb=need_mlb,
            cfg=cfg,
            skip_filter=False,
            alert_on_missing=True,
            exclude_in_party=exclude_in_party,
            allow_steal_confirm=allow_steal_confirm,
            allow_temp_cost_exceeded=allow_temp_cost_exceeded,
        )
        return res == "ok"

    def _pick_ce_by_id_for_slot(
        self,
        slot: int,
        ce_id: int,
        ce_name: str,
        *,
        require_mlb: bool,
        cfg: TeamSyncConfig,
        skip_filter: bool = False,
        apply_bond_filter: bool = False,
        alert_on_missing: bool = True,
        max_scrolls_override: int | None = None,
        exclude_in_party: bool = False,
        allow_steal_confirm: bool = True,
        allow_temp_cost_exceeded: bool = False,
    ) -> Literal["ok", "not_found", "cost_exceeded", "error"]:
        if not self.team_vision._get_ce_box_template_paths(ce_id)[0]:
            if alert_on_missing:
                self._trigger_alert(
                    reason="auto_team_missing_template",
                    title="缺少目标礼装素材缓存，已停机",
                    detail=(
                        f"本地缓存中缺少礼装「{ce_name}」（ID {ce_id}）的图像素材。\n"
                        "请重新导入 Chaldea 链接或在「资料缓存」刷新后重试。"
                    ),
                )
            return "not_found"

        cx, cy = self.device.mapper.get_point("team_ce_slots", slot)
        self.device.tap(cx, cy)
        frame = self._wait_leave_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            if not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title="未能进入礼装选择界面，已停机",
                    detail=f"点击 {slot + 1} 号位礼装槽后未检测到画面切换到礼装列表，请检查后重试。",
                )
            return "error"

        mlb_filter_applied = False
        if not skip_filter:
            if apply_bond_filter:
                self._apply_bond_ce_box_filter(cfg)
            else:
                _, rarity = self.team_vision.resolve_entity_filter_meta("equip", ce_id)
                mlb_filter_applied = self._apply_box_filter(
                    class_key=None,
                    rarity=rarity,
                    cfg=cfg,
                    require_mlb=require_mlb,
                )
        self._scroll_box_to_top(cfg, is_ce=True)
        # When FGO's own '最大進化済み' filter is active, every displayed CE is guaranteed MLB
        check_mlb_in_box = bool(require_mlb and not mlb_filter_applied)

        scroll_limit = (
            max_scrolls_override
            if max_scrolls_override is not None
            else max(cfg.max_ce_box_scrolls, cfg.max_box_scrolls)
        )
        prev_sig: np.ndarray | None = None
        unchanged_streak = 0
        best_seen_score = 0.0
        saw_non_mlb = False
        for scroll_idx in range(scroll_limit + 1):
            if self._stop_event.is_set():
                return "error"
            cur_frame = self.device.capture()
            outcome = self.team_vision.find_ce_in_box(
                cur_frame,
                ce_id,
                require_mlb=check_mlb_in_box,
                exclude_in_party=exclude_in_party,
            )
            best_seen_score = max(best_seen_score, outcome.best_raw_score)
            saw_non_mlb = saw_non_mlb or outcome.found_non_mlb
            self._set_preview_boxes(outcome.boxes)

            if outcome.match is not None:
                self._emit(
                    "log",
                    f"礼装 Box 第 {scroll_idx + 1} 页命中「{ce_name}」"
                    f"（匹配度 {outcome.match.score:.2f}），点击装备",
                )
                self.device.tap(*outcome.match.click_pos)
                self._sleep(max(0.55, cfg.action_delay_sec))
                after_tap = self.device.capture()

                # If the CE is currently equipped on another party member, FGO pops up a
                # '概念礼装の装備変更' (はい / いいえ) confirmation dialog before returning to CE Box.
                yes_pt = self.team_vision.detect_confirm_yes_button(after_tap)
                if yes_pt is not None:
                    if not allow_steal_confirm:
                        self._emit(
                            "log",
                            f"拦截到受保护礼装「{ce_name}」的转移确认弹窗，已拒绝扒走原槽位礼装并安全返回",
                        )
                        cancel_pt = (
                            self.team_vision.detect_party_modal_cancel_button(after_tap)
                            or self.device.mapper.map_point((664, 845), "center")
                        )
                        self.device.tap(*cancel_pt)
                        self._sleep(max(0.45, cfg.action_delay_sec))
                        bx, by = self.device.mapper.get_point("box_back_btn")
                        self.device.tap(bx, by)
                        self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                        return "not_found"
                    self._emit("log", "检测到礼装转移确认弹窗，已自动点击确认（はい）")
                    self.device.tap(*yes_pt)
                    self._sleep(max(0.65, cfg.action_delay_sec))
                    after_tap = self.device.capture()

                if not allow_temp_cost_exceeded and self.team_vision.is_total_cost_exceeded(
                    after_tap, on_box_screen=True
                ):
                    if alert_on_missing:
                        self._trigger_alert(
                            reason="auto_team_cost_exceeded",
                            title="队伍总 COST 超出上限，已自动停机",
                            detail=(
                                f"为 {slot + 1} 号位装备礼装「{ce_name}」后队伍总 COST 超出上限。\n"
                                "由于剧本空余槽位默认保留原有蹭羁绊从者，请先手动调整后排从者/礼装降低 COST 后再试。"
                            ),
                        )
                    else:
                        bx, by = self.device.mapper.get_point("box_back_btn")
                        self.device.tap(bx, by)
                        self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                    return "cost_exceeded"

                if not self.battle_vision.is_stage(after_tap, "team"):
                    dx, dy = self.team_vision.detect_button_point(
                        after_tap,
                        "box_decide_btn",
                        "box_decide_btn",
                        tpl_names=("box_ce_decide.png", "decide.png"),
                        ocr_keywords=("決定", "确定"),
                    )
                    self.device.tap(dx, dy)
                    self._sleep(max(0.55, cfg.action_delay_sec))
                    post_decide = self.device.capture()
                    yes_pt2 = self.team_vision.detect_confirm_yes_button(post_decide)
                    if yes_pt2 is not None:
                        self._emit("log", "检测到礼装装备二次确认弹窗，已自动点击确认")
                        self.device.tap(*yes_pt2)
                        self._sleep(max(0.55, cfg.action_delay_sec))
                        post_decide = self.device.capture()
                        if not self.battle_vision.is_stage(post_decide, "team"):
                            self.device.tap(dx, dy)

                    returned = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                    if returned is None:
                        cur = self.device.capture()
                        if self.team_vision.is_total_cost_exceeded(cur, on_box_screen=True):
                            if alert_on_missing:
                                self._trigger_alert(
                                    reason="auto_team_cost_exceeded",
                                    title="队伍总 COST 超出上限，已自动停机",
                                    detail=(
                                        f"为 {slot + 1} 号位装备礼装「{ce_name}」后总 COST 超出上限，无法确定保存。\n"
                                        "请先手动调整后排空位上的蹭羁绊从者/礼装降低 COST 后再试。"
                                    ),
                                )
                            else:
                                bx, by = self.device.mapper.get_point("box_back_btn")
                                self.device.tap(bx, by)
                                self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                            return "cost_exceeded"
                        self._trigger_alert(
                            reason="auto_team_box_return_failed",
                            title=f"装备礼装「{ce_name}」后未能返回编队页，已停机",
                            detail="请检查礼装界面是否存在未关闭弹窗或总 COST 超限。",
                        )
                        return "error"
                    if not allow_temp_cost_exceeded and self.team_vision.is_total_cost_exceeded(
                        returned, on_box_screen=False
                    ):
                        if alert_on_missing:
                            self._trigger_alert(
                                reason="auto_team_cost_exceeded",
                                title="队伍总 COST 超出上限，已自动停机",
                                detail=(
                                    f"为 {slot + 1} 号位装备礼装「{ce_name}」后总 COST 超出上限。\n"
                                    "请先手动调整后排空位上的蹭羁绊从者/礼装降低 COST 后再试。"
                                ),
                            )
                        return "cost_exceeded"
                return "ok"

            cur_sig = self.team_vision.grid_signature(cur_frame, roi_name="ce_box_grid")
            if scroll_idx > 0 and self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                unchanged_streak += 1
                at_bottom = self.team_vision.is_box_scrolled_to_bottom(cur_frame, is_ce=True)
                required_streak = 4 if at_bottom is False else 3
                # Require consecutive unchanged frames (with firmer retry swipes) so a transient
                # lag or dropped swipe never prematurely aborts scanning a large 5★ CE inventory.
                if unchanged_streak >= required_streak:
                    break
            else:
                unchanged_streak = 0
            prev_sig = cur_sig
            if scroll_idx < scroll_limit:
                self._scroll_box_down(cfg, is_ce=True, firm=(unchanged_streak > 0))

        if not alert_on_missing:
            bx, by = self.device.mapper.get_point("box_back_btn")
            self.device.tap(bx, by)
            self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
            return "not_found"

        mlb_hint = (
            "（检测到未满破版本，但当前策略要求满破）"
            if (require_mlb and saw_non_mlb)
            else ""
        )
        self._trigger_alert(
            reason="auto_team_ce_not_found",
            title=f"未在本地 Box 中识别到礼装「{ce_name}」，已自动停机",
            detail=(
                f"剧本要求 {slot + 1} 号位佩戴礼装「{ce_name}」（ID {ce_id}）{mlb_hint}，\n"
                f"已扫描本地礼装 Box 到底仍未找到匹配项（最高相似度 {best_seen_score:.2f}）。\n"
                "请确认该礼装不在保管室、未超过队伍 COST 上限，或在自动配队设置中关闭礼装同步后重试。"
            ),
        )
        return "not_found"

    def _pick_grand_sub_ce_by_id(
        self,
        slot: int,
        sub_slot: GrandCeSubSlot,
        ce_id: int,
        ce_name: str,
        *,
        require_mlb: bool,
        cfg: TeamSyncConfig,
        skip_filter: bool = False,
        apply_bond_filter: bool = False,
        alert_on_missing: bool = True,
        max_scrolls_override: int | None = None,
        exclude_in_party: bool = False,
        allow_steal_confirm: bool = True,
    ) -> Literal["ok", "not_found", "cost_exceeded", "error"]:
        """Equip a CE into a Grand Servant's `normal` / `bond` / `reward` sub-slot via the 3-CE modal."""
        sub_labels: dict[GrandCeSubSlot, str] = {
            "normal": "通常礼装",
            "bond": "羁绊礼装",
            "reward": "奖励礼装(0 COST)",
        }
        sub_label = sub_labels[sub_slot]
        if sub_slot != "bond" and not self.team_vision._get_ce_box_template_paths(ce_id)[0]:
            if alert_on_missing:
                self._trigger_alert(
                    reason="auto_team_missing_template",
                    title="缺少目标冠位礼装素材缓存，已停机",
                    detail=(
                        f"本地缓存中缺少礼装「{ce_name}」（ID {ce_id}）的图像素材。\n"
                        "请重新导入 Chaldea 链接或在「资料缓存」刷新后重试。"
                    ),
                )
            return "not_found"

        modal_frame = self._open_grand_ce_modal(slot, cfg)
        if modal_frame is None:
            cur = self.device.capture()
            if not self.battle_vision.is_stage(cur, "team"):
                bx, by = self.device.mapper.get_point("box_back_btn")
                self.device.tap(bx, by)
                self._wait_for_team_screen(min(3.5, cfg.screen_wait_timeout_sec))
            if alert_on_missing and not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title="未能打开冠位三礼装选择弹窗，已停机",
                    detail=(
                        f"点击 {slot + 1} 号位冠位礼装槽后未检测到「概念礼装選択（通常/絆/報酬アップ）」弹窗，"
                        "请确认该槽位在当前副本中已处于冠位编成状态后重试。"
                    ),
                )
            return "error"

        # Fast idempotency check right inside the 3-slot modal
        if self.team_vision.detect_grand_modal_ce_id(modal_frame, sub_slot, [ce_id]) == ce_id and (
            not require_mlb or self.team_vision.is_grand_modal_slot_mlb(modal_frame, sub_slot)
        ):
            self._emit(
                "log",
                f"{slot + 1} 号位冠位「{sub_label}」已佩戴「{ce_name}」，跳过重复操作",
            )
            self._close_grand_ce_modal(cfg, commit=False)
            return "ok"

        pt_key = f"grand_ce_{sub_slot}_slot"
        default_pts: dict[GrandCeSubSlot, tuple[int, int]] = {
            "normal": (586, 465),
            "bond": (960, 465),
            "reward": (1335, 465),
        }
        if pt_key in self.device.mapper.layout.get("points", {}):
            sx, sy = self.device.mapper.get_point(pt_key)
        else:
            sx, sy = self.device.mapper.map_point(default_pts[sub_slot], "center")
        self.device.tap(sx, sy)

        # Wait until the 3-slot modal transitions into the sub-slot CE Box
        sub_deadline = time.monotonic() + cfg.screen_wait_timeout_sec
        entered_sub = False
        while not self._stop_event.is_set() and time.monotonic() < sub_deadline:
            self._sleep(0.22)
            cur = self.device.capture()
            if not self.team_vision.is_grand_ce_modal_open(cur) and not self.battle_vision.is_stage(
                cur, "team"
            ):
                entered_sub = True
                break
        if not entered_sub:
            if self.team_vision.is_grand_ce_modal_open(self.device.capture()):
                self._close_grand_ce_modal(cfg, commit=False)
            if alert_on_missing and not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title=f"未能进入冠位「{sub_label}」选择界面，已停机",
                    detail=f"点击冠位弹窗中的「{sub_label}」后未检测到界面切换，请检查后重试。",
                )
            return "error"

        def _abort_sub_to_team() -> None:
            bx, by = self.device.mapper.get_point("box_back_btn")
            self.device.tap(bx, by)
            if self._wait_for_grand_ce_modal(min(3.5, cfg.screen_wait_timeout_sec)) is not None:
                self._close_grand_ce_modal(cfg, commit=False)
            else:
                self._wait_for_team_screen(min(3.5, cfg.screen_wait_timeout_sec))

        # Branch A: Bond 10 CE sub-box (only the servant's exclusive Bond 10 CE at top-left)
        if sub_slot == "bond":
            self._sleep(max(0.45, cfg.action_delay_sec))
            cur_frame = self.device.capture()
            outcome = self.team_vision.find_ce_in_box(
                cur_frame, ce_id, require_mlb=False, exclude_in_party=False
            )
            tap_pos: tuple[int, int] | None = (
                outcome.match.click_pos if outcome.match is not None else None
            )
            if tap_pos is None:
                # Fallback: check whether the single Bond 10 CE slot at top-left is populated
                slot0_rect = self.device.mapper.map_rect((105, 560, 345, 795), "center")
                slot0_roi = crop_roi(cur_frame, slot0_rect)
                if slot0_roi.size > 0:
                    hsv = cv2.cvtColor(slot0_roi, cv2.COLOR_BGR2HSV)
                    if float(hsv[:, :, 1].mean()) >= 28.0:
                        tap_pos = (
                            (slot0_rect[0] + slot0_rect[2]) // 2,
                            (slot0_rect[1] + slot0_rect[3]) // 2,
                        )
            if tap_pos is None:
                _abort_sub_to_team()
                if alert_on_missing:
                    self._trigger_alert(
                        reason="auto_team_ce_not_found",
                        title=f"未识别到冠位专属羁绊礼装「{ce_name}」，已停机",
                        detail=(
                            f"进入 {slot + 1} 号位冠位「絆礼装」列表后未找到专属羁绊礼装「{ce_name}」。\n"
                            "请确认该从者已达成羁绊 Lv.10 且羁绊礼装不在保管室内。"
                        ),
                    )
                return "not_found"
            self.device.tap(*tap_pos)
            self._sleep(max(0.50, cfg.action_delay_sec))
            after_tap = self.device.capture()
            if not self.team_vision.is_grand_ce_modal_open(after_tap):
                dx, dy = self.team_vision.detect_button_point(
                    after_tap,
                    "box_decide_btn",
                    "box_decide_btn",
                    tpl_names=("box_ce_decide.png", "decide.png"),
                    ocr_keywords=("決定", "确定"),
                )
                self.device.tap(dx, dy)
            if self._wait_for_grand_ce_modal(cfg.screen_wait_timeout_sec) is None:
                return "error"
            returned = self._close_grand_ce_modal(cfg, commit=True)
            return "ok" if returned is not None else "error"

        # Branch B: Normal or Reward-Up CE sub-box (identical layout to standard CE Box)
        mlb_filter_applied = False
        if not skip_filter:
            if apply_bond_filter:
                self._apply_bond_ce_box_filter(cfg)
            else:
                _, rarity = self.team_vision.resolve_entity_filter_meta("equip", ce_id)
                mlb_filter_applied = self._apply_box_filter(
                    class_key=None,
                    rarity=rarity,
                    cfg=cfg,
                    require_mlb=require_mlb,
                )
        self._scroll_box_to_top(cfg, is_ce=True)
        check_mlb_in_box = bool(require_mlb and not mlb_filter_applied)

        scroll_limit = (
            max_scrolls_override
            if max_scrolls_override is not None
            else (14 if sub_slot == "reward" else max(cfg.max_ce_box_scrolls, cfg.max_box_scrolls))
        )
        prev_sig: np.ndarray | None = None
        unchanged_streak = 0
        best_seen_score = 0.0
        saw_non_mlb = False
        for scroll_idx in range(scroll_limit + 1):
            if self._stop_event.is_set():
                return "error"
            cur_frame = self.device.capture()
            outcome = self.team_vision.find_ce_in_box(
                cur_frame,
                ce_id,
                require_mlb=check_mlb_in_box,
                exclude_in_party=exclude_in_party,
            )
            best_seen_score = max(best_seen_score, outcome.best_raw_score)
            saw_non_mlb = saw_non_mlb or outcome.found_non_mlb
            self._set_preview_boxes(outcome.boxes)

            if outcome.match is not None:
                self._emit(
                    "log",
                    f"冠位「{sub_label}」Box 第 {scroll_idx + 1} 页命中「{ce_name}」"
                    f"（匹配度 {outcome.match.score:.2f}），点击装备",
                )
                self.device.tap(*outcome.match.click_pos)
                self._sleep(max(0.55, cfg.action_delay_sec))
                after_tap = self.device.capture()

                yes_pt = self.team_vision.detect_confirm_yes_button(after_tap)
                if yes_pt is not None:
                    if not allow_steal_confirm:
                        self._emit(
                            "log",
                            f"拦截到受保护礼装「{ce_name}」的转移确认弹窗，已拒绝扒走原槽位礼装并安全返回",
                        )
                        cancel_pt = (
                            self.team_vision.detect_party_modal_cancel_button(after_tap)
                            or self.device.mapper.map_point((664, 845), "center")
                        )
                        self.device.tap(*cancel_pt)
                        self._sleep(max(0.45, cfg.action_delay_sec))
                        _abort_sub_to_team()
                        return "not_found"
                    self._emit("log", "检测到冠位礼装转移确认弹窗，已自动点击确认（はい）")
                    self.device.tap(*yes_pt)
                    self._sleep(max(0.65, cfg.action_delay_sec))
                    after_tap = self.device.capture()

                if sub_slot == "normal" and self.team_vision.is_total_cost_exceeded(
                    after_tap, on_box_screen=True
                ):
                    _abort_sub_to_team()
                    if alert_on_missing:
                        self._trigger_alert(
                            reason="auto_team_cost_exceeded",
                            title="队伍总 COST 超出上限，已自动停机",
                            detail=(
                                f"为 {slot + 1} 号位冠位「通常礼装」装备「{ce_name}」后队伍总 COST 超出上限。\n"
                                "请先手动调整后排从者/礼装降低 COST 后再试。"
                            ),
                        )
                    return "cost_exceeded"

                if not self.team_vision.is_grand_ce_modal_open(after_tap):
                    dx, dy = self.team_vision.detect_button_point(
                        after_tap,
                        "box_decide_btn",
                        "box_decide_btn",
                        tpl_names=("box_ce_decide.png", "decide.png"),
                        ocr_keywords=("決定", "确定"),
                    )
                    self.device.tap(dx, dy)
                    self._sleep(max(0.55, cfg.action_delay_sec))
                    post_decide = self.device.capture()
                    yes_pt2 = self.team_vision.detect_confirm_yes_button(post_decide)
                    if yes_pt2 is not None:
                        self._emit("log", "检测到冠位礼装二次确认弹窗，已自动点击确认")
                        self.device.tap(*yes_pt2)
                        self._sleep(max(0.55, cfg.action_delay_sec))
                        post_decide = self.device.capture()
                        if not self.team_vision.is_grand_ce_modal_open(post_decide):
                            self.device.tap(dx, dy)

                back_modal = self._wait_for_grand_ce_modal(cfg.screen_wait_timeout_sec)
                if back_modal is None:
                    cur = self.device.capture()
                    if sub_slot == "normal" and self.team_vision.is_total_cost_exceeded(
                        cur, on_box_screen=True
                    ):
                        _abort_sub_to_team()
                        return "cost_exceeded"
                    if self.battle_vision.is_stage(cur, "team"):
                        return "ok"
                    _abort_sub_to_team()
                    if alert_on_missing:
                        self._trigger_alert(
                            reason="auto_team_box_return_failed",
                            title=f"装备冠位「{sub_label}」后未能返回三槽弹窗，已停机",
                            detail=f"选中「{ce_name}」并点击決定后未能回到冠位概念礼装選択弹窗，请检查画面。",
                        )
                    return "error"

                # Commit the 3-CE modal back to Team Confirmation screen (writes back to 冠位編成)
                returned = self._close_grand_ce_modal(cfg, commit=True)
                if returned is None:
                    if alert_on_missing:
                        self._trigger_alert(
                            reason="auto_team_box_return_failed",
                            title=f"提交冠位「{sub_label}」修改后未能返回编队页，已停机",
                            detail=f"在冠位弹窗点击「決定」提交「{ce_name}」后未能返回编队确认页，请检查网络或弹窗。",
                        )
                    return "error"
                return "ok"

            cur_sig = self.team_vision.grid_signature(cur_frame, roi_name="ce_box_grid")
            if scroll_idx > 0 and self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                unchanged_streak += 1
                at_bottom = self.team_vision.is_box_scrolled_to_bottom(cur_frame, is_ce=True)
                required_streak = 4 if at_bottom is False else 3
                if unchanged_streak >= required_streak:
                    break
            else:
                unchanged_streak = 0
            prev_sig = cur_sig
            if scroll_idx < scroll_limit:
                self._scroll_box_down(cfg, is_ce=True, firm=(unchanged_streak > 0))

        _abort_sub_to_team()
        if not alert_on_missing:
            return "not_found"

        mlb_hint = (
            "（检测到未满破版本，但当前策略要求满破）"
            if (require_mlb and saw_non_mlb)
            else ""
        )
        self._trigger_alert(
            reason="auto_team_ce_not_found",
            title=f"未在冠位「{sub_label}」列表中识别到「{ce_name}」，已自动停机",
            detail=(
                f"剧本要求 {slot + 1} 号位冠位「{sub_label}」佩戴「{ce_name}」（ID {ce_id}）{mlb_hint}，\n"
                f"已扫描列表到底仍未找到匹配项（最高相似度 {best_seen_score:.2f}）。\n"
                "请确认该礼装不在保管室内、属于对应礼装分类，或检查筛选条件后重试。"
            ),
        )
        return "not_found"

    def _apply_bond_ce_box_filter(self, cfg: TeamSyncConfig) -> bool:
        """Open CE Box filter modal, reset to top, select 5★ (+4★) + '絆アップ / 牵绊提升', confirm."""
        modal_frame = self._open_and_reset_filter_modal(cfg)
        if modal_frame is None or self._stop_event.is_set():
            return False

        ocr_ready = LocalOcrEngine.is_available(self.team_vision.server)
        rarities = (5, 4) if cfg.bond_include_4star else (5,)
        applied_rarities: list[str] = []
        for rar in rarities:
            cur_modal = self.device.capture()
            rar_pt: tuple[int, int] | None = None
            rar_tag = ""
            if ocr_ready:
                for r_scroll in range(2):
                    if self._stop_event.is_set():
                        return False
                    scan_modal = self.device.capture() if r_scroll > 0 else cur_modal
                    rar_hit = self.team_vision.find_filter_rarity_button(scan_modal, rar)
                    if rar_hit is not None:
                        rar_pt, lbl = rar_hit
                        rar_tag = f"{rar}★(OCR:{lbl})"
                        cur_modal = scan_modal
                        break
                    if r_scroll == 0:
                        sx, sy1 = self.device.mapper.map_point((960, 700), "center")
                        _, sy2 = self.device.mapper.map_point((960, 460), "center")
                        self.device.swipe(sx, sy1, sx, sy2, duration_ms=360)
                        self._sleep(max(0.40, cfg.action_delay_sec))
                if rar_pt is None:
                    cur_modal = self._scroll_filter_modal_to_top(cfg, self.device.capture())
            if rar_pt is None and (
                (not ocr_ready) or self.team_vision.is_filter_modal_at_top(cur_modal)
            ):
                fallback_pt = self.device.mapper.get_group_point("box_filter_rarities", str(rar))
                if fallback_pt is not None:
                    rar_pt = fallback_pt
                    rar_tag = f"{rar}★(顶部坐标)"
            if rar_pt is None:
                continue

            was_blue = self.team_vision.is_filter_button_blue(cur_modal, rar_pt)
            self.device.tap(*rar_pt)
            self._sleep(max(0.35, cfg.action_delay_sec * 0.9))
            if was_blue:
                after_rar = self.device.capture()
                toggled = self.team_vision.is_filter_button_toggled_from_blue(
                    cur_modal, after_rar, rar_pt
                )
                # Only retry when the button remained blue & unchanged (NEVER double-tap an already-toggled pill!)
                if not toggled and self.team_vision.is_filter_button_blue(after_rar, rar_pt):
                    self.device.tap(*rar_pt)
                    self._sleep(max(0.38, cfg.action_delay_sec * 0.9))
                    after_rar = self.device.capture()
                    toggled = self.team_vision.is_filter_button_toggled_from_blue(
                        cur_modal, after_rar, rar_pt
                    )
                if toggled:
                    applied_rarities.append(f"{rar_tag}@{rar_pt[0]},{rar_pt[1]}")
                else:
                    self._emit(
                        "log",
                        f"礼装筛选器点击「{rar_tag}」({rar_pt[0]},{rar_pt[1]}) 后未确认变为选中态，"
                        "将继续勾选羁绊词条",
                    )
            else:
                applied_rarities.append(f"{rar_tag}@{rar_pt[0]},{rar_pt[1]}")

        if applied_rarities:
            self._emit("log", "礼装筛选器已选择星级：" + " / ".join(applied_rarities))

        # Jump straight to the very bottom of the tall CE Filter modal (where '絆アップ / 牵绊提升'
        # resides near the end of '効果'), then step UPWARD smoothly until matched or top reached.
        modal_frame = self._scroll_filter_modal_to_bottom(cfg, self.device.capture())
        bond_clicked = False
        prev_modal_sig: np.ndarray | None = None
        unchanged_streak = 0
        for modal_scroll in range(16):
            if self._stop_event.is_set():
                return False
            cur_modal = modal_frame if modal_scroll == 0 else self.device.capture()
            hit = self.team_vision.find_ce_filter_bond_target(cur_modal)
            if hit is not None:
                (bx, by), label, text_abs_rect = hit
                scale = max(0.2, self.device.mapper.metrics.scale)
                modal_rect = self.device.mapper.get_roi("box_filter_modal")
                was_blue = self.team_vision.is_filter_button_blue(cur_modal, (bx, by))

                if was_blue:
                    # Classic blue pill button: click center & verify blue -> bright white
                    self.device.tap(bx, by)
                    self._sleep(max(0.40, cfg.action_delay_sec))
                    after_tap = self.device.capture()
                    toggled_ok = self.team_vision.is_filter_button_selected(after_tap, (bx, by))
                    if not toggled_ok:
                        self.device.tap(bx, by)
                        self._sleep(max(0.40, cfg.action_delay_sec))
                        after_tap = self.device.capture()
                        toggled_ok = self.team_vision.is_filter_button_selected(
                            after_tap, (bx, by)
                        )
                    if toggled_ok:
                        self._emit("log", f"礼装筛选器命中「{label}」，已勾选羁绊加成词条")
                        bond_clicked = True
                        break
                    self._emit(
                        "log",
                        f"点击「{label}」({bx},{by}) 后按钮未变为选中态，继续翻页定位「絆アップ」",
                    )
                else:
                    # FGO '効果' checkbox row (`[☐] 絆アップ`): tapping text does NOT toggle it —
                    # locate the square checkbox to the LEFT of text_abs_rect[0] & verify toggle!
                    cb_hit = self.team_vision.find_filter_checkbox_left_of_rect(
                        cur_modal, text_abs_rect
                    )
                    tx1 = text_abs_rect[0]
                    strip_rect: Rect = (
                        max(modal_rect[0] + round(8 * scale), tx1 - round(130 * scale)),
                        max(modal_rect[1] + round(8 * scale), by - round(38 * scale)),
                        max(modal_rect[0] + round(14 * scale), tx1 - round(2 * scale)),
                        min(modal_rect[3] - round(8 * scale), by + round(38 * scale)),
                    )
                    before_strip = crop_roi(cur_modal, strip_rect)

                    candidates: list[tuple[int, int]] = []
                    if cb_hit is not None:
                        candidates.append(cb_hit[0])
                    min_x = modal_rect[0] + round(18 * scale)
                    for dx_px in (34, 58, 88, 20):
                        cand_x = max(min_x, tx1 - round(dx_px * scale))
                        if all(abs(cand_x - prev_x) >= round(14 * scale) for prev_x, _ in candidates):
                            candidates.append((cand_x, by))

                    # Require visual checkmark delta on real colored FGO modals or whenever a
                    # checkbox contour is detected (keeps flat/grayscale synthetic tests compatible)
                    strip_sat = (
                        float(cv2.cvtColor(before_strip, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
                        if before_strip.size > 0
                        else 0.0
                    )
                    require_visual_delta = cb_hit is not None or (
                        before_strip.size > 0
                        and float(before_strip.std()) >= 3.0
                        and strip_sat >= 15.0
                    )
                    if not require_visual_delta:
                        tx, ty = candidates[0]
                        self.device.tap(tx, ty)
                        self._sleep(max(0.40, cfg.action_delay_sec))
                        self._emit(
                            "log",
                            f"礼装筛选器命中「{label}」，已点击左侧复选框 ({tx},{ty})",
                        )
                        bond_clicked = True
                        break

                    toggled_pt: tuple[int, int] | None = None
                    for tx, ty in candidates:
                        if self._stop_event.is_set():
                            return False
                        self.device.tap(tx, ty)
                        self._sleep(max(0.42, cfg.action_delay_sec))
                        after_tap = self.device.capture()
                        after_strip = crop_roi(after_tap, strip_rect)
                        if self.team_vision.is_checkbox_region_changed(
                            before_strip, after_strip, scale=scale
                        ):
                            toggled_pt = (tx, ty)
                            break

                    if toggled_pt is not None:
                        self._emit(
                            "log",
                            f"礼装筛选器命中「{label}」，已勾选左侧复选框 "
                            f"({toggled_pt[0]},{toggled_pt[1]}) 并确认生效",
                        )
                        bond_clicked = True
                        break
                    self._emit(
                        "log",
                        f"礼装筛选器命中「{label}」，但尝试点击左侧复选框均未检测到勾选变化，"
                        "继续翻页核查",
                    )
            if modal_scroll > 0 and self.team_vision.is_filter_modal_at_top(cur_modal):
                break
            cur_sig = self.team_vision.grid_signature(cur_modal, roi_name="box_filter_modal")
            if modal_scroll > 0 and self.team_vision.is_grid_unchanged(prev_modal_sig, cur_sig):
                unchanged_streak += 1
                if unchanged_streak >= 2:
                    break
            else:
                unchanged_streak = 0
            prev_modal_sig = cur_sig
            if modal_scroll < 15:
                # Swipe finger DOWN to scroll the modal list UPWARD ~1/3 screen so no row skips safe zone
                sx, sy1 = self.device.mapper.map_point((960, 340), "center")
                _, sy2 = self.device.mapper.map_point((960, 680), "center")
                self.device.swipe(sx, sy1, sx, sy2, duration_ms=420)
                self._sleep(max(0.45, cfg.action_delay_sec))

        if not bond_clicked:
            bottom_sample = self.team_vision.sample_filter_modal_ocr_texts(modal_frame, limit=10)
            sample_hint = f"（底部识别词条：{' / '.join(bottom_sample)}）" if bottom_sample else ""
            self._emit(
                "log",
                f"未在筛选弹窗中定位到「絆アップ / 牵绊提升」词条{sample_hint}，"
                "将按已选星级继续扫描羁绊礼装",
            )

        confirm_frame = self.device.capture()
        cx, cy = self.team_vision.detect_button_point(
            confirm_frame,
            "box_filter_confirm_btn",
            "box_filter_confirm_btn",
            tpl_names=("box_filter_confirm.png", "decide.png"),
            ocr_keywords=("決定", "确定"),
        )
        self.device.tap(cx, cy)
        self._sleep(max(0.65, cfg.action_delay_sec))
        return bond_clicked

    def _scan_owned_bond_ces_in_box(
        self,
        catalog: dict[int, BondCeSpec],
        cfg: TeamSyncConfig,
        *,
        bond_filter_applied: bool,
    ) -> list[ScannedOwnedCe]:
        """Scan the filtered CE Box and return deduplicated owned bond CEs with MLB status."""
        self._scroll_box_to_top(cfg, is_ce=True)
        candidate_ids = [
            spec.ce_id
            for spec in sorted(catalog.values(), key=lambda s: s.ce_id)
            if cfg.bond_include_4star or spec.rarity >= 5
        ]
        # Merge per-(ce_id, is_mlb) via max copies seen on any single page to prevent
        # scroll-overlap double counting; keep bottom-clipped sightings (page_index == -1)
        # separate so a clipped MLB card never creates a phantom non-MLB duplicate once seen unclipped.
        max_copies: dict[tuple[int, bool], ScannedOwnedCe] = {}
        max_counts: dict[tuple[int, bool], int] = {}
        clipped_fallback: dict[int, ScannedOwnedCe] = {}

        max_pages = 12 if bond_filter_applied else min(cfg.max_box_scrolls, 12)
        prev_sig: np.ndarray | None = None
        unchanged_streak = 0
        scanned_pages = 0
        for page_idx in range(max_pages + 1):
            if self._stop_event.is_set():
                break
            frame = self.device.capture()
            scanned_pages += 1
            page_hits, boxes = self.team_vision.scan_bond_ces_on_page(frame, candidate_ids)
            if boxes:
                self._set_preview_boxes(boxes)

            page_counts: dict[tuple[int, bool], int] = {}
            for hit in page_hits:
                if hit.page_index < 0:
                    prev_clip = clipped_fallback.get(hit.ce_id)
                    if prev_clip is None or hit.score > prev_clip.score:
                        clipped_fallback[hit.ce_id] = ScannedOwnedCe(
                            ce_id=hit.ce_id,
                            is_mlb=False,
                            is_equipped=hit.is_equipped,
                            score=hit.score,
                            page_index=page_idx,
                        )
                    continue
                hit.page_index = page_idx
                key = (hit.ce_id, hit.is_mlb)
                page_counts[key] = page_counts.get(key, 0) + 1
                prev_best = max_copies.get(key)
                if prev_best is None or hit.score > prev_best.score:
                    max_copies[key] = hit

            for key, cnt in page_counts.items():
                max_counts[key] = max(max_counts.get(key, 0), cnt)

            at_bottom = self.team_vision.is_box_scrolled_to_bottom(frame, is_ce=True)
            cur_sig = self.team_vision.grid_signature(frame, roi_name="ce_box_grid")
            if page_idx > 0 and self.team_vision.is_grid_unchanged(prev_sig, cur_sig):
                unchanged_streak += 1
                # Break immediately once confirmed unchanged at bottom (or no scrollbar),
                # otherwise retry with a firmer swipe so a single dropped swipe never cuts off CEs.
                required_streak = 3 if at_bottom is False else 1
                if unchanged_streak >= required_streak:
                    break
            else:
                unchanged_streak = 0
            prev_sig = cur_sig
            if page_idx < max_pages:
                self._scroll_box_down(cfg, is_ce=True, firm=(unchanged_streak > 0))

        self._emit("log", f"礼装 Box 已扫描 {scanned_pages} 页（含当前可见页）")
        seen_unclipped_ids = {cid for cid, _mlb in max_copies}
        for cid, clip_rep in clipped_fallback.items():
            if cid not in seen_unclipped_ids:
                max_copies[(cid, False)] = clip_rep
                max_counts[(cid, False)] = 1

        owned: list[ScannedOwnedCe] = []
        for key, rep in sorted(max_copies.items(), key=lambda kv: (kv[0][0], not kv[0][1])):
            cnt = max_counts.get(key, 1)
            for _ in range(cnt):
                owned.append(
                    ScannedOwnedCe(
                        ce_id=rep.ce_id,
                        is_mlb=rep.is_mlb,
                        is_equipped=rep.is_equipped,
                        score=rep.score,
                        page_index=rep.page_index,
                    )
                )
        return owned

    def _find_ce_box_remove_point(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate the 'はずす / 卸除' unequip button on an open FGO CE selection screen."""
        search_rect = self.device.mapper.map_rect((40, 140, 1880, 1050), "center")
        search_roi = crop_roi(frame, search_rect)
        if search_roi.size == 0:
            return None
        scale = self.device.mapper.metrics.scale
        remove_tpl = self.team_vision._ui_tpl("box_remove.png")
        if remove_tpl is not None and scale > 0:
            for mul in (1.0, 0.85, 0.72, 1.15):
                hit = match_template(search_roi, remove_tpl, threshold=0.72, scale=scale * mul)
                if hit is not None:
                    abs_rect = _offset_rect(search_rect, hit[1])
                    self._set_preview_boxes(
                        [
                            DetectionBox(
                                label="はずす",
                                rect=abs_rect,
                                score=hit[0],
                                category="ui",
                                color_bgr=COLOR_BOX_MATCH,
                            )
                        ]
                    )
                    return (
                        (abs_rect[0] + abs_rect[2]) // 2,
                        (abs_rect[1] + abs_rect[3]) // 2,
                    )

        if LocalOcrEngine.is_available(self.team_vision.server):
            for text, rect, _score in LocalOcrEngine.read_boxes(
                search_roi, server=self.team_vision.server
            ):
                cleaned = unicodedata.normalize("NFKC", text or "").strip()
                if any(kw in cleaned for kw in ("はずす", "卸除", "卸下")):
                    abs_rect = _offset_rect(search_rect, rect)
                    return (
                        (abs_rect[0] + abs_rect[2]) // 2,
                        (abs_rect[1] + abs_rect[3]) // 2,
                    )
        return None

    def _unequip_ce_on_slot(self, slot: int, cfg: TeamSyncConfig) -> tuple[bool, bool]:
        """Unequip the CE currently worn on `slot` to free party COST.

        Returns `(unequipped_ok, filter_was_reset)`.
        """
        cx, cy = self.device.mapper.get_point("team_ce_slots", slot)
        self.device.tap(cx, cy)
        frame = self._wait_leave_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            return False, False

        self._sleep(max(0.45, cfg.action_delay_sec))
        cur = self.device.capture()
        remove_pt = self._find_ce_box_remove_point(cur)
        filter_reset = False

        if remove_pt is None:
            self._scroll_box_to_top(cfg, is_ce=True)
            cur = self.device.capture()
            remove_pt = self._find_ce_box_remove_point(cur)

        if remove_pt is None and self.team_vision.is_box_filter_active(cur):
            # In rare cases an active filter may hide the equipped CE; reset filter and retry once
            modal = self._open_and_reset_filter_modal(cfg)
            if modal is not None:
                confirm_frame = self.device.capture()
                fx, fy = self.team_vision.detect_button_point(
                    confirm_frame,
                    "box_filter_confirm_btn",
                    "box_filter_confirm_btn",
                    tpl_names=("box_filter_confirm.png", "decide.png"),
                    ocr_keywords=("決定", "确定"),
                )
                self.device.tap(fx, fy)
                self._sleep(max(0.60, cfg.action_delay_sec))
                filter_reset = True
                cur = self.device.capture()
                remove_pt = self._find_ce_box_remove_point(cur)

        if remove_pt is None:
            bx, by = self.device.mapper.get_point("box_back_btn")
            self.device.tap(bx, by)
            self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
            return False, filter_reset

        self.device.tap(*remove_pt)
        self._sleep(max(0.50, cfg.action_delay_sec))
        after_tap = self.device.capture()
        if not self.battle_vision.is_stage(after_tap, "team"):
            dx, dy = self.team_vision.detect_button_point(
                after_tap,
                "box_decide_btn",
                "box_decide_btn",
                tpl_names=("box_ce_decide.png", "decide.png"),
                ocr_keywords=("決定", "确定"),
            )
            self.device.tap(dx, dy)
            returned = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
            if returned is None:
                bx, by = self.device.mapper.get_point("box_back_btn")
                self.device.tap(bx, by)
                self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                return False, filter_reset
        return True, filter_reset

    def _dismiss_party_modal(self, cfg: TeamSyncConfig) -> None:
        """Close any lingering Party Edit / confirmation modal by tapping its actual Cancel button."""
        for _ in range(3):
            if self._stop_event.is_set():
                return
            cur = self.device.capture()
            cancel_pt = self.team_vision.detect_party_modal_cancel_button(cur)
            if cancel_pt is None:
                if self.team_vision.detect_party_edit_clear_ces_button(cur) is not None:
                    cancel_pt = (
                        self.device.mapper.get_point("party_edit_cancel_btn")
                        if "party_edit_cancel_btn" in self.device.mapper.layout.get("points", {})
                        else self.device.mapper.map_point((960, 849), "center")
                    )
                else:
                    return
            self.device.tap(*cancel_pt)
            self._sleep(max(0.45, cfg.action_delay_sec))

    def _clear_all_party_ces(self, cfg: TeamSyncConfig) -> bool:
        """Clear all equipped CEs in the current party via 'パーティ編集 -> パーティの概念礼装をすべて解除 -> 決定'."""
        team_frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        if team_frame is None:
            return False

        edit_pt = self.team_vision.detect_party_edit_button(team_frame)
        self._emit(
            "log",
            f"配装前先通过「パーティ編集」({edit_pt[0]},{edit_pt[1]}) 一键解除全队概念礼装，"
            "避免「装備中」遮罩干扰识图与临时 COST 超限",
        )
        self.device.tap(*edit_pt)

        # Wait for 'パーティ編集' modal and locate 'パーティの概念礼装をすべて解除'
        clear_pt: tuple[int, int] | None = None
        deadline = time.monotonic() + min(4.5, cfg.screen_wait_timeout_sec)
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            self._sleep(0.32)
            cur = self.device.capture()
            clear_pt = self.team_vision.detect_party_edit_clear_ces_button(cur)
            if clear_pt is not None:
                break

        if clear_pt is None:
            self._emit("log", "未检测到「パーティ編集」弹窗中的礼装全解除按钮，改用逐槽替换模式")
            self._dismiss_party_modal(cfg)
            self._wait_for_team_screen(min(3.0, cfg.screen_wait_timeout_sec))
            return False

        # Let modal open zoom-in animation finish so the button tap is never swallowed
        self._sleep(max(0.35, cfg.action_delay_sec * 0.9))
        self.device.tap(*clear_pt)

        # Wait for '概念礼装選択解除' confirmation dialog and tap '決定'; retry once if the first
        # tap landed mid-animation and 'パーティ編集' is still visible.
        confirm_pt: tuple[int, int] | None = None
        tapped_at = time.monotonic()
        retried_clear_tap = False
        deadline = tapped_at + min(4.5, cfg.screen_wait_timeout_sec)
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            self._sleep(0.30)
            cur = self.device.capture()
            confirm_pt = self.team_vision.detect_party_clear_ces_confirm_button(cur)
            if confirm_pt is not None:
                break
            if (not retried_clear_tap) and (time.monotonic() - tapped_at) >= 1.2:
                still_edit_pt = self.team_vision.detect_party_edit_clear_ces_button(cur)
                if still_edit_pt is not None:
                    retried_clear_tap = True
                    self.device.tap(*still_edit_pt)

        if confirm_pt is None:
            self._emit("log", "未检测到「概念礼装選択解除」确认弹窗，已取消并改用逐槽替换模式")
            self._dismiss_party_modal(cfg)
            self._wait_for_team_screen(min(3.0, cfg.screen_wait_timeout_sec))
            return False

        self._sleep(max(0.25, cfg.action_delay_sec * 0.6))
        self.device.tap(*confirm_pt)
        returned = self._wait_for_team_screen(max(5.0, cfg.screen_wait_timeout_sec))
        if returned is None:
            return False
        self._sleep(max(0.35, cfg.action_delay_sec))
        self._emit("log", "已一键解除当前队伍全部概念礼装")
        return True

    def _wait_servant_detail_ready(
        self, initial_frame: np.ndarray, cfg: TeamSyncConfig
    ) -> np.ndarray:
        """Wait until bottom-right Loading/Connecting and dark fade finish on Servant Detail."""
        cur = initial_frame
        deadline = time.monotonic() + max(12.0, cfg.screen_wait_timeout_sec * 2.5)
        stable_clean = 0
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            is_dark = self.team_vision.is_transition_dark_frame(cur)
            on_team = self.battle_vision.is_stage(cur, "team")
            # Fast template check first (~2ms); only run heavier bottom-right OCR when '◀ 閉じる'
            # is not yet visible or a dark/connecting curtain is suspected.
            has_close = (
                not is_dark
                and not on_team
                and self.battle_vision.detect_top_left_close(cur) is not None
            )
            fast_loading = self.battle_vision.is_stage(
                cur, "connecting"
            ) or self.battle_vision.is_stage(cur, "loading")
            if has_close and not fast_loading:
                self._sleep(max(0.25, cfg.action_delay_sec * 0.7))
                settled = self.device.capture()
                if not self.battle_vision.is_stage(settled, "connecting"):
                    return settled
                cur = settled
                continue
            is_loading = fast_loading or self.team_vision.is_bottom_right_loading_or_connecting(cur)
            if is_loading or is_dark or on_team:
                stable_clean = 0
                self._sleep(0.35)
                cur = self.device.capture()
                continue
            stable_clean += 1
            if stable_clean >= 2:
                return cur
            self._sleep(max(0.28, cfg.action_delay_sec))
            cur = self.device.capture()
        return cur

    def _close_servant_detail_to_team(self, detail_frame: np.ndarray, cfg: TeamSyncConfig) -> np.ndarray | None:
        """Close FGO's Servant Detail (or accidental Servant Box) cleanly back to Team screen."""
        cur = detail_frame
        for _retry in range(3):
            if self._stop_event.is_set():
                return None
            if self.battle_vision.is_stage(cur, "team"):
                return cur
            close_pt = (
                self.battle_vision.detect_top_left_close(cur)
                or self.device.mapper.map_point((60, 62), "left")
            )
            self.device.tap(*close_pt)
            returned = self._wait_for_team_screen(min(3.5, cfg.screen_wait_timeout_sec))
            if returned is not None:
                return returned
            cur = self.device.capture()
            # Also try standard box_back_btn if we somehow landed in Servant Box
            if self.team_vision.is_servant_box_screen(cur):
                bx, by = self.device.mapper.get_point("box_back_btn")
                self.device.tap(bx, by)
                returned2 = self._wait_for_team_screen(min(3.5, cfg.screen_wait_timeout_sec))
                if returned2 is not None:
                    return returned2
                cur = self.device.capture()
        return self._wait_for_team_screen(cfg.screen_wait_timeout_sec)

    def _inspect_empty_slot_via_detail(
        self,
        team_frame: np.ndarray,
        slot: int,
        cfg: TeamSyncConfig,
        *,
        directory: dict[int, ServantDirectoryEntry],
        excluded_svt_ids: set[int],
    ) -> tuple[BondServantProfile | None, list[str], np.ndarray]:
        """Long-press Team slot `slot` to open Servant Detail, OCR exact official name, and cache portrait."""
        if not directory or not LocalOcrEngine.is_available(self.team_vision.server):
            return None, [], team_frame

        cost_pair = self.team_vision.read_team_slot_cost_pair(team_frame, slot)
        svt_cost = cost_pair[0] if cost_pair is not None else None
        sx, sy = self.device.mapper.get_point("team_servant_slots", slot)

        raw_cands: list[str] = []
        matched_profile: BondServantProfile | None = None
        cur_team = team_frame

        for hold_ms in (900, 1150):
            if self._stop_event.is_set():
                break
            self.device.swipe(sx, sy, sx, sy, duration_ms=hold_ms)
            # Wait to leave Team screen, extending automatically if bottom-right Loading/Connecting
            # is visible (newly pulled/rarely opened servants can take several seconds to load!)
            leave_deadline = time.monotonic() + min(3.0, cfg.screen_wait_timeout_sec)
            max_load_deadline = time.monotonic() + max(15.0, cfg.screen_wait_timeout_sec * 3.0)
            detail_frame: np.ndarray | None = None
            while not self._stop_event.is_set() and time.monotonic() < leave_deadline:
                self._sleep(0.22)
                cur = self.device.capture()
                if self.battle_vision.is_stage(cur, "connecting") or self.battle_vision.is_stage(
                    cur, "loading"
                ):
                    leave_deadline = min(max_load_deadline, time.monotonic() + 4.0)
                    continue
                if not self.battle_vision.is_stage(cur, "team"):
                    detail_frame = cur
                    break
                if (leave_deadline - time.monotonic()) < 1.2 and (
                    self.team_vision.is_bottom_right_loading_or_connecting(cur)
                ):
                    leave_deadline = min(max_load_deadline, time.monotonic() + 4.0)
            if detail_frame is None:
                continue

            # Wait until bottom-right Loading/Connecting & fade transition fully clear
            settled_detail = self._wait_servant_detail_ready(detail_frame, cfg)

            # Guard: if a laggy short hold opened Servant Box instead of Servant Detail, back out & retry
            if self.team_vision.is_servant_box_screen(settled_detail):
                bx, by = self.device.mapper.get_point("box_back_btn")
                self.device.tap(bx, by)
                back_frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                if back_frame is not None:
                    cur_team = back_frame
                continue

            matched_profile, raw_cands = self.team_vision.identify_servant_from_detail_screen(
                settled_detail,
                slot,
                directory=directory,
                preferred_class=None,
                preferred_cost=svt_cost,
                excluded_svt_ids=excluded_svt_ids,
            )
            # If the detail UI was still fading in and produced no text, wait briefly & retry once
            if matched_profile is None and not raw_cands and not self._stop_event.is_set():
                self._sleep(0.65)
                settled_detail = self._wait_servant_detail_ready(self.device.capture(), cfg)
                matched_profile, raw_cands = self.team_vision.identify_servant_from_detail_screen(
                    settled_detail,
                    slot,
                    directory=directory,
                    preferred_class=None,
                    preferred_cost=svt_cost,
                    excluded_svt_ids=excluded_svt_ids,
                )
            if matched_profile is not None:
                self.team_vision.save_learned_team_portrait(cur_team, slot, matched_profile.svt_id)

            returned = self._close_servant_detail_to_team(settled_detail, cfg)
            if returned is not None:
                cur_team = returned
            break

        return matched_profile, raw_cands, cur_team

    def _hydrate_empty_slot_profile(
        self,
        slot: int,
        profile: BondServantProfile,
        *,
        directory: dict[int, ServantDirectoryEntry] | None = None,
    ) -> BondServantProfile:
        """Fetch & cache authoritative `nice/{region}/servant/{svt_id}` JSON for an empty-slot servant.

        Ensures exact `ascensionAdd.individuality` and permanent `traitAdd` parity with Atlas
        `nice_servant` (avoiding `basic_servant.json` omissions or costume-only search hits).
        """
        if self.atlas_service is None or profile.svt_id <= 0:
            return profile
        server = self.device.mapper.server
        if self.atlas_cache.get_entity("servant", profile.svt_id, server) is not None:
            return self.team_vision._build_profile_from_svt_id(
                slot, profile.svt_id, directory=directory
            )
        try:
            import asyncio

            meta = asyncio.run(
                self.atlas_service.ensure_servant_meta(profile.svt_id, server=server)
            )
            if meta:
                return self.team_vision._build_profile_from_svt_id(
                    slot, profile.svt_id, directory=directory
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Hydrate empty-slot servant %s failed: %s", profile.svt_id, exc)
        return profile

    def _sync_optimal_bond_ces(
        self,
        plan: BattlePlan,
        cfg: TeamSyncConfig,
        *,
        game_support_slot: int | None,
        target_slots: list[int],
        own_by_slot: dict[int, TeamMember],
        step_idx: int,
        total_steps: int,
        all_party_ces_cleared: bool = False,
        grand_slots: set[int] | None = None,
        grand_reward_slots: list[int] | None = None,
    ) -> tuple[bool, dict[int, tuple[int, str]], dict[int, tuple[int, str]], int]:
        """Scan owned bond CEs via in-game filter, solve optimal loadout under OCR COST, and equip.

        Full Grand Duel P2 support:
        - Inspects Grand Servants via the 3-CE modal (~0.6s, fallback to carousel) to accurately
          identify Normal / Bond / Reward CEs and release COST/CE locks only for slots being replaced.
        - Jointly optimizes normal COST-budgeted slots (including Grand Normal slot if enabled) AND
          Grand 0-COST Reward-Up slots (`報酬アップ礼装`), then auto-equips EVERY assignment.
        """
        cache_root = self.atlas_cache.db_path.parent
        catalog = load_bond_ce_catalog(cache_root, self.device.mapper.server)
        candidate_all_ids = list(
            dict.fromkeys(
                list(catalog.keys())
                + [m.ce_id for m in own_by_slot.values() if m.ce_id is not None]
                + [m.bond_ce_id for m in own_by_slot.values() if m.bond_ce_id is not None]
                + [m.reward_ce_id for m in own_by_slot.values() if m.reward_ce_id is not None]
            )
        )

        # 1) Read live TOTAL COST via OCR and inspect ALL 6 slots (servants & CEs) on Team screen
        team_frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        if team_frame is None:
            return False, {}, {}, step_idx

        resolved_grand_slots: set[int] = (
            set(grand_slots)
            if grand_slots is not None
            else self._detect_grand_slots(team_frame, own_by_slot, game_support_slot)
        )
        directory = load_servant_directory(cache_root, self.device.mapper.server)
        full_bond_set = set(cfg.bond_full_slots)
        plan_svt_ids = {m.svt_id for m in own_by_slot.values()}
        loaded_slots: set[int] = set()
        live_empty_slot_servants: dict[int, BondServantProfile | None] = {}

        for slot in range(6):
            if slot == game_support_slot:
                continue
            is_loaded = self.battle_vision.is_team_slot_loaded(team_frame, slot)
            if is_loaded:
                loaded_slots.add(slot)
            if slot not in own_by_slot and is_loaded:
                if slot in full_bond_set:
                    live_empty_slot_servants[slot] = None
                    self._emit("log", f"空位 {slot + 1} 号位有从者上阵，但已标记满绊，不计入羁绊收益")
                else:
                    detected_svt = self.team_vision.identify_live_empty_slot_servant(
                        team_frame,
                        slot,
                        directory=directory,
                        excluded_svt_ids=plan_svt_ids,
                    )
                    via_detail = False
                    detail_ocr_cands: list[str] = []
                    if detected_svt is None and directory and not self._stop_event.is_set():
                        detected_svt, detail_ocr_cands, team_frame = (
                            self._inspect_empty_slot_via_detail(
                                team_frame,
                                slot,
                                cfg,
                                directory=directory,
                                excluded_svt_ids=plan_svt_ids,
                            )
                        )
                        via_detail = detected_svt is not None
                    if detected_svt is not None:
                        detected_svt = self._hydrate_empty_slot_profile(
                            slot, detected_svt, directory=directory
                        )
                    live_empty_slot_servants[slot] = detected_svt
                    if detected_svt is not None:
                        plan_svt_ids.add(detected_svt.svt_id)
                        src_tag = "详情页识别并记住头像" if via_detail else "本地头像缓存命中"
                        self._emit(
                            "log",
                            f"检视全队：识别到空位 {slot + 1} 号位蹭羁绊从者「{detected_svt.name}」"
                            f"（{src_tag}），已纳入全特性羁绊计算",
                        )
                    else:
                        ocr_hint = (
                            f"，详情页 OCR：{' / '.join(detail_ocr_cands[:4])}"
                            if detail_ocr_cands
                            else ""
                        )
                        self._emit(
                            "log",
                            f"检视全队：检测到空位 {slot + 1} 号位有蹭羁绊从者"
                            f"（未识别具体名称{ocr_hint}），已按通用羁绊收益纳入计算",
                        )

        # Skip any plan-empty target slot that currently has NO servant loaded in-game.
        # Grand slots in `target_slots` are supported via the 3-CE modal (`通常礼装`).
        active_target_slots: list[int] = []
        for slot in target_slots:
            if slot not in own_by_slot and slot not in loaded_slots:
                self._emit("log", f"{slot + 1} 号位当前未上阵从者，自动跳过该槽位羁绊礼装替换")
                continue
            active_target_slots.append(slot)

        active_grand_reward_slots: list[int] = [
            s
            for s in (grand_reward_slots or [])
            if 0 <= s < 6
            and s != game_support_slot
            and s in resolved_grand_slots
            and (s in own_by_slot or s in loaded_slots)
        ]

        if not active_target_slots and not active_grand_reward_slots:
            self._emit("log", "勾选的羁绊礼装替换槽位当前均无从者，跳过羁绊礼装填充")
            return True, {}, {}, step_idx

        cost_reading = self.team_vision.read_total_cost(team_frame, on_box_screen=False)
        target_set = set(active_target_slots)
        grand_reward_set = set(active_grand_reward_slots)
        excluded_ce_ids: list[int] = []
        protected_grand_ce_ids: set[int] = set()
        live_grand_ces: dict[int, set[int]] = {}
        current_grand_reward_ce_ids: dict[int, int | None] = {}
        live_party_owned_ces: list[ScannedOwnedCe] = []
        current_target_ce_ids: dict[int, int | None] = {}
        current_target_ce_costs: dict[int, int] = {}
        freed_target_cost = 0

        def _lookup_ce_cost(ce_id: int | None, slot_idx: int, is_eq: bool) -> int:
            if not is_eq:
                return 0
            if ce_id is not None:
                if ce_id in catalog:
                    return catalog[ce_id].cost
                for reg in (
                    ("CN", "JP") if self.device.mapper.server == "CN" else ("JP", "CN")
                ):
                    ent = self.atlas_cache.get_entity("equip", ce_id, reg)
                    if ent is not None:
                        rc = ent.load_meta().get("cost")
                        if isinstance(rc, int) and rc >= 0:
                            return rc
                        break
                return 12
            ocr_ce_cost = self.team_vision.read_team_slot_ce_cost(team_frame, slot_idx)
            return ocr_ce_cost if (ocr_ce_cost is not None and ocr_ce_cost > 0) else 12

        for slot in range(6):
            if slot == game_support_slot:
                continue
            if slot in resolved_grand_slots:
                # Prefer fast, exact 3-CE modal inspection (~0.6s); fallback to carousel sampling.
                sub_info, returned_fr = self._inspect_grand_slot_via_modal(
                    slot, candidate_all_ids, cfg
                )
                if returned_fr is not None:
                    team_frame = returned_fr
                member_g = own_by_slot.get(slot)
                locked_g_ces: set[int] = set()

                if sub_info:
                    norm_cid, norm_eq, norm_mlb = sub_info.get("normal", (None, False, False))
                    bond_cid, _bond_eq, _bond_mlb = sub_info.get("bond", (None, False, False))
                    rew_cid, _rew_eq, rew_mlb = sub_info.get("reward", (None, False, False))
                    live_grand_ces[slot] = {
                        c for c in (norm_cid, bond_cid, rew_cid) if c is not None
                    }
                    if bond_cid is not None:
                        locked_g_ces.add(bond_cid)
                    if member_g is not None and member_g.bond_ce_id is not None:
                        locked_g_ces.add(member_g.bond_ce_id)

                    if slot in target_set:
                        current_target_ce_ids[slot] = norm_cid
                        norm_cost = _lookup_ce_cost(norm_cid, slot, norm_eq)
                        current_target_ce_costs[slot] = norm_cost
                        freed_target_cost += norm_cost
                        if norm_cid is not None and norm_cid in catalog:
                            live_party_owned_ces.append(
                                ScannedOwnedCe(
                                    ce_id=norm_cid,
                                    is_mlb=norm_mlb,
                                    is_equipped=True,
                                    score=0.95,
                                )
                            )
                    else:
                        if norm_cid is not None:
                            locked_g_ces.add(norm_cid)
                        if member_g is not None and member_g.ce_id is not None:
                            locked_g_ces.add(member_g.ce_id)

                    if slot in grand_reward_set:
                        current_grand_reward_ce_ids[slot] = rew_cid
                        if rew_cid is not None and rew_cid in catalog:
                            live_party_owned_ces.append(
                                ScannedOwnedCe(
                                    ce_id=rew_cid,
                                    is_mlb=rew_mlb,
                                    is_equipped=True,
                                    score=0.95,
                                )
                            )
                        elif rew_cid is not None:
                            locked_g_ces.add(rew_cid)
                    else:
                        if rew_cid is not None:
                            locked_g_ces.add(rew_cid)
                        if member_g is not None and member_g.reward_ce_id is not None:
                            locked_g_ces.add(member_g.reward_ce_id)

                    protected_grand_ce_ids |= locked_g_ces
                    excluded_ce_ids.extend(sorted(locked_g_ces))
                else:
                    found_g_ces, team_frame = self._sample_grand_slot_ces(
                        team_frame, slot, candidate_all_ids, cfg, stop_on_all_found=False
                    )
                    live_grand_ces[slot] = found_g_ces
                    if member_g is not None:
                        if slot not in target_set and member_g.ce_id is not None:
                            locked_g_ces.add(member_g.ce_id)
                        if member_g.bond_ce_id is not None:
                            locked_g_ces.add(member_g.bond_ce_id)
                        if slot not in grand_reward_set and member_g.reward_ce_id is not None:
                            locked_g_ces.add(member_g.reward_ce_id)
                    if slot in target_set:
                        est_cost = _lookup_ce_cost(None, slot, True)
                        current_target_ce_ids[slot] = None
                        current_target_ce_costs[slot] = est_cost
                        freed_target_cost += est_cost
                    if slot not in grand_reward_set and slot not in target_set:
                        locked_g_ces |= found_g_ces
                    else:
                        locked_g_ces |= {cid for cid in found_g_ces if cid not in catalog}
                        for cid in sorted(found_g_ces):
                            if cid in catalog and cid not in locked_g_ces:
                                live_party_owned_ces.append(
                                    ScannedOwnedCe(
                                        ce_id=cid, is_mlb=True, is_equipped=True, score=0.95
                                    )
                                )
                    protected_grand_ce_ids |= locked_g_ces
                    excluded_ce_ids.extend(sorted(locked_g_ces))

                if locked_g_ces:
                    g_names = [
                        catalog[cid].display_name if cid in catalog else f"#{cid}"
                        for cid in sorted(locked_g_ces)
                    ]
                    self._emit(
                        "log",
                        f"已保护 {slot + 1} 号位冠位固定礼装（不重复分配/不扒走）："
                        + "、".join(g_names),
                    )
                continue

            if slot in target_set:
                if all_party_ces_cleared or not self.team_vision.is_team_ce_slot_equipped(
                    team_frame, slot
                ):
                    current_target_ce_ids[slot] = None
                    current_target_ce_costs[slot] = 0
                    continue
                detected_cid = self.team_vision.detect_team_slot_ce_id(
                    team_frame, slot, candidate_all_ids
                )
                current_target_ce_ids[slot] = detected_cid
                slot_ce_cost = _lookup_ce_cost(detected_cid, slot, True)
                if detected_cid is not None and detected_cid in catalog:
                    live_party_owned_ces.append(
                        ScannedOwnedCe(
                            ce_id=detected_cid,
                            is_mlb=self.team_vision.is_team_ce_slot_mlb(team_frame, slot),
                            is_equipped=True,
                            score=0.95,
                        )
                    )
                current_target_ce_costs[slot] = slot_ce_cost
                freed_target_cost += slot_ce_cost
            else:
                detected_cid = (
                    self.team_vision.detect_team_slot_ce_id(team_frame, slot, candidate_all_ids)
                    if self.team_vision.is_team_ce_slot_equipped(team_frame, slot)
                    else None
                )
                if detected_cid is not None:
                    excluded_ce_ids.append(detected_cid)
                elif (
                    slot in own_by_slot
                    and own_by_slot[slot].ce_id is not None
                    and own_by_slot[slot].check_ce
                ):
                    excluded_ce_ids.append(own_by_slot[slot].ce_id)

        # Ensure we are strictly back on Team Confirmation screen before tapping into CE Box
        cur_before_ce = self._wait_for_team_screen(min(2.0, cfg.screen_wait_timeout_sec))
        if cur_before_ce is None:
            cur_before_ce = self._close_servant_detail_to_team(self.device.capture(), cfg)
        if cur_before_ce is not None:
            team_frame = cur_before_ce

        # 2) Enter CE Box (prefer a normal slot; fallback to Grand modal -> normal sub-box)
        step_idx += 1
        rar_desc = "5★/4★" if cfg.bond_include_4star else "5★"
        self._advance_step(
            step_idx, total_steps, f"筛选 {rar_desc}+絆アップ 扫描已拥有羁绊礼装"
        )
        scan_entry_slot: int | None = next(
            (s for s in active_target_slots if s not in resolved_grand_slots),
            None,
        ) or next(
            (
                s
                for s in range(6)
                if s != game_support_slot
                and s not in resolved_grand_slots
                and (s in own_by_slot or s in loaded_slots)
            ),
            None,
        )
        scanned_via_grand_modal = False
        if scan_entry_slot is not None:
            cx, cy = self.device.mapper.get_point("team_ce_slots", scan_entry_slot)
            self.device.tap(cx, cy)
            box_frame = self._wait_leave_team_screen(cfg.screen_wait_timeout_sec)
        elif resolved_grand_slots:
            # All loaded own slots are Grand -> scan via Grand 3-CE modal -> 通常礼装 sub-box
            g_scan_slot = min(resolved_grand_slots)
            modal_fr = self._open_grand_ce_modal(g_scan_slot, cfg)
            box_frame = None
            if modal_fr is not None:
                if "grand_ce_normal_slot" in self.device.mapper.layout.get("points", {}):
                    nx, ny = self.device.mapper.get_point("grand_ce_normal_slot")
                else:
                    nx, ny = self.device.mapper.map_point((586, 465), "center")
                self.device.tap(nx, ny)
                sub_dl = time.monotonic() + cfg.screen_wait_timeout_sec
                while not self._stop_event.is_set() and time.monotonic() < sub_dl:
                    self._sleep(0.22)
                    cur = self.device.capture()
                    if not self.team_vision.is_grand_ce_modal_open(
                        cur
                    ) and not self.battle_vision.is_stage(cur, "team"):
                        box_frame = cur
                        scanned_via_grand_modal = True
                        break
        else:
            box_frame = None

        if box_frame is None:
            if not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title="未能进入礼装选择界面，已停机",
                    detail="准备扫描羁绊礼装时画面未能切换到礼装列表，请检查队伍编成后重试。",
                )
            return False, {}, {}, step_idx

        if cost_reading is None:
            cost_reading = self.team_vision.read_total_cost(box_frame, on_box_screen=True)

        bond_filter_ok = self._apply_bond_ce_box_filter(cfg)
        if cost_reading is None:
            cost_reading = self.team_vision.read_total_cost(
                self.device.capture(), on_box_screen=True
            )
        owned_ces = self._scan_owned_bond_ces_in_box(
            catalog, cfg, bond_filter_applied=bond_filter_ok
        )

        # Merge any bond CEs already seen equipped on live target / optimized Grand slots
        # whose CE Box card was occluded by FGO's black '装備中 <Servant>' banner.
        scanned_ce_ids = {o.ce_id for o in owned_ces}
        supplemented_names: list[str] = []
        for live_item in live_party_owned_ces:
            if live_item.ce_id not in scanned_ce_ids:
                owned_ces.append(live_item)
                scanned_ce_ids.add(live_item.ce_id)
                if live_item.ce_id in catalog:
                    supplemented_names.append(catalog[live_item.ce_id].display_name)
        if supplemented_names:
            self._emit(
                "log",
                "补充纳入队内已佩戴羁绊礼装（避开「装備中」遮罩漏扫）："
                + "、".join(supplemented_names),
            )

        # Return to Team Confirmation screen cleanly
        bx, by = self.device.mapper.get_point("box_back_btn")
        self.device.tap(bx, by)
        if scanned_via_grand_modal:
            if self._wait_for_grand_ce_modal(cfg.screen_wait_timeout_sec) is not None:
                self._close_grand_ce_modal(cfg, commit=False)
            else:
                self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        else:
            self._wait_for_team_screen(cfg.screen_wait_timeout_sec)

        if self._stop_event.is_set():
            return False, {}, {}, step_idx

        owned_names = [
            f"{catalog[o.ce_id].display_name}{'(满)' if o.is_mlb else ''}"
            for o in owned_ces
            if o.ce_id in catalog
        ]
        self._emit(
            "log",
            f"礼装 Box 扫描完成，共识别 {len(owned_ces)} 张羁绊礼装："
            + (
                "、".join(owned_names[:10]) + ("…" if len(owned_names) > 10 else "")
                if owned_names
                else "无"
            ),
        )

        if not owned_ces:
            self._trigger_alert(
                reason="auto_team_no_bond_ce_found",
                title="未在礼装 Box 中识别到可用羁绊礼装，已停机",
                detail=(
                    "已通过礼装筛选扫描本地礼装 Box，但未识别到任何羁绊加成礼装。\n"
                    "请确认羁绊礼装不在保管室内、已在「资料缓存」同步图源，或关闭「自动填充最优羁绊礼装」后重试。"
                ),
            )
            return False, {}, {}, step_idx

        # 3) Compute available COST budget from OCR reading
        available_budget: int | None = None
        if cost_reading is not None:
            cur_cost, max_cost = cost_reading
            available_budget = max_cost - cur_cost + freed_target_cost
            self._emit(
                "log",
                f"OCR 读取队伍 COST：{cur_cost}/{max_cost}（目标槽可释放 {freed_target_cost} → "
                f"羁绊礼装可用预算 {available_budget}）",
            )
        else:
            self._emit("log", "未能通过 OCR 读取 TOTAL COST，将按无 COST 上限求解并在装备时实时校验")

        servants = build_servant_profiles(
            plan,
            self.atlas_cache,
            full_bond_slots=full_bond_set,
            support_slot=game_support_slot,
            directory=directory,
            live_empty_slot_servants=live_empty_slot_servants,
        )
        base_bond = resolve_plan_base_bond(
            plan,
            self.atlas_cache,
            override=cfg.bond_base_points,
        )
        counted_desc = "、".join(
            f"{s.slot + 1}号位 {s.name}"
            for s in servants
            if not s.is_support and not s.is_full_bond
        )
        self._emit(
            "log",
            f"计入羁绊收益从者（共 {sum(1 for s in servants if not s.is_support and not s.is_full_bond)} 人，"
            f"基础羁绊 {base_bond}）：{counted_desc or '无'}",
        )
        from backend.core.engine.bond_ce import compute_ce_marginal_gain

        ranked_preview: list[tuple[float, str, int, bool]] = []
        seen_prev: set[tuple[int, bool]] = set()
        for item in owned_ces:
            key = (item.ce_id, item.is_mlb)
            if key in seen_prev or item.ce_id not in catalog:
                continue
            seen_prev.add(key)
            spec = catalog[item.ce_id]
            if spec.rarity == 4 and not cfg.bond_include_4star:
                continue
            g, matched = compute_ce_marginal_gain(spec, item.is_mlb, servants, base_bond)
            if g > 0:
                ranked_preview.append((g, spec.display_name, len(matched), item.is_mlb))
        ranked_preview.sort(key=lambda x: x[0], reverse=True)
        if ranked_preview:
            top_str = " / ".join(
                f"{nm}{'(满)' if mlb else ''}(+{g:.0f}, 命中{cnt}人)"
                for g, nm, cnt, mlb in ranked_preview[:6]
            )
            self._emit("log", f"已扫礼装单卡收益排行：{top_str}")

        # 4) Optimize & auto-equip EVERY assignment (normal slots, Grand Normal, AND Grand Reward 0-COST)
        remaining_slots = list(active_target_slots)
        remaining_grand_slots = list(active_grand_reward_slots)
        remaining_owned = list(owned_ces)
        remaining_excluded = list(excluded_ce_ids)
        locked_party_ce_ids: set[int] = set(excluded_ce_ids) | set(protected_grand_ce_ids)
        remaining_budget = available_budget
        assigned_bond_ces: dict[int, tuple[int, str]] = {}
        assigned_grand_reward_ces: dict[int, tuple[int, str]] = {}
        completed_assign_dicts: list[dict[str, Any]] = []
        completed_grand_hints: dict[int, dict[str, Any]] = {}
        completed_gain = 0.0
        completed_cost = 0
        grand_normal_filter_ok = scanned_via_grand_modal and bond_filter_ok
        grand_reward_filter_ok = False
        final_opt_dict: dict[str, Any] | None = None

        def _publish_opt_snapshot(cur_opt: Any) -> None:
            nonlocal final_opt_dict
            snap = cur_opt.to_dict()
            if completed_assign_dicts:
                seen_keys = {
                    (int(a.get("slot", -1)), str(a.get("slot_kind", "normal")))
                    for a in completed_assign_dicts
                }
                merged_assigns = list(completed_assign_dicts) + [
                    a
                    for a in snap["assignments"]
                    if (int(a.get("slot", -1)), str(a.get("slot_kind", "normal"))) not in seen_keys
                ]
                merged_assigns.sort(
                    key=lambda item: (
                        int(item.get("slot", 0)),
                        0 if item.get("slot_kind", "normal") == "normal" else 1,
                    )
                )
                snap["assignments"] = merged_assigns
                rem_gain = sum(
                    float(a.get("marginal_gain", 0.0))
                    for a in snap["assignments"]
                    if (int(a.get("slot", -1)), str(a.get("slot_kind", "normal"))) not in seen_keys
                )
                rem_cost = sum(
                    int(a.get("effective_cost", 0))
                    for a in snap["assignments"]
                    if (int(a.get("slot", -1)), str(a.get("slot_kind", "normal"))) not in seen_keys
                )
                snap["total_bond_gain"] = round(completed_gain + rem_gain, 1)
                snap["total_ce_cost"] = completed_cost + rem_cost
                snap["available_cost_budget"] = available_budget
            # Merge live equipped status into grand_reward_hints
            merged_hints: dict[int, dict[str, Any]] = {
                s: dict(h) for s, h in completed_grand_hints.items()
            }
            for gh in snap.get("grand_reward_hints", []):
                gs = int(gh.get("slot", -1))
                if gs not in merged_hints:
                    merged_hints[gs] = dict(gh)
            snap["grand_reward_hints"] = [merged_hints[k] for k in sorted(merged_hints)]
            final_opt_dict = snap
            self._update_status(bond_optimization=final_opt_dict)

        max_attempts = len(active_target_slots) + len(active_grand_reward_slots) + 3
        for _attempt in range(max_attempts):
            if self._stop_event.is_set() or (not remaining_slots and not remaining_grand_slots):
                break
            opt = optimize_bond_ces(
                servants,
                remaining_slots,
                remaining_owned,
                catalog,
                grand_reward_slots=remaining_grand_slots,
                excluded_ce_ids=remaining_excluded,
                blacklisted_ce_ids=cfg.bond_excluded_ce_ids,
                available_cost_budget=remaining_budget,
                base_bond=base_bond,
                atk_priority_slots=cfg.bond_atk_priority_slots,
                prefer_frontline_atk=cfg.bond_prefer_frontline_atk,
                include_4star=cfg.bond_include_4star,
            )
            for gh in opt.grand_reward_hints:
                gh_slot = int(gh.get("slot", -1))
                gh_cid = int(gh.get("ce_id", 0))
                cur_rew = current_grand_reward_ce_ids.get(gh_slot)
                gh["already_equipped"] = (
                    cur_rew == gh_cid
                    if gh_slot in current_grand_reward_ce_ids
                    else gh_cid in live_grand_ces.get(gh_slot, set())
                )
                gh["auto_equipped"] = False

            _publish_opt_snapshot(opt)
            if not opt.assignments:
                for w in opt.warnings:
                    self._emit("log", f"羁绊礼装优化提示：{w}")
                break

            plan_desc = " / ".join(
                (
                    f"{a.slot + 1}号位[冠位奖励·0 COST]→{a.ce.display_name}[{a.ce.atk_tier_label}, +{a.marginal_gain:.0f}]"
                    if a.slot_kind == "grand_reward"
                    else f"{a.slot + 1}号位→{a.ce.display_name}[{a.ce.atk_tier_label}, +{a.marginal_gain:.0f}]"
                )
                for a in opt.assignments
            )
            self._emit(
                "log",
                f"最优羁绊礼装方案（总增益 +{opt.total_bond_gain:.0f}，普通槽 COST {opt.total_ce_cost}）：{plan_desc}",
            )
            for fh in opt.form_hints:
                fh_ces = "、".join(f"「{c}」" for c in fh.get("triggered_ces", []))
                fh_cos = "（若未解锁该灵衣则不生效）" if fh.get("is_costume") else ""
                self._emit(
                    "log",
                    f"⚠️ 形态调整提示：{int(fh['slot']) + 1}号位「{fh['name']}」需切换为"
                    f"【{fh['recommended_form']}】{fh_cos}以吃满{fh_ces}加成（+{fh['extra_bond_gain']:.0f}）",
                )

            # 4a) Free COST FIRST: unequip old CE sitting on COST-unallocated normal target slots
            for u_slot in opt.unallocated_slots:
                if self._stop_event.is_set():
                    return False, assigned_bond_ces, assigned_grand_reward_ces, step_idx
                if u_slot in resolved_grand_slots:
                    continue
                old_cost = current_target_ce_costs.get(u_slot, 0)
                if old_cost <= 0:
                    continue
                self._emit(
                    "log",
                    f"先卸下未分配羁绊槽位 {u_slot + 1} 号位旧礼装（释放 COST {old_cost}），"
                    "避免替换其他槽位时临时超限",
                )
                unequipped_ok, did_reset = self._unequip_ce_on_slot(u_slot, cfg)
                if did_reset:
                    bond_filter_ok = False
                if unequipped_ok:
                    current_target_ce_costs[u_slot] = 0
                    current_target_ce_ids[u_slot] = None
                    remaining_slots = [s for s in remaining_slots if s != u_slot]
                else:
                    self._emit(
                        "log",
                        f"未能自动卸下 {u_slot + 1} 号位旧礼装，继续按当前剩余 COST 尝试装备",
                    )

            # 4b) Order assignments to avoid unnecessary CE transfer popups & intermediate COST caps:
            # 1) grand_reward assignments whose target CE is NOT currently worn on a remaining normal slot
            #    (replaces Grand's old reward CE first, freeing it cleanly for normal slots)
            # 2) normal-slot assignments sorted by cost-delta ascending (delta <= 0 before empty slots)
            # 3) remaining grand_reward assignments
            normal_assigns = [a for a in opt.assignments if a.slot_kind == "normal"]
            grand_reward_assigns = [a for a in opt.assignments if a.slot_kind == "grand_reward"]
            normal_current_cids = {
                current_target_ce_ids.get(a.slot)
                for a in normal_assigns
                if current_target_ce_ids.get(a.slot) is not None
            }
            early_grand_rewards = [
                a for a in grand_reward_assigns if a.ce.ce_id not in normal_current_cids
            ]
            late_grand_rewards = [
                a for a in grand_reward_assigns if a.ce.ce_id in normal_current_cids
            ]
            ordered_normal = sorted(
                normal_assigns,
                key=lambda a: (a.ce.cost - current_target_ce_costs.get(a.slot, 0), a.slot),
            )
            execution_queue = early_grand_rewards + ordered_normal + late_grand_rewards
            hints_by_slot = {int(h.get("slot", -1)): h for h in opt.grand_reward_hints}

            need_reopt = False
            for assign in execution_queue:
                if self._stop_event.is_set():
                    return False, assigned_bond_ces, assigned_grand_reward_ces, step_idx
                slot = assign.slot
                ce_id = assign.ce.ce_id
                ce_name = assign.ce.display_name
                is_grand_rew = assign.slot_kind == "grand_reward"
                is_grand_norm = (not is_grand_rew) and (slot in resolved_grand_slots)

                step_idx = min(step_idx + 1, total_steps - 1)
                step_title = (
                    f"{slot + 1} 号位冠位奖励槽(0 COST)装备「{ce_name}」"
                    if is_grand_rew
                    else (
                        f"{slot + 1} 号位冠位通常槽装备「{ce_name}」"
                        if is_grand_norm
                        else f"{slot + 1} 号位装备最优羁绊礼装「{ce_name}」"
                    )
                )
                self._advance_step(step_idx, total_steps, step_title)

                if is_grand_rew:
                    cur_rew = current_grand_reward_ce_ids.get(slot)
                    already_rew = (
                        cur_rew == ce_id
                        if slot in current_grand_reward_ce_ids
                        else ce_id in live_grand_ces.get(slot, set())
                    )
                    if already_rew:
                        self._emit(
                            "log",
                            f"✅ {slot + 1} 号位冠位奖励槽已佩戴最优羁绊礼装「{ce_name}」（0 COST），跳过重复操作",
                        )
                        assigned_grand_reward_ces[slot] = (ce_id, ce_name)
                        completed_assign_dicts.append(assign.to_dict())
                        completed_gain += assign.marginal_gain
                        if slot in hints_by_slot:
                            h_copy = dict(hints_by_slot[slot])
                            h_copy["already_equipped"] = True
                            h_copy["auto_equipped"] = False
                            completed_grand_hints[slot] = h_copy
                        remaining_grand_slots = [s for s in remaining_grand_slots if s != slot]
                        remaining_excluded.append(ce_id)
                        locked_party_ce_ids.add(ce_id)
                        _publish_opt_snapshot(opt)
                        continue

                    protect_copy = ce_id in locked_party_ce_ids
                    pick_res = self._pick_grand_sub_ce_by_id(
                        slot,
                        "reward",
                        ce_id,
                        ce_name,
                        require_mlb=assign.is_mlb,
                        cfg=cfg,
                        skip_filter=grand_reward_filter_ok,
                        apply_bond_filter=not grand_reward_filter_ok,
                        alert_on_missing=False,
                        max_scrolls_override=12,
                        exclude_in_party=protect_copy,
                        allow_steal_confirm=not protect_copy,
                    )
                    if pick_res == "ok":
                        grand_reward_filter_ok = True
                        assigned_grand_reward_ces[slot] = (ce_id, ce_name)
                        current_grand_reward_ce_ids[slot] = ce_id
                        completed_assign_dicts.append(assign.to_dict())
                        completed_gain += assign.marginal_gain
                        if slot in hints_by_slot:
                            h_copy = dict(hints_by_slot[slot])
                            h_copy["already_equipped"] = False
                            h_copy["auto_equipped"] = True
                            completed_grand_hints[slot] = h_copy
                        with self._lock:
                            if slot not in self._status.ces_updated:
                                self._status.ces_updated.append(slot)
                        remaining_grand_slots = [s for s in remaining_grand_slots if s != slot]
                        remaining_excluded.append(ce_id)
                        locked_party_ce_ids.add(ce_id)
                        _publish_opt_snapshot(opt)
                        continue
                    if pick_res == "error":
                        return False, assigned_bond_ces, assigned_grand_reward_ces, step_idx

                    self._emit(
                        "log",
                        f"冠位奖励槽 Box 中未能选定「{ce_name}」，自动剔除并重算次优羁绊礼装",
                    )
                    remaining_owned = [
                        o
                        for o in remaining_owned
                        if not (o.ce_id == ce_id and o.is_mlb == assign.is_mlb)
                    ]
                    need_reopt = True
                    break

                # Normal slot (or Grand Normal sub-slot)
                if current_target_ce_ids.get(slot) == ce_id:
                    self._emit("log", f"{slot + 1} 号位已装备「{ce_name}」，跳过重复操作")
                    assigned_bond_ces[slot] = (ce_id, ce_name)
                    completed_assign_dicts.append(assign.to_dict())
                    completed_gain += assign.marginal_gain
                    completed_cost += assign.effective_cost
                    current_target_ce_costs[slot] = assign.ce.cost
                    remaining_slots = [s for s in remaining_slots if s != slot]
                    remaining_excluded.append(ce_id)
                    locked_party_ce_ids.add(ce_id)
                    if remaining_budget is not None:
                        remaining_budget = max(0, remaining_budget - assign.ce.cost)
                    _publish_opt_snapshot(opt)
                    continue

                protect_copy = ce_id in locked_party_ce_ids
                if is_grand_norm:
                    pick_res = self._pick_grand_sub_ce_by_id(
                        slot,
                        "normal",
                        ce_id,
                        ce_name,
                        require_mlb=assign.is_mlb,
                        cfg=cfg,
                        skip_filter=grand_normal_filter_ok,
                        apply_bond_filter=not grand_normal_filter_ok,
                        alert_on_missing=False,
                        max_scrolls_override=12,
                        exclude_in_party=protect_copy,
                        allow_steal_confirm=not protect_copy,
                    )
                else:
                    pick_res = self._pick_ce_by_id_for_slot(
                        slot,
                        ce_id,
                        ce_name,
                        require_mlb=assign.is_mlb,
                        cfg=cfg,
                        skip_filter=bond_filter_ok,
                        apply_bond_filter=not bond_filter_ok,
                        alert_on_missing=False,
                        max_scrolls_override=12,
                        exclude_in_party=protect_copy,
                        allow_steal_confirm=not protect_copy,
                        allow_temp_cost_exceeded=(
                            assign.ce.cost < current_target_ce_costs.get(slot, 0)
                        ),
                    )
                if pick_res == "ok":
                    if is_grand_norm:
                        grand_normal_filter_ok = True
                    else:
                        bond_filter_ok = True
                    assigned_bond_ces[slot] = (ce_id, ce_name)
                    completed_assign_dicts.append(assign.to_dict())
                    completed_gain += assign.marginal_gain
                    completed_cost += assign.effective_cost
                    current_target_ce_ids[slot] = ce_id
                    current_target_ce_costs[slot] = assign.ce.cost
                    with self._lock:
                        if slot not in self._status.ces_updated:
                            self._status.ces_updated.append(slot)
                    remaining_slots = [s for s in remaining_slots if s != slot]
                    remaining_excluded.append(ce_id)
                    locked_party_ce_ids.add(ce_id)
                    if remaining_budget is not None:
                        remaining_budget = max(0, remaining_budget - assign.ce.cost)
                    _publish_opt_snapshot(opt)
                    continue
                if pick_res == "error":
                    return False, assigned_bond_ces, assigned_grand_reward_ces, step_idx

                if pick_res == "cost_exceeded":
                    self._emit(
                        "log",
                        f"装备「{ce_name}」(COST {assign.ce.cost}) 触发 COST 上限，自动降低预算重算次优方案",
                    )
                    if remaining_budget is not None:
                        remaining_budget = min(remaining_budget, max(0, assign.ce.cost - 1))
                    else:
                        remaining_budget = max(0, assign.ce.cost - 1)
                else:
                    self._emit(
                        "log",
                        f"Box 中未能选定「{ce_name}」，自动剔除并重算次优羁绊礼装",
                    )
                    remaining_owned = [
                        o
                        for o in remaining_owned
                        if not (o.ce_id == ce_id and o.is_mlb == assign.is_mlb)
                    ]
                need_reopt = True
                break

            if not need_reopt:
                break

        return True, assigned_bond_ces, assigned_grand_reward_ces, step_idx

    def _commit_team_edits_if_needed(self, cfg: TeamSyncConfig) -> bool:
        """If Team screen is in unsaved-edit state ('決定'), commit edits so 'マスター装備' is visible."""
        frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            return True
        if self.team_vision.is_total_cost_exceeded(frame, on_box_screen=False):
            self._trigger_alert(
                reason="auto_team_cost_exceeded",
                title="队伍总 COST 超出上限，无法保存编队，已自动停机",
                detail=(
                    "检测到编队确认页「TOTAL COST」超出上限。\n"
                    "剧本空余位置默认保留原有蹭羁绊从者，请手动调整后排或礼装降低 COST 后再试。"
                ),
            )
            return False
        if not self.team_vision.is_team_edit_pending_decide(frame):
            return True

        self._emit("log", "提交编队修改（点击右下角「決定」保存，不触发出击）")
        dx, dy = self.device.mapper.get_point("team_party_swap_confirm")
        self.device.tap(dx, dy)
        deadline = time.monotonic() + max(10.0, cfg.screen_wait_timeout_sec * 2.0)
        while not self._stop_event.is_set() and time.monotonic() < deadline:
            self._sleep(0.35)
            cur = self.device.capture()
            if self.battle_vision.is_stage(cur, "connecting"):
                deadline = max(deadline, time.monotonic() + 8.0)
                continue
            if self.battle_vision._match_in_roi(
                cur, "data_update_dialog", "data_update.png", threshold=0.78
            ):
                self._trigger_alert(
                    reason="data_update",
                    title="检测到游戏数据更新，已自动停机",
                    detail="游戏弹出数据更新提示，请完成更新并重新进入编队确认页后再试。",
                )
                return False
            if self.team_vision.is_total_cost_exceeded(cur, on_box_screen=False):
                self._trigger_alert(
                    reason="auto_team_cost_exceeded",
                    title="队伍总 COST 超出上限，无法保存编队，已自动停机",
                    detail=(
                        "点击保存后检测到队伍总 COST 超出上限。\n"
                        "请手动卸下或替换后排空位上的蹭羁绊从者/礼装后重试。"
                    ),
                )
                return False
            if self.battle_vision.is_stage(cur, "team") and not self.team_vision.is_team_edit_pending_decide(cur):
                return True
        self._trigger_alert(
            reason="auto_team_commit_timeout",
            title="提交编队修改超时，已安全停机",
            detail="点击右下角「決定」后未能恢复到出击确认页，请检查网络或游戏弹窗后重试。",
        )
        return False

    def _select_mystic_code(
        self, mc_id: int, mc_name: str, cfg: TeamSyncConfig
    ) -> bool:
        mx, my = self.device.mapper.get_point("team_mc_btn")
        self.device.tap(mx, my)
        frame = self._wait_leave_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            if not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_box_entry_failed",
                    title="未能进入御主礼装选择界面，已停机",
                    detail="点击左下角御主礼装按钮后未能离开编队页，请检查后重试。",
                )
            return False

        self._sleep(max(0.45, cfg.action_delay_sec))
        best_seen_score = 0.0
        # Scan current visible bar first, then step via right/left carousel arrows
        sweep_directions = (
            "stay",
            "right",
            "right",
            "right",
            "right",
            "left",
            "left",
            "left",
            "left",
            "left",
            "left",
        )
        for direction in sweep_directions:
            if self._stop_event.is_set():
                return False
            if direction == "right":
                nx, ny = self.device.mapper.get_point("mc_select_next_arrow")
                for _ in range(4):
                    self.device.tap(nx, ny)
                    self._sleep(0.18)
                self._sleep(max(0.40, cfg.action_delay_sec))
            elif direction == "left":
                px, py = self.device.mapper.get_point("mc_select_prev_arrow")
                for _ in range(4):
                    self.device.tap(px, py)
                    self._sleep(0.18)
                self._sleep(max(0.40, cfg.action_delay_sec))

            cur_frame = self.device.capture()
            already_ok, prev_sc = self.team_vision.is_mystic_code_preview_selected(cur_frame, mc_id)
            best_seen_score = max(best_seen_score, prev_sc)
            if already_ok:
                bx, by = self.device.mapper.get_point("mc_select_back_btn")
                self.device.tap(bx, by)
                self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                return True

            outcome = self.team_vision.find_mystic_code_in_selector(cur_frame, mc_id)
            best_seen_score = max(best_seen_score, outcome.best_raw_score)
            self._set_preview_boxes(outcome.boxes)
            if outcome.match is not None:
                self._emit(
                    "log",
                    f"御主礼装栏命中「{mc_name}」（匹配度 {outcome.match.score:.2f}），点击切换",
                )
                self.device.tap(*outcome.match.click_pos)
                self._sleep(max(0.55, cfg.action_delay_sec))
                bx, by = self.device.mapper.get_point("mc_select_back_btn")
                self.device.tap(bx, by)
                self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
                return True

        bx, by = self.device.mapper.get_point("mc_select_back_btn")
        self.device.tap(bx, by)
        self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        self._trigger_alert(
            reason="auto_team_mc_not_found",
            title=f"未识别到御主礼装「{mc_name}」，已自动停机",
            detail=(
                f"翻页查找后未识别到御主礼装「{mc_name}」（ID {mc_id}，最高相似度 {best_seen_score:.2f}）。\n"
                "请确认已获取该御主礼装，或手动切换后再开始刷本。"
            ),
        )
        return False

    def _final_verify(
        self,
        plan: BattlePlan,
        cfg: TeamSyncConfig,
        own_by_slot: dict[int, TeamMember],
        *,
        assigned_bond_ces: dict[int, tuple[int, str]] | None = None,
        assigned_grand_reward_ces: dict[int, tuple[int, str]] | None = None,
        grand_ces_equipped: list[tuple[int, GrandCeSubSlot, int, str]] | None = None,
        grand_slots: set[int] | None = None,
    ) -> bool:
        frame = self._wait_for_team_screen(cfg.screen_wait_timeout_sec)
        if frame is None:
            if not self._stop_event.is_set():
                self._trigger_alert(
                    reason="auto_team_verify_failed",
                    title="配队结束后未能回到编队确认页，已停机",
                    detail="请检查游戏画面是否停留在弹窗（如 COST 超限提示）或子界面。",
                )
            return False

        bond_map = assigned_bond_ces or {}
        grand_rew_map = assigned_grand_reward_ces or {}
        grand_set = (
            set(grand_slots)
            if grand_slots is not None
            else {s for s, m in own_by_slot.items() if m.is_grand}
        )
        bond_target_set = set(cfg.bond_ce_slots) if cfg.auto_bond_ce else set()

        # Collect expected Grand sub-slot CEs per Grand slot so each Grand slot opens modal at most once
        expected_grand_sub: dict[int, dict[GrandCeSubSlot, tuple[int, str]]] = {}
        for g_slot, sub_slot, cid, cname in grand_ces_equipped or []:
            if g_slot in grand_set:
                expected_grand_sub.setdefault(g_slot, {})[sub_slot] = (cid, cname)
        for g_slot, (cid, cname) in grand_rew_map.items():
            if g_slot in grand_set:
                expected_grand_sub.setdefault(g_slot, {})["reward"] = (cid, cname)

        for slot, member in sorted(own_by_slot.items()):
            if self.battle_vision.has_team_servant_templates(member.svt_id):
                ok, sc = self.battle_vision.verify_team_servant(frame, slot, member.svt_id)
                if not ok:
                    svt_name = member.name_cn or member.name or f"ID {member.svt_id}"
                    self._trigger_alert(
                        reason="auto_team_verify_failed",
                        title="配队终态复核未通过，已自动停机",
                        detail=(
                            f"调整完成后复核 {slot + 1} 号位「{svt_name}」未通过（匹配度 {sc:.2f}）。\n"
                            "请检查游戏内编队是否生效（例如是否触发队伍 COST 上限或编成限制）。"
                        ),
                    )
                    return False
            if (
                slot not in bond_target_set
                and cfg.sync_ce
                and member.ce_id is not None
                and (not cfg.respect_member_ce_toggle or member.check_ce)
                and self.battle_vision.has_team_ce_templates(member.ce_id)
            ):
                ce_name = member.ce_name_cn or member.ce_name or f"ID {member.ce_id}"
                if slot in grand_set:
                    expected_grand_sub.setdefault(slot, {}).setdefault("normal", (member.ce_id, ce_name))
                else:
                    ce_ok, ce_sc = self.battle_vision.verify_team_ce(frame, slot, member.ce_id)
                    if not ce_ok:
                        self._trigger_alert(
                            reason="auto_team_verify_failed",
                            title="礼装终态复核未通过，已自动停机",
                            detail=(
                                f"调整完成后复核 {slot + 1} 号位礼装「{ce_name}」未通过（匹配度 {ce_sc:.2f}）。\n"
                                "请检查是否因 COST 超限导致礼装未能装备。"
                            ),
                        )
                        return False

        for slot, (bond_ce_id, bond_ce_name) in sorted(bond_map.items()):
            if slot in grand_set:
                expected_grand_sub.setdefault(slot, {})["normal"] = (bond_ce_id, bond_ce_name)
                continue
            if self.battle_vision.has_team_ce_templates(bond_ce_id):
                ce_ok, ce_sc = self.battle_vision.verify_team_ce(frame, slot, bond_ce_id)
                if not ce_ok:
                    self._trigger_alert(
                        reason="auto_team_verify_failed",
                        title="羁绊礼装终态复核未通过，已自动停机",
                        detail=(
                            f"调整完成后复核 {slot + 1} 号位羁绊礼装「{bond_ce_name}」未通过（匹配度 {ce_sc:.2f}）。\n"
                            "请检查是否因 COST 超限或编成限制导致礼装未能生效。"
                        ),
                    )
                    return False

        # Verify Grand sub-slot CEs via 3-CE modal (~0.6s, fallback to carousel)
        sub_labels: dict[GrandCeSubSlot, str] = {
            "normal": "通常礼装",
            "bond": "羁绊礼装",
            "reward": "奖励礼装",
        }
        for g_slot, sub_targets in sorted(expected_grand_sub.items()):
            verifiable = {
                sub: (cid, nm)
                for sub, (cid, nm) in sub_targets.items()
                if self.battle_vision.has_team_ce_templates(cid)
            }
            if not verifiable:
                continue
            target_cids = [cid for cid, _ in verifiable.values()]
            sub_info, returned_fr = self._inspect_grand_slot_via_modal(g_slot, target_cids, cfg)
            if returned_fr is not None:
                frame = returned_fr
            if sub_info:
                for sub, (cid, nm) in verifiable.items():
                    if sub_info.get(sub, (None, False, False))[0] != cid:
                        self._trigger_alert(
                            reason="auto_team_verify_failed",
                            title="冠位礼装终态复核未通过，已自动停机",
                            detail=(
                                f"调整完成后复核 {g_slot + 1} 号位冠位「{sub_labels[sub]}」"
                                f"礼装「{nm}」未通过，请检查冠位编成弹窗是否生效。"
                            ),
                        )
                        return False
            else:
                found_g, frame = self._sample_grand_slot_ces(
                    frame, g_slot, target_cids, cfg, stop_on_all_found=True
                )
                for sub, (cid, nm) in verifiable.items():
                    if cid not in found_g:
                        self._trigger_alert(
                            reason="auto_team_verify_failed",
                            title="冠位礼装终态复核未通过，已自动停机",
                            detail=(
                                f"轮播复核未检测到 {g_slot + 1} 号位冠位「{sub_labels[sub]}」"
                                f"礼装「{nm}」，请检查是否成功保存。"
                            ),
                        )
                        return False

        if cfg.sync_mystic_code and plan.mystic_code is not None:
            mc_ok, mc_sc = self.battle_vision.verify_mystic_code(frame, plan.mystic_code.mc_id)
            if not mc_ok:
                mc_name = (
                    plan.mystic_code.name_cn
                    or plan.mystic_code.name
                    or f"ID {plan.mystic_code.mc_id}"
                )
                self._trigger_alert(
                    reason="auto_team_verify_failed",
                    title="御主礼装终态复核未通过，已自动停机",
                    detail=(
                        f"调整完成后复核御主礼装「{mc_name}」未通过（匹配度 {mc_sc:.2f}）。\n"
                        "请检查游戏左下角御主礼装是否已正确切换。"
                    ),
                )
                return False

        return True
