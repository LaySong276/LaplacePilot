"""Pydantic models for raw Chaldea Laplace share payloads and compiled BattlePlan IR."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.config import ServerRegion

AppendMinimums = Annotated[
    list[Annotated[int, Field(strict=True, ge=0, le=10)]], Field(min_length=5, max_length=5)
]
CardColor = Literal["A", "B", "Q"]
FallbackCardMode = Literal["avoid_chain", "max_damage", "max_crit_damage", "np_gain"]
CardMissPolicy = Literal["max_damage", "stop_and_alert"]
SupportPolicy = Literal["keep", "self_replace"]
PostSyncAction = Literal["stop_and_notify", "start_battle"]

# Native FGO / Chaldea cardType integer codes
CARD_TYPE_TO_COLOR: dict[int, CardColor] = {
    1: "A",  # Arts
    2: "B",  # Buster
    3: "Q",  # Quick
}


# ---------------------------------------------------------------------------
# 1. Raw Chaldea Laplace Share Schema (tolerant of extra/future fields)
# ---------------------------------------------------------------------------


class LaplaceQuest(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int
    phase: int = 1
    enemyHash: str | None = None


class LaplaceMysticCode(BaseModel):
    model_config = ConfigDict(extra="allow")

    mysticCodeId: int
    level: int = 10


class LaplaceEquip(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: int | None = None
    limitBreak: bool = False
    lv: int = 0


class LaplaceServant(BaseModel):
    model_config = ConfigDict(extra="allow")

    svtId: int
    limitCount: int = 4
    skillIds: list[int] = Field(default_factory=list)
    skillLvs: list[int] = Field(default_factory=lambda: [10, 10, 10])
    appendLvs: list[int] = Field(default_factory=list)
    commandCodeIds: list[int | None] | None = None
    disabledExtraSkills: list[int] | None = None
    allowedExtraSkills: list[int] | None = None
    customPassives: list[dict[str, Any]] | None = None
    customPassiveLvs: list[int] | None = None
    tdId: int | None = None
    tdLv: int = 1
    lv: int = 90
    atkFou: int = 0
    hpFou: int = 0
    ceId: int | None = None
    ceLimitBreak: bool = False
    ceLv: int = 0
    equip1: LaplaceEquip | None = None
    equip2: LaplaceEquip | None = None
    equip3: LaplaceEquip | None = None
    supportType: str = "none"
    grandSvt: bool = False
    classBoardData: dict[str, Any] | None = None

    @property
    def resolved_ce_id(self) -> int | None:
        if self.ceId is not None:
            return self.ceId
        if self.equip1 is not None:
            return self.equip1.id
        return None

    @property
    def resolved_ce_limit_break(self) -> bool:
        if self.ceId is not None:
            return self.ceLimitBreak
        if self.equip1 is not None:
            return self.equip1.limitBreak
        return False

    @property
    def resolved_bond_ce_id(self) -> int | None:
        return self.equip2.id if self.equip2 is not None else None

    @property
    def resolved_reward_ce_id(self) -> int | None:
        return self.equip3.id if self.equip3 is not None else None

    @property
    def resolved_reward_ce_limit_break(self) -> bool:
        return bool(self.equip3.limitBreak) if self.equip3 is not None else False

    @property
    def resolved_grand_bond_np50(self) -> bool:
        if not self.grandSvt or not isinstance(self.classBoardData, dict):
            return False
        return bool(self.classBoardData.get("grandBondEquipSkillChange"))


class LaplaceTeam(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    mysticCode: LaplaceMysticCode | None = None
    onFieldSvts: list[LaplaceServant | None] = Field(default_factory=list)
    backupSvts: list[LaplaceServant | None] = Field(default_factory=list)


class LaplaceActionOptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    playerTarget: int | None = None
    enemyTarget: int | None = None
    subSvt: int | None = None
    onFieldSvt: int | None = None
    random: int | None = None
    threshold: int | None = None
    extraOption: Any = None


class LaplaceAttackCard(BaseModel):
    model_config = ConfigDict(extra="allow")

    svt: int  # 0..2 frontline slot index
    card: int = -1  # 0..4 deck index; -1 for NP (TD)
    isTD: bool = False
    critical: bool = False
    cardType: int = 2  # 1=Arts, 2=Buster, 3=Quick


class LaplaceAction(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str  # "skill", "attack", "orderChange", "commandSpell", etc.
    svt: int | None = None  # None when Master Skill
    skill: int | None = None  # 0..2
    attacks: list[LaplaceAttackCard] = Field(default_factory=list)
    options: LaplaceActionOptions = Field(default_factory=LaplaceActionOptions)


class LaplaceShareData(BaseModel):
    model_config = ConfigDict(extra="allow")

    minBuild: int | None = None
    appBuild: int | None = None
    quest: LaplaceQuest | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    team: LaplaceTeam
    delegate: dict[str, Any] = Field(default_factory=dict)
    actions: list[LaplaceAction] = Field(default_factory=list)
    isCritTeam: bool = False


# ---------------------------------------------------------------------------
# 2. Compiled BattlePlan IR (Engine-ready & UI-editable)
# ---------------------------------------------------------------------------


class QuestInfo(BaseModel):
    quest_id: int
    phase: int = 1
    enemy_hash: str | None = None
    name: str | None = None
    name_cn: str | None = None
    spot_name: str | None = None
    war_name: str | None = None
    waves: int | None = None
    bond: int | None = None


class TeamMember(BaseModel):
    slot: int = Field(ge=0, le=5, description="0..2 frontline, 3..5 backline")
    svt_id: int
    name: str | None = None
    name_cn: str | None = None
    class_name: str | None = None
    limit_count: int = 4
    lv: int = 90
    td_lv: int = 1
    skill_ids: list[int] = Field(default_factory=list)
    skill_lvs: list[int] = Field(default_factory=lambda: [10, 10, 10])
    append_lvs: list[int] = Field(default_factory=list)
    min_append_lvs: AppendMinimums | None = None
    # None means unspecified. Preserve explicit empty slots and malformed lengths.
    command_code_ids: list[int | None] | None = None
    disabled_extra_skills: list[int] | None = None
    allowed_extra_skills: list[int] | None = None
    custom_passives: list[dict[str, Any]] | None = None
    custom_passive_lvs: list[int] | None = None
    ce_id: int | None = None
    ce_name: str | None = None
    ce_name_cn: str | None = None
    ce_limit_break: bool = False
    check_ce: bool = True
    is_grand: bool = False
    bond_ce_id: int | None = None
    bond_ce_name: str | None = None
    bond_ce_name_cn: str | None = None
    bond_ce_asset: str | None = None
    check_bond_ce: bool = True
    grand_bond_np50: bool = False
    class_board_data: dict[str, Any] | None = None
    reward_ce_id: int | None = None
    reward_ce_name: str | None = None
    reward_ce_name_cn: str | None = None
    reward_ce_limit_break: bool = False
    reward_ce_asset: str | None = None
    check_reward_ce: bool = True
    is_support: bool = False
    support_type: str = "none"
    face_asset: str | None = None
    ce_asset: str | None = None


class MysticCodePlan(BaseModel):
    mc_id: int
    level: int = 10
    name: str | None = None
    name_cn: str | None = None
    figure_asset: str | None = None
    skill_icons: list[str | None] = Field(default_factory=list)


CheckPolicy = Literal["auto", "always", "never"]


class TeamCheckConfig(BaseModel):
    """Pre-battle team verification rules.

    In `"auto"` mode:
    - `check_own_servants` checks non-support servants and enabled CEs on the first Team screen visit
      (`"always"` checks every Team screen visit; `"never"` skips all own-party checks).
    - `check_mystic_code` is active only if the script actually casts a Master skill / Order Change.
    - `check_support_servant` is active only if the script uses the support servant's skills/NP/cards
      (or assist mode explicitly requires servant matching).
    """

    check_own_servants: CheckPolicy = "auto"
    check_mystic_code: CheckPolicy = "auto"
    check_support_servant: CheckPolicy = "auto"
    # Computed usage flags from the compiled turns (informational + drives "auto" policy)
    script_uses_master_skill: bool = False
    script_uses_support_skill: bool = False
    script_uses_support_np: bool = False
    script_uses_support_cards: bool = False


class AutoTeamConfig(BaseModel):
    """Per-plan persisted auto-team formation strategy (preserved locally until re-imported)."""

    support_policy: SupportPolicy = "keep"
    sync_ce: bool = True
    respect_member_ce_toggle: bool = True
    require_mlb_ce: bool = True
    sync_mystic_code: bool = True
    keep_empty_slot_servants: bool = True
    auto_bond_ce: bool = False
    bond_ce_slots: list[int] = Field(default_factory=list)
    bond_grand_reward_slots: list[int] = Field(default_factory=list)
    bond_full_slots: list[int] = Field(default_factory=list)
    bond_atk_priority_slots: list[int] = Field(default_factory=list)
    bond_excluded_ce_ids: list[int] = Field(default_factory=list)
    bond_prefer_frontline_atk: bool = True
    bond_include_4star: bool = True
    bond_base_points: int | None = Field(default=None, ge=0, le=50000)
    post_sync_action: PostSyncAction = "stop_and_notify"


class AssistFilter(BaseModel):
    mode: Literal["servant_ce", "ce_only", "servant_only", "any"] = "servant_ce"
    slot: int | None = Field(default=None, description="Which team slot (0..5) is the support")
    svt_id: int | None = None
    svt_name: str | None = None
    class_name: str | None = None
    ce_id: int | None = None
    ce_name: str | None = None
    check_ce: bool = True
    require_full_ce: bool = True
    require_grand: bool = False
    check_full_class_board: bool = False
    bond_ce_id: int | None = None
    bond_ce_name: str | None = None
    check_bond_ce: bool = False
    require_bond_np50: bool = False
    reward_ce_id: int | None = None
    reward_ce_name: str | None = None
    check_reward_ce: bool = False
    # 0 means "ignore this skill level"; skills actually cast by the support default to 10
    min_skill_lvs: list[int] = Field(default_factory=lambda: [0, 0, 0])
    used_skill_indices: list[int] = Field(default_factory=list)
    min_append_lvs: list[int] = Field(default_factory=list)
    check_append_lvs: bool = False
    append_lvs_override: AppendMinimums | None = None

    check_td_lv: bool = False
    min_td_lv: int = Field(default=1, ge=1, le=5)
    only_friend: bool = False
    inferred_from_share: bool = False

    @property
    def required_append_lvs(self) -> list[int]:
        if not self.check_append_lvs or self.mode not in ("servant_only", "servant_ce"):
            return []
        return self.append_lvs_override or self.min_append_lvs[:5]


class SkillAction(BaseModel):
    kind: Literal["skill"] = "skill"
    source: Literal["servant", "master"] = "servant"
    slot: int | None = Field(default=None, description="Frontline slot 0..2 for servant skills")
    svt_id: int | None = None
    skill_index: int = Field(ge=0, le=2)
    skill_id: int | None = None
    skill_name: str | None = None
    skill_icon: str | None = None
    needs_ally_target: bool = False
    ally_target: int | None = Field(default=None, ge=0, le=2)
    special_choice: str | None = Field(
        default=None,
        description="Secondary modal choice option if skill opens a sub-menu",
    )
    special_kind: Literal["select_add", "td_type"] | None = None
    special_options: list[str] = Field(default_factory=list)
    special_choice_index: int | None = Field(default=None, strict=True)
    target_inferred: bool = Field(
        default=False,
        description="True if needs_ally_target was resolved from Atlas metadata",
    )

    @model_validator(mode="after")
    def sync_special_choice(self) -> SkillAction:
        # Old plans can contain a display string only. Never infer a click from that string.
        if self.special_kind or self.special_options:
            index = self.special_choice_index
            if index is None or not 0 <= index < len(self.special_options):
                self.special_choice_index = None
                self.special_choice = None
            else:
                self.special_choice = self.special_options[index]
        return self


class OrderChangeAction(BaseModel):
    kind: Literal["order_change"] = "order_change"
    master_skill_index: int = 2
    front_slot: int = Field(ge=0, le=2)
    back_slot: int = Field(ge=3, le=5)
    skill_name: str | None = None
    skill_icon: str | None = None


class EnemyTargetAction(BaseModel):
    kind: Literal["enemy_target"] = "enemy_target"
    enemy_index: int = Field(ge=0, le=5)


TurnAction = Annotated[
    SkillAction | OrderChangeAction | EnemyTargetAction,
    Field(discriminator="kind"),
]


class CardSlotRule(BaseModel):
    """Rule for picking one of the 3 cards in a turn."""

    kind: Literal["np", "command", "any"] = "command"
    servant_slot: int | None = Field(default=None, ge=0, le=2)
    svt_id: int | None = None
    preferred_color: CardColor | None = None
    prefer_crit: bool = False
    min_crit_rate: int = Field(default=0, ge=0, le=100)
    required: bool = Field(
        default=False,
        description="Whether missing this card triggers on_card_miss policy (fallback vs stop-alert)",
    )
    priority_cards: list[str] = Field(
        default_factory=list,
        description="Ordered preference tokens like ['0B', '0A', '0Q', '2B']",
    )


class CardSelectionPlan(BaseModel):
    """Compiled card-picking strategy for a turn with deterministic fallbacks."""

    slots: list[CardSlotRule] = Field(default_factory=list, min_length=0, max_length=3)
    fallback_mode: FallbackCardMode = "max_damage"
    avoid_same_servant_chain: bool = False
    is_crit_turn: bool = False
    color_first: bool = True


class TurnPlan(BaseModel):
    turn_index: int = Field(ge=1, description="1-based turn index in replay")
    expected_wave: int | None = Field(default=None, ge=1, le=5)
    active_frontline_svt_ids: list[int | None] = Field(default_factory=list)
    actions: list[TurnAction] = Field(default_factory=list)
    cards: CardSelectionPlan = Field(default_factory=CardSelectionPlan)
    notes: list[str] = Field(default_factory=list)


class BattlePlan(BaseModel):
    """Complete compiled farming plan ready for UI editing and BattleEngine execution."""

    schema_version: int = 1
    plan_id: str | None = None
    name: str = "Imported Chaldea Plan"
    server: ServerRegion = "JP"
    source_url: str | None = None
    quest: QuestInfo | None = None
    mystic_code: MysticCodePlan | None = None
    team: list[TeamMember] = Field(default_factory=list)
    team_check: TeamCheckConfig = Field(default_factory=TeamCheckConfig)
    auto_team: AutoTeamConfig = Field(default_factory=AutoTeamConfig)
    assist: AssistFilter = Field(default_factory=AssistFilter)
    turns: list[TurnPlan] = Field(default_factory=list)
    extra_turn_fallback: FallbackCardMode = "max_damage"
    on_card_miss: CardMissPolicy = "max_damage"
    is_crit_team: bool = False
    warnings: list[str] = Field(default_factory=list)
    unresolved_special_choices: bool = False
