"""Compiler converting deterministic Chaldea Laplace replays into resilient BattlePlan IR."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import yaml

from backend.config import PROJECT_ROOT, ServerRegion
from backend.core.laplace.models import (
    CARD_TYPE_TO_COLOR,
    AssistFilter,
    AutoTeamConfig,
    BattlePlan,
    CardColor,
    CardSelectionPlan,
    CardSlotRule,
    EnemyTargetAction,
    FallbackCardMode,
    LaplaceAction,
    LaplaceAttackCard,
    LaplaceServant,
    LaplaceShareData,
    MysticCodePlan,
    OrderChangeAction,
    QuestInfo,
    SkillAction,
    TeamCheckConfig,
    TeamMember,
    TurnAction,
    TurnPlan,
)


@dataclass(slots=True)
class SkillMetaHint:
    """Resolved skill behavior metadata (typically supplied by Atlas Academy)."""

    skill_id: int | None = None
    name: str | None = None
    icon: str | None = None
    needs_ally_target: bool = False
    is_order_change: bool = False
    resolved: bool = False
    select_add_levels: list[list[str]] = field(default_factory=list)


def _bind_choices(
    turns: list[TurnPlan], delegate: dict, warnings: list[str]
) -> bool:
    """Bind only complete queues. Chaldea stores no action IDs for these records."""
    unresolved = False
    for kind, key in (
        ("select_add", "skillActSelectSelections"),
        ("td_type", "tdTypeChanges"),
    ):
        skills = [
            action for turn in turns for action in turn.actions
            if isinstance(action, SkillAction) and action.special_kind == kind
        ]
        queue = delegate.get(key, [])
        if not isinstance(queue, list) or len(queue) != len(skills):
            if not isinstance(queue, list) or len(queue) > len(skills):
                unresolved = True
                warnings.append(f"{key} 存在无法定位的技能选择，请更新从者数据后重新导入。")
            else:
                warnings.append(f"导入时 {key} 记录不足，未自动填写该类技能选项。")
            continue
        for skill, value in zip(skills, queue, strict=True):
            if kind == "td_type":
                # Chaldea records Arts=1, Buster=2, Quick=3 (legacy exports use names).
                # Three-button selectors are Q/A/B, two-button selectors are A/B
                # or BB Dubai's attack/defense, in TD ID order.
                if isinstance(value, str):
                    value = {"arts": 1, "buster": 2, "quick": 3}.get(value)
                codes = [3, 1, 2] if len(skill.special_options) == 3 else [1, 2]
                if type(value) is int and value in codes:
                    value = codes.index(value)
                else:
                    value = None
            if type(value) is int and 0 <= value < len(skill.special_options):
                skill.special_choice_index = value
                skill.special_choice = skill.special_options[value]
            else:
                warnings.append(f"导入时从者 {skill.svt_id} 技能 {skill.skill_index + 1} 选项无效。")
    return unresolved


@dataclass(slots=True)
class EntityDisplayHint:
    """Display metadata for a servant, CE, mystic code, or quest."""

    name: str | None = None
    name_cn: str | None = None
    class_name: str | None = None
    icon_or_face: str | None = None
    extra_icons: list[str | None] = field(default_factory=list)
    spot_name: str | None = None
    war_name: str | None = None
    waves: int | None = None
    bond: int | None = None
    stage_enemy_counts: list[int] = field(default_factory=list)
    stage_default_enemy_targets: list[int] = field(default_factory=list)


class SkillMetadataProvider(Protocol):
    """Protocol decoupling LaplaceCompiler from Atlas Academy I/O."""

    def get_servant_display(self, svt_id: int) -> EntityDisplayHint | None: ...

    def get_equip_display(self, ce_id: int) -> EntityDisplayHint | None: ...

    def get_mc_display(self, mc_id: int) -> EntityDisplayHint | None: ...

    def get_quest_display(self, quest_id: int, phase: int) -> EntityDisplayHint | None: ...

    def get_servant_skill_hint(
        self,
        svt_id: int,
        skill_index: int,
        skill_id: int | None = None,
    ) -> SkillMetaHint | None: ...

    def get_mc_skill_hint(self, mc_id: int, skill_index: int) -> SkillMetaHint | None: ...


class LaplaceCompiler:
    """Compile a `LaplaceShareData` replay into a resilient, UI-editable `BattlePlan`."""

    def __init__(self, special_skills_path: Path | None = None) -> None:
        self._special_skills_path = (
            special_skills_path or PROJECT_ROOT / "backend" / "layouts" / "special_skills.yaml"
        )
        self._special_skills = self._load_special_skills()

    def _load_special_skills(self) -> dict[int, dict[int, dict]]:
        if not self._special_skills_path.is_file():
            return {}
        raw = yaml.safe_load(self._special_skills_path.read_text(encoding="utf-8")) or {}
        servants = raw.get("servants") or {}
        parsed: dict[int, dict[int, dict]] = {}
        for svt_id, cfg in servants.items():
            skills_cfg = (cfg or {}).get("skills") or {}
            parsed[int(svt_id)] = {int(k): v for k, v in skills_cfg.items()}
        return parsed

    def compile(
        self,
        share: LaplaceShareData,
        *,
        metadata: SkillMetadataProvider | None = None,
        server: ServerRegion = "JP",
        source_url: str | None = None,
        plan_name: str | None = None,
    ) -> BattlePlan:
        warnings: list[str] = []

        # 1. Quest metadata
        quest_info: QuestInfo | None = None
        stage_enemy_counts: list[int] = []
        stage_default_enemy_targets: list[int] = []
        if share.quest is not None:
            q_hint = (
                metadata.get_quest_display(share.quest.id, share.quest.phase)
                if metadata
                else None
            )
            if q_hint and q_hint.stage_enemy_counts:
                stage_enemy_counts = list(q_hint.stage_enemy_counts)
            if q_hint and q_hint.stage_default_enemy_targets:
                stage_default_enemy_targets = list(q_hint.stage_default_enemy_targets)
            quest_info = QuestInfo(
                quest_id=share.quest.id,
                phase=share.quest.phase,
                enemy_hash=share.quest.enemyHash,
                name=q_hint.name if q_hint else None,
                name_cn=q_hint.name_cn if q_hint else None,
                spot_name=q_hint.spot_name if q_hint else None,
                war_name=q_hint.war_name if q_hint else None,
                waves=q_hint.waves if q_hint else None,
                bond=q_hint.bond if q_hint else None,
            )

        # 2. Mystic Code
        mc_plan: MysticCodePlan | None = None
        if share.team.mysticCode is not None:
            mc_id = share.team.mysticCode.mysticCodeId
            mc_hint = metadata.get_mc_display(mc_id) if metadata else None
            mc_plan = MysticCodePlan(
                mc_id=mc_id,
                level=share.team.mysticCode.level,
                name=mc_hint.name if mc_hint else None,
                name_cn=mc_hint.name_cn if mc_hint else None,
                figure_asset=mc_hint.icon_or_face if mc_hint else None,
                skill_icons=list(mc_hint.extra_icons) if mc_hint else [],
            )

        # 3. Team members (slots 0..2 frontline, 3..5 backline)
        is_grand_quest = self._is_grand_duel_quest(quest_info)
        team_members: list[TeamMember] = []
        slot_svts: list[LaplaceServant | None] = [None] * 6

        for idx, svt in enumerate(share.team.onFieldSvts[:3]):
            if svt is not None:
                slot_svts[idx] = svt
                team_members.append(
                    self._build_team_member(idx, svt, metadata, is_grand_quest=is_grand_quest)
                )

        for idx, svt in enumerate(share.team.backupSvts[:3]):
            abs_slot = idx + 3
            if svt is not None:
                slot_svts[abs_slot] = svt
                team_members.append(
                    self._build_team_member(abs_slot, svt, metadata, is_grand_quest=is_grand_quest)
                )

        # 4. Walk actions and split into turns on each "attack" action
        turns: list[TurnPlan] = []
        current_actions: list[TurnAction] = []
        current_notes: list[str] = []
        turn_index = 1

        # Detect single-enemy / single-wave Raid replays where Chaldea puts a constant
        # center slot enemyTarget (e.g. always 1) on every action — emitting an EnemyTargetAction
        # on a single Raid Boss bar opens FGO's "Buff & Debuff" detail modal instead of targeting!
        attack_count = sum(1 for a in share.actions if a.type == "attack")
        distinct_enemy_targets = {
            a.options.enemyTarget for a in share.actions if a.options.enemyTarget is not None
        }
        is_single_wave_constant_target = (
            len(distinct_enemy_targets) == 1
            and (
                (quest_info is not None and quest_info.waves == 1)
                or attack_count <= 1
            )
        )

        def _expected_wave_for_turn(cur_turn: int) -> int:
            if quest_info and quest_info.waves:
                return min(max(1, cur_turn), quest_info.waves)
            if stage_enemy_counts:
                return min(max(1, cur_turn), len(stage_enemy_counts))
            return max(1, cur_turn)

        def _is_single_enemy_wave(cur_turn: int) -> bool:
            if not stage_enemy_counts:
                return is_single_wave_constant_target
            w_idx = min(max(0, _expected_wave_for_turn(cur_turn) - 1), len(stage_enemy_counts) - 1)
            return stage_enemy_counts[w_idx] <= 1

        def _default_enemy_target_for_turn(cur_turn: int) -> int:
            if not stage_default_enemy_targets:
                return 0
            w_idx = min(
                max(0, _expected_wave_for_turn(cur_turn) - 1),
                len(stage_default_enemy_targets) - 1,
            )
            return stage_default_enemy_targets[w_idx]

        current_enemy_target: int = _default_enemy_target_for_turn(turn_index)

        def _maybe_switch_enemy_target(target: int | None) -> None:
            nonlocal current_enemy_target
            if target is None or _is_single_enemy_wave(turn_index):
                return
            if target != current_enemy_target:
                current_enemy_target = target
                current_actions.append(EnemyTargetAction(enemy_index=current_enemy_target))

        # Track live slot mapping across order-change swaps
        live_slots: list[LaplaceServant | None] = list(slot_svts)
        swap_records = share.delegate.get("replaceMemberIndexes", [])
        swap_index = 0

        def apply_swap(swap: OrderChangeAction, record: LaplaceAction) -> None:
            nonlocal swap_index
            if swap_records:
                if not isinstance(swap_records, list) or swap_index >= len(swap_records):
                    raise ValueError("换人记录不完整，无法确定后续技能归属。")
                pair = swap_records[swap_index]
                if (
                    not isinstance(pair, list) or len(pair) != 2
                    or not all(type(i) is int and 0 <= i <= 2 for i in pair)
                ):
                    raise ValueError("换人记录中的前排或后排位置无效。")
                front, back = pair[0], pair[1] + 3
                if (
                    record.options.onFieldSvt is not None and swap.front_slot != front
                    or record.options.subSvt is not None and swap.back_slot != back
                ):
                    raise ValueError("换人记录与技能位置冲突，无法确定后续技能归属。")
                swap.front_slot, swap.back_slot = front, back
                swap_index += 1
            front, back = swap.front_slot, swap.back_slot
            live_slots[front], live_slots[back] = live_slots[back], live_slots[front]

        def snapshot_frontline_ids() -> list[int | None]:
            return [s.svtId if s is not None else None for s in live_slots[:3]]

        turn_start_frontline = snapshot_frontline_ids()

        for action in share.actions:
            if action.type == "attack":
                # Check if enemy target changed right before attack
                _maybe_switch_enemy_target(action.options.enemyTarget)

                card_plan, card_notes = self._compile_card_plan(
                    action.attacks,
                    live_slots[:3],
                )
                current_notes.extend(card_notes)

                expected_wave = _expected_wave_for_turn(turn_index)

                turns.append(
                    TurnPlan(
                        turn_index=turn_index,
                        expected_wave=expected_wave,
                        active_frontline_svt_ids=turn_start_frontline,
                        actions=current_actions,
                        cards=card_plan,
                        notes=current_notes,
                    )
                )
                prev_wave = expected_wave
                turn_index += 1
                next_wave = _expected_wave_for_turn(turn_index)
                if next_wave != prev_wave:
                    # FGO resets the focused enemy target whenever a new wave starts
                    current_enemy_target = _default_enemy_target_for_turn(turn_index)
                current_actions = []
                current_notes = []
                turn_start_frontline = snapshot_frontline_ids()
                continue

            # Enemy target change prior to a skill
            _maybe_switch_enemy_target(action.options.enemyTarget)

            if action.type == "skill":
                compiled_action = self._compile_skill_action(
                    action=action,
                    live_slots=live_slots,
                    mc_id=mc_plan.mc_id if mc_plan else None,
                    metadata=metadata,
                )
                if isinstance(compiled_action, OrderChangeAction):
                    apply_swap(compiled_action, action)
                current_actions.append(compiled_action)
            elif action.type in ("orderChange", "order_change", "swap"):
                front_slot = action.options.onFieldSvt if action.options.onFieldSvt is not None else 0
                back_slot = action.options.subSvt if action.options.subSvt is not None else 3
                if back_slot < 3:
                    back_slot += 3
                swap = OrderChangeAction(
                    master_skill_index=action.skill if action.skill is not None else 2,
                    front_slot=front_slot,
                    back_slot=back_slot,
                )
                apply_swap(swap, action)
                current_actions.append(swap)
            else:
                warnings.append(f"Unsupported Laplace action type '{action.type}' skipped.")

        # Handle trailing skills if the replay ended without a final attack
        if current_actions:
            turns.append(
                TurnPlan(
                    turn_index=turn_index,
                    expected_wave=turn_index,
                    active_frontline_svt_ids=turn_start_frontline,
                    actions=current_actions,
                    cards=CardSelectionPlan(fallback_mode="max_damage"),
                    notes=current_notes + ["Trailing actions without attack record"],
                )
            )

        # Derive readable default plan name
        resolved_name = plan_name or share.team.name or self._default_plan_name(team_members, quest_info)

        has_any_crit = share.isCritTeam or any(t.cards.is_crit_turn for t in turns)

        unresolved = _bind_choices(turns, share.delegate, warnings)
        if swap_records and (not isinstance(swap_records, list) or swap_index != len(swap_records)):
            unresolved = True
            warnings.append("无法定位换人动作，请更新御主礼装数据后重新导入。")

        plan = BattlePlan(
            name=resolved_name,
            server=server,
            source_url=source_url,
            quest=quest_info,
            mystic_code=mc_plan,
            team=team_members,
            turns=turns,
            extra_turn_fallback="max_crit_damage" if has_any_crit else "max_damage",
            is_crit_team=has_any_crit,
            warnings=warnings,
            unresolved_special_choices=unresolved,
        )
        plan = recompute_assist_and_team_check(plan, inferred_from_share=True)
        plan, _swapped = normalize_grand_duel_support_slot(plan)
        return plan

    @staticmethod
    def _is_grand_duel_quest(quest: QuestInfo | None) -> bool:
        if quest is None:
            return False
        haystack = " ".join(
            part for part in (quest.war_name, quest.name, quest.name_cn) if part
        )
        return any(tok in haystack for tok in ("冠位", "グランド", "Grand Duel"))

    def _build_team_member(
        self,
        slot: int,
        svt: LaplaceServant,
        metadata: SkillMetadataProvider | None,
        *,
        is_grand_quest: bool = False,
    ) -> TeamMember:
        svt_hint = metadata.get_servant_display(svt.svtId) if metadata else None
        ce_id = svt.resolved_ce_id
        ce_hint = metadata.get_equip_display(ce_id) if (metadata and ce_id) else None
        bond_ce_id = svt.resolved_bond_ce_id
        bond_ce_hint = (
            metadata.get_equip_display(bond_ce_id) if (metadata and bond_ce_id) else None
        )
        reward_ce_id = svt.resolved_reward_ce_id
        reward_ce_hint = (
            metadata.get_equip_display(reward_ce_id) if (metadata and reward_ce_id) else None
        )
        is_support = (svt.supportType or "none").lower() != "none"
        has_grand_loadout = bool(
            bond_ce_id is not None
            or reward_ce_id is not None
            or (
                isinstance(svt.classBoardData, dict)
                and bool(svt.classBoardData.get("grandClassBoardSquares"))
            )
        )
        # Chaldea exports grandSvt=True even on ordinary 90++ quests where Grand frame/3-CE is inactive.
        # Only activate Grand checks when the quest is a Grand Duel or Grand loadout (equip2/3/score) is present.
        effective_grand = bool(svt.grandSvt and (is_grand_quest or has_grand_loadout))

        return TeamMember(
            slot=slot,
            svt_id=svt.svtId,
            name=svt_hint.name if svt_hint else None,
            name_cn=svt_hint.name_cn if svt_hint else None,
            class_name=svt_hint.class_name if svt_hint else None,
            limit_count=svt.limitCount,
            lv=svt.lv,
            td_lv=svt.tdLv,
            skill_ids=list(svt.skillIds),
            skill_lvs=list(svt.skillLvs),
            append_lvs=list(svt.appendLvs),
            command_code_ids=list(svt.commandCodeIds) if svt.commandCodeIds is not None else None,
            disabled_extra_skills=deepcopy(svt.disabledExtraSkills),
            allowed_extra_skills=deepcopy(svt.allowedExtraSkills),
            custom_passives=deepcopy(svt.customPassives),
            custom_passive_lvs=deepcopy(svt.customPassiveLvs),
            ce_id=ce_id,
            ce_name=ce_hint.name if ce_hint else None,
            ce_name_cn=ce_hint.name_cn if ce_hint else None,
            ce_limit_break=svt.resolved_ce_limit_break,
            is_grand=effective_grand,
            bond_ce_id=bond_ce_id,
            bond_ce_name=bond_ce_hint.name if bond_ce_hint else None,
            bond_ce_name_cn=bond_ce_hint.name_cn if bond_ce_hint else None,
            bond_ce_asset=bond_ce_hint.icon_or_face if bond_ce_hint else None,
            grand_bond_np50=bool(effective_grand and svt.resolved_grand_bond_np50),
            class_board_data=deepcopy(svt.classBoardData),
            reward_ce_id=reward_ce_id,
            reward_ce_name=reward_ce_hint.name if reward_ce_hint else None,
            reward_ce_name_cn=reward_ce_hint.name_cn if reward_ce_hint else None,
            reward_ce_limit_break=svt.resolved_reward_ce_limit_break,
            reward_ce_asset=reward_ce_hint.icon_or_face if reward_ce_hint else None,
            is_support=is_support,
            support_type=svt.supportType,
            face_asset=svt_hint.icon_or_face if svt_hint else None,
            ce_asset=ce_hint.icon_or_face if ce_hint else None,
        )

    def _compile_skill_action(
        self,
        *,
        action: LaplaceAction,
        live_slots: list[LaplaceServant | None],
        mc_id: int | None,
        metadata: SkillMetadataProvider | None,
    ) -> SkillAction | OrderChangeAction:
        skill_idx = action.skill if action.skill is not None else 0

        # Master skill (no `svt` field)
        if action.svt is None:
            hint = metadata.get_mc_skill_hint(mc_id, skill_idx) if (metadata and mc_id) else None
            if hint and hint.is_order_change:
                front_slot = (
                    action.options.onFieldSvt
                    if action.options.onFieldSvt is not None
                    else (action.options.playerTarget or 0)
                )
                back_slot = action.options.subSvt if action.options.subSvt is not None else 3
                if back_slot < 3:
                    back_slot += 3
                return OrderChangeAction(
                    master_skill_index=skill_idx,
                    front_slot=front_slot,
                    back_slot=back_slot,
                    skill_name=hint.name,
                    skill_icon=hint.icon,
                )

            needs_target = hint.needs_ally_target if (hint and hint.resolved) else (
                action.options.playerTarget is not None
            )
            return SkillAction(
                source="master",
                skill_index=skill_idx,
                skill_id=hint.skill_id if hint else None,
                skill_name=hint.name if hint else None,
                skill_icon=hint.icon if hint else None,
                needs_ally_target=needs_target,
                ally_target=action.options.playerTarget if needs_target else None,
                target_inferred=bool(hint and hint.resolved),
            )

        # Servant skill
        slot = action.svt
        svt = live_slots[slot] if 0 <= slot < len(live_slots) else None
        svt_id = svt.svtId if svt else None
        skill_id = (
            svt.skillIds[skill_idx]
            if (svt and 0 <= skill_idx < len(svt.skillIds))
            else None
        )

        hint = (
            metadata.get_servant_skill_hint(svt_id, skill_idx, skill_id)
            if (metadata and svt_id is not None)
            else None
        )

        special_kind = None
        options: list[str] = []
        actual_id = skill_id or (hint.skill_id if hint else None)
        cfg = self._special_skills.get(svt_id, {}).get(skill_idx) if svt_id else None
        if hint and hint.select_add_levels and svt and hint.skill_id in (None, actual_id):
            special_kind = "select_add"
            levels = hint.select_add_levels
            lv = svt.skillLvs[skill_idx] if 0 <= skill_idx < len(svt.skillLvs) else 10
            if len(levels) == 1:
                options = levels[0]
            elif 1 <= lv <= len(levels):
                options = levels[lv - 1]
        elif cfg and cfg.get("kind") and (not cfg.get("skill_id") or cfg["skill_id"] == actual_id):
            special_kind = cfg["kind"]
            options = cfg["options"]

        needs_target = bool(
            (hint and hint.resolved and hint.needs_ally_target)
            or (cfg and cfg.get("needs_ally_target"))
        )
        ally_target = action.options.playerTarget if needs_target else None

        return SkillAction(
            source="servant",
            slot=slot,
            svt_id=svt_id,
            skill_index=skill_idx,
            skill_id=actual_id,
            skill_name=hint.name if hint else None,
            skill_icon=hint.icon if hint else None,
            needs_ally_target=needs_target,
            ally_target=ally_target,
            special_kind=special_kind,
            special_options=options,
            target_inferred=bool(hint and hint.resolved),
        )

    def _compile_card_plan(
        self,
        attacks: list[LaplaceAttackCard],
        frontline: list[LaplaceServant | None],
    ) -> tuple[CardSelectionPlan, list[str]]:
        rules: list[CardSlotRule] = []
        notes: list[str] = []

        turn_attacks = attacks[:3]
        np_count = sum(1 for a in turn_attacks if a.isTD)
        crit_count = sum(1 for a in turn_attacks if (not a.isTD and a.critical))
        is_crit_turn = crit_count > 0
        first_np_pos = next((i for i, a in enumerate(turn_attacks) if a.isTD), None)

        svt_counts: dict[int, int] = {}
        for a in turn_attacks:
            svt_counts[a.svt] = svt_counts.get(a.svt, 0) + 1
        is_same_color_chain = len(turn_attacks) == 3 and len({a.cardType for a in turn_attacks}) == 1

        for pos_idx, atk in enumerate(turn_attacks):
            color: CardColor = CARD_TYPE_TO_COLOR.get(atk.cardType, "B")
            svt = frontline[atk.svt] if 0 <= atk.svt < len(frontline) else None
            svt_id = svt.svtId if svt else None

            if atk.isTD:
                rules.append(
                    CardSlotRule(
                        kind="np",
                        servant_slot=atk.svt,
                        svt_id=svt_id,
                        preferred_color=color,
                        prefer_crit=False,
                        required=True,
                        priority_cards=[f"{atk.svt}NP"],
                    )
                )
            else:
                # Command card is strictly intentional/required if:
                # - marked critical in simulation, OR
                # - placed before an NP (e.g. pre-NP Arts/Buster card), OR
                # - pure command-card turn (no NP), OR
                # - same-servant multi-card combo (Brave Chain / 2x same-servant cards), OR
                # - intentional 3-card Color Chain (BBB / AAA / QQQ)
                is_required = bool(
                    atk.critical
                    or first_np_pos is None
                    or pos_idx < first_np_pos
                    or svt_counts.get(atk.svt, 0) >= 2
                    or is_same_color_chain
                )
                priority = self._build_card_priority(atk.svt, color, atk.critical)
                rules.append(
                    CardSlotRule(
                        kind="command",
                        servant_slot=atk.svt,
                        svt_id=svt_id,
                        preferred_color=color,
                        prefer_crit=atk.critical,
                        min_crit_rate=60 if atk.critical else 0,
                        required=is_required,
                        priority_cards=priority,
                    )
                )

        required_cmd_count = sum(1 for r in rules if r.kind == "command" and r.required)
        has_intentional_chain = any(c >= 2 for c in svt_counts.values()) or is_same_color_chain

        # Choose sensible fallback strategy
        fallback_mode: FallbackCardMode
        avoid_chain = False
        if is_crit_turn:
            fallback_mode = "max_crit_damage"
            notes.append(f"暴击输出回合（模拟记录含 {crit_count} 张暴击指令卡），优先匹配同从者同色高暴击卡")
        elif (
            np_count == 1
            and first_np_pos == 0
            and crit_count == 0
            and required_cmd_count == 0
            and not has_intentional_chain
        ):
            fallback_mode = "avoid_chain"
            avoid_chain = True
            notes.append("单宝具速刷回合，其余指令卡默认防同从者连携以节省动画时间")
        elif required_cmd_count > 0:
            fallback_mode = "max_damage"
            notes.append(
                f"含 {required_cmd_count} 张指定指令卡（不启用防连携），未发到目标卡时按「缺卡策略」处理"
            )
        else:
            fallback_mode = "max_damage"

        return (
            CardSelectionPlan(
                slots=rules,
                fallback_mode=fallback_mode,
                avoid_same_servant_chain=avoid_chain,
                is_crit_turn=is_crit_turn,
                color_first=not is_crit_turn,
            ),
            notes,
        )

    @staticmethod
    def _build_card_priority(target_slot: int, color: CardColor, prefer_crit: bool) -> list[str]:
        """Build ordered fallback tokens like ['0B', '0A', '0Q', '1B', '2B', ...]."""
        other_colors: list[CardColor] = [c for c in ("B", "A", "Q") if c != color]
        other_slots = [s for s in (0, 1, 2) if s != target_slot]

        tokens: list[str] = [f"{target_slot}{color}"]
        # Same servant, other colors first (keeps brave chain / buffed attacker priority)
        for c in other_colors:
            tokens.append(f"{target_slot}{c}")
        # Other servants, same color next (keeps color chain / Buster first bonus)
        for s in other_slots:
            tokens.append(f"{s}{color}")
        # Remaining cards
        for c in other_colors:
            for s in other_slots:
                tokens.append(f"{s}{c}")
        return tokens

    @staticmethod
    def _default_plan_name(
        team_members: list[TeamMember],
        quest: QuestInfo | None,
    ) -> str:
        front_names = [
            m.name_cn or m.name or str(m.svt_id)
            for m in team_members
            if m.slot < 3
        ]
        team_str = " / ".join(front_names) if front_names else "FGO Team"
        if quest and (quest.name_cn or quest.name):
            return f"{quest.name_cn or quest.name} ({team_str})"
        return team_str


def is_grand_duel_plan(plan: BattlePlan) -> bool:
    """Return True if `plan` targets an FGO Grand Duel (冠位戴冠戦) where SUPPORT is locked to slot 0."""
    if LaplaceCompiler._is_grand_duel_quest(plan.quest):
        return True
    return any(m.is_grand for m in plan.team)


def swap_plan_frontline_slots(plan: BattlePlan, slot_a: int, slot_b: int) -> BattlePlan:
    """Atomically swap two frontline slots (`0..2`) across team, assist, auto_team, and all turns."""
    if slot_a == slot_b or not (0 <= slot_a < 3 and 0 <= slot_b < 3):
        return plan

    swap = {slot_a: slot_b, slot_b: slot_a}

    def _remap_opt(val: int | None) -> int | None:
        return swap.get(val, val) if val is not None else None

    def _remap_list(vals: list[int]) -> list[int]:
        return sorted({swap.get(s, s) for s in vals})

    def _remap_priority_token(tok: str) -> str:
        if len(tok) >= 2 and tok[0].isdigit():
            d = int(tok[0])
            if d in swap:
                return f"{swap[d]}{tok[1:]}"
        return tok

    for m in plan.team:
        if m.slot in swap:
            m.slot = swap[m.slot]
    plan.team.sort(key=lambda m: m.slot)

    plan.assist.slot = _remap_opt(plan.assist.slot)
    plan.auto_team.bond_ce_slots = _remap_list(plan.auto_team.bond_ce_slots)
    plan.auto_team.bond_grand_reward_slots = _remap_list(plan.auto_team.bond_grand_reward_slots)
    plan.auto_team.bond_full_slots = _remap_list(plan.auto_team.bond_full_slots)
    plan.auto_team.bond_atk_priority_slots = _remap_list(plan.auto_team.bond_atk_priority_slots)

    for turn in plan.turns:
        if len(turn.active_frontline_svt_ids) >= 3:
            turn.active_frontline_svt_ids[slot_a], turn.active_frontline_svt_ids[slot_b] = (
                turn.active_frontline_svt_ids[slot_b],
                turn.active_frontline_svt_ids[slot_a],
            )
        for action in turn.actions:
            if isinstance(action, SkillAction):
                if action.source == "servant":
                    action.slot = _remap_opt(action.slot)
                action.ally_target = _remap_opt(action.ally_target)
            elif isinstance(action, OrderChangeAction):
                action.front_slot = swap.get(action.front_slot, action.front_slot)
        for rule in turn.cards.slots:
            rule.servant_slot = _remap_opt(rule.servant_slot)
            if rule.priority_cards:
                rule.priority_cards = [_remap_priority_token(t) for t in rule.priority_cards]

    return plan


def normalize_grand_duel_support_slot(plan: BattlePlan) -> tuple[BattlePlan, int | None]:
    """Align a Grand Duel plan's SUPPORT servant to Slot 0 (leftmost), remapping all actions/cards.

    In FGO Grand Duel (冠位戴冠戦), the in-game `+SUPPORT` slot is permanently fixed at Slot 0.
    Chaldea Laplace shares frequently place Support at Slot 1 or Slot 2; swapping `0 <-> sup_slot`
    preserves exact battle semantics across skills, ally targets, order changes, and card rules.

    Returns `(plan, swapped_from_slot)` where `swapped_from_slot` is the former frontline slot
    swapped with Slot 0 (1 or 2), or `None` if no swap occurred.
    """
    if not is_grand_duel_plan(plan):
        return plan, None

    support_member = next((m for m in plan.team if m.is_support), None)
    sup_slot = support_member.slot if support_member is not None else plan.assist.slot
    if sup_slot is None or sup_slot == 0:
        return plan, None

    if sup_slot in (1, 2):
        sup_name = (
            (support_member.name_cn or support_member.name or f"#{support_member.svt_id}")
            if support_member is not None
            else "助战"
        )
        swap_plan_frontline_slots(plan, 0, sup_slot)
        note = (
            f"冠位戴冠战助战栏固定在 1 号位（最左侧），已自动将原 {sup_slot + 1} 号位助战「{sup_name}」"
            "与 1 号位对调，并同步更新全部技能、目标、换人与选卡槽位。"
        )
        if note not in plan.warnings:
            plan.warnings.insert(0, note)
        return plan, sup_slot

    back_note = (
        f"冠位戴冠战助战栏固定在 1 号位（最左侧），但原剧本将助战排在后排 {sup_slot + 1} 号位，"
        "请确认编队位置后再执行。"
    )
    if back_note not in plan.warnings:
        plan.warnings.insert(0, back_note)
    return plan, None


def recompute_assist_and_team_check(
    plan: BattlePlan,
    *,
    mode_override: str | None = None,
    inferred_from_share: bool = False,
    preserve_policies: bool = False,
) -> BattlePlan:
    """Analyze actual script usage of Mystic Code and Support Servant across all turns.

    - Detects whether any Master skill / Order Change is cast (`script_uses_master_skill`).
    - Tracks frontline/backline swaps to identify which skills, NP, and cards of the
      designated support servant are actually used in the script.
    - Sets `assist.min_skill_lvs[i] = 10` for every support skill used in the script,
      and `0` (ignored) for skills never cast.
    - Configures smart default `assist.mode` and `check_td_lv` / `min_td_lv`.
    """
    support_member = next((m for m in plan.team if m.is_support), None)
    support_slot = support_member.slot if support_member is not None else None

    live_origin_slots: list[int] = [0, 1, 2, 3, 4, 5]
    uses_master = False
    used_support_skills: set[int] = set()
    uses_support_np = False
    uses_support_cards = False

    for turn in plan.turns:
        for action in turn.actions:
            if isinstance(action, OrderChangeAction):
                uses_master = True
                f_slot, b_slot = action.front_slot, action.back_slot
                live_origin_slots[f_slot], live_origin_slots[b_slot] = (
                    live_origin_slots[b_slot],
                    live_origin_slots[f_slot],
                )
            elif isinstance(action, SkillAction):
                if action.source == "master":
                    uses_master = True
                elif (
                    action.source == "servant"
                    and action.slot is not None
                    and support_slot is not None
                    and 0 <= action.slot < 6
                    and live_origin_slots[action.slot] == support_slot
                ):
                    used_support_skills.add(action.skill_index)

        if support_slot is not None:
            for rule in turn.cards.slots:
                if rule.servant_slot is None or not (0 <= rule.servant_slot < 6):
                    continue
                if live_origin_slots[rule.servant_slot] != support_slot:
                    continue
                if rule.kind == "np":
                    uses_support_np = True
                elif rule.kind == "command" and (rule.prefer_crit or rule.required):
                    uses_support_cards = True

    uses_support_skill = len(used_support_skills) > 0
    check_full_board = preserve_policies and plan.assist.check_full_class_board
    prev_check = plan.team_check
    plan.team_check = TeamCheckConfig(
        check_own_servants=prev_check.check_own_servants if preserve_policies else "auto",
        check_mystic_code=prev_check.check_mystic_code if preserve_policies else "auto",
        check_support_servant=prev_check.check_support_servant if preserve_policies else "auto",
        script_uses_master_skill=uses_master,
        script_uses_support_skill=uses_support_skill,
        script_uses_support_np=uses_support_np,
        script_uses_support_cards=uses_support_cards,
    )

    plan.warnings = [w for w in plan.warnings if "未标记助战槽位" not in w]

    occupied_count = sum(1 for m in plan.team if 0 <= m.slot < 6)
    inferred_support_policy = (
        "keep" if (support_member is not None or occupied_count >= 6) else "self_replace"
    )
    if inferred_from_share:
        # Fresh import refreshes per-plan auto-team config from the Chaldea share
        plan.auto_team = AutoTeamConfig(
            support_policy=inferred_support_policy,
            sync_ce=True,
            respect_member_ce_toggle=True,
            require_mlb_ce=True,
            sync_mystic_code=plan.mystic_code is not None,
            keep_empty_slot_servants=True,
        )
    else:
        # Preserve the plan's saved CE/MC preferences; only keep support_policy aligned with slot toggle
        plan.auto_team = plan.auto_team.model_copy(
            update={"support_policy": inferred_support_policy}
        )

    if support_member is None:
        if inferred_from_share:
            plan.warnings.append(
                "Chaldea 分享记录中未标记助战槽位（supportType 均为 none），可在编队卡片点击“设助战”自动生成助战筛选规则。"
            )
        plan.assist = AssistFilter(
            mode="any",
            check_full_class_board=check_full_board,
            min_skill_lvs=[0, 0, 0],
            used_skill_indices=[],
            check_td_lv=False,
            min_td_lv=1,
            inferred_from_share=False,
        )
        return plan

    used_in_battle = uses_support_skill or uses_support_np or uses_support_cards
    has_any_ce = bool(
        support_member.ce_id is not None
        or (
            support_member.is_grand
            and (
                support_member.bond_ce_id is not None
                or support_member.reward_ce_id is not None
            )
        )
    )
    if mode_override in ("servant_ce", "ce_only", "servant_only", "any"):
        mode = mode_override
    elif not used_in_battle and has_any_ce:
        # Support servant's skills/NP/cards are never used -> default to CE-only matching
        mode = "ce_only"
    elif has_any_ce:
        mode = "servant_ce"
    else:
        mode = "servant_only"

    # Used skills default to Lv.10; unused skills default to 0 (ignored)
    min_skill_lvs = [10 if idx in used_support_skills else 0 for idx in range(3)]
    check_td_lv = uses_support_np and support_member.td_lv > 1
    min_td_lv = max(1, min(5, support_member.td_lv)) if check_td_lv else 1

    # Slot swaps remap assist.slot together with the member, including duplicate servants.
    same_support = (
        not inferred_from_share
        and plan.assist.slot == support_member.slot
        and plan.assist.svt_id == support_member.svt_id
    )
    plan.assist = AssistFilter(
        mode=mode,  # type: ignore[arg-type]
        slot=support_member.slot,
        svt_id=support_member.svt_id,
        svt_name=support_member.name_cn or support_member.name,
        class_name=support_member.class_name,
        ce_id=support_member.ce_id,
        ce_name=support_member.ce_name_cn or support_member.ce_name,
        check_ce=support_member.ce_id is not None and mode in ("servant_ce", "ce_only"),
        require_full_ce=support_member.ce_limit_break,
        require_grand=bool(support_member.is_grand),
        check_full_class_board=check_full_board,
        bond_ce_id=support_member.bond_ce_id,
        bond_ce_name=support_member.bond_ce_name_cn or support_member.bond_ce_name,
        check_bond_ce=bool(
            support_member.is_grand
            and support_member.bond_ce_id is not None
            and mode in ("servant_ce", "ce_only")
        ),
        require_bond_np50=bool(support_member.is_grand and support_member.grand_bond_np50),
        reward_ce_id=support_member.reward_ce_id,
        reward_ce_name=support_member.reward_ce_name_cn or support_member.reward_ce_name,
        check_reward_ce=bool(
            support_member.is_grand
            and support_member.reward_ce_id is not None
            and mode in ("servant_ce", "ce_only")
        ),
        min_skill_lvs=min_skill_lvs,
        used_skill_indices=sorted(used_support_skills),
        min_append_lvs=list(support_member.append_lvs),
        check_append_lvs=same_support and plan.assist.check_append_lvs,
        append_lvs_override=plan.assist.append_lvs_override if same_support else None,
        check_td_lv=check_td_lv,
        min_td_lv=min_td_lv,
        only_friend=(
            support_member.support_type.lower() == "friend"
            if inferred_from_share
            else plan.assist.only_friend
        ),
        inferred_from_share=inferred_from_share,
    )
    return plan
