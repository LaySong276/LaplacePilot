"""Resilient 3-card picker combining Laplace compiled rules with FGO damage-formula fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Literal

from backend.core.laplace.models import CardSelectionPlan, CardSlotRule, FallbackCardMode
from backend.core.vision.recognizer import CommandCardInfo

# Real FGO position & card-type multipliers
PLACE_FACTOR: dict[str, tuple[float, float, float]] = {
    "B": (1.5, 1.8, 2.1),
    "A": (1.0, 1.2, 1.4),
    "Q": (0.8, 0.96, 1.12),
}
AFFINITY_FACTOR: dict[str, float] = {
    "weak": 2.0,
    "normal": 1.0,
    "resist": 0.5,
}
COLOR_CN: dict[str, str] = {
    "B": "红卡(B)",
    "A": "蓝卡(A)",
    "Q": "绿卡(Q)",
}


@dataclass(frozen=True, slots=True)
class CardPickOption:
    kind: Literal["np", "command"]
    index: int  # 0..2 for NP slot; 0..4 for command card slot


@dataclass(slots=True)
class CardPickResult:
    """Rich card-picking result reporting whether all required script cards were dealt."""

    picks: list[CardPickOption]
    matched_required: bool = True
    missing_rules: list[str] = field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: str | None = None
    dealt_summary: str = ""


class CardPicker:
    """Selects 3 cards given a turn's `CardSelectionPlan`, recognized 5 cards, and NP gauges."""

    def pick_cards(
        self,
        plan: CardSelectionPlan,
        cards: list[CommandCardInfo],
        np_gauges: list[int | None] | None = None,
        *,
        fallback_override: FallbackCardMode | None = None,
    ) -> list[CardPickOption]:
        return self.evaluate_and_pick(
            plan,
            cards,
            np_gauges,
            fallback_override=fallback_override,
        ).picks

    def evaluate_and_pick(
        self,
        plan: CardSelectionPlan,
        cards: list[CommandCardInfo],
        np_gauges: list[int | None] | None = None,
        *,
        fallback_override: FallbackCardMode | None = None,
    ) -> CardPickResult:
        """Evaluate required card availability and pick either exact cards or max-damage fallback."""
        mode: FallbackCardMode = fallback_override or plan.fallback_mode
        dealt_summary = self._format_dealt_summary(cards)

        valid_cards = [c for c in cards if not c.sealed]
        if len(valid_cards) < 3:
            valid_cards = list(cards)
        if not valid_cards:
            return CardPickResult(
                picks=[CardPickOption("command", i) for i in (0, 1, 2)],
                matched_required=False,
                missing_rules=["未识别到任何可用指令卡"],
                used_fallback=True,
                fallback_reason="未识别到任何可用指令卡",
                dealt_summary=dealt_summary,
            )

        # 1. Resolve usable planned NP slots & check if any required NP is not ready
        fixed_nps: dict[int, CardPickOption] = {}
        used_np_slots: set[int] = set()
        missing_rules: list[str] = []

        for pos_idx, rule in enumerate(plan.slots[:3]):
            if rule.kind == "np" and rule.servant_slot is not None:
                slot = rule.servant_slot
                if slot in used_np_slots:
                    continue
                if self._is_np_ready(slot, np_gauges):
                    fixed_nps[pos_idx] = CardPickOption("np", slot)
                    used_np_slots.add(slot)
                elif rule.required:
                    gauge = (
                        np_gauges[slot]
                        if (np_gauges is not None and 0 <= slot < len(np_gauges))
                        else None
                    )
                    missing_rules.append(
                        f"第{pos_idx + 1}张需要 {slot + 1}号位宝具，但当前 NP 仅 {gauge if gauge is not None else '?'}%"
                    )

        open_positions = [p for p in range(3) if p not in fixed_nps]
        need_cmd_count = len(open_positions)
        if need_cmd_count == 0:
            return CardPickResult(
                picks=[fixed_nps[0], fixed_nps[1], fixed_nps[2]],
                matched_required=len(missing_rules) == 0,
                missing_rules=missing_rules,
                used_fallback=len(missing_rules) > 0,
                fallback_reason="；".join(missing_rules) if missing_rules else None,
                dealt_summary=dealt_summary,
            )

        cmd_pool = valid_cards[:5]
        if len(cmd_pool) < need_cmd_count:
            cmd_pool = [CommandCardInfo(index=i) for i in range(5)]

        # 2. Identify required command slots among open positions
        required_cmd_positions = [
            p
            for p in open_positions
            if p < len(plan.slots)
            and plan.slots[p].kind == "command"
            and plan.slots[p].required
        ]

        # 3. Search all permutations: track both (a) best permutation satisfying ALL required slots
        #    and (b) best damage-maximizing fallback permutation (in case required cards weren't dealt)
        best_exact_combo: list[CardPickOption] | None = None
        best_exact_score = float("-inf")

        best_fallback_combo: list[CardPickOption] | None = None
        best_fallback_score = float("-inf")
        best_general_combo: list[CardPickOption] | None = None
        best_general_score = float("-inf")

        fallback_damage_mode: FallbackCardMode = (
            "max_crit_damage" if (plan.is_crit_turn or mode == "max_crit_damage") else "max_damage"
        )

        for perm in permutations(cmd_pool, need_cmd_count):
            triplet: list[CardPickOption] = [CardPickOption("command", 0)] * 3
            cmd_by_pos: dict[int, CommandCardInfo] = {}
            for p, np_opt in fixed_nps.items():
                triplet[p] = np_opt
            for p, card in zip(open_positions, perm, strict=True):
                triplet[p] = CardPickOption("command", card.index)
                cmd_by_pos[p] = card

            general_score = self._score_triplet(
                triplet=triplet,
                cmd_by_pos=cmd_by_pos,
                plan=plan,
                mode=mode,
            )
            if general_score > best_general_score:
                best_general_score = general_score
                best_general_combo = triplet

            # Check exact satisfaction of all required command rules simultaneously
            if (
                required_cmd_positions
                and all(
                    self._card_satisfies_rule(cmd_by_pos[p], plan.slots[p])
                    for p in required_cmd_positions
                )
                and general_score > best_exact_score
            ):
                best_exact_score = general_score
                best_exact_combo = triplet

            # Pure damage-maximizing fallback score (ignoring avoid_chain when required cards missed)
            dmg_score = self._score_max_damage_fallback(
                triplet=triplet,
                cmd_by_pos=cmd_by_pos,
                plan=plan,
                mode=fallback_damage_mode,
            )
            if dmg_score > best_fallback_score:
                best_fallback_score = dmg_score
                best_fallback_combo = triplet

        # 4. Determine if required command cards were missing
        if required_cmd_positions and best_exact_combo is None:
            missing_rules.extend(
                self._describe_missing_command_rules(
                    [plan.slots[p] for p in required_cmd_positions],
                    cmd_pool,
                )
            )

        matched_required = len(missing_rules) == 0
        if matched_required:
            chosen = best_exact_combo or best_general_combo
            assert chosen is not None
            return CardPickResult(
                picks=chosen,
                matched_required=True,
                missing_rules=[],
                used_fallback=False,
                fallback_reason=None,
                dealt_summary=dealt_summary,
            )

        chosen_fallback = best_fallback_combo or best_general_combo
        assert chosen_fallback is not None
        return CardPickResult(
            picks=chosen_fallback,
            matched_required=False,
            missing_rules=missing_rules,
            used_fallback=True,
            fallback_reason="；".join(missing_rules),
            dealt_summary=dealt_summary,
        )

    @staticmethod
    def _is_np_ready(slot: int, np_gauges: list[int | None] | None) -> bool:
        if np_gauges is None or not (0 <= slot < len(np_gauges)):
            return True
        val = np_gauges[slot]
        # If NP digit read failed (`None`), still attempt planned NP rather than dropping it
        return val is None or val >= 100

    @staticmethod
    def _card_satisfies_rule(card: CommandCardInfo, rule: CardSlotRule) -> bool:
        if card.sealed:
            return False
        if rule.servant_slot is not None and card.servant_slot != rule.servant_slot:
            return False
        if rule.preferred_color is not None and card.color != rule.preferred_color:
            return False
        return not (rule.prefer_crit and card.crit_rate < rule.min_crit_rate)

    @classmethod
    def _describe_missing_command_rules(
        cls,
        required_rules: list[CardSlotRule],
        dealt_cards: list[CommandCardInfo],
    ) -> list[str]:
        # Group identical requirements so e.g. 2x "3号位红卡(B)" reports count clearly
        counts: dict[tuple[int | None, str | None, bool, int], int] = {}
        for r in required_rules:
            key = (r.servant_slot, r.preferred_color, r.prefer_crit, r.min_crit_rate)
            counts[key] = counts.get(key, 0) + 1

        reasons: list[str] = []
        for (slot, color, prefer_crit, min_crit), need_cnt in counts.items():
            dummy = CardSlotRule(
                kind="command",
                servant_slot=slot,
                preferred_color=color,  # type: ignore[arg-type]
                prefer_crit=prefer_crit,
                min_crit_rate=min_crit,
                required=True,
            )
            have_cnt = sum(1 for c in dealt_cards if cls._card_satisfies_rule(c, dummy))
            if have_cnt < need_cnt:
                slot_txt = f"{slot + 1}号位" if slot is not None else "任意从者"
                color_txt = COLOR_CN.get(color, "") if color else "任意色卡"
                crit_txt = f"且暴击≥{min_crit}%" if prefer_crit else ""
                reasons.append(
                    f"需要 {need_cnt} 张 {slot_txt}{color_txt}{crit_txt}（当前仅发到 {have_cnt} 张）"
                )
        if not reasons:
            reasons.append("目标指令卡组合无法同时满足")
        return reasons

    @staticmethod
    def _format_dealt_summary(cards: list[CommandCardInfo]) -> str:
        if not cards:
            return "无"
        parts: list[str] = []
        for c in cards:
            s = f"S{c.servant_slot + 1}" if c.servant_slot is not None else "S?"
            col = c.color or "?"
            crit = f"({c.crit_rate}%)" if c.crit_rate > 0 else ""
            seal = "[封印]" if c.sealed else ""
            parts.append(f"#{c.index + 1}:{s}{col}{crit}{seal}")
        return " / ".join(parts)

    def _score_max_damage_fallback(
        self,
        *,
        triplet: list[CardPickOption],
        cmd_by_pos: dict[int, CommandCardInfo],
        plan: CardSelectionPlan,
        mode: FallbackCardMode,
    ) -> float:
        """Pure FGO damage-maximization scoring (Buster first, Mighty Chain, Buster Chain, Brave EX, Crit)."""
        colors: list[str | None] = []
        for pos_idx in range(3):
            opt = triplet[pos_idx]
            if opt.kind == "np":
                rule_c = plan.slots[pos_idx].preferred_color if pos_idx < len(plan.slots) else None
                colors.append(rule_c)
            else:
                colors.append(cmd_by_pos[pos_idx].color)

        is_mighty_chain = len({c for c in colors if c in ("B", "A", "Q")}) == 3
        is_buster_chain = colors == ["B", "B", "B"]
        first_buster_bonus = 0.5 if (colors[0] == "B" or is_mighty_chain) else 0.0
        mighty_crit_bonus = 0.20 if is_mighty_chain else 0.0

        score = 0.0
        for pos_idx, card in cmd_by_pos.items():
            c = card.color or "A"
            place_mult = PLACE_FACTOR.get(c, (1.0, 1.2, 1.4))[pos_idx]
            aff_mult = AFFINITY_FACTOR.get(card.affinity, 1.0)
            eff_crit = min(1.0, (card.crit_rate / 100.0) + mighty_crit_bonus)
            crit_mult = 1.0 + eff_crit
            buster_chain_flat = 0.2 if (is_buster_chain and c == "B") else 0.0

            if mode == "max_crit_damage":
                score += (place_mult + first_buster_bonus + buster_chain_flat) * aff_mult * (crit_mult**1.4) * 5.0
            else:
                score += (place_mult + first_buster_bonus + buster_chain_flat) * aff_mult * crit_mult * 5.0

            # Gentle tie-breaker towards planned attacker slot when damage is otherwise tied
            rule = plan.slots[pos_idx] if pos_idx < len(plan.slots) else None
            if rule is not None and rule.servant_slot is not None and card.servant_slot == rule.servant_slot:
                score += 1.2

        # Chain bonuses
        if is_buster_chain:
            score += 6.0
        elif is_mighty_chain:
            score += 3.5

        owners_all = [
            (triplet[p].index if triplet[p].kind == "np" else cmd_by_pos[p].servant_slot)
            for p in range(3)
        ]
        if owners_all[0] is not None and owners_all[0] == owners_all[1] == owners_all[2]:
            # Same-color Brave EX = 3.5x; mixed Brave EX = 2.0x
            same_color = colors[0] is not None and colors[0] == colors[1] == colors[2]
            score += 8.5 if same_color else 5.5

        return score

    def _score_triplet(
        self,
        *,
        triplet: list[CardPickOption],
        cmd_by_pos: dict[int, CommandCardInfo],
        plan: CardSelectionPlan,
        mode: FallbackCardMode,
    ) -> float:
        score = 0.0

        # 1. Rule alignment score from compiled Laplace CardSlotRules
        for pos_idx, card in cmd_by_pos.items():
            rule: CardSlotRule | None = (
                plan.slots[pos_idx] if pos_idx < len(plan.slots) else None
            )
            if rule is not None and rule.kind == "command":
                score += self._score_rule_match(card, rule)

        # 2. Same-servant chain avoidance (breakpoint) for fast farming / overkill switching
        if plan.avoid_same_servant_chain or mode == "avoid_chain":
            owners: list[int | None] = []
            for pos_idx in range(3):
                opt = triplet[pos_idx]
                if opt.kind == "np":
                    owners.append(opt.index)
                else:
                    owners.append(cmd_by_pos[pos_idx].servant_slot)
            if owners[0] is not None and owners[0] == owners[1]:
                score -= 25.0
            if owners[1] is not None and owners[1] == owners[2]:
                score -= 25.0
            if owners[0] is not None and owners[0] == owners[1] == owners[2]:
                score -= 40.0

        # 3. FGO Damage / NP Gain / Crit formula score
        colors: list[str | None] = []
        for pos_idx in range(3):
            opt = triplet[pos_idx]
            if opt.kind == "np":
                rule_c = plan.slots[pos_idx].preferred_color if pos_idx < len(plan.slots) else None
                colors.append(rule_c)
            else:
                colors.append(cmd_by_pos[pos_idx].color)

        is_mighty_chain = len({c for c in colors if c in ("B", "A", "Q")}) == 3
        first_buster_bonus = 0.5 if (colors[0] == "B" or is_mighty_chain) else 0.0
        for pos_idx, card in cmd_by_pos.items():
            c = card.color or "A"
            place_mult = PLACE_FACTOR.get(c, (1.0, 1.2, 1.4))[pos_idx]
            aff_mult = AFFINITY_FACTOR.get(card.affinity, 1.0)
            crit_mult = 1.0 + (card.crit_rate / 100.0)

            if mode == "max_crit_damage":
                score += (place_mult + first_buster_bonus) * aff_mult * (crit_mult**1.5) * 4.0
            elif mode == "np_gain":
                np_weight = 2.2 if c == "A" else (1.4 if c == "Q" else 0.4)
                score += np_weight * (1.0 + 0.35 * pos_idx) * 3.0
            else:
                score += (place_mult + first_buster_bonus) * aff_mult * crit_mult * 3.0

        # Color / Mighty / Brave chain bonuses (unless explicitly avoiding chains)
        if not (plan.avoid_same_servant_chain or mode == "avoid_chain"):
            if colors[0] and colors[0] == colors[1] == colors[2]:
                if colors[0] == "B":
                    score += 5.5
                elif colors[0] == "A" and mode == "np_gain":
                    score += 8.0
                else:
                    score += 3.0
            elif is_mighty_chain:
                score += 2.5

            owners_all = [
                (triplet[p].index if triplet[p].kind == "np" else cmd_by_pos[p].servant_slot)
                for p in range(3)
            ]
            if owners_all[0] is not None and owners_all[0] == owners_all[1] == owners_all[2]:
                score += 5.0  # Brave Chain EX attack

        return score

    @staticmethod
    def _score_rule_match(card: CommandCardInfo, rule: CardSlotRule) -> float:
        token = (
            f"{card.servant_slot}{card.color}"
            if (card.servant_slot is not None and card.color is not None)
            else None
        )
        score = 0.0
        if token and rule.priority_cards:
            if token in rule.priority_cards:
                rank = rule.priority_cards.index(token)
                score += max(1.0, 30.0 - rank * 3.0)
        else:
            if rule.servant_slot is not None and card.servant_slot == rule.servant_slot:
                score += 18.0
            if rule.preferred_color is not None and card.color == rule.preferred_color:
                score += 10.0

        if rule.prefer_crit:
            if card.crit_rate >= rule.min_crit_rate:
                score += 12.0 + card.crit_rate * 0.1
            else:
                score += card.crit_rate * 0.05
        return score
