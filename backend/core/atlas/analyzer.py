"""Pure analyzers extracting skill behavior and asset URLs from Atlas Academy JSON."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.core.laplace.compiler import SkillMetaHint

# Atlas Academy funcTargetType values that open the in-battle ally target selector (slots 1..3)
ALLY_SELECT_TARGET_TYPES = frozenset({"ptOne", "ptOneOther", "ptOneHpLowestValue"})

# Atlas Academy funcType values representing party frontline/backline swap (Order Change)
ORDER_CHANGE_FUNC_TYPES = frozenset({"replaceMember", "changeOrder"})


@dataclass(slots=True)
class AssetDownloadSpec:
    category: str
    variant_key: str
    url: str


def _choice_levels(skill_json: dict[str, Any]) -> list[list[str]]:
    """Preserve button positions, including image-only buttons and malformed entries."""
    script = skill_json.get("script")
    levels = script.get("SelectAddInfo") if isinstance(script, dict) else None
    if not isinstance(levels, list):
        return []
    result = []
    for info in levels:
        buttons = info.get("btn") if isinstance(info, dict) else None
        labels = []
        for button in buttons if isinstance(buttons, list) else []:
            name = button.get("name") if isinstance(button, dict) else None
            labels.append(name.strip() if isinstance(name, str) else "")
        result.append(labels)
    return result


def analyze_skill_functions(skill_json: dict[str, Any]) -> SkillMetaHint:
    """Infer whether a servant or mystic-code skill needs an ally target or triggers order change."""
    functions = skill_json.get("functions") or []
    is_order_change = False
    # Chaldea asks for playerTarget before resolving an NP-dependent branch
    # (Touko S1). The top-level functions alone may all target self.
    script = skill_json.get("script") or {}
    branches = script.get("condBranchSkillInfo") if isinstance(script, dict) else None
    needs_ally_target = isinstance(branches, list) and any(
        isinstance(branch, dict) and branch.get("condType") == "condType3"
        for branch in branches
    )

    for fn in functions:
        if not isinstance(fn, dict):
            continue
        func_type = str(fn.get("funcType") or "")
        target_type = str(fn.get("funcTargetType") or "")
        target_team = str(fn.get("funcTargetTeam") or "")

        if func_type in ORDER_CHANGE_FUNC_TYPES:
            is_order_change = True
            break

        # `ptOne` / `ptOneOther` targeting player side prompts ally selection
        if target_type in ALLY_SELECT_TARGET_TYPES and target_team in ("", "player", "playerAndEnemy"):
            needs_ally_target = True

    return SkillMetaHint(
        skill_id=skill_json.get("id"),
        name=skill_json.get("name"),
        icon=skill_json.get("icon"),
        needs_ally_target=needs_ally_target and not is_order_change,
        is_order_change=is_order_change,
        select_add_levels=_choice_levels(skill_json),
        resolved=True,
    )


def select_servant_skill_json(
    servant_json: dict[str, Any],
    skill_index: int,
    skill_id: int | None = None,
) -> dict[str, Any] | None:
    """Pick the best matching skill entry for slot `skill_index` (0..2) from servant JSON.

    Atlas `skills` list includes pre-upgrade and post-upgrade variants sharing the same `num` (1..3).
    If `skill_id` from Laplace matches directly, prefer it; otherwise take the highest-priority
    (latest upgraded) skill for `num == skill_index + 1`.
    """
    skills = servant_json.get("skills") or []
    if skill_id is not None:
        for s in skills:
            if s.get("id") == skill_id:
                return s

    target_num = skill_index + 1
    candidates = [s for s in skills if s.get("num") == target_num]
    if not candidates:
        return None
    candidates.sort(key=lambda s: (s.get("priority", 0), s.get("id", 0)), reverse=True)
    return candidates[0]


def _collect_variant_map(
    extra_assets: dict[str, Any],
    atlas_key: str,
    local_category: str,
) -> list[AssetDownloadSpec]:
    specs: list[AssetDownloadSpec] = []
    group = extra_assets.get(atlas_key) or {}
    if not isinstance(group, dict):
        return specs

    for sub_group in ("ascension", "costume", "equip"):
        mapping = group.get(sub_group)
        if not isinstance(mapping, dict):
            continue
        for variant_id, url in mapping.items():
            if isinstance(url, str) and url.startswith("http"):
                key = f"{sub_group}_{variant_id}" if sub_group != "ascension" else f"asc_{variant_id}"
                specs.append(AssetDownloadSpec(category=local_category, variant_key=key, url=url))
    return specs


def extract_servant_assets(servant_json: dict[str, Any]) -> list[AssetDownloadSpec]:
    """Extract all face, command-card, narrow-figure, and skill-icon URLs for a servant."""
    extra = servant_json.get("extraAssets") or {}
    specs: list[AssetDownloadSpec] = []
    specs.extend(_collect_variant_map(extra, "faces", "faces"))
    specs.extend(_collect_variant_map(extra, "commands", "commands"))
    specs.extend(_collect_variant_map(extra, "narrowFigure", "narrow"))

    # Deduplicated skill icons for slots 1..3 (latest upgraded version)
    for idx in range(3):
        skill = select_servant_skill_json(servant_json, idx)
        if skill and isinstance(skill.get("icon"), str) and skill["icon"].startswith("http"):
            specs.append(
                AssetDownloadSpec(
                    category="skills",
                    variant_key=f"skill_{idx}",
                    url=skill["icon"],
                )
            )
    return specs


def extract_equip_assets(equip_json: dict[str, Any]) -> list[AssetDownloadSpec]:
    """Extract Craft Essence Team/Assist banners (`equip_face`) AND CE Box square icons (`box_face`)."""
    extra = equip_json.get("extraAssets") or {}
    specs: list[AssetDownloadSpec] = []
    specs.extend(_collect_variant_map(extra, "equipFace", "equip_face"))
    specs.extend(_collect_variant_map(extra, "faces", "box_face"))
    if not specs:
        specs.extend(_collect_variant_map(extra, "faces", "equip_face"))
    return specs


def extract_mc_assets(mc_json: dict[str, Any]) -> list[AssetDownloadSpec]:
    """Extract Mystic Code portrait and 3 skill icons."""
    extra = mc_json.get("extraAssets") or {}
    specs: list[AssetDownloadSpec] = []

    figure = extra.get("masterFigure") or {}
    if isinstance(figure, dict):
        for gender in ("male", "female"):
            url = figure.get(gender)
            if isinstance(url, str) and url.startswith("http"):
                specs.append(
                    AssetDownloadSpec(category="figure", variant_key=gender, url=url)
                )

    item_icons = extra.get("item") or {}
    if isinstance(item_icons, dict):
        for gender in ("male", "female"):
            url = item_icons.get(gender)
            if isinstance(url, str) and url.startswith("http"):
                specs.append(
                    AssetDownloadSpec(category="item", variant_key=gender, url=url)
                )

    for idx, skill in enumerate((mc_json.get("skills") or [])[:3]):
        icon = skill.get("icon") if isinstance(skill, dict) else None
        if isinstance(icon, str) and icon.startswith("http"):
            specs.append(AssetDownloadSpec(category="skills", variant_key=f"skill_{idx}", url=icon))
    return specs


def extract_quest_summary(quest_json: dict[str, Any]) -> dict[str, Any]:
    """Extract human-friendly quest title, spot/war names, wave count, and enemy layout per wave."""
    stages = quest_json.get("stages") or []
    stage_enemy_counts: list[int] = []
    stage_default_enemy_targets: list[int] = []
    for st in stages:
        if isinstance(st, dict):
            enemies = st.get("enemies")
            if isinstance(enemies, list):
                stage_enemy_counts.append(len(enemies))
                # In FGO, initial frontline enemy slots use deckId 1 (right/front), 2 (center),
                # 3 (left/back); on wave entry FGO auto-targets the lowest deckId present.
                on_field_deck_ids = [
                    int(e["deckId"])
                    for e in enemies
                    if isinstance(e, dict)
                    and isinstance(e.get("deckId"), int)
                    and 1 <= int(e["deckId"]) <= 3
                ]
                default_target = (min(on_field_deck_ids) - 1) if on_field_deck_ids else 0
                stage_default_enemy_targets.append(default_target)
    raw_bond = quest_json.get("bond")
    bond_val = int(raw_bond) if isinstance(raw_bond, (int, float)) and raw_bond > 0 else None
    return {
        "name": quest_json.get("name"),
        "spot_name": quest_json.get("spotName"),
        "war_name": quest_json.get("warLongName"),
        "waves": len(stages) if stages else None,
        "bond": bond_val,
        "stage_enemy_counts": stage_enemy_counts,
        "stage_default_enemy_targets": stage_default_enemy_targets,
    }
