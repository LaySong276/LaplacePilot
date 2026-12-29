"""Bond Craft Essence catalog, Atlas trait matching, COST-constrained DP optimizer, and ATK assignment."""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from backend.config import ServerRegion
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.laplace.models import BattlePlan, TeamMember
from backend.core.vision.ocr import servant_name_matches

# Default fallback base bond (typical FGO 90++ / high-efficiency free quest)
DEFAULT_BASE_BOND = 1318

# Standard 7-class mapping to Atlas trait IDs (fallback when cached meta omits traits)
CLASS_NAME_TO_TRAIT_IDS: dict[str, tuple[int, ...]] = {
    "saber": (100, 2858),
    "archer": (101, 2858),
    "lancer": (102, 2858),
    "rider": (103, 2858),
    "caster": (104, 2858),
    "assassin": (105, 2858),
    "berserker": (106, 2858),
    "shielder": (107,),
}

# Known Atlas trait ID -> concise Chinese label for UI display
TRAIT_ID_LABELS_CN: dict[int, str] = {
    2: "女性",
    100: "剑阶",
    101: "弓阶",
    102: "枪阶",
    103: "骑阶",
    104: "术阶",
    105: "杀阶",
    106: "狂阶",
    200: "天属性",
    201: "地属性",
    202: "人属性",
    203: "星之力",
    204: "兽属性",
    300: "秩序",
    301: "混沌",
    302: "中立",
    303: "善",
    304: "恶",
    2654: "活在当下",
    2780: "持有灵衣",
    2821: "兽科",
    2858: "七骑",
    2883: "FSN",
}

# Bump whenever servant directory or bond CE catalog schema changes so cached files refresh once
SERVANT_DIRECTORY_SCHEMA_VERSION = 3
BOND_CE_CATALOG_SCHEMA_VERSION = 2

# Permanent bond-CE traits that FGO retroactively grants via `traitAdd` (missing in `basic_servant.json`)
SUPPLEMENTAL_TRAIT_ADD_IDS: tuple[int, ...] = (2821, 2654, 2883)

# Heroic Spirit Portrait & Extreme series IDs (players only obtain 1 representative copy in practice
# when previewing before live Box scan)
PORTRAIT_SERIES_IDS = frozenset(range(9400970, 9401070, 10))
EXTREME_SERIES_PREFIX = "英霊極点"


@dataclass(frozen=True, slots=True)
class BondCeEffect:
    """Bond gain effect for one limit-break state (non-MLB or MLB).

    `trait_groups` is in Disjunctive Normal Form (OR of ANDs):
    - Empty tuple `()`: applies to ALL party servants.
    - `((300, 303),)`: servant must have BOTH 300 (Lawful) AND 303 (Good).
    - `((304,), (203,))`: servant must have 304 (Evil) OR 203 (Star).
    """

    rate_permille: int = 0  # 200 -> +20%, 100 -> +10%, 50 -> +5%, 25 -> +2.5%
    add_flat: int = 0  # 50 -> +50 flat bond points
    trait_groups: tuple[tuple[int, ...], ...] = ()
    target_self_only: bool = False

    def is_nonzero(self) -> bool:
        return self.rate_permille > 0 or self.add_flat > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rate_permille": self.rate_permille,
            "add_flat": self.add_flat,
            "trait_groups": [list(g) for g in self.trait_groups],
            "target_self_only": self.target_self_only,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BondCeEffect:
        groups = tuple(
            tuple(int(tid) for tid in g)
            for g in (raw.get("trait_groups") or [])
            if isinstance(g, (list, tuple)) and g
        )
        return cls(
            rate_permille=int(raw.get("rate_permille") or 0),
            add_flat=int(raw.get("add_flat") or 0),
            trait_groups=groups,
            target_self_only=bool(raw.get("target_self_only", False)),
        )


@dataclass(frozen=True, slots=True)
class BondCeSpec:
    """Metadata and bond effects for a permanent bond-gain Craft Essence."""

    ce_id: int
    name: str
    name_cn: str | None
    rarity: int
    cost: int
    atk_base: int
    atk_max: int
    hp_base: int
    hp_max: int
    mlb_effect: BondCeEffect
    non_mlb_effect: BondCeEffect
    trait_label_cn: str = ""
    equip_face_url: str | None = None
    box_face_url: str | None = None
    cn_available: bool = True

    @property
    def display_name(self) -> str:
        return self.name_cn or self.name

    @property
    def atk_tier(self) -> int:
        """2 = Pure ATK (HP=0, ATK>0), 1 = Balanced (ATK>0, HP>0), 0 = Pure HP (ATK=0)."""
        if self.atk_max > 0 and self.hp_max == 0:
            return 2
        if self.atk_max > 0:
            return 1
        return 0

    @property
    def atk_tier_label(self) -> str:
        if self.atk_tier == 2:
            return f"纯ATK({self.atk_max})"
        if self.atk_tier == 1:
            return f"双维ATK({self.atk_max})"
        return "纯HP"

    def effect_for(self, is_mlb: bool) -> BondCeEffect:
        if is_mlb and self.mlb_effect.is_nonzero():
            return self.mlb_effect
        if self.non_mlb_effect.is_nonzero():
            return self.non_mlb_effect
        return self.mlb_effect

    def to_dict(self) -> dict[str, Any]:
        return {
            "ce_id": self.ce_id,
            "name": self.name,
            "name_cn": self.name_cn,
            "rarity": self.rarity,
            "cost": self.cost,
            "atk_base": self.atk_base,
            "atk_max": self.atk_max,
            "hp_base": self.hp_base,
            "hp_max": self.hp_max,
            "mlb_effect": self.mlb_effect.to_dict(),
            "non_mlb_effect": self.non_mlb_effect.to_dict(),
            "trait_label_cn": self.trait_label_cn,
            "equip_face_url": self.equip_face_url,
            "box_face_url": self.box_face_url,
            "cn_available": self.cn_available,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BondCeSpec:
        return cls(
            ce_id=int(raw["ce_id"]),
            name=str(raw.get("name") or f"CE #{raw['ce_id']}"),
            name_cn=raw.get("name_cn"),
            rarity=int(raw.get("rarity") or 5),
            cost=int(raw.get("cost") or 12),
            atk_base=int(raw.get("atk_base") or 0),
            atk_max=int(raw.get("atk_max") or 0),
            hp_base=int(raw.get("hp_base") or 0),
            hp_max=int(raw.get("hp_max") or 0),
            mlb_effect=BondCeEffect.from_dict(raw.get("mlb_effect") or {}),
            non_mlb_effect=BondCeEffect.from_dict(raw.get("non_mlb_effect") or {}),
            trait_label_cn=str(raw.get("trait_label_cn") or ""),
            equip_face_url=raw.get("equip_face_url"),
            box_face_url=raw.get("box_face_url"),
            cn_available=bool(raw.get("cn_available", True)),
        )


@dataclass(slots=True)
class ScannedOwnedCe:
    """A single bond CE copy discovered in the player's live CE Box (or assumed in preview)."""

    ce_id: int
    is_mlb: bool = True
    is_equipped: bool = False
    score: float = 1.0
    page_index: int = 0


@dataclass(frozen=True, slots=True)
class ServantBondForm:
    """One physically selectable battle-character form (ascension stage or Spiritron Dress)."""

    form_key: str
    label_cn: str
    trait_ids: frozenset[int]
    is_default: bool = False
    is_costume: bool = False


@dataclass(slots=True)
class BondServantProfile:
    """Party servant metadata used for bond-gain & COST calculation."""

    slot: int
    svt_id: int
    name: str
    cost: int
    trait_ids: frozenset[int]
    is_support: bool = False
    is_full_bond: bool = False
    limit_count: int = 4
    from_empty_slot: bool = False
    identified: bool = True
    forms: tuple[ServantBondForm, ...] = ()


# FGO servants whose in-game Servant Detail displays an unlocked True Name (or ascension
# alternate name) that differs from the spoiler-masked title in Atlas `basic_servant.json`.
SERVANT_TRUE_NAME_ALIASES: dict[int, tuple[str, ...]] = {
    105000: ("バーゲスト", "巴格斯特"),                                # 妖精騎士ガウェイン
    204300: ("バーヴァン・シー", "芭万・希", "芭万希", "巴万希"),         # 妖精騎士トリスタン
    304800: ("メリュジーヌ", "梅柳齐娜", "美露莘"),                      # 妖精騎士ランスロット
    504500: ("アルトリア・アヴァロン", "阿尔托莉雅·阿瓦隆"),              # アルトリア・キャスター Asc3/4
    505300: ("水妃モルガン", "雨の魔女トネリコ", "水妃摩根", "雨之魔女托内莉可"),  # 救世主トネリコ
    2800001: ("オベロン・ヴォーティガーン", "奥伯龙·沃提庚"),             # オベロン
    3300100: ("ドラコー", "德拉科"),                                     # ソドムズビースト／ドラコー
    3300200: ("エレシュキガル", "埃列什基伽勒"),                          # スペース・エレシュキガル (Beast)
}


@dataclass(frozen=True, slots=True)
class ServantDirectoryEntry:
    """Compact servant lookup record (from Atlas `basic_servant.json`) for empty-slot recognition."""

    svt_id: int
    name: str
    name_cn: str | None
    original_name: str | None
    class_name: str | None
    rarity: int
    cost: int
    trait_ids: tuple[int, ...]
    costume_names: dict[int, str] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.name_cn or self.name

    def candidate_names(self) -> list[str]:
        names: list[str] = []
        for n in (self.name, self.original_name, self.name_cn):
            if n and n not in names:
                names.append(n)
        for alias in SERVANT_TRUE_NAME_ALIASES.get(self.svt_id, ()):
            if alias and alias not in names:
                names.append(alias)
        return names

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "svt_id": self.svt_id,
            "name": self.name,
            "name_cn": self.name_cn,
            "original_name": self.original_name,
            "class_name": self.class_name,
            "rarity": self.rarity,
            "cost": self.cost,
            "trait_ids": list(self.trait_ids),
        }
        if self.costume_names:
            out["costume_names"] = {str(k): v for k, v in self.costume_names.items()}
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ServantDirectoryEntry:
        raw_cos = raw.get("costume_names")
        cos_map: dict[int, str] = {}
        if isinstance(raw_cos, dict):
            for k, v in raw_cos.items():
                try:
                    if v:
                        cos_map[int(k)] = str(v)
                except (TypeError, ValueError):
                    continue
        return cls(
            svt_id=int(raw["svt_id"]),
            name=str(raw.get("name") or f"#{raw['svt_id']}"),
            name_cn=raw.get("name_cn"),
            original_name=raw.get("original_name"),
            class_name=raw.get("class_name"),
            rarity=int(raw.get("rarity") or 5),
            cost=int(raw.get("cost") or 16),
            trait_ids=tuple(int(t) for t in (raw.get("trait_ids") or [])),
            costume_names=cos_map,
        )


BondSlotKind = Literal["normal", "grand_reward"]


@dataclass(slots=True)
class BondSlotAssignment:
    """One slot's recommended/chosen bond CE with breakdown."""

    slot: int
    ce: BondCeSpec
    is_mlb: bool
    marginal_gain: float
    matched_slots: list[int]
    atk_priority_slot: bool = False
    slot_kind: BondSlotKind = "normal"
    cost_free: bool = False

    @property
    def effective_cost(self) -> int:
        return 0 if self.cost_free else self.ce.cost

    def to_dict(self) -> dict[str, Any]:
        eff = self.ce.effect_for(self.is_mlb)
        return {
            "slot": self.slot,
            "slot_kind": self.slot_kind,
            "cost_free": self.cost_free,
            "effective_cost": self.effective_cost,
            "manual_apply_required": False,
            "ce_id": self.ce.ce_id,
            "ce_name": self.ce.display_name,
            "rarity": self.ce.rarity,
            "cost": self.ce.cost,
            "is_mlb": self.is_mlb,
            "rate_percent": round(eff.rate_permille / 10.0, 2),
            "add_flat": eff.add_flat,
            "trait_label_cn": self.ce.trait_label_cn,
            "atk_tier": self.ce.atk_tier,
            "atk_max": self.ce.atk_max,
            "atk_tier_label": self.ce.atk_tier_label,
            "marginal_gain": round(self.marginal_gain, 1),
            "matched_slots": list(self.matched_slots),
            "atk_priority_slot": self.atk_priority_slot,
        }


@dataclass(slots=True)
class BondOptimizationResult:
    """Complete optimal bond CE assignment plan."""

    assignments: list[BondSlotAssignment] = field(default_factory=list)
    total_bond_gain: float = 0.0
    total_ce_cost: int = 0
    available_cost_budget: int | None = None
    base_bond: int = DEFAULT_BASE_BOND
    eligible_servant_slots: list[int] = field(default_factory=list)
    counted_servants: list[dict[str, Any]] = field(default_factory=list)
    unallocated_slots: list[int] = field(default_factory=list)
    form_hints: list[dict[str, Any]] = field(default_factory=list)
    grand_reward_hints: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignments": [a.to_dict() for a in self.assignments],
            "total_bond_gain": round(self.total_bond_gain, 1),
            "total_ce_cost": self.total_ce_cost,
            "available_cost_budget": self.available_cost_budget,
            "base_bond": self.base_bond,
            "eligible_servant_slots": list(self.eligible_servant_slots),
            "counted_servants": list(self.counted_servants),
            "unallocated_slots": list(self.unallocated_slots),
            "form_hints": list(self.form_hints),
            "grand_reward_hints": list(self.grand_reward_hints),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Built-in Permanent Bond CE Catalog (Offline Fallback + CN Localization)
# ---------------------------------------------------------------------------


def _mk_spec(
    ce_id: int,
    name: str,
    name_cn: str | None,
    rarity: int,
    cost: int,
    atk_base: int,
    atk_max: int,
    hp_base: int,
    hp_max: int,
    mlb_rate: int,
    non_mlb_rate: int,
    *,
    mlb_flat: int = 0,
    non_mlb_flat: int = 0,
    trait_groups: tuple[tuple[int, ...], ...] = (),
    trait_label_cn: str = "全队通用",
    cn_available: bool = True,
) -> BondCeSpec:
    return BondCeSpec(
        ce_id=ce_id,
        name=name,
        name_cn=name_cn,
        rarity=rarity,
        cost=cost,
        atk_base=atk_base,
        atk_max=atk_max,
        hp_base=hp_base,
        hp_max=hp_max,
        mlb_effect=BondCeEffect(
            rate_permille=mlb_rate,
            add_flat=mlb_flat,
            trait_groups=trait_groups,
        ),
        non_mlb_effect=BondCeEffect(
            rate_permille=non_mlb_rate,
            add_flat=non_mlb_flat,
            trait_groups=trait_groups,
        ),
        trait_label_cn=trait_label_cn,
        cn_available=cn_available,
    )


BUILTIN_BOND_CE_SPECS: tuple[BondCeSpec, ...] = (
    # --- 5★ Universal Bond CEs ---
    _mk_spec(9401970, "カルデア・ランチタイム", "迦勒底午餐时光", 5, 12, 250, 1000, 400, 1600, 100, 20),
    _mk_spec(9403520, "カルデア・ティータイム", "迦勒底午茶时光", 5, 12, 0, 0, 750, 3000, 50, 10),
    _mk_spec(9403990, "名探偵フォウムズ", "名侦探芙尔摩斯", 5, 12, 500, 2000, 0, 0, 50, 10),
    _mk_spec(9404180, "カルデア・ディナータイム", "迦勒底晚餐时光", 5, 12, 0, 0, 750, 3000, 50, 10),
    _mk_spec(9404360, "グラン・カヴァッロ", "格兰·卡瓦洛", 5, 12, 250, 1000, 400, 1600, 50, 10),
    _mk_spec(9405170, "雪花なき夜の先へ", "无雪之夜过后", 5, 12, 0, 0, 750, 3000, 50, 10),
    _mk_spec(9406010, "狼のはなし", "狼的故事", 5, 12, 500, 2000, 0, 0, 25, 5),
    _mk_spec(9406200, "碧空に立つ", "迎向碧空", 5, 12, 250, 1000, 400, 1600, 25, 5),
    _mk_spec(9406740, "ドリーム・クローゼット", "梦想衣橱", 5, 12, 0, 0, 750, 3000, 25, 5),
    # --- 5★ 20% Trait / Class Bond CEs (Mana Prism Shop Series) ---
    _mk_spec(
        9407480, "ＮＦＦから愛をこめて", "来自NFF的爱", 5, 12, 500, 2000, 0, 0, 200, 40,
        trait_groups=((2821,),), trait_label_cn="兽科",
    ),
    _mk_spec(
        9407740, "カルデア・モーニング", "迦勒底之晨", 5, 12, 250, 1000, 400, 1600, 200, 40,
        trait_groups=((2654,),), trait_label_cn="活在当下",
    ),
    _mk_spec(
        9407850, "レポートチェック", "检查报告", 5, 12, 0, 0, 750, 3000, 200, 40,
        trait_groups=((300, 303),), trait_label_cn="秩序·善",
    ),
    _mk_spec(
        9408060, "手稿の翼", "手稿之翼", 5, 12, 250, 1000, 400, 1600, 200, 40,
        trait_groups=((104,),), trait_label_cn="术阶",
    ),
    _mk_spec(
        9408220, "シークレット・ミッション", "秘密任务", 5, 12, 500, 2000, 0, 0, 200, 40,
        trait_groups=((103,),), trait_label_cn="骑阶",
    ),
    _mk_spec(
        9408390, "至誠の一針", "至诚的一针", 5, 12, 250, 1000, 400, 1600, 200, 40,
        trait_groups=((2780,),), trait_label_cn="持有灵衣",
    ),
    _mk_spec(
        9408590, "幸せな花嫁へ", "献给幸福的新娘", 5, 12, 250, 1000, 400, 1600, 200, 40,
        trait_groups=((300, 2),), trait_label_cn="秩序·女性",
    ),
    _mk_spec(
        9408800, "異星の神", "异星之神", 5, 12, 500, 2000, 0, 0, 200, 40,
        trait_groups=((304,), (203,)), trait_label_cn="星之力/恶",
    ),
    _mk_spec(
        9408990, "カルデアの者", "迦勒底之人", 5, 12, 250, 1000, 400, 1600, 200, 40,
        trait_groups=((301, 2858), (2801200,)), trait_label_cn="混沌·七骑",
    ),
    _mk_spec(
        9409210, "記憶の大図書館", "记忆的大图书馆", 5, 12, 250, 1000, 400, 1600, 200, 40,
        trait_groups=((302,),), trait_label_cn="中立", cn_available=False,
    ),
    _mk_spec(
        9409320, "流転の剣聖", "流转的剑圣", 5, 12, 500, 2000, 0, 0, 200, 40,
        trait_groups=((100,),), trait_label_cn="剑阶", cn_available=False,
    ),
    _mk_spec(
        9409490, "ガン・ディーラー", "枪械交易商", 5, 12, 500, 2000, 0, 0, 200, 40,
        trait_groups=((105,),), trait_label_cn="杀阶", cn_available=False,
    ),
    _mk_spec(
        9409790, "容赦なく完全に", "毫不留情地彻底", 5, 12, 500, 2000, 0, 0, 200, 40,
        trait_groups=((106,),), trait_label_cn="狂阶", cn_available=False,
    ),
    # --- 4★ Fixed +50 Heroic Spirit Portraits (COST 5) ---
    _mk_spec(9400970, "英霊肖像:マシュ・キリエライト", "英灵肖像：玛修", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9400980, "英霊肖像:アルトリア・ペンドラゴン", "英灵肖像：阿尔托莉雅", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9400990, "英霊肖像:ジャンヌ・ダルク", "英灵肖像：贞德", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401000, "英霊肖像:アルテラ", "英灵肖像：阿蒂拉", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401010, "英霊肖像:アルジュナ", "英灵肖像：阿周那", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401020, "英霊肖像:スカサハ", "英灵肖像：斯卡哈", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401030, "英霊肖像:牛若丸", "英灵肖像：牛若丸", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401040, "英霊肖像:ヘンリー・ジキル＆ハイド", "英灵肖像：杰基尔＆海德", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401050, "英霊肖像:メフィストフェレス", "英灵肖像：梅菲斯托", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    _mk_spec(9401060, "英霊肖像:ダレイオス三世", "英灵肖像：大流士三世", 4, 5, 500, 500, 500, 500, 0, 0, mlb_flat=50, non_mlb_flat=50),
    # --- 4★ +2% Heroic Spirit Extreme Representative (COST 9) ---
    _mk_spec(9311350, "英霊極点：カーマ", "英灵极点：迦摩", 4, 9, 500, 500, 500, 500, 20, 20),
)

BUILTIN_BOND_CE_MAP: dict[int, BondCeSpec] = {s.ce_id: s for s in BUILTIN_BOND_CE_SPECS}


# ---------------------------------------------------------------------------
# Atlas Academy Dynamic Bond CE Parser & Local Catalog Cache
# ---------------------------------------------------------------------------


def _format_trait_groups_cn(trait_groups: tuple[tuple[int, ...], ...]) -> str:
    if not trait_groups:
        return "全队通用"
    parts: list[str] = []
    for grp in trait_groups:
        labels = [TRAIT_ID_LABELS_CN[tid] for tid in grp if tid in TRAIT_ID_LABELS_CN]
        if labels:
            parts.append("·".join(labels))
    if not parts:
        return "特定特性"
    return "/".join(dict.fromkeys(parts))


def parse_bond_ce_from_atlas(
    equip_json: dict[str, Any],
    *,
    cn_name: str | None = None,
) -> BondCeSpec | None:
    """Parse an Atlas `NiceEquip` JSON object into a permanent `BondCeSpec`, or None if ineligible."""
    ce_id = equip_json.get("id")
    if not isinstance(ce_id, int):
        return None
    rarity = int(equip_json.get("rarity") or 0)
    if rarity not in (4, 5):
        return None

    mlb_effect: BondCeEffect | None = None
    non_mlb_effect: BondCeEffect | None = None

    for skill in equip_json.get("skills") or []:
        if not isinstance(skill, dict):
            continue
        cond_lb = int(skill.get("condLimitCount") or 0)
        for fn in skill.get("functions") or []:
            if not isinstance(fn, dict) or fn.get("funcType") != "servantFriendshipUp":
                continue
            svals = fn.get("svals") or []
            if not svals or not isinstance(svals[0], dict):
                continue
            sv0 = svals[0]
            # Skip event-only temporary bond bonuses
            if sv0.get("EventId"):
                continue
            rate_permille = int(sv0.get("RateCount") or 0)
            add_flat = int(sv0.get("AddCount") or 0)
            if rate_permille <= 0 and add_flat <= 0:
                continue

            ow = fn.get("overWriteTvalsList") or []
            ft = fn.get("functvals") or []
            if ow:
                groups = tuple(
                    tuple(int(t["id"]) for t in grp if isinstance(t, dict) and "id" in t)
                    for grp in ow
                    if isinstance(grp, list) and grp
                )
                groups = tuple(g for g in groups if g)
            elif ft:
                groups = tuple(
                    (int(t["id"]),) for t in ft if isinstance(t, dict) and "id" in t
                )
            else:
                groups = ()

            target_self = str(fn.get("funcTargetType") or "ptFull") == "self"
            # Known Atlas data quirk: Heroic Spirit Portrait Darius (9401060) works for full party
            if ce_id in PORTRAIT_SERIES_IDS:
                target_self = False

            eff = BondCeEffect(
                rate_permille=rate_permille,
                add_flat=add_flat,
                trait_groups=groups,
                target_self_only=target_self,
            )
            if cond_lb >= 4:
                mlb_effect = eff
            else:
                non_mlb_effect = eff

    if mlb_effect is None and non_mlb_effect is None:
        return None
    if mlb_effect is None:
        mlb_effect = non_mlb_effect
    if non_mlb_effect is None:
        non_mlb_effect = mlb_effect
    assert mlb_effect is not None and non_mlb_effect is not None

    extra = equip_json.get("extraAssets") or {}
    equip_face_map = (extra.get("equipFace") or {}).get("equip") or {}
    face_url = next(
        (u for u in equip_face_map.values() if isinstance(u, str) and u.startswith("http")),
        None,
    )
    faces_map = (extra.get("faces") or {}).get("equip") or {}
    box_face_url = next(
        (u for u in faces_map.values() if isinstance(u, str) and u.startswith("http")),
        None,
    )
    if face_url is None:
        face_url = box_face_url

    builtin = BUILTIN_BOND_CE_MAP.get(ce_id)
    resolved_cn = cn_name or (builtin.name_cn if builtin else None)
    trait_label = (
        builtin.trait_label_cn
        if builtin is not None and builtin.trait_label_cn
        else _format_trait_groups_cn(mlb_effect.trait_groups)
    )

    return BondCeSpec(
        ce_id=ce_id,
        name=str(equip_json.get("name") or f"CE #{ce_id}"),
        name_cn=resolved_cn,
        rarity=rarity,
        cost=int(equip_json.get("cost") or (12 if rarity == 5 else 5)),
        atk_base=int(equip_json.get("atkBase") or 0),
        atk_max=int(equip_json.get("atkMax") or 0),
        hp_base=int(equip_json.get("hpBase") or 0),
        hp_max=int(equip_json.get("hpMax") or 0),
        mlb_effect=mlb_effect,
        non_mlb_effect=non_mlb_effect,
        trait_label_cn=trait_label,
        equip_face_url=face_url,
        box_face_url=box_face_url,
    )


def catalog_cache_path(cache_dir: Path, server: ServerRegion) -> Path:
    return cache_dir / f"bond_ce_catalog_{server.lower()}.json"


def load_bond_ce_catalog(
    cache_dir: Path | None,
    server: ServerRegion = "JP",
    *,
    max_age_seconds: float | None = None,
) -> dict[int, BondCeSpec]:
    """Load cached Atlas bond CE catalog for `server`, falling back to built-in specs."""
    if cache_dir is not None:
        path = catalog_cache_path(cache_dir, server)
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                fetched_at = float(raw.get("fetched_at") or 0.0)
                schema_ver = int(raw.get("schema_version") or 1)
                if max_age_seconds is None or (
                    schema_ver >= BOND_CE_CATALOG_SCHEMA_VERSION
                    and (time.time() - fetched_at) <= max_age_seconds
                ):
                    items = raw.get("items") or []
                    parsed = {
                        int(item["ce_id"]): BondCeSpec.from_dict(item)
                        for item in items
                        if isinstance(item, dict) and "ce_id" in item
                    }
                    if parsed:
                        return parsed
            except (OSError, ValueError, KeyError):
                pass

    return {
        spec.ce_id: spec
        for spec in BUILTIN_BOND_CE_SPECS
        if server == "JP" or spec.cn_available
    }


def save_bond_ce_catalog(
    cache_dir: Path,
    server: ServerRegion,
    specs: dict[int, BondCeSpec],
) -> Path:
    path = catalog_cache_path(cache_dir, server)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "server": server,
        "schema_version": BOND_CE_CATALOG_SCHEMA_VERSION,
        "fetched_at": time.time(),
        "items": [spec.to_dict() for spec in sorted(specs.values(), key=lambda s: s.ce_id)],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Servant Directory (Atlas `basic_servant.json`) & Trait Extraction
# ---------------------------------------------------------------------------

RARITY_DEFAULT_COST: dict[int, int] = {5: 16, 4: 12, 3: 7, 2: 4, 1: 3, 0: 4}


def servant_directory_cache_path(cache_dir: Path, server: ServerRegion) -> Path:
    return cache_dir / f"servant_directory_{server.lower()}.json"


def parse_servant_directory_entry(
    raw: dict[str, Any],
    *,
    cn_name: str | None = None,
) -> ServantDirectoryEntry | None:
    """Parse one `basic_servant.json` entry into a compact `ServantDirectoryEntry`."""
    sid = raw.get("id")
    if not isinstance(sid, int):
        return None
    svt_type = str(raw.get("type") or "")
    if svt_type and svt_type not in ("normal", "heroine"):
        return None
    rarity = int(raw.get("rarity") or 5)
    raw_cost = raw.get("cost")
    cost = (
        int(raw_cost)
        if isinstance(raw_cost, int) and raw_cost >= 0
        else (0 if sid == 800100 else RARITY_DEFAULT_COST.get(rarity, 16))
    )
    trait_ids = extract_servant_trait_ids(raw, limit_count=4)
    costume_names: dict[int, str] = {}
    raw_cos = raw.get("costume")
    if isinstance(raw_cos, dict):
        for ck, cv in raw_cos.items():
            if not isinstance(cv, dict) or int(cv.get("costumeCollectionNo") or 0) <= 0:
                continue
            cname = str(cv.get("shortName") or cv.get("name") or "").strip()
            try:
                cid = int(cv.get("battleCharaId") or ck)
            except (TypeError, ValueError):
                continue
            if cname:
                costume_names[cid] = cname
    return ServantDirectoryEntry(
        svt_id=sid,
        name=str(raw.get("name") or f"#{sid}"),
        name_cn=cn_name,
        original_name=raw.get("originalName"),
        class_name=raw.get("className"),
        rarity=rarity,
        cost=cost,
        trait_ids=tuple(sorted(trait_ids)),
        costume_names=costume_names,
    )


def load_servant_directory(
    cache_dir: Path | None,
    server: ServerRegion = "JP",
    *,
    max_age_seconds: float | None = None,
) -> dict[int, ServantDirectoryEntry]:
    if cache_dir is None:
        return {}
    path = servant_directory_cache_path(cache_dir, server)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        fetched_at = float(raw.get("fetched_at") or 0.0)
        schema_ver = int(raw.get("schema_version") or 1)
        if max_age_seconds is not None and (
            schema_ver < SERVANT_DIRECTORY_SCHEMA_VERSION
            or (time.time() - fetched_at) > max_age_seconds
        ):
            return {}
        items = raw.get("items") or []
        return {
            int(item["svt_id"]): ServantDirectoryEntry.from_dict(item)
            for item in items
            if isinstance(item, dict) and "svt_id" in item
        }
    except (OSError, ValueError, KeyError):
        return {}


def save_servant_directory(
    cache_dir: Path,
    server: ServerRegion,
    entries: dict[int, ServantDirectoryEntry],
) -> Path:
    path = servant_directory_cache_path(cache_dir, server)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "server": server,
        "schema_version": SERVANT_DIRECTORY_SCHEMA_VERSION,
        "fetched_at": time.time(),
        "items": [e.to_dict() for e in sorted(entries.values(), key=lambda x: x.svt_id)],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def match_servant_in_directory(
    ocr_candidates: list[str],
    directory: dict[int, ServantDirectoryEntry],
    *,
    min_ratio: float = 0.72,
    preferred_class: str | None = None,
    preferred_cost: int | None = None,
    excluded_svt_ids: set[int] | None = None,
) -> tuple[ServantDirectoryEntry, float] | None:
    """Fuzzy-match OCR text lines against the full servant directory with class/cost disambiguation.

    Multiple FGO servants share the exact same name across classes (e.g. Artoria Saber/Archer/Lancer,
    Tamamo Caster/Lancer, Medusa Rider/Lancer/Saber). When `preferred_class` or `preferred_cost` is
    provided, evaluates all entries rather than early-returning on the first exact name hit.
    """
    clean_texts = [t.strip() for t in ocr_candidates if t and t.strip()]
    if not clean_texts or not directory:
        return None

    pref_cls = preferred_class.strip().lower() if preferred_class else None
    exclude_set = excluded_svt_ids or set()
    need_disambig = pref_cls is not None or preferred_cost is not None

    best_entry: ServantDirectoryEntry | None = None
    best_rank = (-1.0, -1.0)
    best_sim = 0.0
    for entry in directory.values():
        if entry.svt_id in exclude_set:
            continue
        names = entry.candidate_names()
        if not names:
            continue
        entry_best_sim = 0.0
        for text in clean_texts:
            if len(text) < 2:
                continue
            matched, sim = servant_name_matches(text, names, min_ratio=min_ratio)
            if matched and sim > entry_best_sim:
                entry_best_sim = sim
        if entry_best_sim <= 0.0:
            continue

        adj = entry_best_sim
        if pref_cls is not None and entry.class_name:
            e_cls = entry.class_name.strip().lower()
            if e_cls == pref_cls or (pref_cls == "beast" and "beast" in e_cls):
                adj += 0.08
            else:
                adj -= 0.10
        if preferred_cost is not None and entry.cost >= 0:
            if entry.cost == preferred_cost:
                adj += 0.04
            elif entry.cost > 0:
                adj -= 0.05

        rank = (adj, entry_best_sim)
        if rank > best_rank:
            best_rank = rank
            best_sim = entry_best_sim
            best_entry = entry
            if not need_disambig and best_sim >= 0.999:
                return best_entry, best_sim
    if best_entry is not None:
        return best_entry, best_sim
    return None


def extract_servant_trait_ids(
    servant_meta: dict[str, Any],
    *,
    limit_count: int = 4,
    fallback_class_name: str | None = None,
) -> frozenset[int]:
    """Extract active Atlas trait IDs for a servant at `limit_count`.

    In Atlas `NiceServant`, `ascensionAdd.individuality.ascension[str(limit_count)]` (when non-empty)
    is a full replacement trait list for that ascension stage (e.g. Kama losing `childServant` at
    ascension 3/4), NOT additive on top of stage-0 traits.
    """
    ids: set[int] = set()
    asc_add = (servant_meta.get("ascensionAdd") or {}).get("individuality") or {}
    asc_map = asc_add.get("ascension") if isinstance(asc_add, dict) else None
    stage_traits = asc_map.get(str(limit_count)) if isinstance(asc_map, dict) else None

    source_traits = (
        stage_traits
        if isinstance(stage_traits, list) and stage_traits
        else (servant_meta.get("traits") or [])
    )
    for t in source_traits:
        if isinstance(t, dict) and isinstance(t.get("id"), int):
            ids.add(int(t["id"]))

    # Include permanent retroactive `traitAdd` entries (eventId == 0, e.g. 2821 Beast-like /
    # 2654 Living Human granted to older servants such as Tamamo, Melusine, Asterios).
    for ta in servant_meta.get("traitAdd") or []:
        if not isinstance(ta, dict):
            continue
        if int(ta.get("eventId") or 0) != 0:
            continue
        raw_lc = ta.get("limitCount")
        ta_lc = int(raw_lc) if isinstance(raw_lc, int) else -1
        if ta_lc not in (-1, limit_count):
            continue
        for t in ta.get("trait") or []:
            if isinstance(t, dict) and isinstance(t.get("id"), int):
                ids.add(int(t["id"]))

    # Defensive class/costume fallback when cached metadata is partial or missing
    cls_name = str(servant_meta.get("className") or fallback_class_name or "").strip().lower()
    if cls_name in CLASS_NAME_TO_TRAIT_IDS:
        ids.update(CLASS_NAME_TO_TRAIT_IDS[cls_name])

    costumes = servant_meta.get("costume")
    if not isinstance(costumes, dict):
        costumes = (servant_meta.get("profile") or {}).get("costume")
    if isinstance(costumes, dict):
        # In Atlas `basic_servant.json`, ordinary Ascension 1/2/3 battle sprites appear inside
        # `costume` with `id = 0, 1, 3` and `costumeCollectionNo = 0`. Only real Spiritron Dresses
        # (霊衣) carry `costumeCollectionNo > 0`.
        has_real_costume = any(
            isinstance(v, dict) and int(v.get("costumeCollectionNo") or 0) > 0
            for v in costumes.values()
        )
        if has_real_costume:
            ids.add(2780)

    return frozenset(ids)


def _format_ascension_stage_label(stages: list[int]) -> str:
    """Format Atlas battle stage indices (`0=第1阶段`, `1=第2阶段`, `3=第3阶段`) in concise CN."""
    nums: list[int] = []
    for st in stages:
        display = 1 if st == 0 else (2 if st in (1, 2) else 3)
        if display not in nums:
            nums.append(display)
    nums.sort()
    if nums == [1, 2, 3]:
        return "任意阶段"
    if nums == [1, 2]:
        return "第1~2阶段"
    if nums == [2, 3]:
        return "第2~3阶段"
    if len(nums) == 1:
        return f"第{nums[0]}阶段"
    return "或".join(f"第{n}阶段" for n in nums)


def extract_servant_bond_forms(
    servant_meta: dict[str, Any],
    *,
    default_limit_count: int = 4,
    fallback_class_name: str | None = None,
    costume_names: dict[int, str] | None = None,
) -> tuple[ServantBondForm, ...]:
    """Extract all physically selectable battle forms (ascension stages + costumes) for a servant.

    Returns deduplicated `ServantBondForm` entries with the default form (`default_limit_count`)
    placed first. Only servants with stage- or costume-dependent traits produce multiple forms.
    """
    default_tids = extract_servant_trait_ids(
        servant_meta,
        limit_count=default_limit_count,
        fallback_class_name=fallback_class_name,
    )
    default_stage = 0 if default_limit_count == 0 else (1 if default_limit_count in (1, 2) else 3)
    if not servant_meta:
        return (
            ServantBondForm(
                form_key=f"asc_{default_stage}",
                label_cn=_format_ascension_stage_label([default_stage]),
                trait_ids=default_tids,
                is_default=True,
                is_costume=False,
            ),
        )

    asc_indiv = (servant_meta.get("ascensionAdd") or {}).get("individuality") or {}
    cos_map = asc_indiv.get("costume") if isinstance(asc_indiv, dict) else None

    # 1) Group battle ascension stages (0 = Stage 1, 1 = Stage 2, 3 = Stage 3) by exact trait set
    stage_groups: dict[frozenset[int], list[int]] = {}
    for st in (default_stage, 0, 1, 3):
        tids = (
            default_tids
            if st == default_stage
            else extract_servant_trait_ids(
                servant_meta,
                limit_count=st,
                fallback_class_name=fallback_class_name,
            )
        )
        grp = stage_groups.setdefault(tids, [])
        if st not in grp:
            grp.append(st)

    forms: list[ServantBondForm] = []
    seen_sets: set[frozenset[int]] = set()
    for tids, stages in stage_groups.items():
        is_def = default_stage in stages
        forms.append(
            ServantBondForm(
                form_key=f"asc_{stages[0]}",
                label_cn=_format_ascension_stage_label(stages),
                trait_ids=tids,
                is_default=is_def,
                is_costume=False,
            )
        )
        seen_sets.add(tids)

    # 2) Add Spiritron Dress costume forms from `ascensionAdd.individuality.costume`
    if isinstance(cos_map, dict) and cos_map:
        perm_add: set[int] = set()
        for ta in servant_meta.get("traitAdd") or []:
            if not isinstance(ta, dict) or int(ta.get("eventId") or 0) != 0:
                continue
            if int(ta.get("limitCount", -1)) == -1:
                for t in ta.get("trait") or []:
                    if isinstance(t, dict) and isinstance(t.get("id"), int):
                        perm_add.add(int(t["id"]))
        cls_name = str(servant_meta.get("className") or fallback_class_name or "").strip().lower()
        cls_tids = set(CLASS_NAME_TO_TRAIT_IDS.get(cls_name, ()))
        cos_name_lookup: dict[int, str] = dict(costume_names or {})
        raw_prof_cos = (servant_meta.get("profile") or {}).get("costume")
        if isinstance(raw_prof_cos, dict):
            for ck, cv in raw_prof_cos.items():
                if isinstance(cv, dict):
                    nm = str(cv.get("shortName") or cv.get("name") or "").strip()
                    if nm:
                        try:
                            cos_name_lookup.setdefault(int(ck), nm)
                        except (TypeError, ValueError):
                            pass

        for raw_cid, clist in cos_map.items():
            if not isinstance(clist, list) or not clist:
                continue
            cos_tids = {
                int(t["id"]) for t in clist if isinstance(t, dict) and isinstance(t.get("id"), int)
            }
            cos_tids |= perm_add | cls_tids
            cos_tids.add(2780)
            frozen_cos = frozenset(cos_tids)
            if frozen_cos in seen_sets:
                continue
            seen_sets.add(frozen_cos)
            try:
                cid_int = int(raw_cid)
            except (TypeError, ValueError):
                cid_int = 0
            cname = cos_name_lookup.get(cid_int, "")
            label = f"穿戴灵衣「{cname}」" if cname else "穿戴对应灵衣"
            forms.append(
                ServantBondForm(
                    form_key=f"cos_{raw_cid}",
                    label_cn=label,
                    trait_ids=frozen_cos,
                    is_default=False,
                    is_costume=True,
                )
            )

    # Ensure default form is strictly first
    forms.sort(key=lambda f: (not f.is_default, f.is_costume))
    return tuple(forms)


def resolve_plan_base_bond(
    plan: BattlePlan,
    atlas_cache: AtlasCacheStore | None,
    *,
    override: int | None = None,
) -> int:
    """Resolve quest base bond points: user override -> plan.quest.bond -> cached quest meta -> default."""
    if override is not None and override > 0:
        return int(override)
    if plan.quest is not None:
        if plan.quest.bond is not None and plan.quest.bond > 0:
            return int(plan.quest.bond)
        if atlas_cache is not None:
            regions: tuple[ServerRegion, ServerRegion] = (
                ("CN", "JP") if plan.server == "CN" else ("JP", "CN")
            )
            for reg in regions:
                ent = atlas_cache.get_entity("quest", plan.quest.quest_id, reg)
                if ent is None:
                    continue
                raw_bond = ent.load_meta().get("bond")
                if isinstance(raw_bond, (int, float)) and raw_bond > 0:
                    return int(raw_bond)
    return DEFAULT_BASE_BOND


def build_servant_profiles(
    plan: BattlePlan,
    atlas_cache: AtlasCacheStore | None,
    *,
    full_bond_slots: set[int] | None = None,
    support_slot: int | None = None,
    directory: dict[int, ServantDirectoryEntry] | None = None,
    live_empty_slot_servants: dict[int, BondServantProfile | None] | None = None,
    include_uninspected_empty_slots: bool = False,
) -> list[BondServantProfile]:
    """Build `BondServantProfile` list for the full party, including live/empty-slot bond farmers.

    - Plan members use cached Atlas metadata (falling back to `directory` when cache misses).
    - If `live_empty_slot_servants` is supplied (from live Team screen inspection), every occupied
      non-support plan-empty slot is included — either with its identified `BondServantProfile`
      (exact traits) or as a generic occupied bond-farming slot (`trait_ids=frozenset()`) so
      universal bond CEs (+10% Lunchtime, +5% Teatime/Holmes, +50 Portrait) count all real members.
    - When `live_empty_slot_servants` is None and `include_uninspected_empty_slots=True` (preview
      mode), non-support plan-empty slots not marked full-bond are included as generic bond farmers.
    """
    full_set = full_bond_slots or set()
    regions: tuple[ServerRegion, ServerRegion] = (
        ("CN", "JP") if plan.server == "CN" else ("JP", "CN")
    )
    resolved_sup = support_slot
    if resolved_sup is None:
        resolved_sup = next((m.slot for m in plan.team if m.is_support), None)

    profiles_by_slot: dict[int, BondServantProfile] = {}
    for member in sorted(plan.team, key=lambda m: m.slot):
        if not (0 <= member.slot < 6):
            continue
        meta: dict[str, Any] = {}
        if atlas_cache is not None:
            for reg in regions:
                ent = atlas_cache.get_entity("servant", member.svt_id, reg)
                if ent is not None:
                    meta = ent.load_meta()
                    break
        dir_entry = directory.get(member.svt_id) if directory else None
        if meta:
            trait_ids = extract_servant_trait_ids(
                meta,
                limit_count=member.limit_count,
                fallback_class_name=member.class_name,
            )
            forms = extract_servant_bond_forms(
                meta,
                default_limit_count=member.limit_count,
                fallback_class_name=member.class_name,
                costume_names=dir_entry.costume_names if dir_entry else None,
            )
            raw_cost = meta.get("cost")
            cost = int(raw_cost) if isinstance(raw_cost, int) and raw_cost >= 0 else 16
        elif dir_entry is not None:
            trait_ids = frozenset(dir_entry.trait_ids)
            forms = ()
            cost = dir_entry.cost
        else:
            trait_ids = extract_servant_trait_ids({}, fallback_class_name=member.class_name)
            forms = ()
            cost = 16

        is_sup = member.is_support or (resolved_sup is not None and member.slot == resolved_sup)
        profiles_by_slot[member.slot] = BondServantProfile(
            slot=member.slot,
            svt_id=member.svt_id,
            name=member.name_cn or member.name or f"#{member.svt_id}",
            cost=cost,
            trait_ids=trait_ids,
            is_support=is_sup,
            is_full_bond=(member.slot in full_set),
            limit_count=member.limit_count,
            from_empty_slot=False,
            identified=True,
            forms=forms,
        )

    # Incorporate live-inspected servants sitting in plan-empty non-support slots
    if live_empty_slot_servants is not None:
        for slot, detected in sorted(live_empty_slot_servants.items()):
            if not (0 <= slot < 6) or slot == resolved_sup or slot in profiles_by_slot:
                continue
            if detected is not None:
                profiles_by_slot[slot] = BondServantProfile(
                    slot=slot,
                    svt_id=detected.svt_id,
                    name=detected.name,
                    cost=detected.cost,
                    trait_ids=detected.trait_ids,
                    is_support=False,
                    is_full_bond=(slot in full_set or detected.is_full_bond),
                    limit_count=detected.limit_count,
                    from_empty_slot=True,
                    identified=detected.identified,
                    forms=detected.forms,
                )
            else:
                profiles_by_slot[slot] = BondServantProfile(
                    slot=slot,
                    svt_id=0,
                    name=f"空位从者({slot + 1}号位)",
                    cost=0,
                    trait_ids=frozenset(),
                    is_support=False,
                    is_full_bond=(slot in full_set),
                    from_empty_slot=True,
                    identified=False,
                )
    elif include_uninspected_empty_slots:
        for slot in range(6):
            if slot == resolved_sup or slot in profiles_by_slot:
                continue
            profiles_by_slot[slot] = BondServantProfile(
                slot=slot,
                svt_id=0,
                name=f"空位蹭羁绊({slot + 1}号位)",
                cost=0,
                trait_ids=frozenset(),
                is_support=False,
                is_full_bond=(slot in full_set),
                from_empty_slot=True,
                identified=False,
            )

    return [profiles_by_slot[s] for s in sorted(profiles_by_slot)]


# ---------------------------------------------------------------------------
# Trait Matching, Marginal Gain, and Exact 2D 0/1 Knapsack Optimizer
# ---------------------------------------------------------------------------


def effect_matches_servant(effect: BondCeEffect, servant: BondServantProfile) -> bool:
    """Return True if `servant` receives `effect`'s bond bonus."""
    if not effect.trait_groups:
        return True
    return any(
        all(tid in servant.trait_ids for tid in group) for group in effect.trait_groups
    )


def compute_ce_marginal_gain(
    spec: BondCeSpec,
    is_mlb: bool,
    servants: list[BondServantProfile],
    base_bond: int,
) -> tuple[float, list[int]]:
    """Compute total marginal bond points added across all eligible non-support non-full servants."""
    eff = spec.effect_for(is_mlb)
    if not eff.is_nonzero():
        return 0.0, []

    eligible = [s for s in servants if not s.is_support and not s.is_full_bond]
    if not eligible:
        return 0.0, []

    per_svt_gain = base_bond * (eff.rate_permille / 1000.0) + eff.add_flat
    matched_slots = [s.slot for s in eligible if effect_matches_servant(eff, s)]
    if not matched_slots:
        return 0.0, []

    if eff.target_self_only:
        return per_svt_gain, matched_slots[:1]
    return per_svt_gain * len(matched_slots), matched_slots


def build_preview_owned_pool(
    catalog: dict[int, BondCeSpec],
    *,
    include_4star: bool = True,
) -> list[ScannedOwnedCe]:
    """Build an idealized owned pool from `catalog` for offline preview (1 copy per unique series)."""
    pool: list[ScannedOwnedCe] = []
    seen_portrait = False
    seen_extreme = False
    for spec in sorted(catalog.values(), key=lambda s: s.ce_id):
        if spec.rarity == 4 and not include_4star:
            continue
        if spec.ce_id in PORTRAIT_SERIES_IDS:
            if seen_portrait:
                continue
            seen_portrait = True
        elif spec.name.startswith(EXTREME_SERIES_PREFIX):
            if seen_extreme:
                continue
            seen_extreme = True
        pool.append(ScannedOwnedCe(ce_id=spec.ce_id, is_mlb=True))
    return pool


def optimize_bond_ces(
    servants: list[BondServantProfile],
    target_slots: list[int],
    owned_ces: list[ScannedOwnedCe],
    catalog: dict[int, BondCeSpec],
    *,
    grand_reward_slots: list[int] | set[int] = (),
    excluded_ce_ids: list[int] | set[int] = (),
    blacklisted_ce_ids: list[int] | set[int] = (),
    available_cost_budget: int | None = None,
    base_bond: int = DEFAULT_BASE_BOND,
    atk_priority_slots: list[int] | set[int] = (),
    prefer_frontline_atk: bool = True,
    include_4star: bool = True,
) -> BondOptimizationResult:
    """Solve for the globally optimal set of bond CEs and assign high-ATK CEs to priority slots.

    Supports both normal COST-consuming slots (`target_slots`) and Grand Servant 0-COST
    Reward-Up CE slots (`grand_reward_slots`, 報酬アップ枠) in a single joint 0/1 Knapsack DP.

    Guarantees:
    1. Never picks a CE copy already consumed by `excluded_ce_ids` (remaining unselected pool).
    2. Strictly obeys `available_cost_budget` for normal slots while allowing `grand_reward_slots`
       to equip any bond CE at 0 COST (full ATK/HP still applies to the Grand Servant).
    3. Maximizes total marginal bond gain across non-support, non-full-bond servants,
       accurately trading off percentage CEs (+20%/+10%/+5%) vs fixed +50 CEs (COST 5)
       using `base_bond`.
    4. Breaks equal-bond ties in favor of default battle form, higher ATK tier
       (Pure ATK > Balanced > Pure HP), higher `atk_max`, and lower normal-slot COST.
    5. Assigns chosen CEs with highest ATK stats to `atk_priority_slots` first, then frontline
       slots (`0..2`) when `prefer_frontline_atk=True`, then remaining slots, while preserving
       normal-slot COST feasibility.
    """
    support_slots = {s.slot for s in servants if s.is_support}
    clean_slots = sorted({s for s in target_slots if 0 <= s < 6 and s not in support_slots})
    clean_grand_slots = sorted(
        {s for s in grand_reward_slots if 0 <= s < 6 and s not in support_slots}
    )
    eligible_servants = [s for s in servants if not s.is_support and not s.is_full_bond]
    eligible_slots = [s.slot for s in eligible_servants]
    servant_by_slot = {s.slot: s for s in servants}
    counted_servants = [
        {
            "slot": s.slot,
            "svt_id": s.svt_id,
            "name": s.name,
            "from_empty_slot": s.from_empty_slot,
            "identified": s.identified,
        }
        for s in eligible_servants
    ]
    warnings: list[str] = []

    if not clean_slots and not clean_grand_slots:
        return BondOptimizationResult(
            base_bond=base_bond,
            available_cost_budget=available_cost_budget,
            eligible_servant_slots=eligible_slots,
            counted_servants=counted_servants,
        )

    normal_cost_deficit = available_cost_budget is not None and available_cost_budget < 0
    if normal_cost_deficit and not clean_grand_slots:
        warnings.append(f"当前剩余可用 COST 不足（{available_cost_budget}），无法额外装备羁绊礼装")
        return BondOptimizationResult(
            base_bond=base_bond,
            available_cost_budget=available_cost_budget,
            eligible_servant_slots=eligible_slots,
            counted_servants=counted_servants,
            unallocated_slots=list(clean_slots),
            warnings=warnings,
        )
    if normal_cost_deficit and clean_slots:
        warnings.append(
            f"当前剩余可用 COST 不足（{available_cost_budget}），普通槽位无法装备羁绊礼装，"
            "仅计算冠位 0 COST 奖励槽"
        )

    # Subtract already-fixed CEs on non-replaced slots from the available owned copies
    blacklist_set = {int(cid) for cid in blacklisted_ce_ids}
    excluded_counts: dict[int, int] = {}
    for cid in excluded_ce_ids:
        excluded_counts[cid] = excluded_counts.get(cid, 0) + 1

    # Prefer keeping MLB copies when removing one copy consumed by another fixed slot
    ordered_owned = sorted(
        owned_ces,
        key=lambda o: (o.ce_id, not o.is_mlb, not o.is_equipped),
    )
    available_pool: list[tuple[BondCeSpec, bool]] = []
    for item in ordered_owned:
        if item.ce_id in blacklist_set:
            continue
        spec = catalog.get(item.ce_id)
        if spec is None:
            continue
        if spec.rarity == 4 and not include_4star:
            continue
        if excluded_counts.get(item.ce_id, 0) > 0:
            excluded_counts[item.ce_id] -= 1
            continue
        available_pool.append((spec, item.is_mlb))

    # Build physically selectable concrete form options per eligible servant (projected onto the
    # trait IDs actually referenced by bond CEs in `catalog`, so non-bond traits collapse cleanly).
    relevant_tids: set[int] = {
        tid
        for spec in catalog.values()
        for eff in (spec.mlb_effect, spec.non_mlb_effect)
        for grp in eff.trait_groups
        for tid in grp
    }
    servant_form_choices: list[tuple[BondServantProfile, list[ServantBondForm]]] = []
    for s in eligible_servants:
        def_form = next((f for f in s.forms if f.is_default), None)
        if def_form is None:
            def_form = ServantBondForm(
                form_key="default",
                label_cn="第3阶段" if s.limit_count >= 3 else f"第{max(1, s.limit_count)}阶段",
                trait_ids=s.trait_ids,
                is_default=True,
                is_costume=False,
            )
        dedup_forms: list[ServantBondForm] = [def_form]
        seen_proj: set[frozenset[int]] = {frozenset(def_form.trait_ids & relevant_tids)}
        for form in s.forms:
            if form is def_form or form.is_default:
                continue
            proj = frozenset(form.trait_ids & relevant_tids)
            if proj in seen_proj:
                continue
            seen_proj.add(proj)
            dedup_forms.append(form)
        servant_form_choices.append((s, dedup_forms))

    # Enumerate joint concrete party form combinations (always ≤ 64; typically 1..4 in FGO)
    if servant_form_choices:
        raw_combos = itertools.product(*(choices for _, choices in servant_form_choices))
        form_combos: list[tuple[ServantBondForm, ...]] = list(itertools.islice(raw_combos, 64))
    else:
        form_combos = [()]

    # Exact 3D 0/1 Knapsack DP solver for one concrete party form assignment:
    # dp[k_norm][k_free][used_norm_cost] = (DpScore, norm_indices, free_indices)
    DpScore = tuple[int, int, int, int]
    GlobalRank = tuple[int, int, int, int, int, int]
    best_global_rank: GlobalRank | None = None
    best_chosen_norm: list[tuple[BondCeSpec, bool, float, list[int]]] = []
    best_chosen_free: list[tuple[BondCeSpec, bool, float, list[int]]] = []
    best_combo: tuple[ServantBondForm, ...] = form_combos[0] if form_combos else ()
    any_candidates = False

    for combo in form_combos:
        if combo:
            form_by_slot = {
                svt.slot: chosen_form
                for (svt, _), chosen_form in zip(servant_form_choices, combo, strict=False)
            }
            eff_servants = [
                BondServantProfile(
                    slot=s.slot,
                    svt_id=s.svt_id,
                    name=s.name,
                    cost=s.cost,
                    trait_ids=form_by_slot[s.slot].trait_ids
                    if s.slot in form_by_slot
                    else s.trait_ids,
                    is_support=s.is_support,
                    is_full_bond=s.is_full_bond,
                    limit_count=s.limit_count,
                    from_empty_slot=s.from_empty_slot,
                    identified=s.identified,
                    forms=s.forms,
                )
                for s in servants
            ]
        else:
            eff_servants = servants

        candidates: list[tuple[BondCeSpec, bool, float, list[int]]] = []
        for spec, is_mlb in available_pool:
            gain, matched = compute_ce_marginal_gain(spec, is_mlb, eff_servants, base_bond)
            if gain <= 0.0 and not eligible_slots:
                eff = spec.effect_for(is_mlb)
                if not eff.trait_groups and eff.is_nonzero():
                    gain = base_bond * (eff.rate_permille / 1000.0) + eff.add_flat
                    matched = []
            if gain > 0.0:
                candidates.append((spec, is_mlb, gain, matched))

        if not candidates:
            continue
        any_candidates = True

        max_norm = 0 if normal_cost_deficit else min(len(clean_slots), len(candidates))
        max_free = min(len(clean_grand_slots), len(candidates))
        max_cost = (
            max(0, available_cost_budget)
            if available_cost_budget is not None
            else sum(sorted((c[0].cost for c in candidates), reverse=True)[:max_norm])
        )

        dp: list[list[dict[int, tuple[DpScore, tuple[int, ...], tuple[int, ...]]]]] = [
            [{} for _ in range(max_free + 1)] for _ in range(max_norm + 1)
        ]
        dp[0][0][0] = ((0, 0, 0, 0), (), ())

        for idx, (spec, _is_mlb, gain, _matched) in enumerate(candidates):
            ce_cost = max(0, spec.cost)
            can_norm = max_norm > 0 and ce_cost <= max_cost
            can_free = max_free > 0
            if not can_norm and not can_free:
                continue
            gain_milli = round(gain * 1000)
            atk_tier = spec.atk_tier
            atk_max = spec.atk_max

            for kn in range(max_norm, -1, -1):
                for kf in range(max_free, -1, -1):
                    cur_layer = dp[kn][kf]
                    if not cur_layer:
                        continue
                    cur_states = list(cur_layer.items())
                    # Branch 1: place in a normal COST-consuming slot
                    if can_norm and kn < max_norm:
                        nxt_norm = dp[kn + 1][kf]
                        for used_cost, (sc, n_ch, f_ch) in cur_states:
                            new_cost = used_cost + ce_cost
                            if new_cost > max_cost:
                                continue
                            new_sc: DpScore = (
                                sc[0] + gain_milli,
                                sc[1] + atk_tier,
                                sc[2] + atk_max,
                                sc[3] - ce_cost,
                            )
                            prev = nxt_norm.get(new_cost)
                            if prev is None or new_sc > prev[0]:
                                nxt_norm[new_cost] = (new_sc, (*n_ch, idx), f_ch)
                    # Branch 2: place in a Grand Servant 0-COST Reward-Up slot
                    if can_free and kf < max_free:
                        nxt_free = dp[kn][kf + 1]
                        for used_cost, (sc, n_ch, f_ch) in cur_states:
                            new_sc_f: DpScore = (
                                sc[0] + gain_milli,
                                sc[1] + atk_tier,
                                sc[2] + atk_max,
                                sc[3],
                            )
                            prev_f = nxt_free.get(used_cost)
                            if prev_f is None or new_sc_f > prev_f[0]:
                                nxt_free[used_cost] = (new_sc_f, n_ch, (*f_ch, idx))

        best_dp_score: DpScore = (-1, -1, -1, -999999)
        best_norm_indices: tuple[int, ...] = ()
        best_free_indices: tuple[int, ...] = ()
        for kn in range(max_norm + 1):
            for kf in range(max_free + 1):
                if kn == 0 and kf == 0:
                    continue
                for sc, n_ch, f_ch in dp[kn][kf].values():
                    if sc > best_dp_score:
                        best_dp_score = sc
                        best_norm_indices = n_ch
                        best_free_indices = f_ch

        if not best_norm_indices and not best_free_indices:
            continue

        # Equal bond gain strictly prefers default Stage 3 (and ascension stages over costumes)
        costume_switches = sum(1 for f in combo if not f.is_default and f.is_costume)
        asc_switches = sum(1 for f in combo if not f.is_default and not f.is_costume)
        global_rank: GlobalRank = (
            best_dp_score[0],
            -costume_switches,
            -asc_switches,
            best_dp_score[1],
            best_dp_score[2],
            best_dp_score[3],
        )
        if best_global_rank is None or global_rank > best_global_rank:
            best_global_rank = global_rank
            best_chosen_norm = [candidates[i] for i in best_norm_indices]
            best_chosen_free = [candidates[i] for i in best_free_indices]
            best_combo = combo

    if not eligible_slots and any_candidates:
        warnings.append("剧本内所有参战从者均已标记满绊或为空，将按全队通用羁绊加成优先推荐")

    if not any_candidates:
        warnings.append("未找到可提供正羁绊收益的剩余候选礼装")
        return BondOptimizationResult(
            base_bond=base_bond,
            available_cost_budget=available_cost_budget,
            eligible_servant_slots=eligible_slots,
            counted_servants=counted_servants,
            unallocated_slots=list(clean_slots),
            warnings=warnings,
        )

    if not best_chosen_norm and not best_chosen_free:
        warnings.append(
            f"在剩余 COST 上限（{available_cost_budget}）内无法装备任何候选羁绊礼装"
        )
        return BondOptimizationResult(
            base_bond=base_bond,
            available_cost_budget=available_cost_budget,
            eligible_servant_slots=eligible_slots,
            counted_servants=counted_servants,
            unallocated_slots=list(clean_slots),
            warnings=warnings,
        )

    chosen_all = list(best_chosen_norm) + list(best_chosen_free)

    # Record explicit form-adjustment hints for any servant whose winning form differs from default
    form_hints: list[dict[str, Any]] = []
    for (svt, choices), selected_form in zip(servant_form_choices, best_combo, strict=False):
        if selected_form.is_default or not choices:
            continue
        default_form = choices[0]
        def_prof = BondServantProfile(
            slot=svt.slot,
            svt_id=svt.svt_id,
            name=svt.name,
            cost=svt.cost,
            trait_ids=default_form.trait_ids,
        )
        sel_prof = BondServantProfile(
            slot=svt.slot,
            svt_id=svt.svt_id,
            name=svt.name,
            cost=svt.cost,
            trait_ids=selected_form.trait_ids,
        )
        triggered_ces: list[str] = []
        extra_gain = 0.0
        for spec, is_mlb, _gain, _matched in chosen_all:
            eff = spec.effect_for(is_mlb)
            sel_hit = effect_matches_servant(eff, sel_prof)
            def_hit = effect_matches_servant(eff, def_prof)
            per_svt = base_bond * (eff.rate_permille / 1000.0) + eff.add_flat
            if sel_hit and not def_hit:
                triggered_ces.append(spec.display_name)
                extra_gain += per_svt
            elif def_hit and not sel_hit:
                extra_gain -= per_svt
        if triggered_ces and extra_gain > 0.0:
            form_hints.append(
                {
                    "slot": svt.slot,
                    "svt_id": svt.svt_id,
                    "name": svt.name,
                    "recommended_form": selected_form.label_cn,
                    "is_costume": selected_form.is_costume,
                    "triggered_ces": triggered_ces,
                    "extra_bond_gain": round(extra_gain, 1),
                }
            )
            ce_str = "、".join(f"「{c}」" for c in triggered_ces)
            costume_note = "（若未解锁该灵衣则本次加成不生效）" if selected_form.is_costume else ""
            warnings.append(
                f"形态调整提示：{svt.slot + 1}号位「{svt.name}」需切换为【{selected_form.label_cn}】"
                f"{costume_note}，以吃满{ce_str}的羁绊加成（+{extra_gain:.0f}）"
            )

    # Step B: Assign highest-ATK CEs to highest-priority slots while strictly preserving
    # normal-slot COST feasibility (and saving COST on equal ATK).
    atk_prio_set = {s for s in atk_priority_slots if 0 <= s < 6}

    def _slot_atk_rank(slot: int, kind: BondSlotKind) -> tuple[int, int, int, int]:
        is_explicit_prio = 0 if slot in atk_prio_set else 1
        is_frontline = 0 if (prefer_frontline_atk and slot < 3) else 1
        is_grand = 0 if kind == "grand_reward" else 1
        return (is_explicit_prio, is_frontline, is_grand, slot)

    def _item_atk_key(
        item: tuple[BondCeSpec, bool, float, list[int]],
    ) -> tuple[int, int, int, float]:
        return (item[0].atk_tier, item[0].atk_max, item[0].atk_base, item[2])

    n_free = len(best_chosen_free)
    n_norm = len(best_chosen_norm)
    ordered_free_slots = sorted(
        clean_grand_slots, key=lambda s: _slot_atk_rank(s, "grand_reward")
    )[:n_free]
    ordered_norm_slots = sorted(
        clean_slots, key=lambda s: _slot_atk_rank(s, "normal")
    )[:n_norm]

    assignments: list[BondSlotAssignment] = []
    if n_free == 0:
        sorted_norm_items = sorted(best_chosen_norm, key=_item_atk_key, reverse=True)
        for slot, (spec, is_mlb, gain, matched) in zip(
            ordered_norm_slots, sorted_norm_items, strict=False
        ):
            assignments.append(
                BondSlotAssignment(
                    slot=slot,
                    ce=spec,
                    is_mlb=is_mlb,
                    marginal_gain=gain,
                    matched_slots=matched,
                    atk_priority_slot=(slot in atk_prio_set),
                    slot_kind="normal",
                    cost_free=False,
                )
            )
    else:
        # Enumerate all COST-feasible ways to partition `chosen_all` into (free_items, norm_items)
        # (<= C(6,1)=6 combinations in FGO) to jointly optimize ATK placement & normal COST savings.
        eff_budget = max(0, available_cost_budget) if available_cost_budget is not None else None
        all_target_order = sorted(
            [(s, "grand_reward") for s in ordered_free_slots]
            + [(s, "normal") for s in ordered_norm_slots],
            key=lambda sk: _slot_atk_rank(sk[0], sk[1]),
        )
        best_part_rank: tuple[Any, ...] | None = None
        best_part_assignments: list[BondSlotAssignment] = []

        for free_idxs in itertools.combinations(range(len(chosen_all)), n_free):
            free_idx_set = set(free_idxs)
            norm_items = [chosen_all[i] for i in range(len(chosen_all)) if i not in free_idx_set]
            norm_cost = sum(max(0, it[0].cost) for it in norm_items)
            if eff_budget is not None and norm_cost > eff_budget:
                continue
            free_items = sorted(
                (chosen_all[i] for i in free_idxs), key=_item_atk_key, reverse=True
            )
            norm_items_sorted = sorted(norm_items, key=_item_atk_key, reverse=True)

            paired: dict[tuple[int, BondSlotKind], tuple[BondCeSpec, bool, float, list[int]]] = {}
            for slot, it in zip(ordered_free_slots, free_items, strict=False):
                paired[(slot, "grand_reward")] = it
            for slot, it in zip(ordered_norm_slots, norm_items_sorted, strict=False):
                paired[(slot, "normal")] = it

            atk_profile = tuple(
                (paired[sk][0].atk_tier, paired[sk][0].atk_max, paired[sk][0].atk_base)
                for sk in all_target_order
            )
            part_rank = (*atk_profile, -norm_cost)
            if best_part_rank is None or part_rank > best_part_rank:
                best_part_rank = part_rank
                best_part_assignments = [
                    BondSlotAssignment(
                        slot=sk[0],
                        ce=paired[sk][0],
                        is_mlb=paired[sk][1],
                        marginal_gain=paired[sk][2],
                        matched_slots=paired[sk][3],
                        atk_priority_slot=(sk[0] in atk_prio_set),
                        slot_kind=sk[1],
                        cost_free=(sk[1] == "grand_reward"),
                    )
                    for sk in all_target_order
                ]

        assignments = best_part_assignments

    # Sort returned assignments by slot index (normal before grand_reward on same slot)
    assignments.sort(key=lambda a: (a.slot, 0 if a.slot_kind == "normal" else 1))

    # Generate explicit manual-apply hints for Grand Servant 0-COST Reward-Up CE assignments
    grand_reward_hints: list[dict[str, Any]] = []
    for a in assignments:
        if a.slot_kind != "grand_reward":
            continue
        prof = servant_by_slot.get(a.slot)
        grand_reward_hints.append(
            {
                "slot": a.slot,
                "svt_id": prof.svt_id if prof is not None else 0,
                "name": prof.name if prof is not None else f"{a.slot + 1}号位冠位",
                "ce_id": a.ce.ce_id,
                "ce_name": a.ce.display_name,
                "is_mlb": a.is_mlb,
                "atk_tier_label": a.ce.atk_tier_label,
                "marginal_gain": round(a.marginal_gain, 1),
                "already_equipped": False,
            }
        )

    allocated_norm_set = {a.slot for a in assignments if a.slot_kind == "normal"}
    unallocated = [s for s in clean_slots if s not in allocated_norm_set]
    if unallocated and available_cost_budget is not None:
        warnings.append(
            f"受剩余 COST 上限（{available_cost_budget}）限制，以下普通槽位暂未分配羁绊礼装："
            + "、".join(f"{s + 1} 号位" for s in unallocated)
        )

    return BondOptimizationResult(
        assignments=assignments,
        total_bond_gain=sum(a.marginal_gain for a in assignments),
        total_ce_cost=sum(a.effective_cost for a in assignments),
        available_cost_budget=available_cost_budget,
        base_bond=base_bond,
        eligible_servant_slots=eligible_slots,
        counted_servants=counted_servants,
        unallocated_slots=unallocated,
        form_hints=form_hints,
        grand_reward_hints=grand_reward_hints,
        warnings=warnings,
    )


def estimate_plan_fixed_cost(
    plan: BattlePlan,
    atlas_cache: AtlasCacheStore | None,
    *,
    replaced_slots: set[int],
    support_slot: int | None,
) -> int:
    """Estimate COST consumed by plan's own servants + non-replaced fixed CEs (for preview only)."""
    profiles = build_servant_profiles(plan, atlas_cache)
    total = 0
    regions: tuple[ServerRegion, ServerRegion] = (
        ("CN", "JP") if plan.server == "CN" else ("JP", "CN")
    )
    member_by_slot: dict[int, TeamMember] = {m.slot: m for m in plan.team}
    for prof in profiles:
        if prof.slot == support_slot or prof.is_support:
            continue
        total += prof.cost
        if prof.slot in replaced_slots:
            continue
        member = member_by_slot.get(prof.slot)
        if member is None or member.ce_id is None:
            continue
        ce_cost = 12
        if atlas_cache is not None:
            for reg in regions:
                ent = atlas_cache.get_entity("equip", member.ce_id, reg)
                if ent is not None:
                    raw_c = ent.load_meta().get("cost")
                    if isinstance(raw_c, int) and raw_c >= 0:
                        ce_cost = raw_c
                    break
        total += ce_cost
    return total


def build_default_bond_slots(plan: BattlePlan) -> list[int]:
    """Suggest default non-support, non-grand slots with unreviewed/empty CEs for bond CE replacement."""
    slots: list[int] = []
    for m in sorted(plan.team, key=lambda x: x.slot):
        if m.is_support or m.is_grand or not (0 <= m.slot < 6):
            continue
        if m.ce_id is None or not m.check_ce:
            slots.append(m.slot)
    return slots


def build_default_grand_reward_slots(plan: BattlePlan) -> list[int]:
    """Suggest default own Grand Servant slots whose Reward-Up CE slot can be bond-optimized."""
    slots: list[int] = []
    for m in sorted(plan.team, key=lambda x: x.slot):
        if m.is_support or not m.is_grand or not (0 <= m.slot < 6):
            continue
        if m.reward_ce_id is None or not m.check_reward_ce:
            slots.append(m.slot)
    return slots


def summary_dict(result: BondOptimizationResult) -> dict[str, Any]:
    return asdict(result)
