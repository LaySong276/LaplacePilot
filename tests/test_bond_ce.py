"""Unit & integration tests for Bond CE catalog, COST-constrained DP optimizer, OCR, and API."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.device.mapper import CoordinateMapper
from backend.core.engine.bond_ce import (
    BUILTIN_BOND_CE_MAP,
    BondServantProfile,
    ScannedOwnedCe,
    ServantDirectoryEntry,
    build_preview_owned_pool,
    build_servant_profiles,
    extract_servant_trait_ids,
    match_servant_in_directory,
    optimize_bond_ces,
    parse_bond_ce_from_atlas,
    resolve_plan_base_bond,
)
from backend.core.engine.team_builder import (
    TeamSyncConfig,
    TeamSyncPlan,
    TeamVision,
    build_team_sync_plan,
)
from backend.core.laplace.models import BattlePlan, QuestInfo, TeamMember
from backend.core.vision.ocr import parse_cost_fraction
from tests.test_team_builder import _write_synthetic_patch

# ---------------------------------------------------------------------------
# 1. Atlas Bond CE JSON Parser Tests
# ---------------------------------------------------------------------------


def test_parse_bond_ce_from_atlas_compound_or_and_event_exclusion() -> None:
    # 1) AND compound trait: Lawful (300) AND Good (303)
    lawful_good_json = {
        "id": 9407850,
        "name": "レポートチェック",
        "rarity": 5,
        "cost": 12,
        "atkBase": 0,
        "atkMax": 0,
        "hpBase": 750,
        "hpMax": 3000,
        "skills": [
            {
                "condLimitCount": 0,
                "functions": [
                    {
                        "funcType": "servantFriendshipUp",
                        "funcTargetType": "ptFull",
                        "functvals": [],
                        "overWriteTvalsList": [[{"id": 300}, {"id": 303}]],
                        "svals": [{"RateCount": 40}],
                    }
                ],
            },
            {
                "condLimitCount": 4,
                "functions": [
                    {
                        "funcType": "servantFriendshipUp",
                        "funcTargetType": "ptFull",
                        "functvals": [],
                        "overWriteTvalsList": [[{"id": 300}, {"id": 303}]],
                        "svals": [{"RateCount": 200}],
                    }
                ],
            },
        ],
    }
    spec = parse_bond_ce_from_atlas(lawful_good_json)
    assert spec is not None
    assert spec.mlb_effect.rate_permille == 200
    assert spec.non_mlb_effect.rate_permille == 40
    assert spec.mlb_effect.trait_groups == ((300, 303),)
    assert spec.atk_tier == 0

    # 2) OR trait: Evil (304) OR Star (203)
    or_json = {
        "id": 9408800,
        "name": "異星の神",
        "rarity": 5,
        "cost": 12,
        "atkBase": 500,
        "atkMax": 2000,
        "hpBase": 0,
        "hpMax": 0,
        "skills": [
            {
                "condLimitCount": 4,
                "functions": [
                    {
                        "funcType": "servantFriendshipUp",
                        "funcTargetType": "ptFull",
                        "functvals": [{"id": 304}, {"id": 203}],
                        "overWriteTvalsList": [],
                        "svals": [{"RateCount": 200}],
                    }
                ],
            }
        ],
    }
    or_spec = parse_bond_ce_from_atlas(or_json)
    assert or_spec is not None
    assert or_spec.mlb_effect.trait_groups == ((304,), (203,))
    assert or_spec.atk_tier == 2

    # 3) Event-restricted bond CE must be excluded
    event_json = {
        "id": 9405710,
        "name": "エンプティ・ガーデン",
        "rarity": 5,
        "cost": 12,
        "skills": [
            {
                "condLimitCount": 4,
                "functions": [
                    {
                        "funcType": "servantFriendshipUp",
                        "funcTargetType": "ptFull",
                        "functvals": [],
                        "overWriteTvalsList": [],
                        "svals": [{"EventId": 80349, "RateCount": 350}],
                    }
                ],
            }
        ],
    }
    assert parse_bond_ce_from_atlas(event_json) is None


# ---------------------------------------------------------------------------
# 2. Optimizer Tests: Traits, Full Bond, Remaining Pool, COST & +50, ATK Priority
# ---------------------------------------------------------------------------


def test_optimizer_maximizes_trait_bond_and_respects_full_bond_exclusion() -> None:
    # Party:
    # Slot 0 (front): Caster + Star + Neutral + Good (traits 104, 203, 302, 303)
    # Slot 1 (support): excluded from bond gain
    # Slot 2 (front): Caster + Lawful + Good (traits 104, 300, 303)
    # Slot 3 (back): Beast trait (2821)
    servants = [
        BondServantProfile(0, 504500, "Castoria", 16, frozenset({104, 203, 302, 303})),
        BondServantProfile(1, 504500, "Support", 16, frozenset({104, 203}), is_support=True),
        BondServantProfile(2, 501900, "Waver", 16, frozenset({104, 300, 303})),
        BondServantProfile(3, 604200, "Koyanskaya", 16, frozenset({2821})),
    ]
    owned = [
        ScannedOwnedCe(9401970, is_mlb=True),  # Lunchtime: +10% x 3 = 30%
        ScannedOwnedCe(9408060, is_mlb=True),  # Caster +20% x 2 = 40%
        ScannedOwnedCe(9407480, is_mlb=True),  # Beast +20% x 1 = 20%
        ScannedOwnedCe(9403520, is_mlb=True),  # Teatime +5% x 3 = 15%
    ]

    # Pick 2 slots (0, 3): Caster 20% (40%) + Lunchtime 10% (30%) = 70% beats Beast (20%)
    res = optimize_bond_ces(
        servants,
        target_slots=[0, 3],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        base_bond=1000,
    )
    chosen_ids = {a.ce.ce_id for a in res.assignments}
    assert chosen_ids == {9408060, 9401970}
    assert round(res.total_bond_gain) == 700

    # Now mark BOTH Casters (slot 0 & slot 2) as full bond -> only slot 3 (Beast) gains bond!
    # Beast +20% (200) + Lunchtime +10% (100) = 300 beats Caster +20% (0)!
    servants_full = [
        BondServantProfile(
            0, 504500, "Castoria", 16, frozenset({104, 203, 302, 303}), is_full_bond=True
        ),
        BondServantProfile(1, 504500, "Support", 16, frozenset({104, 203}), is_support=True),
        BondServantProfile(
            2, 501900, "Waver", 16, frozenset({104, 300, 303}), is_full_bond=True
        ),
        BondServantProfile(3, 604200, "Koyanskaya", 16, frozenset({2821})),
    ]
    res_full = optimize_bond_ces(
        servants_full,
        target_slots=[0, 3],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        base_bond=1000,
    )
    assert {a.ce.ce_id for a in res_full.assignments} == {9407480, 9401970}
    assert round(res_full.total_bond_gain) == 300


def test_optimizer_excludes_fixed_ces_and_balances_cost_vs_flat_50_portrait() -> None:
    servants = [
        BondServantProfile(0, 100100, "S1", 16, frozenset()),
        BondServantProfile(2, 100200, "S2", 16, frozenset()),
        BondServantProfile(3, 100300, "S3", 16, frozenset()),
    ]
    owned = [
        ScannedOwnedCe(9401970, is_mlb=True),  # Lunchtime +10% (COST 12)
        ScannedOwnedCe(9403990, is_mlb=True),  # Holmes +5% Pure ATK (COST 12)
        ScannedOwnedCe(9403520, is_mlb=True),  # Teatime +5% Pure HP (COST 12)
        ScannedOwnedCe(9400970, is_mlb=True),  # Portrait +50 flat (COST 5)
    ]

    # 1) Tight COST budget = 17 for 2 slots at base_bond=1318:
    # Cannot fit two 12-COST CEs (24 > 17), so must pick Lunchtime (12) + Portrait (5) = 17 COST!
    res_tight = optimize_bond_ces(
        servants,
        target_slots=[0, 3],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        available_cost_budget=17,
        base_bond=1318,
    )
    assert {a.ce.ce_id for a in res_tight.assignments} == {9401970, 9400970}
    assert res_tight.total_ce_cost == 17

    # 2) Low base_bond=600 (5% = 30 < 50): Portrait (+50) beats +5% Holmes (+30) even without COST cap!
    res_low = optimize_bond_ces(
        servants,
        target_slots=[0, 3],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        excluded_ce_ids=[9401970],  # Lunchtime already fixed on another slot!
        base_bond=600,
    )
    assert 9401970 not in {a.ce.ce_id for a in res_low.assignments}
    assert {a.ce.ce_id for a in res_low.assignments} == {9400970, 9403990}


def test_optimizer_atk_tiebreak_and_frontline_or_explicit_atk_slot_assignment() -> None:
    servants = [
        BondServantProfile(0, 100100, "Front1", 16, frozenset()),
        BondServantProfile(2, 100200, "Front3", 16, frozenset()),
        BondServantProfile(4, 100300, "Back5", 16, frozenset()),
    ]
    # All three give identical +5% bond:
    # - 9403990 Holmes: Pure ATK (500/2000, tier=2)
    # - 9404360 Gran Cavallo: Balanced (250/1000, tier=1)
    # - 9403520 Teatime: Pure HP (0/0, tier=0)
    owned = [
        ScannedOwnedCe(9403520, is_mlb=True),
        ScannedOwnedCe(9404360, is_mlb=True),
        ScannedOwnedCe(9403990, is_mlb=True),
    ]

    # Pick 2 slots (frontline 0 + backline 4): must prefer Holmes (tier 2) + Cavallo (tier 1) over Teatime!
    # And assign Pure ATK Holmes to frontline slot 0, Balanced Cavallo to backline slot 4.
    res_front = optimize_bond_ces(
        servants,
        target_slots=[0, 4],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        prefer_frontline_atk=True,
        base_bond=1318,
    )
    by_slot = {a.slot: a.ce.ce_id for a in res_front.assignments}
    assert by_slot == {0: 9403990, 4: 9404360}

    # Explicit ATK priority on backline slot 4 overrides default frontline preference!
    res_explicit = optimize_bond_ces(
        servants,
        target_slots=[0, 4],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        atk_priority_slots=[4],
        prefer_frontline_atk=True,
        base_bond=1318,
    )
    by_slot_exp = {a.slot: a.ce.ce_id for a in res_explicit.assignments}
    assert by_slot_exp == {4: 9403990, 0: 9404360}


# ---------------------------------------------------------------------------
# 3. OCR COST Parsing, Filter Label Matching & Box Scan Vision Tests
# ---------------------------------------------------------------------------


def test_parse_cost_fraction_and_bond_filter_label_matching() -> None:
    assert parse_cost_fraction("TOTAL COST 98/114") == (98, 114)
    assert parse_cost_fraction("９８／１１４") == (98, 114)
    assert parse_cost_fraction("118 / 114") == (118, 114)
    assert parse_cost_fraction("COST 84 | 112") == (84, 112)
    assert parse_cost_fraction("Lv.90") is None
    assert parse_cost_fraction("3/5") is None

    # Bond-up effect filter labels MUST match while Lv10 servant bond CE label MUST NOT match
    assert TeamVision._is_bond_up_filter_label("絆アップ") is True
    assert TeamVision._is_bond_up_filter_label("絆ポイント獲得量アップ") is True
    assert TeamVision._is_bond_up_filter_label("牵绊提升") is True
    assert TeamVision._is_bond_up_filter_label("羁绊加成") is True
    assert TeamVision._is_bond_up_filter_label("絆") is True
    assert TeamVision._is_bond_up_filter_label("絆礼装") is False
    assert TeamVision._is_bond_up_filter_label("羁绊礼装") is False
    assert TeamVision._is_bond_up_filter_label("牵绊礼装") is False
    assert TeamVision._is_bond_up_filter_label("NPチャージ") is False


def test_build_team_sync_plan_skips_bond_replaced_slots_and_scans_box_page(tmp_path: Path) -> None:
    plan = BattlePlan(
        plan_id="p-bond",
        name="Bond Sync Test",
        server="JP",
        team=[
            TeamMember(slot=0, svt_id=100100, ce_id=900100, check_ce=True),
            TeamMember(slot=1, svt_id=100101, ce_id=900101, is_support=True),
            TeamMember(slot=2, svt_id=100102, ce_id=900102, check_ce=True),
        ],
    )
    # Slot 2 is chosen for automatic bond CE replacement -> fixed CE sync should skip slot 2
    sync = build_team_sync_plan(
        plan,
        TeamSyncConfig(
            support_policy="keep",
            sync_ce=True,
            auto_bond_ce=True,
            bond_ce_slots=[2],
        ),
        game_support_slot=1,
        current_slots_svt={0: 100100, 1: None, 2: 100102, 3: None, 4: None, 5: None},
        current_slots_loaded={0: True, 1: True, 2: True, 3: False, 4: False, 5: False},
        current_ce_ok={0: False, 1: True, 2: False, 3: False, 4: False, 5: False},
        current_mc_ok=True,
    )
    assert isinstance(sync, TeamSyncPlan)
    assert [s for s, _ in sync.ces_to_pick] == [0]

    # Synthetic filtered CE Box page scan with 2 bond CEs (1 MLB, 1 non-MLB)
    cache = AtlasCacheStore(tmp_path / "idx.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    p1 = _write_synthetic_patch(tmp_path / "ce1.png", seed=11, size=(128, 128), cool_palette=True)
    p2 = _write_synthetic_patch(tmp_path / "ce2.png", seed=22, size=(128, 128), cool_palette=True)
    cache.upsert_asset("equip", 9401970, "equip_face", "equip_9401970", "http://x/1", p1)
    cache.upsert_asset("equip", 9403990, "equip_face", "equip_9403990", "http://x/2", p2)

    box_frame = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    img1 = cv2.imread(str(p1))
    img2 = cv2.imread(str(p2))
    assert img1 is not None and img2 is not None
    # Place Lunchtime (MLB: draw bright golden MLB star in bottom-right corner) at (220, 620)
    box_frame[620 : 620 + 128, 220 : 220 + 128] = img1
    cv2.circle(box_frame, (220 + 114, 620 + 114), 12, (20, 220, 250), -1)
    # Place Holmes (non-MLB) at (500, 620)
    box_frame[620 : 620 + 128, 500 : 500 + 128] = img2

    found, boxes = vision.scan_bond_ces_on_page(box_frame, [9401970, 9403990])
    assert len(boxes) == 2
    by_id = {f.ce_id: f for f in found}
    assert set(by_id.keys()) == {9401970, 9403990}
    assert by_id[9401970].is_mlb is True
    assert by_id[9403990].is_mlb is False


# ---------------------------------------------------------------------------
# 4. FastAPI Bond CE Preview Endpoint & Plan Persistence Tests
# ---------------------------------------------------------------------------


def test_bond_ce_preview_api_and_default_pool(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path / "data"))
    ctx = app.state.ctx
    # Seed Castoria meta (Caster + Star + Neutral + Good) in local Atlas cache
    ctx.atlas_service().cache.upsert_entity(
        "servant",
        504500,
        "JP",
        {
            "id": 504500,
            "name": "アルトリア・キャスター",
            "cost": 16,
            "traits": [
                {"id": 104, "name": "classCaster"},
                {"id": 203, "name": "attributeStar"},
                {"id": 302, "name": "alignmentNeutral"},
                {"id": 303, "name": "alignmentGood"},
            ],
        },
        name="アルトリア・キャスター",
        name_cn="阿尔托莉雅·卡斯特",
    )
    plan = BattlePlan(
        plan_id="plan-bond-api",
        name="API 羁绊测试",
        server="JP",
        quest=QuestInfo(quest_id=94000001, name_cn="90++测试", bond=1318),
        team=[
            TeamMember(slot=0, svt_id=504500, name_cn="C呆", ce_id=None, check_ce=False),
            TeamMember(slot=1, svt_id=504500, name_cn="助战C呆", is_support=True),
            TeamMember(slot=2, svt_id=504500, name_cn="副C呆", ce_id=None, check_ce=False),
        ],
    )
    ctx.plan_store.save(plan)

    # Preview pool collapses 10 portraits to 1 representative
    pool = build_preview_owned_pool(BUILTIN_BOND_CE_MAP, include_4star=True)
    portrait_count = sum(1 for p in pool if 9400970 <= p.ce_id <= 9401060)
    assert portrait_count == 1

    # Preview API includes 3 plan-empty non-support slots (3, 4, 5) by default -> 5 total counted servants!
    client = TestClient(app)
    resp = client.post(
        "/api/engine/bond-ce/preview",
        json={
            "plan_id": "plan-bond-api",
            "bond_ce_slots": [0, 2],
            "bond_full_slots": [],
            "bond_atk_priority_slots": [2],
            "bond_prefer_frontline_atk": True,
            "bond_include_4star": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["base_bond"] == 1318
    assert len(body["assignments"]) == 2
    assert len(body["counted_servants"]) == 5
    # With 5 non-full servants (2 Casters + 3 generic empty-slot bond farmers):
    # Lunchtime +10% x 5 = 50% beats Caster/Star/Neutral +20% x 2 = 40%!
    # So optimal 2 CEs are Lunchtime (9401970, Balanced) + Star/Evil +20% (9408800, Pure ATK)!
    # Pure ATK 9408800 must go to ATK-priority slot 2.
    by_slot = {a["slot"]: a for a in body["assignments"]}
    assert set(by_slot.keys()) == {0, 2}
    assert {a["ce_id"] for a in body["assignments"]} == {9401970, 9408800}
    assert by_slot[2]["ce_id"] == 9408800
    assert by_slot[2]["atk_priority_slot"] is True
    assert by_slot[2]["atk_tier"] == 2
    assert body["total_bond_gain"] > 1100

    # Marking empty slots 3, 4, 5 as full/empty excludes them -> only 2 Casters remain
    resp_excl = client.post(
        "/api/engine/bond-ce/preview",
        json={
            "plan_id": "plan-bond-api",
            "bond_ce_slots": [0, 2],
            "bond_full_slots": [3, 4, 5],
            "bond_atk_priority_slots": [2],
            "bond_prefer_frontline_atk": True,
            "bond_include_4star": True,
        },
    )
    assert resp_excl.status_code == 200
    body_excl = resp_excl.json()
    assert len(body_excl["counted_servants"]) == 2
    assert 9401970 not in {a["ce_id"] for a in body_excl["assignments"]}


def test_empty_slot_live_servants_change_optimal_ce_and_ascension_replaces_traits(
    tmp_path: Path,
) -> None:
    cache = AtlasCacheStore(tmp_path / "idx.sqlite", tmp_path / "assets")
    # Seed Kama-like ascension replacement: stage 0 has 2667 (child), stage 4 replaces without 2667
    kama_meta = {
        "id": 603700,
        "name": "カーマ",
        "className": "assassin",
        "cost": 16,
        "traits": [{"id": 105}, {"id": 2667}, {"id": 2858}],
        "ascensionAdd": {
            "individuality": {
                "ascension": {
                    "0": [{"id": 105}, {"id": 2667}, {"id": 2858}],
                    "4": [{"id": 105}, {"id": 2847}, {"id": 2858}],
                }
            }
        },
    }
    traits_asc4 = extract_servant_trait_ids(kama_meta, limit_count=4)
    assert 2667 not in traits_asc4
    assert 2847 in traits_asc4 and 105 in traits_asc4 and 2858 in traits_asc4

    # Quest base bond backfill from cached Atlas quest JSON when plan.quest.bond is None
    cache.upsert_entity("quest", 94000099, "JP", {"id": 94000099, "bond": 1636}, name="Test")
    plan = BattlePlan(
        plan_id="p-empty-live",
        name="3人本含后排蹭羁绊",
        server="JP",
        quest=QuestInfo(quest_id=94000099, name_cn="90++", bond=None),
        team=[
            TeamMember(slot=0, svt_id=504500, name_cn="C呆", class_name="caster"),
            TeamMember(slot=1, svt_id=504500, name_cn="助战C呆", is_support=True),
            TeamMember(slot=2, svt_id=501900, name_cn="孔明", class_name="caster"),
        ],
    )
    assert resolve_plan_base_bond(plan, cache) == 1636

    # Directory lookup by OCR text lines
    directory = {
        504500: ServantDirectoryEntry(
            504500, "アルトリア・キャスター", "阿尔托莉雅·卡斯特", "アルトリア・キャスター",
            "caster", 5, 16, (104, 203, 302, 303, 2858),
        ),
        501900: ServantDirectoryEntry(
            501900, "諸葛孔明〔エルメロイⅡ世〕", "诸葛孔明", "諸葛孔明〔エルメロイⅡ世〕",
            "caster", 5, 16, (104, 302, 303, 2858),
        ),
        604200: ServantDirectoryEntry(
            604200, "光のコヤンスカヤ", "光之高扬斯卡娅", "光のコヤンスカヤ",
            "assassin", 5, 16, (105, 2821, 2858),
        ),
    }
    hit = match_servant_in_directory(["アルトリア・キャスター"], directory)
    assert hit is not None and hit[0].svt_id == 504500

    # Case A: 3 backline empty slots occupied by unidentified non-Casters -> 5 total servants!
    # Lunchtime (+10% x 5 = 50%) MUST beat Caster +20% (+20% x 2 = 40%) for 1 target slot!
    profiles_generic = build_servant_profiles(
        plan,
        cache,
        support_slot=1,
        directory=directory,
        live_empty_slot_servants={3: None, 4: None, 5: None},
    )
    owned = [
        ScannedOwnedCe(9401970, is_mlb=True),  # Lunchtime +10%
        ScannedOwnedCe(9408060, is_mlb=True),  # Caster +20%
    ]
    res_generic = optimize_bond_ces(
        profiles_generic,
        target_slots=[0],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        base_bond=1000,
    )
    assert len(res_generic.counted_servants) == 5
    assert res_generic.assignments[0].ce.ce_id == 9401970
    assert round(res_generic.total_bond_gain) == 500

    # Case B: Empty slot 3 is identified as a 3rd Caster -> Caster +20% (3 x 20% = 60%) beats Lunchtime (50%)!
    extra_caster = BondServantProfile(
        slot=3, svt_id=500800, name="梅林", cost=16, trait_ids=frozenset({104, 2858})
    )
    profiles_ident = build_servant_profiles(
        plan,
        cache,
        support_slot=1,
        directory=directory,
        live_empty_slot_servants={3: extra_caster, 4: None, 5: None},
    )
    res_ident = optimize_bond_ces(
        profiles_ident,
        target_slots=[0],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        base_bond=1000,
    )
    assert res_ident.assignments[0].ce.ce_id == 9408060
    assert round(res_ident.total_bond_gain) == 600


def test_parse_slot_cost_pair_and_unknown_ce_freed_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Team card 'COST svt+ce' parsing and visual CE-occupied fallback for freed COST."""
    from backend.core.device.mapper import CoordinateMapper
    from backend.core.engine.team_builder import TeamVision
    from backend.core.vision.ocr import LocalOcrEngine, parse_slot_cost_pair

    assert parse_slot_cost_pair("COST 16+12") == (16, 12)
    assert parse_slot_cost_pair("消耗值 7+0") == (7, 0)
    assert parse_slot_cost_pair("12＋9") == (12, 9)
    assert parse_slot_cost_pair("0") is None
    from backend.core.vision.ocr import parse_cost_fraction

    assert parse_cost_fraction("112/11,5") == (112, 115)
    assert parse_cost_fraction("109 / 115") == (109, 115)

    cache = AtlasCacheStore(tmp_path / "idx.sqlite", tmp_path / "assets")
    mapper = CoordinateMapper("JP", screen_size=(1920, 1080))
    vision = TeamVision(mapper, cache)

    # Empty gray CE box vs vivid equipped CE box
    frame = np.full((1080, 1920, 3), 48, dtype=np.uint8)
    assert vision.is_team_ce_slot_equipped(frame, 4) is False

    rng = np.random.default_rng(42)
    sx4 = vision.battle_vision.TEAM_SLOT_X[4]
    ce_art = rng.integers(30, 240, size=(120, 240, 3), dtype=np.uint8)
    ce_art[:, :, 0] = 220
    frame[655:775, sx4 + 20 : sx4 + 260] = ce_art
    assert vision.is_team_ce_slot_equipped(frame, 4) is True

    # OCR reading '16+12' on Slot 4 card returns exact CE cost 12
    monkeypatch.setattr(
        LocalOcrEngine,
        "read_boxes",
        classmethod(lambda cls, img, server="JP": [("16+12", (10, 5, 110, 35), 0.99)]),
    )
    assert vision.read_team_slot_ce_cost(frame, 4) == 12


def test_extract_trait_add_kemono_and_schema_version_invalidation(tmp_path: Path) -> None:
    """Permanent `traitAdd` (eventId=0, e.g. 2821 Beast-like on Tamamo/Melusine/Asterios) must be parsed."""
    import json
    import time

    from backend.core.engine.bond_ce import (
        SERVANT_DIRECTORY_SCHEMA_VERSION,
        load_servant_directory,
        save_servant_directory,
        servant_directory_cache_path,
    )

    tamamo_meta = {
        "id": 500300,
        "name": "玉藻の前",
        "className": "caster",
        "cost": 16,
        "traits": [{"id": 104}, {"id": 304}, {"id": 2632}, {"id": 2858}],
        "traitAdd": [
            {
                "idx": 1,
                "trait": [{"id": 2821, "name": "havingAnimalsCharacteristics"}],
                "limitCount": -1,
                "eventId": 0,
            },
            {
                "idx": 8047201,
                "trait": [{"id": 2900, "name": "unknown"}],
                "limitCount": -1,
                "eventId": 80472,  # Temporary event trait — must be ignored!
            },
        ],
    }
    tids = extract_servant_trait_ids(tamamo_meta, limit_count=4)
    assert 2821 in tids
    assert 304 in tids
    assert 2900 not in tids

    # Full 5-servant Beast-like team (~兽科队~): NFF Love (9407480, 5/5 = +1318, Pure ATK 2000)
    # + Alien God (9408800, 4/5 = +1054, Pure ATK 2000) -> +2372, NFF Love on ATK-priority slot 4!
    servants = [
        BondServantProfile(0, 3300100, "德拉科", 16, frozenset({2821, 304})),
        BondServantProfile(1, 2801400, "助战", 0, frozenset(), is_support=True),
        BondServantProfile(2, 500300, "玉藻前", 16, tids),
        BondServantProfile(3, 405900, "リリス", 16, frozenset({2821, 103, 301, 2858})),
        BondServantProfile(4, 304800, "妖兰", 16, frozenset({2821, 304, 2780, 2858})),
        BondServantProfile(5, 700900, "阿斯忒里俄斯", 3, frozenset({2821, 304, 106, 301, 2858})),
    ]
    owned = [
        ScannedOwnedCe(9403520, is_mlb=True),  # Teatime
        ScannedOwnedCe(9403990, is_mlb=True),  # Holmes
        ScannedOwnedCe(9407480, is_mlb=True),  # NFF Love (Beast-like +20%, Pure ATK 2000)
        ScannedOwnedCe(9408800, is_mlb=True),  # Alien God (Evil/Star +20%, Pure ATK 2000)
        ScannedOwnedCe(9408990, is_mlb=True),  # Man of Chaldea
    ]
    res = optimize_bond_ces(
        servants,
        target_slots=[3, 4, 5],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        available_cost_budget=24,
        base_bond=1318,
        atk_priority_slots=[4],
        prefer_frontline_atk=True,
        include_4star=False,
    )
    by_slot = {a.slot: a for a in res.assignments}
    assert set(by_slot.keys()) == {3, 4}
    assert by_slot[4].ce.ce_id == 9407480  # NFF Love on explicit ATK priority slot 5 (index 4)
    assert by_slot[3].ce.ce_id == 9408800  # Alien God on slot 4 (index 3)
    assert res.unallocated_slots == [5]    # Slot 6 (index 5) unallocated -> must be unequipped first
    assert round(res.total_bond_gain) == 2372

    # Schema version check: v1 cached servant directory refreshes when max_age_seconds is provided
    legacy_path = servant_directory_cache_path(tmp_path, "JP")
    legacy_path.write_text(
        json.dumps(
            {
                "server": "JP",
                "fetched_at": time.time(),
                "items": [
                    {
                        "svt_id": 500300,
                        "name": "玉藻の前",
                        "trait_ids": [104, 304],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_servant_directory(tmp_path, "JP", max_age_seconds=3600) == {}
    # Offline load (max_age_seconds=None) still works as graceful fallback
    assert 500300 in load_servant_directory(tmp_path, "JP", max_age_seconds=None)

    save_servant_directory(
        tmp_path,
        "JP",
        {
            500300: ServantDirectoryEntry(
                500300, "玉藻の前", "玉藻前", "玉藻の前", "caster", 5, 16, (104, 304, 2821)
            )
        },
    )
    reloaded = load_servant_directory(tmp_path, "JP", max_age_seconds=3600)
    assert 500300 in reloaded and 2821 in reloaded[500300].trait_ids
    saved_raw = json.loads(legacy_path.read_text(encoding="utf-8"))
    assert saved_raw["schema_version"] == SERVANT_DIRECTORY_SCHEMA_VERSION


def test_ascension_costume_entries_never_grant_has_costume_trait_2780() -> None:
    """Atlas `basic_servant.json` lists ordinary Ascension 1/2/3 sprites under `costume` with
    `id=0,1,3` and `costumeCollectionNo=0`; only real Spiritron Dresses (`costumeCollectionNo>0`)
    may grant trait 2780 ('持有灵衣')."""
    tiamat_basic = {
        "id": 1001600,
        "name": "ラーヴァ／ティアマト",
        "className": "alterEgo",
        "traits": [{"id": 2821, "name": "havingAnimalsCharacteristics"}, {"id": 304}],
        "costume": {
            "1001600": {"id": 0, "costumeCollectionNo": 0, "shortName": ""},
            "1001610": {"id": 1, "costumeCollectionNo": 0, "shortName": ""},
            "1001620": {"id": 3, "costumeCollectionNo": 0, "shortName": ""},
        },
    }
    koyan_basic = {
        "id": 604200,
        "name": "光のコヤンスカヤ",
        "className": "assassin",
        "traits": [{"id": 304}],
        "costume": {
            "604200": {"id": 0, "costumeCollectionNo": 0, "shortName": ""},
            "604210": {"id": 1, "costumeCollectionNo": 0, "shortName": ""},
            "604230": {"id": 11, "costumeCollectionNo": 98, "shortName": "ＮＦＦバニー"},
        },
    }
    assert 2780 not in extract_servant_trait_ids(tiamat_basic)
    assert 2780 in extract_servant_trait_ids(koyan_basic)


def test_joint_form_optimizer_ascension_costume_hints_and_mutual_exclusion() -> None:
    """Plan B joint-form optimizer:
    1) Switches Tonelico to Stage 1 ('第1阶段') when '检查报告' increases bond gain.
    2) Switches Scathach to Bunny costume when '来自ＮＦＦ的爱' increases bond gain.
    3) Never double-counts mutually exclusive forms (Miyu cannot be both Good & Evil in one battle).
    4) Emits zero form hints when default Stage 3 ties for maximum bond gain.
    """
    from backend.core.engine.bond_ce import extract_servant_bond_forms

    tonelico_meta = {
        "id": 505300,
        "name": "雨の魔女トネリコ",
        "className": "caster",
        "traits": [{"id": 2}, {"id": 104}, {"id": 300}, {"id": 2858}],
        "ascensionAdd": {
            "individuality": {
                "ascension": {
                    "0": [{"id": 2}, {"id": 104}, {"id": 300}, {"id": 303}, {"id": 2858}],
                    "1": [{"id": 2}, {"id": 104}, {"id": 300}, {"id": 2858}],
                    "2": [{"id": 2}, {"id": 104}, {"id": 300}, {"id": 2858}],
                    "3": [{"id": 2}, {"id": 104}, {"id": 300}, {"id": 2858}],
                    "4": [{"id": 2}, {"id": 104}, {"id": 300}, {"id": 2858}],
                }
            }
        },
    }
    scathach_meta = {
        "id": 301300,
        "name": "スカサハ",
        "className": "lancer",
        "traits": [{"id": 2}, {"id": 102}, {"id": 203}, {"id": 302}, {"id": 303}, {"id": 2780}, {"id": 2858}],
        "ascensionAdd": {
            "individuality": {
                "ascension": {},
                "costume": {
                    "301330": [
                        {"id": 2}, {"id": 102}, {"id": 203}, {"id": 302}, {"id": 303},
                        {"id": 2780}, {"id": 2821}, {"id": 2858},
                    ],
                },
            }
        },
    }
    miyu_meta = {
        "id": 306000,
        "name": "美遊・エーデルフェルト",
        "className": "lancer",
        "traits": [{"id": 2}, {"id": 102}, {"id": 300}, {"id": 303}, {"id": 2654}, {"id": 2858}],
        "ascensionAdd": {
            "individuality": {
                "ascension": {
                    "0": [{"id": 2}, {"id": 102}, {"id": 300}, {"id": 303}, {"id": 2654}, {"id": 2858}],
                    "1": [{"id": 2}, {"id": 102}, {"id": 300}, {"id": 303}, {"id": 2654}, {"id": 2858}],
                    "2": [{"id": 2}, {"id": 102}, {"id": 300}, {"id": 303}, {"id": 2654}, {"id": 2858}],
                    "3": [{"id": 2}, {"id": 102}, {"id": 300}, {"id": 304}, {"id": 2654}, {"id": 2858}],
                    "4": [{"id": 2}, {"id": 102}, {"id": 300}, {"id": 304}, {"id": 2654}, {"id": 2858}],
                }
            }
        },
    }

    ton_forms = extract_servant_bond_forms(tonelico_meta, default_limit_count=4)
    sca_forms = extract_servant_bond_forms(
        scathach_meta, default_limit_count=4, costume_names={301330: "刺し穿つバニー"}
    )
    miyu_forms = extract_servant_bond_forms(miyu_meta, default_limit_count=4)
    assert len(ton_forms) == 2 and ton_forms[0].is_default and ton_forms[1].label_cn == "第1阶段"
    assert len(sca_forms) == 2 and sca_forms[1].is_costume and "刺し穿つバニー" in sca_forms[1].label_cn

    # 1) Tonelico + Scathach with 2 slots: NFF Love (Beast) + Report Check (Lawful+Good)
    servants = [
        BondServantProfile(0, 505300, "雨之魔女托内莉可", 16, ton_forms[0].trait_ids, forms=ton_forms),
        BondServantProfile(1, 301300, "斯卡哈", 16, sca_forms[0].trait_ids, forms=sca_forms),
        BondServantProfile(2, 3300100, "德拉科", 16, frozenset({2, 2821, 304})),
    ]
    owned = [
        ScannedOwnedCe(9407480, is_mlb=True),  # NFF Love (Beast +20% -> Draco + Bunny Scathach = 2)
        ScannedOwnedCe(9407850, is_mlb=True),  # Report Check (Lawful+Good +20% -> Stage-1 Tonelico = 1)
        ScannedOwnedCe(9401970, is_mlb=True),  # Lunchtime (+10% -> 3 -> 30% > 20%)
        ScannedOwnedCe(9403990, is_mlb=True),  # Holmes (+5% -> 3 -> 15% < 20%)
    ]
    res = optimize_bond_ces(
        servants,
        target_slots=[0, 1, 2],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        base_bond=1000,
        include_4star=False,
    )
    chosen_ids = {a.ce.ce_id for a in res.assignments}
    # NFF Love (+400 via Bunny Scathach + Draco) + Lunchtime (+300) + Report Check (+200 via Stage-1 Tonelico) = +900!
    assert chosen_ids == {9407480, 9401970, 9407850}
    assert round(res.total_bond_gain) == 900
    hints_by_svt = {h["svt_id"]: h for h in res.form_hints}
    assert 505300 in hints_by_svt and hints_by_svt[505300]["recommended_form"] == "第1阶段"
    assert hints_by_svt[505300]["is_costume"] is False
    assert 301300 in hints_by_svt and "刺し穿つバニー" in hints_by_svt[301300]["recommended_form"]
    assert hints_by_svt[301300]["is_costume"] is True

    # 2) Mutual-exclusion test: solo Miyu with Report Check (Lawful+Good) + Alien God (Evil)
    # Miyu CANNOT be both Good (Stage 1~2) and Evil (Stage 3) simultaneously -> max gain is 200 (not 400)!
    res_miyu = optimize_bond_ces(
        [BondServantProfile(0, 306000, "美游", 16, miyu_forms[0].trait_ids, forms=miyu_forms)],
        target_slots=[0, 1],
        owned_ces=[
            ScannedOwnedCe(9407850, is_mlb=True),  # Report Check (Lawful+Good +20%)
            ScannedOwnedCe(9408800, is_mlb=True),  # Alien God (Evil +20%)
            ScannedOwnedCe(9401970, is_mlb=True),  # Lunchtime (+10%)
        ],
        catalog=BUILTIN_BOND_CE_MAP,
        base_bond=1000,
        include_4star=False,
    )
    # Stage 3 (default, Evil) + Alien God (+200) + Lunchtime (+100) = 300, ZERO form hints (default ties Stage 1~2!)
    assert round(res_miyu.total_bond_gain) == 300
    assert {a.ce.ce_id for a in res_miyu.assignments} == {9408800, 9401970}
    assert res_miyu.form_hints == []


def test_grand_reward_zero_cost_3d_knapsack_and_blacklist(tmp_path: Path) -> None:
    """P1: Joint 3D DP places heavy 5★ CE into 0-COST Grand Reward slot & optimizes ATK placement."""
    # All-Saber Grand Duel party (5 own Sabers, Lawful+Good, base bond 4748)
    sabers = [
        BondServantProfile(s, 100100 + s, f"剑阶{s + 1}", 16, frozenset({100, 300, 303, 2858}))
        for s in (0, 2, 3, 4, 5)
    ]
    owned = [
        ScannedOwnedCe(9409320, is_mlb=True),  # 流转的剑圣 (Saber +20%, COST 12, Pure ATK 2000)
        ScannedOwnedCe(9407850, is_mlb=True),  # 检查报告 (Lawful+Good +20%, COST 12, Pure HP)
        ScannedOwnedCe(9401970, is_mlb=True),  # 迦勒底午餐时光 (+10%, COST 12, Balanced 1000)
        ScannedOwnedCe(9400970, is_mlb=True),  # 英灵肖像 (+50, COST 5, 500 ATK)
    ]

    # Case A: Tight normal budget = 17, 1 Grand Reward slot (slot 0, ATK prio) + 2 normal slots (3, 4).
    # Without 0-COST Grand slot, budget 17 only fits 12+5 (2 CEs).
    # With 0-COST Grand Reward slot, we fit ALL THREE:
    # - Grand slot 0 (0 COST, ATK prio) -> 流转的剑圣 (12 COST -> 0 effective, Pure ATK 2000!)
    # - Normal slot 3 (COST 12) -> 检查报告 (+20% x 5 = +4748, Pure HP) or 肖像 (500 ATK)
    # - Normal slot 4 (COST 5)  -> 英灵肖像 (+50 x 5 = +250, 500 ATK)
    res = optimize_bond_ces(
        sabers,
        target_slots=[3, 4],
        grand_reward_slots=[0],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        available_cost_budget=17,
        base_bond=4748,
        atk_priority_slots=[0],
        prefer_frontline_atk=True,
        include_4star=True,
    )
    assert len(res.assignments) == 3
    assert res.total_ce_cost == 17  # 0 (Grand Reward) + 12 + 5 = 17 <= 17!
    by_key = {(a.slot, a.slot_kind): a for a in res.assignments}
    assert (0, "grand_reward") in by_key
    assert by_key[(0, "grand_reward")].ce.ce_id == 9409320  # Pure ATK 2000 on Grand DPS!
    assert by_key[(0, "grand_reward")].cost_free is True
    assert by_key[(0, "grand_reward")].effective_cost == 0
    assert {by_key[(3, "normal")].ce.ce_id, by_key[(4, "normal")].ce.ce_id} == {9407850, 9400970}
    # Balanced 500 ATK Portrait beats Pure HP Report Check on earlier normal slot 3
    assert by_key[(3, "normal")].ce.ce_id == 9400970
    assert by_key[(4, "normal")].ce.ce_id == 9407850
    assert len(res.grand_reward_hints) == 1
    assert res.grand_reward_hints[0]["slot"] == 0
    assert res.grand_reward_hints[0]["ce_id"] == 9409320
    assert res.grand_reward_hints[0]["already_equipped"] is False

    # Case B: Zero normal budget (0) still fills Grand Reward slot at 0 COST while normal slots stay unallocated
    res_zero = optimize_bond_ces(
        sabers,
        target_slots=[3, 4],
        grand_reward_slots=[0],
        owned_ces=owned,
        catalog=BUILTIN_BOND_CE_MAP,
        available_cost_budget=0,
        base_bond=4748,
        include_4star=True,
    )
    assert len(res_zero.assignments) == 1
    assert res_zero.assignments[0].slot_kind == "grand_reward"
    assert res_zero.assignments[0].ce.ce_id == 9409320
    assert res_zero.total_ce_cost == 0
    assert res_zero.unallocated_slots == [3, 4]

    # Case C: Blacklisted CE is completely excluded even if player owns 2 copies
    res_bl = optimize_bond_ces(
        sabers,
        target_slots=[3],
        grand_reward_slots=[0],
        owned_ces=[
            ScannedOwnedCe(9409320, is_mlb=True),
            ScannedOwnedCe(9409320, is_mlb=False),
            ScannedOwnedCe(9407850, is_mlb=True),
            ScannedOwnedCe(9401970, is_mlb=True),
        ],
        catalog=BUILTIN_BOND_CE_MAP,
        blacklisted_ce_ids=[9409320],
        base_bond=4748,
        include_4star=False,
    )
    assert 9409320 not in {a.ce.ce_id for a in res_bl.assignments}
    assert {a.ce.ce_id for a in res_bl.assignments} == {9407850, 9401970}


def test_grand_preview_api_excludes_locked_grand_reward_ce_and_supports_zero_cost_opt(
    tmp_path: Path,
) -> None:
    """P0+P1 API: preview protects locked Grand `reward_ce_id` and jointly solves checked Grand Reward slot."""
    from fastapi.testclient import TestClient

    from backend.api.app import create_app
    from backend.config import AppSettings
    from backend.core.laplace.models import QuestInfo

    settings = AppSettings(data_dir=tmp_path / "data")
    app = create_app(settings)
    ctx = app.state.ctx
    atlas = ctx.atlas_service()
    atlas.cache.upsert_entity(
        "servant",
        100100,
        "JP",
        {"id": 100100, "name": "アルトリア", "className": "saber", "cost": 16, "traits": [{"id": 100}, {"id": 300}, {"id": 303}, {"id": 2858}]},
    )
    plan = BattlePlan(
        plan_id="plan-grand-saber",
        name="剑阶冠位研钻战",
        server="JP",
        quest=QuestInfo(quest_id=94099901, name_cn="冠位研钻战·剑", bond=4748),
        team=[
            TeamMember(
                slot=0,
                svt_id=100100,
                name_cn="呆毛王(冠位)",
                class_name="saber",
                is_grand=True,
                ce_id=9400140,  # Black Grail
                reward_ce_id=9409320,  # 流转的剑圣 locked on Grand Reward slot
                check_reward_ce=True,
            ),
            TeamMember(slot=1, svt_id=100100, name_cn="助战冠位", is_support=True, is_grand=True),
            TeamMember(slot=2, svt_id=100100, name_cn="副剑", class_name="saber", ce_id=None, check_ce=False),
        ],
    )
    ctx.plan_store.save(plan)
    client = TestClient(app)

    # 1) When Grand Reward slot is NOT checked for optimization, locked `reward_ce_id=9409320`
    # MUST be excluded so normal slot 2 never duplicates/steals it!
    resp_locked = client.post(
        "/api/engine/bond-ce/preview",
        json={
            "plan_id": "plan-grand-saber",
            "bond_ce_slots": [2],
            "bond_grand_reward_slots": [],
            "bond_full_slots": [3, 4, 5],
            "bond_atk_priority_slots": [],
            "bond_prefer_frontline_atk": True,
            "bond_include_4star": False,
        },
    )
    assert resp_locked.status_code == 200
    body_locked = resp_locked.json()
    assert len(body_locked["assignments"]) == 1
    assert body_locked["assignments"][0]["slot"] == 2
    assert body_locked["assignments"][0]["ce_id"] != 9409320

    # 1b) P2 W-bond Grand: explicitly including Grand slot 0 in `bond_ce_slots` + `bond_grand_reward_slots`
    # assigns BOTH Slot 0 normal (12 COST) and Slot 0 grand_reward (0 COST)!
    resp_double = client.post(
        "/api/engine/bond-ce/preview",
        json={
            "plan_id": "plan-grand-saber",
            "bond_ce_slots": [0, 2],
            "bond_grand_reward_slots": [0],
            "bond_full_slots": [3, 4, 5],
            "bond_atk_priority_slots": [0],
            "bond_prefer_frontline_atk": True,
            "bond_include_4star": False,
        },
    )
    assert resp_double.status_code == 200
    body_double = resp_double.json()
    assert len(body_double["assignments"]) == 3
    assert body_double["total_ce_cost"] == 24  # Two normal slots (0 & 2) + one 0-COST Grand Reward!

    # 2) When Grand Reward slot 0 IS checked + Teatime (9403520) blacklisted,
    # slot 0 gets `grand_reward` (cost_free=True) and `9409320` is released back to the pool!
    resp_grand = client.post(
        "/api/engine/bond-ce/preview",
        json={
            "plan_id": "plan-grand-saber",
            "bond_ce_slots": [2],
            "bond_grand_reward_slots": [0],
            "bond_full_slots": [3, 4, 5],
            "bond_atk_priority_slots": [0],
            "bond_excluded_ce_ids": [9403520],
            "bond_prefer_frontline_atk": True,
            "bond_include_4star": False,
        },
    )
    assert resp_grand.status_code == 200
    body_grand = resp_grand.json()
    assert len(body_grand["assignments"]) == 2
    by_kind = {a["slot_kind"]: a for a in body_grand["assignments"]}
    assert by_kind["grand_reward"]["slot"] == 0
    assert by_kind["grand_reward"]["cost_free"] is True
    assert by_kind["grand_reward"]["effective_cost"] == 0
    assert by_kind["grand_reward"]["ce_id"] == 9409320
    assert body_grand["total_ce_cost"] == 12  # Only normal slot 2 counts toward party COST!
    assert len(body_grand["grand_reward_hints"]) == 1
    assert body_grand["excluded_ces"] == [{"ce_id": 9403520, "ce_name": "迦勒底午茶时光"}]
