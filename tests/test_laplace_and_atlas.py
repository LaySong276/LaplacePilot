"""Unit tests for M1: Chaldea Laplace decoder/compiler and Atlas cache/analyzer."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.core.atlas.analyzer import (
    analyze_skill_functions,
    extract_equip_assets,
    extract_mc_assets,
    extract_servant_assets,
    select_servant_skill_json,
)
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.atlas.service import AtlasMetadataProvider
from backend.core.laplace import (
    EnemyTargetAction,
    LaplaceCompiler,
    LaplaceDecodeError,
    OrderChangeAction,
    SkillAction,
    decode_laplace_share,
)

SAMPLE_SHARE_URL = (
    "https://link.chaldea.center/laplace/share?data=GH4sIAAAAAAACCsVX227bOBD9l3k-C_Cq29vabdECeWqy"
    "T4VRMBZjE5YlRaIMBIH_fUHKt4W3zrpNvZBhaYgZDuecMyP7ldaungyuKqnIpQSZtt2buQA9D7b3VLySCyuKJ4qzDNQu"
    "TW-p4CBb2_XLZ9MvqSD-nSUq_f4oOc8fJW1BTetdU_dhg7VbLP3LdGlcTYXvBgsqXW8eK_txY2tPxZOpegtqG1f7yfD0"
    "1FNRD1UF6t16qIy3f7qDU8z61Xj7Vzt6bUHemnVIVJu13YeuX3rv5tOmtPEIB-tLSYVioMpubEVFHo5af3K2Ku83vqfi2"
    "yv1Gx-8pGSMs-Dq1s5PmyEcVYH6lauqL2XwFYJpqRmkzhLGIARLpGaznc_dJvhwhviZRYRtXY7LcTVeM5Avjwl5MO82V"
    "GhQtaGCCwYyfvWpGagQLBxo2Z4Y81hSrpjM82jeheNOOmtWe7TnNuwXa7HPg2v5kdZdVHUWU40RW1A_tG3T-YeX1lJBd"
    "VNbAs0r0_eTxnTlB-NN2G_RmbqcNHX5MaS4DwBMl6Ze2AN1x5j758F0NqIDAQkFjQQpMuQRLA4uwCW4AtfgCXgKnoHnE"
    "AyCQwgICaEgNEQCkUJkEDkkg-SQAlJCKkgNmUCmkBlkDsWgOJSAklAKSkMlUClUBpVDM2gOLaAltILW0Al0Cp1B50gYE"
    "o5EzDAWOv2XWma7Eu-98S7oLS5utzhIKmFKXFZUzrTWDDlLxluqL-hplE3c9KAaPlKXn4jmqJgzfeyZiQI5k8fYSdW5f"
    "8jwA2mcVCsyxtUbDZRyGQoVKVdqvGv1nztovE6gGDNewoJrcYSD_7OBsoz9RAONUVc20HYGejTz1dDupk6E-vA124JKW"
    "9mF8WF8bUFmvhun317JjxtFhAgB7cjdaIenk9nbVubFdg-mW9jRK87PEzuIuVkHkBjILzvbL5vwDgjYROlezsZvmk3cI"
    "Bu_aW38prWJm9Ymblbb21nEu_PFfk82472Zrwi7h8MvknF4m66MI9T1Dx-O07tz3s1NdVwwXTlOG7EbxyfR8meixT76D"
    "74P303GH0fzMOR-OyHipvSL_49-8Tb9O0ousX8Vf2fsyytS35b8a-YZf9duFL9Ch_yVYPVObFyNzywknnbOP8Q_XjH99"
    "m96SZpdUA4AAA%3D%3D&questId=94164108&phase=1&enemyHash=1_0647_b3119b3"
)


def test_decode_real_chaldea_share_url() -> None:
    share = decode_laplace_share(SAMPLE_SHARE_URL)
    assert share.quest is not None
    assert share.quest.id == 94164108
    assert share.quest.phase == 1
    assert share.team.mysticCode is not None
    assert share.team.mysticCode.mysticCodeId == 40
    assert [s.svtId for s in share.team.onFieldSvts if s is not None] == [3300100, 604200, 2801400]
    assert len(share.actions) == 15


def test_decode_invalid_payload_raises() -> None:
    with pytest.raises(LaplaceDecodeError):
        decode_laplace_share("")
    with pytest.raises(LaplaceDecodeError):
        decode_laplace_share("not_valid_base64!!!")


def test_compile_sample_share_with_atlas_metadata(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")

    # Populate synthetic Atlas metadata matching the 3 servants + Atlas Uniform (MC 40)
    cache.upsert_entity(
        "servant",
        3300100,
        "JP",
        {
            "id": 3300100,
            "name": "ソドムズビースト／ドラコー",
            "className": "beast",
            "skills": [
                {"id": 2205350, "num": 1, "name": "黄金の杯", "functions": [{"funcTargetType": "self"}]},
                {"id": 358600, "num": 2, "name": "獣の数字", "functions": [{"funcTargetType": "self"}]},
                {"id": 2206350, "num": 3, "name": "七つの丘", "functions": [{"funcTargetType": "self"}]},
            ],
        },
        name_cn="所多玛之兽／德拉科",
    )
    cache.upsert_entity(
        "servant",
        604200,
        "JP",
        {
            "id": 604200,
            "name": "光のコヤンスカヤ",
            "className": "assassin",
            "skills": [
                {
                    "id": 905550,
                    "num": 1,
                    "name": "イノセント・ブルー",
                    "functions": [{"funcTargetType": "ptOne", "funcTargetTeam": "player"}],
                },
                {
                    "id": 906550,
                    "num": 2,
                    "name": "殺戮技巧",
                    "functions": [{"funcTargetType": "ptOne", "funcTargetTeam": "player"}],
                },
                {
                    "id": 907550,
                    "num": 3,
                    "name": "女神変生",
                    "functions": [{"funcTargetType": "ptOne", "funcTargetTeam": "player"}],
                },
            ],
        },
        name_cn="光之高扬斯卡娅",
    )
    cache.upsert_entity(
        "servant",
        2801400,
        "JP",
        {
            "id": 2801400,
            "name": "卑弥呼＆壱与",
            "className": "pretender",
            "skills": [
                {"id": 2713550, "num": 1, "name": "S1", "functions": [{"funcTargetType": "ptAll"}]},
                {"id": 2714450, "num": 2, "name": "S2", "functions": [{"funcTargetType": "ptAll"}]},
                {"id": 2715450, "num": 3, "name": "S3", "functions": [{"funcTargetType": "self"}]},
            ],
        },
        name_cn="卑弥呼＆壱与",
    )
    cache.upsert_entity(
        "mc",
        40,
        "JP",
        {
            "id": 40,
            "name": "アトラス院制服",
            "skills": [
                {"id": 1, "name": "オシリスの塵", "functions": [{"funcTargetType": "ptOne"}]},
                {"id": 2, "name": "イシスの雨", "functions": [{"funcTargetType": "ptOne"}]},
                {"id": 3, "name": "メジェドの眼", "functions": [{"funcTargetType": "ptOne"}]},
            ],
        },
        name_cn="魔术礼装·阿特拉斯院制服",
    )

    share = decode_laplace_share(SAMPLE_SHARE_URL)
    provider = AtlasMetadataProvider(cache, primary_region="JP")
    plan = LaplaceCompiler().compile(share, metadata=provider, server="JP", source_url=SAMPLE_SHARE_URL)

    assert len(plan.turns) == 3
    assert plan.is_crit_team is True
    assert plan.mystic_code is not None
    assert plan.mystic_code.name_cn == "魔术礼装·阿特拉斯院制服"

    # Turn 1: 9 skills (including Master S3 targeting slot 2 and Koyan S1 targeting slot 2)
    t1 = plan.turns[0]
    assert len(t1.actions) == 9
    master_action = t1.actions[7]
    assert isinstance(master_action, SkillAction)
    assert master_action.source == "master"
    assert master_action.skill_index == 2
    assert master_action.needs_ally_target is True
    assert master_action.ally_target == 2

    koyan_s1 = t1.actions[8]
    assert isinstance(koyan_s1, SkillAction)
    assert koyan_s1.slot == 1
    assert koyan_s1.skill_index == 0
    assert koyan_s1.needs_ally_target is True
    assert koyan_s1.ally_target == 2

    # Turn 1 cards: 2 pre-NP command cards + slot 2 NP -> treated as required cards (max_damage)
    assert t1.cards.fallback_mode == "max_damage"
    assert t1.cards.slots[0].required is True
    assert t1.cards.slots[2].kind == "np"
    assert t1.cards.slots[2].servant_slot == 2

    # Turn 2: crit cards + slot 0 NP -> max_crit_damage
    t2 = plan.turns[1]
    assert t2.cards.is_crit_turn is True
    assert t2.cards.fallback_mode == "max_crit_damage"
    assert t2.cards.slots[1].kind == "np"
    assert t2.cards.slots[1].servant_slot == 0

    # Turn 3: enemy target switches from 0 -> 1 before skill, then 3x Draco Buster crits
    t3 = plan.turns[2]
    assert isinstance(t3.actions[0], EnemyTargetAction)
    assert t3.actions[0].enemy_index == 1
    assert all(r.kind == "command" and r.servant_slot == 0 and r.preferred_color == "B" and r.prefer_crit for r in t3.cards.slots)


def test_order_change_and_support_inference(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    cache.upsert_entity(
        "mc",
        20,
        "JP",
        {
            "id": 20,
            "name": "カルデア戦闘服",
            "skills": [
                {"id": 1, "name": "全体強化", "functions": [{"funcTargetType": "ptAll"}]},
                {"id": 2, "name": "ガンド", "functions": [{"funcTargetType": "enemy"}]},
                {"id": 3, "name": "オーダーチェンジ", "functions": [{"funcType": "replaceMember"}]},
            ],
        },
    )
    payload = {
        "team": {
            "mysticCode": {"mysticCodeId": 20, "level": 10},
            "onFieldSvts": [
                {"svtId": 100100, "skillLvs": [10, 10, 10], "tdLv": 2, "supportType": "none"},
                {"svtId": 504500, "skillLvs": [10, 10, 10], "tdLv": 1, "ceId": 9403000, "ceLimitBreak": True, "supportType": "friend"},
                {"svtId": 504500, "skillLvs": [10, 10, 10], "tdLv": 1, "supportType": "none"},
            ],
            "backupSvts": [
                {"svtId": 2800100, "skillLvs": [10, 10, 10], "tdLv": 1, "supportType": "none"},
                None,
                None,
            ],
        },
        "actions": [
            {"type": "skill", "skill": 2, "options": {"onFieldSvt": 1, "subSvt": 0}},
            {"type": "skill", "svt": 1, "skill": 0, "options": {"playerTarget": 0}},
            {"type": "attack", "attacks": [{"svt": 0, "isTD": True, "cardType": 1}]},
        ],
    }
    import json

    share = decode_laplace_share(json.dumps(payload))
    provider = AtlasMetadataProvider(cache, primary_region="JP")
    plan = LaplaceCompiler().compile(share, metadata=provider)

    assert plan.assist.inferred_from_share is True
    assert plan.assist.svt_id == 504500
    assert plan.assist.ce_id == 9403000
    assert plan.assist.only_friend is True

    assert isinstance(plan.turns[0].actions[0], OrderChangeAction)
    oc = plan.turns[0].actions[0]
    assert oc.front_slot == 1
    assert oc.back_slot == 3
    # Next skill on slot 1 must resolve to the swapped-in backline servant (2800100)
    next_skill = plan.turns[0].actions[1]
    assert isinstance(next_skill, SkillAction)
    assert next_skill.svt_id == 2800100


def test_atlas_analyzers() -> None:
    hint = analyze_skill_functions(
        {"id": 99, "name": "Order Change", "functions": [{"funcType": "replaceMember"}]}
    )
    assert hint.is_order_change is True
    assert hint.needs_ally_target is False

    chosen = select_servant_skill_json(
        {
            "skills": [
                {"id": 100, "num": 1, "priority": 1},
                {"id": 200, "num": 1, "priority": 2},
            ]
        },
        skill_index=0,
    )
    assert chosen is not None and chosen["id"] == 200

    svt_assets = extract_servant_assets(
        {
            "extraAssets": {
                "faces": {"ascension": {"1": "https://a/f1.png"}, "costume": {"10": "https://a/fc.png"}},
                "commands": {"ascension": {"1": "https://a/c1.png"}},
                "narrowFigure": {"ascension": {"1": "https://a/n1.png"}},
            },
            "skills": [{"id": 1, "num": 1, "priority": 1, "icon": "https://a/s1.png"}],
        }
    )
    assert len(svt_assets) == 5

    eq_assets = extract_equip_assets(
        {"extraAssets": {"equipFace": {"equip": {"9403990": "https://a/ce.png"}}}}
    )
    assert len(eq_assets) == 1

    mc_assets = extract_mc_assets(
        {
            "extraAssets": {"masterFigure": {"male": "https://a/m.png"}},
            "skills": [{"icon": "https://a/ms1.png"}],
        }
    )
    assert len(mc_assets) == 2


def test_smart_team_check_and_used_skills_default_lv10() -> None:
    import json

    # Case 1: No master skill used; support at slot 1 only uses S1 & S3 (S2 unused -> 0)
    payload = {
        "team": {
            "mysticCode": {"mysticCodeId": 40, "level": 10},
            "onFieldSvts": [
                {"svtId": 3300100, "skillLvs": [10, 10, 10], "tdLv": 5, "supportType": "none"},
                {
                    "svtId": 604200,
                    "skillLvs": [9, 8, 9],
                    "tdLv": 1,
                    "ceId": 9403990,
                    "ceLimitBreak": True,
                    "supportType": "friend",
                },
                {"svtId": 2801400, "skillLvs": [10, 10, 10], "tdLv": 1, "supportType": "none"},
            ],
            "backupSvts": [None, None, None],
        },
        "actions": [
            {"type": "skill", "svt": 1, "skill": 0, "options": {"playerTarget": 0}},
            {"type": "skill", "svt": 1, "skill": 2, "options": {"playerTarget": 0}},
            {"type": "attack", "attacks": [{"svt": 0, "isTD": True, "cardType": 1}]},
        ],
    }
    plan = LaplaceCompiler().compile(decode_laplace_share(json.dumps(payload)))
    assert plan.team_check.script_uses_master_skill is False
    assert plan.team_check.check_mystic_code == "auto"
    assert plan.team_check.script_uses_support_skill is True
    assert plan.assist.mode == "servant_ce"
    assert plan.assist.used_skill_indices == [0, 2]
    assert plan.assist.min_skill_lvs == [10, 0, 10]
    assert plan.assist.check_td_lv is False

    # Case 2: Backline support servant never used in battle -> defaults to ce_only & [0, 0, 0]
    payload_unused_sup = {
        "team": {
            "mysticCode": {"mysticCodeId": 40, "level": 10},
            "onFieldSvts": [
                {"svtId": 3300100, "skillLvs": [10, 10, 10], "tdLv": 5, "supportType": "none"},
                None,
                None,
            ],
            "backupSvts": [
                {
                    "svtId": 604200,
                    "skillLvs": [10, 10, 10],
                    "tdLv": 1,
                    "ceId": 9403990,
                    "ceLimitBreak": True,
                    "supportType": "friend",
                },
                None,
                None,
            ],
        },
        "actions": [
            {"type": "attack", "attacks": [{"svt": 0, "isTD": True, "cardType": 1}]},
        ],
    }
    plan2 = LaplaceCompiler().compile(decode_laplace_share(json.dumps(payload_unused_sup)))
    assert plan2.team_check.script_uses_support_skill is False
    assert plan2.team_check.script_uses_support_np is False
    assert plan2.assist.mode == "ce_only"
    assert plan2.assist.min_skill_lvs == [0, 0, 0]


@pytest.mark.asyncio
async def test_resolve_chaldea_short_id_share_url(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from backend.core.laplace.decoder import (
        extract_chaldea_share_id,
        resolve_laplace_share_async,
    )

    assert extract_chaldea_share_id("https://link.chaldea.center/laplace/share?id=111875") == 111875
    assert extract_chaldea_share_id("https://api.chaldea.center/api/v1/teams/111875") == 111875
    assert extract_chaldea_share_id(SAMPLE_SHARE_URL) is None

    # Extract real compressed `data` token from SAMPLE_SHARE_URL to mock API response cleanly
    import urllib.parse

    sample_qs = urllib.parse.parse_qs(urllib.parse.urlparse(SAMPLE_SHARE_URL).query)
    sample_data = sample_qs["data"][0]

    class _MockResp:
        def __init__(self, status_code: int, payload: dict) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

        def json(self) -> dict:
            return self._payload

    class _MockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            pass

        async def get(self, url: str) -> _MockResp:
            if url.endswith("/111875"):
                return _MockResp(
                    200,
                    {
                        "id": 111875,
                        "quest_id": 94165507,
                        "phase": 1,
                        "enemy_hash": "1_0922_3da76f7",
                        "data": sample_data,
                    },
                )
            return _MockResp(404, {"detail": "Not Found"})

    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)

    resolved = await resolve_laplace_share_async("https://link.chaldea.center/laplace/share?id=111875")
    assert resolved.quest is not None
    assert resolved.quest.id == 94164108 or resolved.quest.id == 94165507
    assert len(resolved.team.onFieldSvts) == 3

    with pytest.raises(LaplaceDecodeError, match="不存在或已被删除"):
        await resolve_laplace_share_async("https://link.chaldea.center/laplace/share?id=99999999")


def test_grand_duel_servant_and_three_ce_compilation() -> None:
    import json

    payload = {
        "quest": {"id": 94151247, "phase": 1},
        "team": {
            "mysticCode": {"mysticCodeId": 110, "level": 10},
            "onFieldSvts": [
                {
                    "svtId": 501800,
                    "skillLvs": [10, 10, 10],
                    "tdLv": 5,
                    "ceId": 9403990,
                    "ceLimitBreak": True,
                    "supportType": "none",
                },
                {
                    "svtId": 504400,
                    "skillLvs": [10, 10, 10],
                    "tdLv": 5,
                    "ceId": 9408800,
                    "ceLimitBreak": True,
                    "equip1": {"id": 9408800, "limitBreak": True, "lv": 100},
                    "equip2": {"id": 9309100, "limitBreak": True, "lv": 80},
                    "equip3": {"id": 9408060, "limitBreak": True, "lv": 100},
                    "supportType": "none",
                    "grandSvt": True,
                    "classBoardData": {"grandBondEquipSkillChange": True},
                },
                {
                    "svtId": 501900,
                    "skillLvs": [10, 10, 10],
                    "tdLv": 1,
                    "ceId": 9403520,
                    "ceLimitBreak": True,
                    "equip1": {"id": 9403520, "limitBreak": True, "lv": 15},
                    "equip3": {"id": 9408060, "limitBreak": True, "lv": 15},
                    "supportType": "friend",
                    "grandSvt": True,
                    "classBoardData": {"grandBondEquipSkillChange": True},
                },
            ],
            "backupSvts": [None, None, None],
        },
        "actions": [
            {"type": "skill", "svt": 2, "skill": 0, "options": {"playerTarget": 1}},
            {"type": "attack", "attacks": [{"svt": 1, "isTD": True, "cardType": 1}]},
        ],
    }

    share = decode_laplace_share(json.dumps(payload))
    plan = LaplaceCompiler().compile(share, server="JP")

    # Grand Duel locks +SUPPORT permanently to Slot 0 (leftmost), so former Slot 2 Support
    # (501900) is automatically swapped with Slot 0 (501800), remapping actions/cards cleanly!
    assert plan.team[0].svt_id == 501900
    assert plan.team[0].is_support is True
    assert plan.team[0].is_grand is True
    assert plan.assist.slot == 0
    assert plan.assist.require_grand is True
    assert plan.assist.require_bond_np50 is True
    assert plan.assist.reward_ce_id == 9408060
    assert plan.assist.check_reward_ce is True

    assert plan.team[1].svt_id == 504400
    assert plan.team[1].is_grand is True
    assert plan.team[1].ce_id == 9408800
    assert plan.team[1].bond_ce_id == 9309100
    assert plan.team[1].reward_ce_id == 9408060
    assert plan.team[1].grand_bond_np50 is True

    assert plan.team[2].svt_id == 501800
    assert plan.team[2].is_grand is False

    # Support's skill (was svt=2) must now be slot=0 and active frontline swapped
    assert plan.turns[0].active_frontline_svt_ids == [501900, 504400, 501800]
    assert plan.turns[0].actions[0].slot == 0
    assert plan.turns[0].cards.slots[0].servant_slot == 1


def test_grand_duel_support_slot_normalization_remaps_targets_order_change_and_cards() -> None:
    """When Chaldea puts Support at Slot 2 and Grand DPS at Slot 0, swapping 0<->2 remaps every slot."""
    import json

    from backend.core.laplace.compiler import SkillMetaHint
    from backend.core.laplace.models import OrderChangeAction, SkillAction

    class _TargetMeta:
        def get_servant_display(self, _svt_id: int):
            return None

        def get_equip_display(self, _ce_id: int):
            return None

        def get_mc_display(self, _mc_id: int):
            return None

        def get_quest_display(self, _quest_id: int, _phase: int):
            return None

        def get_servant_skill_hint(self, svt_id: int, skill_index: int, skill_id: int | None):
            if svt_id == 2800100 and skill_index == 1:
                return SkillMetaHint(skill_id=skill_id, needs_ally_target=True, resolved=True)
            return SkillMetaHint(skill_id=skill_id, needs_ally_target=False, resolved=True)

        def get_mc_skill_hint(self, _mc_id: int, skill_index: int):
            if skill_index == 1:
                return SkillMetaHint(needs_ally_target=True, resolved=True)
            return SkillMetaHint(needs_ally_target=False, resolved=True)

    payload = {
        "quest": {"id": 94149017, "phase": 1},
        "team": {
            "mysticCode": {"mysticCodeId": 110, "level": 10},
            "onFieldSvts": [
                {
                    "svtId": 4000100,
                    "skillLvs": [10, 10, 10],
                    "ceId": 9403990,
                    "equip3": {"id": 9401970, "limitBreak": True},
                    "grandSvt": True,
                    "supportType": "none",
                },
                {"svtId": 3300200, "skillLvs": [10, 10, 10], "supportType": "none"},
                {"svtId": 2800100, "skillLvs": [10, 10, 10], "supportType": "friend"},
            ],
            "backupSvts": [
                {"svtId": 500800, "skillLvs": [10, 10, 10], "supportType": "none"},
                None,
                None,
            ],
        },
        "actions": [
            # Oberon (orig slot 2) S2 targeting U-Olga (orig slot 0)
            {"type": "skill", "svt": 2, "skill": 1, "options": {"playerTarget": 0}},
            # U-Olga (orig slot 0) S1
            {"type": "skill", "svt": 0, "skill": 0},
            # Master skill targeting U-Olga (orig slot 0)
            {"type": "skill", "skill": 1, "options": {"playerTarget": 0}},
            # Order change: swap orig slot 2 (Oberon) with backline slot 3
            {"type": "orderChange", "options": {"onFieldSvt": 2, "subSvt": 3}},
            # Attack: U-Olga (orig slot 0) NP + 2 Buster cards
            {
                "type": "attack",
                "attacks": [
                    {"svt": 0, "isTD": True, "cardType": 2},
                    {"svt": 0, "isTD": False, "cardType": 2},
                    {"svt": 0, "isTD": False, "cardType": 2},
                ],
            },
        ],
    }

    plan = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload)),
        metadata=_TargetMeta(),  # type: ignore[arg-type]
        server="JP",
    )
    assert plan.assist.slot == 0
    assert [m.svt_id for m in plan.team[:3]] == [2800100, 3300200, 4000100]
    assert plan.team[0].is_support is True
    assert plan.team[2].is_grand is True

    t1 = plan.turns[0]
    assert t1.active_frontline_svt_ids == [2800100, 3300200, 4000100]
    a0, a1, a2, a3 = t1.actions
    assert isinstance(a0, SkillAction) and a0.slot == 0 and a0.ally_target == 2
    assert isinstance(a1, SkillAction) and a1.slot == 2
    assert isinstance(a2, SkillAction) and a2.source == "master" and a2.ally_target == 2
    assert isinstance(a3, OrderChangeAction) and a3.front_slot == 0 and a3.back_slot == 3
    assert t1.cards.slots[0].servant_slot == 2 and t1.cards.slots[0].priority_cards == ["2NP"]
    assert t1.cards.slots[1].servant_slot == 2 and t1.cards.slots[1].priority_cards[0] == "2B"


def test_single_enemy_raid_suppresses_bogus_enemy_target_action(tmp_path: Path) -> None:
    import json

    payload = {
        "quest": {"id": 94199999, "phase": 1},
        "team": {
            "mysticCode": {"mysticCodeId": 20, "level": 10},
            "onFieldSvts": [
                {"svtId": 3300200, "skillLvs": [10, 10, 10], "tdLv": 1},
                {"svtId": 200200, "skillLvs": [10, 10, 10], "tdLv": 1},
                {"svtId": 300800, "skillLvs": [10, 10, 10], "tdLv": 5, "supportType": "friend"},
            ],
            "backupSvts": [None, None, None],
        },
        "actions": [
            {"type": "skill", "svt": 2, "skill": 0, "options": {"enemyTarget": 1}},
            {"type": "skill", "svt": 2, "skill": 1, "options": {"enemyTarget": 1}},
            {"type": "attack", "attacks": [{"svt": 2, "isTD": True, "cardType": 2}], "options": {"enemyTarget": 1}},
        ],
    }

    # 1. Without Atlas quest metadata: 1-turn replay with constant enemyTarget=1 suppresses EnemyTargetAction
    plan_no_meta = LaplaceCompiler().compile(decode_laplace_share(json.dumps(payload)), server="CN")
    assert not any(isinstance(a, EnemyTargetAction) for a in plan_no_meta.turns[0].actions)

    # 2. With Atlas quest metadata showing 1 enemy in Wave 1: suppresses even across multi-turn Raid
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    cache.upsert_entity(
        "quest",
        94199999,
        "CN",
        {"id": 94199999, "name": "大蛇·冻土", "stages": [{"enemies": [{"id": 1}]}]},
    )
    provider = AtlasMetadataProvider(cache, primary_region="CN")
    plan_meta = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload)), metadata=provider, server="CN"
    )
    assert not any(isinstance(a, EnemyTargetAction) for a in plan_meta.turns[0].actions)

    # 3. With Atlas quest metadata showing 3 enemies in Wave 1: preserves intentional target switch to slot 1!
    cache.upsert_entity(
        "quest",
        94199998,
        "CN",
        {"id": 94199998, "name": "三敌周回", "stages": [{"enemies": [{"id": 1}, {"id": 2}, {"id": 3}]}]},
    )
    payload_multi = json.loads(json.dumps(payload))
    payload_multi["quest"]["id"] = 94199998
    plan_multi = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload_multi)), metadata=provider, server="CN"
    )
    assert isinstance(plan_multi.turns[0].actions[0], EnemyTargetAction)
    assert plan_multi.turns[0].actions[0].enemy_index == 1


def test_wave_transition_resets_enemy_target_and_avoids_spurious_turn3_switch(
    tmp_path: Path,
) -> None:
    """Reproduces 3-1-2 90++ quests where Wave 2 has 1 center enemy (enemyTarget=1) and
    Wave 3 returns to default front enemy (enemyTarget=0) with NO manual target switch."""
    import json

    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    cache.upsert_entity(
        "quest",
        94165510,
        "JP",
        {
            "id": 94165510,
            "name": "黒くつした集め 尽きせぬ祝宴",
            "stages": [
                {"wave": 1, "enemies": [{"deckId": 1}, {"deckId": 2}, {"deckId": 3}]},
                {"wave": 2, "enemies": [{"deckId": 2}]},
                {"wave": 3, "enemies": [{"deckId": 1}, {"deckId": 3}]},
            ],
        },
    )
    provider = AtlasMetadataProvider(cache, primary_region="JP")

    payload = {
        "quest": {"id": 94165510, "phase": 1},
        "team": {
            "mysticCode": {"mysticCodeId": 40, "level": 9},
            "onFieldSvts": [
                {"svtId": 3300100, "skillLvs": [10, 10, 10], "tdLv": 5},
                {"svtId": 2801400, "skillLvs": [10, 10, 10], "tdLv": 2},
                {"svtId": 604200, "skillLvs": [10, 10, 10], "tdLv": 1, "supportType": "friend"},
            ],
            "backupSvts": [None, None, None],
        },
        "actions": [
            # Wave 1 (3 enemies): default enemyTarget=0
            {"type": "skill", "svt": 0, "skill": 0, "options": {"enemyTarget": 0}},
            {"type": "attack", "attacks": [{"svt": 1, "isTD": True, "cardType": 1}], "options": {"enemyTarget": 0}},
            # Wave 2 (1 center enemy, deckId=2): Chaldea records enemyTarget=1
            {"type": "skill", "svt": 1, "skill": 0, "options": {"enemyTarget": 1}},
            {"type": "attack", "attacks": [{"svt": 1, "isTD": False, "cardType": 2}], "options": {"enemyTarget": 1}},
            # Wave 3 (2 enemies, deckId=1,3): Chaldea resets to default enemyTarget=0
            {"type": "skill", "svt": 1, "skill": 1, "options": {"enemyTarget": 0}},
            {"type": "attack", "attacks": [{"svt": 0, "isTD": True, "cardType": 1}], "options": {"enemyTarget": 0}},
        ],
    }

    # 1. With Atlas quest metadata: NONE of Turn 1/2/3 should emit an EnemyTargetAction
    plan = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload)), metadata=provider, server="JP"
    )
    assert len(plan.turns) == 3
    for t in plan.turns:
        assert not any(isinstance(a, EnemyTargetAction) for a in t.actions)

    # 2. Even WITHOUT Atlas quest metadata: Turn 3 resets to default 0 and emits no bogus target switch
    plan_no_meta = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload)), server="JP"
    )
    assert not any(isinstance(a, EnemyTargetAction) for a in plan_no_meta.turns[2].actions)

    # 3. Intentional switch on Wave 3 to innermost enemy (deckId=3 -> enemyTarget=2) is preserved
    payload_boss = json.loads(json.dumps(payload))
    payload_boss["actions"][4]["options"]["enemyTarget"] = 2
    payload_boss["actions"][5]["options"]["enemyTarget"] = 2
    plan_boss = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload_boss)), metadata=provider, server="JP"
    )
    t3_targets = [a for a in plan_boss.turns[2].actions if isinstance(a, EnemyTargetAction)]
    assert len(t3_targets) == 1 and t3_targets[0].enemy_index == 2

    # 4. Consecutive 3-enemy waves both targeting center (1) must emit EnemyTargetAction on BOTH waves
    cache.upsert_entity(
        "quest",
        94165511,
        "JP",
        {
            "id": 94165511,
            "name": "双三敌波次",
            "stages": [
                {"wave": 1, "enemies": [{"deckId": 1}, {"deckId": 2}, {"deckId": 3}]},
                {"wave": 2, "enemies": [{"deckId": 1}, {"deckId": 2}, {"deckId": 3}]},
            ],
        },
    )
    payload_consec = json.loads(json.dumps(payload))
    payload_consec["quest"]["id"] = 94165511
    payload_consec["actions"] = [
        {"type": "skill", "svt": 0, "skill": 0, "options": {"enemyTarget": 1}},
        {"type": "attack", "attacks": [{"svt": 0, "isTD": True, "cardType": 1}], "options": {"enemyTarget": 1}},
        {"type": "skill", "svt": 1, "skill": 0, "options": {"enemyTarget": 1}},
        {"type": "attack", "attacks": [{"svt": 1, "isTD": True, "cardType": 1}], "options": {"enemyTarget": 1}},
    ]
    plan_consec = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload_consec)), metadata=provider, server="JP"
    )
    assert [a.enemy_index for a in plan_consec.turns[0].actions if isinstance(a, EnemyTargetAction)] == [1]
    assert [a.enemy_index for a in plan_consec.turns[1].actions if isinstance(a, EnemyTargetAction)] == [1]

    # 5. Same 1-wave multi-turn 3-enemy battle staying on enemyTarget=1 does NOT re-tap on Turn 2
    cache.upsert_entity(
        "quest",
        94165512,
        "JP",
        {
            "id": 94165512,
            "name": "单面多回合三敌",
            "stages": [{"wave": 1, "enemies": [{"deckId": 1}, {"deckId": 2}, {"deckId": 3}]}],
        },
    )
    payload_same_wave = json.loads(json.dumps(payload_consec))
    payload_same_wave["quest"]["id"] = 94165512
    plan_same_wave = LaplaceCompiler().compile(
        decode_laplace_share(json.dumps(payload_same_wave)), metadata=provider, server="JP"
    )
    assert [a.enemy_index for a in plan_same_wave.turns[0].actions if isinstance(a, EnemyTargetAction)] == [1]
    assert not any(isinstance(a, EnemyTargetAction) for a in plan_same_wave.turns[1].actions)





