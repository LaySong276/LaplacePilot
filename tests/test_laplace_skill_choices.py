"""Chaldea choice queues and Atlas skill metadata, without network or game access."""

import json
from pathlib import Path

import pytest

from backend.core.atlas.analyzer import analyze_skill_functions
from backend.core.atlas.cache import AtlasCacheStore
from backend.core.atlas.service import AtlasMetadataProvider
from backend.core.laplace import LaplaceCompiler, SkillAction, decode_laplace_share
from backend.core.skill_choices import skill_choice_error


def test_touko_np_source_uses_player_target_without_consuming_choice() -> None:
    hint = analyze_skill_functions({
        "script": {"condBranchSkillInfo": [{"condType": "condType3"}]},
        "functions": [{"funcTargetType": "self"}],
    })
    assert hint.needs_ally_target
    share = decode_laplace_share(json.dumps({
        "team": {"onFieldSvts": [{"svtId": 405900}, {"svtId": 506200}, {"svtId": 2300800}]},
        "actions": [
            {"type": "skill", "svt": 1, "skill": 0, "options": {"playerTarget": 2}},
            {"type": "skill", "svt": 1, "skill": 1, "options": {"playerTarget": 0}},
            {"type": "skill", "svt": 1, "skill": 2},
            {"type": "skill", "svt": 0, "skill": 2},
        ],
        "delegate": {"skillActSelectSelections": [0]},
    }))
    plan = LaplaceCompiler().compile(share)
    copy, buff, third, lilith = plan.turns[0].actions
    assert copy.ally_target == 2 and copy.special_kind is None
    assert buff.ally_target == 0 and not third.needs_ally_target
    assert lilith.special_choice == "付与しない"
    assert skill_choice_error(copy) is None
    copy.ally_target = None
    assert skill_choice_error(copy)


def test_independent_queues_and_order_change(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    cache.upsert_entity(
        "mc",
        20,
        "JP",
        {
            "id": 20,
            "skills": [{}, {}, {"functions": [{"funcType": "replaceMember"}]}],
        },
    )
    payload = {
        "team": {
            "mysticCode": {"mysticCodeId": 20},
            "onFieldSvts": [{"svtId": 1100900}, {"svtId": 200100}, {"svtId": 2501100}],
            "backupSvts": [None, {"svtId": 405900}],
        },
        "actions": [
            {"type": "skill", "svt": 0, "skill": 1},
            {"type": "skill", "svt": 2, "skill": 1, "options": {"playerTarget": 0}},
            {"type": "skill", "skill": 2, "options": {"playerTarget": 0}},
            {"type": "attack"},
            {"type": "skill", "svt": 1, "skill": 2},
            {"type": "skill", "svt": 0, "skill": 1},
        ],
        "delegate": {
            "tdTypeChanges": [3, "buster"],
            "skillActSelectSelections": [0, 1],
            "replaceMemberIndexes": [[1, 1]],
        },
    }
    share = decode_laplace_share(json.dumps(payload))
    plan = LaplaceCompiler().compile(share, metadata=AtlasMetadataProvider(cache))
    first, second = plan.turns
    color, star, swap = first.actions
    lilith, color2 = second.actions
    assert color.special_kind == "td_type"
    assert color.special_choice == "Quick"
    assert color2.special_choice == "Buster"
    assert star.special_choice == "消費しない" and star.ally_target == 0
    assert (swap.front_slot, swap.back_slot) == (1, 4)
    assert lilith.svt_id == 405900
    assert lilith.special_kind == "select_add"
    assert (lilith.special_choice_index, lilith.special_choice) == (1, "付与する")
    assert not plan.unresolved_special_choices
    assert share.delegate == payload["delegate"]


def test_atlas_skill_level_and_label_positions(tmp_path: Path) -> None:
    cache = AtlasCacheStore(tmp_path / "index.sqlite", tmp_path / "assets")
    cache.upsert_entity(
        "servant",
        123,
        "JP",
        {
            "id": 123,
            "skills": [
                {
                    "id": 456,
                    "num": 1,
                    "script": {
                        "SelectAddInfo": [
                            {"btn": [{"name": "旧选项"}, {"name": "另一个"}]},
                            {"btn": [{"image": "example"}, {"name": "第二项"}, {"name": "第三项"}]},
                        ]
                    },
                    "functions": [{"funcTargetType": "ptOne"}],
                }
            ],
        },
    )
    share = decode_laplace_share(
        json.dumps(
            {
                "team": {"onFieldSvts": [{"svtId": 123, "skillIds": [456], "skillLvs": [2]}]},
                "actions": [
                    {"type": "skill", "svt": 0, "skill": 0, "options": {"playerTarget": 1}}
                ],
                "delegate": {"skillActSelectSelections": [1]},
            }
        )
    )
    plan = LaplaceCompiler().compile(share, metadata=AtlasMetadataProvider(cache))
    skill = plan.turns[0].actions[0]
    assert skill.special_options == ["", "第二项", "第三项"]
    assert skill.special_choice == "第二项"
    assert skill.ally_target == 1


@pytest.mark.parametrize(
    ("records", "indices", "unresolved"),
    [
        ([], [None, None], False),
        ([1], [None, None], False),
        ([1, 0, 0], [None, None], True),
        ([None, 0], [None, 0], False),
        ([True, 1], [None, 1], False),
        ([-1, 2], [None, None], False),
        ("10", [None, None], True),
    ],
)
def test_missing_invalid_or_misaligned_choices(records, indices, unresolved) -> None:
    share = decode_laplace_share(
        json.dumps(
            {
                "team": {"onFieldSvts": [{"svtId": 405900}]},
                "actions": [{"type": "skill", "svt": 0, "skill": 2}] * 2,
                "delegate": {"skillActSelectSelections": records},
            }
        )
    )
    plan = LaplaceCompiler().compile(share)
    assert plan.warnings
    assert plan.unresolved_special_choices is unresolved
    assert [a.special_choice_index for a in plan.turns[0].actions] == indices


def test_td_type_upgrade_and_bb_dubai() -> None:
    share = decode_laplace_share(
        json.dumps(
            {
                "team": {
                    "onFieldSvts": [
                        {"svtId": 200100, "skillIds": [1, 2, 263550]},
                        {"svtId": 200100, "skillIds": [1, 2, 754650]},
                        {"svtId": 2300600},
                    ]
                },
                "actions": [{"type": "skill", "svt": i, "skill": 2} for i in range(3)],
                "delegate": {"tdTypeChanges": [1, 2]},
            }
        )
    )
    old, new, bb = LaplaceCompiler().compile(share).turns[0].actions
    assert old.special_kind is None
    assert new.special_choice == "Arts"
    assert bb.special_choice == "防御タイプ"


def test_choice_index_overrides_stale_label_and_legacy_is_preserved() -> None:
    legacy = {"skill_index": 2, "special_choice": "old"}
    assert SkillAction.model_validate(legacy).special_choice == "old"
    data = dict(legacy, special_kind="select_add", special_options=["a", "b"])
    assert SkillAction(**data, special_choice_index=0).special_choice == "a"
    assert SkillAction(**data, special_choice_index=2).special_choice is None
    assert SkillAction(**data).special_choice is None
