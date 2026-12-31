"""Synthetic slot positions only. No assumptions about game card colors or Atlas IDs."""

import base64
import gzip
import json
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings, ServerRegion
from backend.core.atlas.service import AtlasService, AtlasSyncResult
from backend.core.engine.command_codes import compare_command_codes
from backend.core.laplace import LaplaceCompiler, TeamMember, decode_laplace_share
from backend.core.plan_store import PlanStore
from backend.core.vision.ocr import LocalOcrEngine
from scripts.replay_command_codes import locate_cards, popup_title


def _link(front: dict, back: dict | None = None) -> str:
    payload = {
        "team": {
            "onFieldSvts": [
                front,
                {
                    "svtId": 2,
                    "supportType": "friend",
                    "commandCodeIds": [None, 101, None, None, None],
                },
            ],
            "backupSvts": [back],
        },
        "actions": [
            {"type": "orderChange", "options": {"onFieldSvt": 0, "subSvt": 3}},
            {"type": "attack", "attacks": [{"svt": 0, "card": 1}]},
        ],
    }
    token = base64.urlsafe_b64encode(gzip.compress(json.dumps(payload).encode())).decode()
    return f"https://link.chaldea.center/laplace/share?data=G{token}"


@pytest.mark.parametrize("server", ["JP", "CN"])
def test_import_save_reload_and_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: ServerRegion
) -> None:
    sync = AsyncMock(return_value=AtlasSyncResult(server=server, errors=["offline"]))
    monkeypatch.setattr(AtlasService, "prepare_for_share", sync)
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)
    first = [101, None, 103, None, 105]
    last = [None] * 5
    link = _link(
        {
            "svtId": 1,
            "commandCodeIds": first,
            "grandSvt": True,
            "classBoardData": {"grandClassBoardSquares": [1]},
        },
        {"svtId": 3, "commandCodeIds": last},
    )
    response = client.post("/api/laplace/import", json={"share_input": link, "server": server})
    assert response.status_code == 200, response.text
    plan = response.json()["plan"]
    path = "/api/plans/" + plan["plan_id"]
    expected = {1: first, 2: [None, 101, None, None, None], 3: last}
    assert [(m["slot"], m["svt_id"]) for m in plan["team"]] == [(0, 2), (1, 1), (3, 3)]
    assert {m["svt_id"]: m["command_code_ids"] for m in plan["team"]} == expected

    # Move a member to the back row, save, then change the support marker.
    plan["team"][1]["slot"], plan["team"][2]["slot"] = 3, 1
    assert client.put(path, json=plan).status_code == 200
    assert client.post(path + "/support", json={"slot": 1}).status_code == 200
    saved = PlanStore(app.state.ctx.plan_store.plans_dir).get(plan["plan_id"])
    assert saved is not None
    assert {m.svt_id: m.command_code_ids for m in saved.team} == expected
    assert {m.slot: m.svt_id for m in saved.team} == {0: 2, 1: 3, 3: 1}
    team = client.get(path).json()["team"]
    assert {m["svt_id"]: m["command_code_ids"] for m in team} == expected


@pytest.mark.parametrize(
    "ids",
    [
        None,
        [],
        [None] * 5,
        [101, None],
        [1] * 6,
        [999999999, None, 101, 101, None],
        [101, None, None, None, None],
        [None, 101, None, None, None],
    ],
)
def test_preserve_positions_without_affecting_cards(ids: list[int | None] | None) -> None:
    front = {"svtId": 1, "cardStrengthens": [10] * 5}
    compiler = LaplaceCompiler()
    original = compiler.compile(decode_laplace_share(_link(front)), server="JP")
    assert original.team[0].command_code_ids is None
    share = decode_laplace_share(_link({**front, "commandCodeIds": ids}))
    plan = compiler.compile(share, server="JP")
    assert plan.turns == original.turns
    assert plan.team[0].command_code_ids == ids
    if ids is not None:
        assert share.team.onFieldSvts[0].commandCodeIds is not plan.team[0].command_code_ids


def test_legacy_member() -> None:
    assert TeamMember.model_validate({"slot": 0, "svt_id": 1}).command_code_ids is None


def test_fixed_slot_comparison() -> None:
    member = TeamMember(slot=2, svt_id=7, command_code_ids=[101, None, 103, None, 101])
    observed = {1: None, 2: 101, 3: 103, 4: None, 5: 101}
    known = {101, 103}
    checks = compare_command_codes(member, observed, known_ids=known)
    assert [(c.card_number, c.status) for c in checks] == [
        (1, "mismatch"),
        (3, "match"),
        (5, "match"),
    ]
    assert (checks[0].member_slot, checks[0].svt_id, checks[0].expected, checks[0].actual) == (
        2,
        7,
        101,
        None,
    )
    strict = compare_command_codes(member, observed, known_ids=known, strict=True)
    assert [c.status for c in strict] == ["mismatch", "mismatch", "match", "match", "match"]


def test_unavailable_slots_and_unknown_resources() -> None:
    member = TeamMember(slot=1, svt_id=2, is_support=True, command_code_ids=[9, 1, 1, None, None])
    for observed in ({}, {1: 9, 2: 9}):
        checks = compare_command_codes(member, observed, known_ids={1})
        assert [c.status for c in checks] == ["unavailable"] * 3


@pytest.mark.parametrize("ids", [None, [], [1, None], [1] * 6])
def test_invalid_lengths_never_compared(ids: list[int | None] | None) -> None:
    member = TeamMember(slot=0, svt_id=1, command_code_ids=ids)
    assert compare_command_codes(member, {1: 1}, known_ids={1}, strict=True) == []


@pytest.mark.parametrize("top", [325, 565])
def test_repeated_portraits_at_different_scroll_offsets(top: int) -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    portrait = np.random.default_rng(10).integers(0, 255, (95, 80, 1), dtype=np.uint8)
    colors = {"A": (255, 0, 0), "B": (0, 0, 255), "Q": (0, 255, 0)}
    for i, color in enumerate("ABBQQ"):
        x = round(885 + i * 206.25)
        frame[top : top + 95, x - 40 : x + 40] = portrait
        frame[top + 110 : top + 190, x - 85 : x + 85] = colors[color]
        if i in (0, 4):
            frame[top - 10 : top + 30, x + 50 : x + 80] = portrait[:40, :30]
    cards = locate_cards(frame)
    assert "".join(card.color for card in cards) == "ABBQQ"
    assert [card.number for card in cards if card.badge_candidate] == [1, 5]
    assert all(abs(card.center[1] - top - 15) <= 2 for card in cards)
    assert locate_cards(frame[:, :1600]) == []
    frame[:, 1600:] = 0
    assert locate_cards(frame) == []


def test_popup_needs_subtitle_and_confident_unique_title(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    title = ("sample", (750, 2, 1100, 76), 0.95)
    subtitle = ("COMMAND CODE", (840, 95, 1120, 130), 0.99)
    boxes = [title]
    monkeypatch.setattr(LocalOcrEngine, "read_boxes", lambda image, server: boxes)
    assert popup_title(frame) is None
    boxes.append(subtitle)
    assert popup_title(frame) == ("sample", 0.95)
    boxes.append(title)
    assert popup_title(frame) is None
    boxes[:] = [subtitle, ("sample", title[1], 0.8)]
    assert popup_title(frame) is None
