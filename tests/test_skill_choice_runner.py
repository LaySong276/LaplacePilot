from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend.core.device.mapper import CoordinateMapper
from backend.core.engine.runner import BattleRunner, RunConfig
from backend.core.laplace.models import SkillAction
from backend.core.vision.ocr import LocalOcrEngine
from backend.core.vision.skill_choice import read_skill_modal

LABELS = ["付与しない", "付与する"]
BUTTONS = [("付与する", (200, 410, 360, 450), 0.99), ("付与しない", (900, 410, 1150, 450), 0.98)]
ALLY = [("対象を選択してください", (500, 100, 900, 140), 0.97)]


def test_hakuno_row_requires_cancel_and_all_three_distinct_attributes() -> None:
    frame = np.full((1080, 1920, 3), 230, np.uint8)
    mapper = CoordinateMapper()
    labels = [f"威力アップ〔{attr}の力〕" for attr in "天地人"]
    boxes = [
        ("キャンセル", (130, 40, 420, 96), 0.99),
        ("威カアップ（天のカ", (650, 40, 1050, 96), 0.88),
        ("威カアップ（地の力", (1170, 40, 1570, 96), 0.92),
        ("威カアップ人の力]", (1700, 40, 2100, 96), 0.93),
    ]
    with patch.object(LocalOcrEngine, "read_boxes", return_value=boxes):
        rects, ally = read_skill_modal(frame, mapper, labels)
        assert not ally and len(rects) == 3 and rects[0][0] > 600
        boxes[2] = ("威カアップ天の力", boxes[2][1], 0.99)
        assert read_skill_modal(frame, mapper, labels) == ([], False)
        boxes.pop(0)
        assert read_skill_modal(frame, mapper, labels) == ([], False)


@pytest.mark.parametrize("boxes", [
    BUTTONS[:1],
    [*BUTTONS, BUTTONS[0]],
    [BUTTONS[0], ("付与しない", (910, 410, 1160, 450), 0.5)],
    [BUTTONS[0], ("付与しない", (300, 420, 560, 460), 0.98)],
    [BUTTONS[0], ("付与しな", (910, 410, 1160, 450), 0.98)],
    [*BUTTONS, *ALLY],
])
def test_ambiguous_modal_is_rejected(boxes: list) -> None:
    with patch.object(LocalOcrEngine, "read_boxes", return_value=boxes):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        assert read_skill_modal(frame, CoordinateMapper(), LABELS) == ([], False)


def test_cn_modal_widescreen_and_three_vertical_options() -> None:
    mapper = CoordinateMapper("CN", screen_size=(2400, 1080))
    frame = np.zeros((1080, 2400, 3), np.uint8)
    boxes = [
        ("不付与", (100, 100, 200, 150), 0.98),
        ("付与", (100, 200, 200, 250), 0.98),
        ("其他", (100, 300, 200, 350), 0.98),
    ]
    with patch.object(LocalOcrEngine, "read_boxes", return_value=boxes):
        rects, ally = read_skill_modal(frame, mapper, [*LABELS, "其他"])
        assert not ally
        assert rects[2] == (510, 420, 610, 470)


def _run(states: list[str], index: int | None = 1) -> tuple[BattleRunner, list]:
    device = MagicMock()
    device.mapper = CoordinateMapper()
    taps = []
    device.tap.side_effect = lambda x, y: taps.append((x, y))

    def state() -> str:
        return states[min(len(taps), len(states) - 1)]

    frames = {k: np.full((1080, 1920, 3), i * 30, np.uint8) for i, k in enumerate(set(states))}
    device.capture.side_effect = lambda: frames[state()]
    runner = BattleRunner(device, MagicMock())
    runner.vision = MagicMock()
    runner.vision.is_stage.return_value = True  # Attack remains visible below the dialog
    runner.vision.detect_stray_popup_close.return_value = None
    runner.vision.detect_target_selector_open.side_effect = lambda _frame: state() == "ally"
    boxes = {"choice": BUTTONS, "ally": ALLY, "main": [], "unknown": BUTTONS[:1]}
    action = SkillAction(
        skill_index=2, slot=0, needs_ally_target="ally" in states, ally_target=1,
        special_kind="select_add", special_options=LABELS, special_choice_index=index,
    )
    with (
        patch.object(runner, "_sleep"),
        patch("backend.core.engine.runner.time.monotonic", side_effect=range(1000)),
        patch.object(LocalOcrEngine, "read_boxes", side_effect=lambda *_: boxes[state()]),
    ):
        runner._execute_action(action, RunConfig())
    return runner, taps


@pytest.mark.parametrize("steps", [["choice"], ["ally", "choice"], ["choice", "ally"]])
def test_confirm_buttons_before_tap_in_either_order(steps: list[str]) -> None:
    runner, taps = _run(["main", *steps, "main"])
    mapper = runner.device.mapper
    points = {"choice": (450, 550), "ally": mapper.get_point("ally_targets", 1)}
    assert taps == [mapper.get_point("servant_skills", 2), *(points[step] for step in steps)]
    assert not runner._stop_event.is_set()


@pytest.mark.parametrize(("states", "index", "count"), [
    (["main"], None, 0),
    (["main", "unknown"], 1, 1),
    (["main", "choice"], 1, 2),
    (["main", "ally", "unknown"], 0, 2),
])
def test_stop_without_skip_or_retry(states: list[str], index: int | None, count: int) -> None:
    runner, taps = _run(states, index)
    assert len(taps) == count
    assert runner._stop_event.is_set()
    assert runner.status().alert_reason == "skill_choice"
