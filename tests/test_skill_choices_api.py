from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import AppSettings
from backend.core.laplace.models import BattlePlan, SkillAction, TurnPlan
from backend.core.skill_choices import check_plan_skill_choices, skill_choice_error


def test_choice_edit_round_trip_and_start_guard(tmp_path: Path) -> None:
    app = create_app(AppSettings(data_dir=tmp_path))
    client = TestClient(app)
    skill = SkillAction(
        slot=0, skill_index=2, special_kind="select_add", special_options=["不赋予", "赋予"]
    )
    plan = BattlePlan(turns=[TurnPlan(turn_index=2, actions=[skill])])
    saved = app.state.ctx.plan_store.save(plan)
    request = {"plan_id": saved.plan_id, "post_sync_action": "start_battle"}
    for endpoint in ("/api/engine/start", "/api/engine/team-sync/start"):
        response = client.post(endpoint, json=request)
        assert response.status_code == 400
        assert "第 2 回合" in response.json()["detail"]
        assert "选择技能选项" in response.json()["detail"]

    url = f"/api/plans/{saved.plan_id}"
    body = client.get(url).json()
    action = body["turns"][0]["actions"][0]
    action.update(special_choice_index=0, special_choice="赋予")
    assert client.put(url, json=body).status_code == 200
    restored = client.get(url).json()
    assert restored["turns"][0]["actions"][0]["special_choice"] == "不赋予"
    check_plan_skill_choices(BattlePlan.model_validate(restored))
    snapshot = app.state.ctx.build_plan_debug_snapshot(saved.plan_id)
    assert snapshot["turns"][0]["actions"][0]["special_choice_index"] == 0


def test_unknown_and_legacy_choices_cannot_start() -> None:
    with pytest.raises(RuntimeError, match="重新导入"):
        check_plan_skill_choices(BattlePlan(unresolved_special_choices=True))
    skill = SkillAction(skill_index=0)
    assert skill_choice_error(skill) is None
    skill.special_choice = "A"
    assert "重新导入" in skill_choice_error(skill)
    skill.special_kind = "td_type"
    skill.special_options = ["A", "B"]
    skill.special_choice_index = 2
    assert skill_choice_error(skill)
    skill.special_choice_index = 1
    assert skill_choice_error(skill) is None
    skill.special_options = ["A", "A"]
    assert skill_choice_error(skill)
