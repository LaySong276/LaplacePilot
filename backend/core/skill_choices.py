"""Shared preflight checks for skill choices in saved and newly imported plans."""

from backend.core.laplace.models import BattlePlan, SkillAction


def skill_choice_error(action: SkillAction) -> str | None:
    if (
        action.svt_id == 506200
        and action.skill_index in (0, 1)
        and (not action.needs_ally_target or action.ally_target is None)
    ):
        return "缺少苍崎橙子的技能目标，请重新导入带有选人记录的剧本"
    options = action.special_options
    index = action.special_choice_index
    if not options and action.special_kind is None:
        if action.special_choice is None and index is None:
            return None
        return "旧版剧本缺少技能选项信息，请重新导入分享链接"
    if action.special_kind not in {"select_add", "td_type"}:
        return "暂不支持此类技能选项"
    if action.needs_ally_target and action.ally_target is None:
        return "缺少我方目标，请检查分享链接并重新导入"
    labels = {label.strip() for label in options}
    if len(options) not in (2, 3) or "" in labels or len(labels) != len(options):
        return "无法区分技能按钮，需要两个或三个不同的选项名称"
    if index is None or not 0 <= index < len(options):
        return "请在剧本中选择技能选项并保存"
    return None


def check_plan_skill_choices(plan: BattlePlan) -> None:
    if plan.unresolved_special_choices:
        raise RuntimeError("无法定位全部技能选项，请检查 Atlas 数据同步结果并重新导入剧本")
    for turn in plan.turns:
        for action in turn.actions:
            if isinstance(action, SkillAction) and (error := skill_choice_error(action)):
                name = action.skill_name or f"技能 {action.skill_index + 1}"
                raise RuntimeError(f"第 {turn.turn_index} 回合「{name}」{error}")
