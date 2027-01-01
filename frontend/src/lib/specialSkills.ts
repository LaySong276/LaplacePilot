import type { BattlePlan, SkillAction } from "../types/api";

export function specialSkillState(action: SkillAction) {
  if (action.svt_id === 506200 && action.skill_index < 2 &&
      (!action.needs_ally_target || action.ally_target == null)) {
    return { editable: false, label: null, issue: "缺少苍崎橙子的技能目标，请重新导入带有选人记录的剧本" };
  }
  const { special_kind: kind, special_choice_index: index } = action;
  const options = action.special_options ?? [];
  if (!kind && !options.length && !action.special_choice && index == null) return null;
  if (action.needs_ally_target && action.ally_target == null) {
    return { editable: false, label: null, issue: "缺少我方目标，请检查分享链接并重新导入" };
  }

  const labels = options.map((option) => option.trim());
  if (
    (kind !== "select_add" && kind !== "td_type") ||
    (labels.length !== 2 && labels.length !== 3) ||
    labels.some((label) => !label) ||
    new Set(labels).size !== labels.length
  ) {
    return { editable: false, label: null, issue: "技能选项数据不完整或暂不支持，请重新导入剧本" };
  }
  const label = index != null && Number.isInteger(index) ? options[index] : null;
  return {
    editable: true,
    label,
    issue: label ? null : "缺少技能选项，请在「剧本精调」的回合时间轴中选择",
  };
}

export function specialSkillIssue(plan: BattlePlan | null) {
  if (plan?.unresolved_special_choices) {
    return "无法定位全部技能选项，请检查 Atlas 数据同步后重新导入剧本";
  }
  for (const turn of plan?.turns ?? []) {
    for (const action of turn.actions) {
      if (action.kind !== "skill") continue;
      const issue = specialSkillState(action)?.issue;
      if (issue) {
        const owner = action.slot == null ? "御主" : `${action.slot + 1}号位`;
        return `第 ${turn.turn_index} 回合 · ${owner} S${action.skill_index + 1} ${issue}`;
      }
    }
  }
  return null;
}
