import {
  ArrowLeftRight,
  ArrowRight,
  Crosshair,
  Sparkles,
  Swords,
  Zap,
} from "lucide-react";
import { CardEmblem } from "./GameIcons";
import { specialSkillState } from "../lib/specialSkills";
import type {
  CardColor,
  FallbackCardMode,
  TeamMember,
  TurnAction,
  TurnPlan,
} from "../types/api";

interface TurnTimelineProps {
  turns: TurnPlan[];
  team: TeamMember[];
  onUpdateTurn: (turnIndex: number, updater: (t: TurnPlan) => TurnPlan) => void;
}

const COLOR_STYLES: Record<CardColor, { label: string; badge: string }> = {
  B: {
    label: "Buster",
    badge: "border-rose-500/50 bg-gradient-to-r from-rose-600/35 to-red-700/35 text-rose-100",
  },
  A: {
    label: "Arts",
    badge: "border-blue-500/50 bg-gradient-to-r from-blue-600/35 to-indigo-700/35 text-blue-100",
  },
  Q: {
    label: "Quick",
    badge:
      "border-emerald-500/50 bg-gradient-to-r from-emerald-600/35 to-teal-700/35 text-emerald-100",
  },
};

const FALLBACK_LABELS: Record<FallbackCardMode, string> = {
  avoid_chain: "单宝具防连携（速刷）",
  max_damage: "最高伤害优先",
  max_crit_damage: "暴击伤害优先",
  np_gain: "蓝卡/NP 回收优先",
};

export function TurnTimeline({ turns, team, onUpdateTurn }: TurnTimelineProps) {
  const memberById = new Map(team.map((m) => [m.svt_id, m]));
  const memberBySlot = new Map(team.map((m) => [m.slot, m]));

  const labelForSlot = (slot: number | null, svtId: number | null) => {
    const m = (svtId != null ? memberById.get(svtId) : undefined) ??
      (slot != null ? memberBySlot.get(slot) : undefined);
    const shortName = m ? (m.name_cn || m.name || `#${m.svt_id}`) : svtId ? `#${svtId}` : "未知";
    return slot != null ? `${slot + 1}号·${shortName}` : shortName;
  };

  const renderActionChip = (action: TurnAction, idx: number, turnIndex: number) => {
    if (action.kind === "enemy_target") {
      const posHint = ["右/前", "中", "左/里"][Math.max(0, Math.min(2, action.enemy_index))];
      return (
        <div
          key={idx}
          className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-2.5 py-1.5 text-xs font-medium text-rose-200"
        >
          <Crosshair className="h-3.5 w-3.5 text-rose-400" />
          <span>
            切集火目标 → 敌方 {action.enemy_index + 1} 号位（{posHint}）
          </span>
        </div>
      );
    }

    if (action.kind === "order_change") {
      return (
        <div
          key={idx}
          className="inline-flex items-center gap-2 rounded-xl border border-purple-500/40 bg-purple-500/15 px-2.5 py-1.5 text-xs font-medium text-purple-100"
        >
          {action.skill_icon ? (
            <img src={action.skill_icon} alt="换人" className="h-5 w-5 rounded" />
          ) : (
            <ArrowLeftRight className="h-3.5 w-3.5 text-purple-300" />
          )}
          <span>
            换人：前排 {action.front_slot + 1} ↔ 后排 {action.back_slot + 1}
          </span>
        </div>
      );
    }

    const isMaster = action.source === "master";
    const special = specialSkillState(action);
    const ownerLabel = isMaster
      ? `御主 S${action.skill_index + 1}`
      : `${labelForSlot(action.slot, action.svt_id)} S${action.skill_index + 1}`;

    return (
      <div
        key={idx}
        className={`inline-flex max-w-full flex-wrap items-center gap-2 rounded-xl border px-2.5 py-1.5 text-xs ${
          isMaster
            ? "border-amber-500/40 bg-amber-500/15 text-amber-100"
            : "border-slate-700/80 bg-slate-800/75 text-slate-100"
        }`}
        title={action.skill_name ?? undefined}
      >
        {action.skill_icon ? (
          <img
            src={action.skill_icon}
            alt={action.skill_name ?? ownerLabel}
            className="h-5 w-5 shrink-0 rounded bg-slate-900"
          />
        ) : (
          <Zap className="h-3.5 w-3.5 text-sky-400" />
        )}
        <span className="font-medium">{ownerLabel}</span>
        {action.needs_ally_target && action.ally_target !== null && (
          <span className="inline-flex items-center gap-1 rounded-md bg-sky-500/20 px-1.5 py-0.5 text-[11px] text-sky-200">
            <ArrowRight className="h-3 w-3" />
            {action.ally_target + 1}号位
          </span>
        )}
        {special?.editable ? (
          <select
            aria-label={`第 ${turnIndex} 回合 ${ownerLabel} 技能选项`}
            aria-invalid={!!special.issue}
            title={special.issue ?? special.label ?? undefined}
            value={special.label ? action.special_choice_index! : ""}
            onChange={(event) => {
              const index = Number(event.target.value);
              onUpdateTurn(turnIndex, (turn) => ({
                ...turn,
                actions: turn.actions.map((step, i) =>
                  i === idx && step.kind === "skill"
                    ? { ...step, special_choice_index: index, special_choice: step.special_options[index] }
                    : step,
                ),
              }));
            }}
            className={`max-w-full rounded-md border bg-slate-950 px-1.5 py-1 text-xs focus:border-sky-400 ${
              special.issue ? "border-amber-500/60 text-amber-200" : "border-fuchsia-500/40 text-fuchsia-200"
            }`}
          >
            <option value="" disabled>请选择技能选项</option>
            {action.special_options.map((label, i) => (
              <option key={i} value={i}>{i + 1} · {label}</option>
            ))}
          </select>
        ) : special && (
          <span className="rounded-md bg-amber-500/20 px-1.5 py-0.5 text-xs text-amber-200">
            {special.issue}
          </span>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2">
        <Swords className="h-4 w-4 text-sky-400" />
        <h3 className="text-sm font-semibold tracking-wide text-slate-200">
          回合动作时间轴（已编译为实战容错策略）
        </h3>
      </div>

      <div className="space-y-3">
        {turns.map((turn) => (
          <div
            key={turn.turn_index}
            className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-4 backdrop-blur-sm"
          >
            {/* Header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2.5">
                <span className="inline-flex h-7 items-center rounded-lg bg-sky-500/20 px-2.5 text-xs font-bold text-sky-200 ring-1 ring-sky-400/30">
                  Turn {turn.turn_index}
                </span>
                {turn.expected_wave && (
                  <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                    第 {turn.expected_wave} 面
                  </span>
                )}
                {turn.cards.is_crit_turn && (
                  <span className="inline-flex items-center gap-1 rounded-md bg-amber-500/20 px-2 py-0.5 text-[11px] font-medium text-amber-200">
                    <Sparkles className="h-3 w-3" /> 暴击回合
                  </span>
                )}
              </div>

              {/* Inline Strategy Controls */}
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <label className="flex items-center gap-1.5 text-slate-400">
                  <span>降级策略</span>
                  <select
                    value={turn.cards.fallback_mode}
                    onChange={(e) => {
                      const nextMode = e.target.value as FallbackCardMode;
                      onUpdateTurn(turn.turn_index, (t) => ({
                        ...t,
                        cards: { ...t.cards, fallback_mode: nextMode },
                      }));
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 focus:border-sky-400 focus:outline-none"
                  >
                    {(Object.keys(FALLBACK_LABELS) as FallbackCardMode[]).map((mode) => (
                      <option key={mode} value={mode}>
                        {FALLBACK_LABELS[mode]}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="inline-flex cursor-pointer items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={turn.cards.avoid_same_servant_chain}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      onUpdateTurn(turn.turn_index, (t) => ({
                        ...t,
                        cards: { ...t.cards, avoid_same_servant_chain: checked },
                      }));
                    }}
                    className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 accent-sky-500"
                  />
                  <span>防同从者连携</span>
                </label>
              </div>
            </div>

            {/* Skill Actions */}
            <div className="mt-3">
              <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                技能与目标操作 ({turn.actions.length})
              </div>
              {turn.actions.length === 0 ? (
                <div className="text-xs text-slate-500">本回合无技能操作</div>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {turn.actions.map((act, idx) => renderActionChip(act, idx, turn.turn_index))}
                </div>
              )}
            </div>

            {/* Cards */}
            <div className="mt-4">
              <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                出卡策略（1 → 2 → 3 卡）
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {turn.cards.slots.map((rule, i) => {
                  const colorStyle = rule.preferred_color
                    ? COLOR_STYLES[rule.preferred_color]
                    : COLOR_STYLES.B;
                  const svtMember =
                    (rule.svt_id != null ? memberById.get(rule.svt_id) : undefined) ??
                    (rule.servant_slot != null ? memberBySlot.get(rule.servant_slot) : undefined);
                  const svtLabel = labelForSlot(rule.servant_slot, rule.svt_id);

                  return (
                    <div
                      key={i}
                      className={`flex items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-xs ${
                        rule.kind === "np"
                          ? "border-amber-400/60 bg-gradient-to-r from-amber-500/25 via-yellow-500/15 to-amber-600/20 text-amber-100"
                          : colorStyle.badge
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        {svtMember?.face_asset ? (
                          <img
                            src={svtMember.face_asset}
                            alt={svtLabel}
                            className="h-9 w-9 shrink-0 rounded-lg object-cover ring-1 ring-black/30"
                          />
                        ) : (
                          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-black/25 font-mono text-xs">
                            P{(rule.servant_slot ?? 0) + 1}
                          </div>
                        )}
                        <div className="min-w-0">
                          <div className="flex items-center gap-1.5 font-semibold">
                            <CardEmblem
                              color={rule.preferred_color}
                              isNp={rule.kind === "np"}
                              size="xs"
                            />
                            <span>{rule.kind === "np" ? "宝具" : colorStyle.label}</span>
                            {rule.prefer_crit && (
                              <span className="rounded bg-amber-300/25 px-1 py-0.5 text-[10px] text-amber-200">
                                ★≥{rule.min_crit_rate}%
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 truncate text-[11px] opacity-85" title={svtLabel}>
                            {svtLabel}
                          </div>
                        </div>
                      </div>
                      <div className="ml-1 flex shrink-0 flex-col items-end gap-1">
                        <span className="rounded-md bg-black/25 px-1.5 py-0.5 font-mono text-[10px]">
                          #{i + 1}
                        </span>
                        {rule.kind === "command" && (
                          <button
                            type="button"
                            title="切换该卡是否为剧本必选卡（未发到时触发缺卡策略）"
                            onClick={() =>
                              onUpdateTurn(turn.turn_index, (t) => ({
                                ...t,
                                cards: {
                                  ...t.cards,
                                  slots: t.cards.slots.map((s, idx) =>
                                    idx === i ? { ...s, required: !s.required } : s,
                                  ),
                                },
                              }))
                            }
                            className={`rounded px-1.5 py-0.5 text-[9px] font-semibold transition ${
                              rule.required
                                ? "bg-amber-400/30 text-amber-100 ring-1 ring-amber-300/50 hover:bg-amber-400/40"
                                : "bg-black/25 text-slate-300/75 hover:bg-black/40 hover:text-white"
                            }`}
                          >
                            {rule.required ? "必选卡" : "可选补卡"}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Notes */}
            {turn.notes.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-2 text-[11px] text-slate-400">
                {turn.notes.map((n, idx) => (
                  <span key={idx} className="rounded-md bg-slate-950/70 px-2 py-0.5">
                    {n}
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
