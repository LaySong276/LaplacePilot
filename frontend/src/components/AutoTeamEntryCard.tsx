import {
  ArrowRight,
  CheckCircle2,
  Crown,
  Heart,
  Loader2,
  Play,
  Sparkles,
  Wand2,
} from "lucide-react";
import type { BattlePlan, TeamSyncStatus } from "../types/api";

interface AutoTeamEntryCardProps {
  plan: BattlePlan | null;
  teamSyncStatus: TeamSyncStatus;
  onEnterAutoTeam: () => void;
}

export function AutoTeamEntryCard({
  plan,
  teamSyncStatus,
  onEnterAutoTeam,
}: AutoTeamEntryCardProps) {
  const isRunning = teamSyncStatus.state === "running" || teamSyncStatus.state === "stopping";
  const isFinished =
    !isRunning &&
    plan != null &&
    teamSyncStatus.state === "finished" &&
    teamSyncStatus.plan_id === plan.plan_id;

  const supportMember = plan?.team.find((m) => m.is_support) ?? null;
  const occupiedSlots = plan ? plan.team.filter((m) => m.slot >= 0 && m.slot < 6).length : 0;
  const supportPolicy = plan
    ? (plan.auto_team?.support_policy ??
      (supportMember != null || occupiedSlots >= 6 ? "keep" : "self_replace"))
    : null;
  const autoBondCe = plan?.auto_team?.auto_bond_ce ?? false;
  const bondTargetCount =
    (plan?.auto_team?.bond_ce_slots?.length ?? 0) +
    (plan?.auto_team?.bond_grand_reward_slots?.length ?? 0);
  const postSyncStartBattle = plan?.auto_team?.post_sync_action === "start_battle";

  return (
    <button
      type="button"
      onClick={onEnterAutoTeam}
      className="group relative flex w-full flex-wrap items-center justify-between gap-3 overflow-hidden rounded-2xl border border-sky-400/45 bg-gradient-to-r from-sky-500/18 via-cyan-500/12 to-indigo-500/16 px-4 py-3.5 text-left shadow-lg shadow-sky-950/35 transition hover:border-sky-300/75 hover:from-sky-500/24 hover:via-cyan-500/18 hover:to-indigo-500/22 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/80"
    >
      {/* Subtle decorative glow */}
      <span
        aria-hidden="true"
        className="pointer-events-none absolute -right-10 -top-10 h-28 w-28 rounded-full bg-cyan-400/15 blur-2xl transition group-hover:bg-cyan-300/25"
      />

      <div className="relative flex min-w-0 flex-1 items-center gap-3">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-cyan-500 text-slate-950 shadow-md shadow-sky-500/30 transition group-hover:scale-105">
          <Wand2 className="h-5 w-5" />
        </span>

        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-bold tracking-wide text-white">自动配队</span>
            <span className="inline-flex items-center gap-1 rounded-full border border-sky-300/45 bg-sky-400/20 px-2 py-0.5 text-[10px] font-semibold text-sky-100">
              <Sparkles className="h-2.5 w-2.5" /> 一键同步编队 · 最优羁绊礼装
            </span>
            {isRunning && (
              <span className="inline-flex items-center gap-1 rounded-full bg-sky-400/25 px-2 py-0.5 text-[10px] font-bold text-sky-100 ring-1 ring-sky-300/50">
                <Loader2 className="h-2.5 w-2.5 animate-spin" />
                执行中 {teamSyncStatus.step_index}/{teamSyncStatus.total_steps || "?"}
              </span>
            )}
            {isFinished && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-200 ring-1 ring-emerald-400/40">
                <CheckCircle2 className="h-2.5 w-2.5" /> 本队已同步
              </span>
            )}
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-300">
            {supportPolicy && (
              <span className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-slate-950/60 px-1.5 py-0.5 text-[10px] text-slate-200">
                <Crown className="h-2.5 w-2.5 text-amber-400" />
                {supportPolicy === "keep" ? "保留助战" : "取消助战自出"}
              </span>
            )}
            {autoBondCe && bondTargetCount > 0 && (
              <span className="inline-flex items-center gap-1 rounded-md border border-rose-400/40 bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-200">
                <Heart className="h-2.5 w-2.5" /> 羁绊优化 {bondTargetCount} 槽
              </span>
            )}
            {postSyncStartBattle && (
              <span className="inline-flex items-center gap-1 rounded-md border border-emerald-400/40 bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-200">
                <Play className="h-2.5 w-2.5" /> 配完直接开刷
              </span>
            )}
            <span className="truncate text-slate-300/90">
              点击进入左侧「自动配队」标签页进行详细配置与启动
            </span>
          </div>
        </div>
      </div>

      <span className="relative inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-400 to-cyan-400 px-3.5 py-2 text-xs font-bold text-slate-950 shadow-md shadow-sky-500/30 transition group-hover:brightness-110">
        {isRunning ? "查看配队进度" : "前往配置"}
        <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
      </span>
    </button>
  );
}
