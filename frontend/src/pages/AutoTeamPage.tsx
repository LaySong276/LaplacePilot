import { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowUpRight,
  BookOpen,
  DownloadCloud,
  PlugZap,
  Radar,
  SlidersHorizontal,
  Wand2,
} from "lucide-react";
import { api } from "../lib/api";
import { AutoTeamPanel } from "../components/AutoTeamPanel";
import { LiveMonitorCards } from "../components/LiveMonitorCards";
import { TeamGrid } from "../components/TeamGrid";
import type {
  AutoTeamConfig,
  BattlePlan,
  DeviceStatus,
  PersistedSettings,
  PlanSummary,
  PostSyncAction,
  SupportPolicy,
  TeamSyncStatus,
} from "../types/api";

interface AutoTeamPageProps {
  settings: PersistedSettings;
  activePlan: BattlePlan | null;
  plans: PlanSummary[];
  deviceStatus: DeviceStatus;
  farmingRunning: boolean;
  teamSyncStatus: TeamSyncStatus;
  wsState: string;
  logs: string[];
  onSelectPlan: (plan: BattlePlan | null) => void;
  onUpdateSettings: (patch: Partial<PersistedSettings>) => Promise<void> | void;
  onUpdatePlanAutoTeam: (patch: Partial<AutoTeamConfig>) => Promise<void> | void;
  onToggleSupport: (slot: number | null) => Promise<void> | void;
  onToggleCheckCe: (
    slot: number,
    enabled: boolean,
    field?: "check_ce" | "check_bond_ce" | "check_reward_ce",
  ) => Promise<void> | void;
  onStartTeamSync: (payload: {
    plan_id: string;
    support_policy: SupportPolicy;
    sync_ce: boolean;
    respect_member_ce_toggle: boolean;
    require_mlb_ce: boolean;
    sync_mystic_code: boolean;
    use_box_filter: boolean;
    auto_bond_ce: boolean;
    bond_ce_slots: number[];
    bond_grand_reward_slots: number[];
    bond_full_slots: number[];
    bond_atk_priority_slots: number[];
    bond_excluded_ce_ids: number[];
    bond_prefer_frontline_atk: boolean;
    bond_include_4star: boolean;
    bond_base_points: number | null;
    post_sync_action: PostSyncAction;
  }) => Promise<void> | void;
  onStopTeamSync: () => Promise<void> | void;
  onOpenTutorial: () => void;
  onNavigate: (nav: "dashboard" | "workbench" | "devices" | "cache") => void;
  onScanDevices: () => void;
}

export function AutoTeamPage({
  settings,
  activePlan,
  plans,
  deviceStatus,
  farmingRunning,
  teamSyncStatus,
  wsState,
  logs,
  onSelectPlan,
  onUpdateSettings,
  onUpdatePlanAutoTeam,
  onToggleSupport,
  onToggleCheckCe,
  onStartTeamSync,
  onStopTeamSync,
  onOpenTutorial,
  onNavigate,
  onScanDevices,
}: AutoTeamPageProps) {
  const [error, setError] = useState<string | null>(null);
  const isTeamSyncRunning =
    teamSyncStatus.state === "running" || teamSyncStatus.state === "stopping";

  const handleLoadPlan = async (planId: string) => {
    if (!planId) return;
    setError(null);
    try {
      const loaded = await api.getPlan(planId);
      onSelectPlan(loaded);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStartWithErrorCatch: AutoTeamPageProps["onStartTeamSync"] = async (payload) => {
    setError(null);
    try {
      await onStartTeamSync(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStopWithErrorCatch = async () => {
    setError(null);
    try {
      await onStopTeamSync();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="min-w-0 space-y-3">
      {/* Top Header & Context Bar */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-3.5 backdrop-blur-md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-cyan-500 text-slate-950 shadow-md shadow-sky-500/25">
              <Wand2 className="h-5 w-5" />
            </span>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-base font-bold text-white">自动配队</h1>
                <span className="rounded-md border border-sky-400/35 bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-sky-200">
                  仅副本编队确认页
                </span>
              </div>
              <p className="mt-0.5 truncate text-xs text-slate-400">
                按当前剧本自动同步从者、固定礼装、最优羁绊礼装与御主礼装
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Plan Selector */}
            <select
              value={activePlan?.plan_id ?? ""}
              onChange={(e) => void handleLoadPlan(e.target.value)}
              className="max-w-[240px] rounded-xl border border-slate-700/80 bg-slate-950/90 px-2.5 py-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
            >
              <option value="" disabled>
                {plans.length > 0 ? "选择本地已存剧本..." : "暂无本地剧本"}
              </option>
              {plans.map((p) => (
                <option key={p.plan_id} value={p.plan_id}>
                  [{p.server}] {p.name} ({p.turns_count}T)
                </option>
              ))}
            </select>

            {/* Device Connection Pill */}
            <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-950/80 px-2.5 py-1.5 text-xs">
              <span
                className={`h-2 w-2 shrink-0 rounded-full ${
                  deviceStatus.connected ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              <PlugZap className="h-3.5 w-3.5 shrink-0 text-sky-400" />
              {deviceStatus.connected ? (
                <span className="max-w-[140px] truncate font-mono text-emerald-200">
                  {deviceStatus.serial || "已连接设备"}
                </span>
              ) : (
                <button
                  type="button"
                  onClick={onScanDevices}
                  className="inline-flex items-center gap-1 font-medium text-amber-200 hover:text-sky-200"
                >
                  未连接设备 · 扫描
                  <Radar className="h-3 w-3 text-sky-400" />
                </button>
              )}
            </div>

            <button
              type="button"
              onClick={onOpenTutorial}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-500/15 px-3 py-2 text-xs font-semibold text-sky-200 transition hover:border-sky-400/70 hover:bg-sky-500/25"
            >
              <BookOpen className="h-3.5 w-3.5" />
              使用教程
            </button>

            <button
              type="button"
              onClick={() => onNavigate("dashboard")}
              className="inline-flex items-center gap-1 rounded-xl border border-slate-700/80 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-slate-600 hover:bg-slate-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              返回主控台
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-2.5 flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-[minmax(0,1fr)_316px]">
        {/* Left Detailed Configuration Area */}
        <div className="min-w-0 space-y-3">
          {activePlan ? (
            <>
              {/* Active Plan Summary Strip */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-800/90 bg-slate-900/60 px-4 py-2.5">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] font-bold text-sky-300">
                      {activePlan.server}
                    </span>
                    <span className="truncate text-sm font-bold text-slate-100">
                      {activePlan.name}
                    </span>
                  </div>
                  {activePlan.quest && (
                    <div className="mt-0.5 text-[11px] text-slate-400">
                      {activePlan.quest.name_cn || activePlan.quest.name}
                      {activePlan.quest.spot_name ? ` · ${activePlan.quest.spot_name}` : ""}
                      {activePlan.quest.waves ? ` · ${activePlan.quest.waves} 面` : ""}
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => onNavigate("workbench")}
                  className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs text-slate-200 transition hover:border-sky-500/50 hover:text-sky-200"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  剧本精调
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              </div>

              {/* Team Formation Preview (interactive support & per-member CE toggles) */}
              <TeamGrid
                team={activePlan.team}
                mysticCode={activePlan.mystic_code}
                checkOwnPolicy={activePlan.team_check.check_own_servants}
                supportRequireGrand={Boolean(activePlan.assist.require_grand)}
                onToggleSupport={(slot) => void onToggleSupport(slot)}
                onToggleCheckCe={(slot, enabled, field) =>
                  void onToggleCheckCe(slot, enabled, field)
                }
              />

              {/* Full Expanded Auto-Team Configuration & Launch Panel */}
              <AutoTeamPanel
                plan={activePlan}
                settings={settings}
                deviceConnected={deviceStatus.connected}
                farmingRunning={farmingRunning}
                teamSyncStatus={teamSyncStatus}
                alwaysExpanded
                onOpenTutorial={onOpenTutorial}
                onUpdateSettings={onUpdateSettings}
                onUpdatePlanAutoTeam={onUpdatePlanAutoTeam}
                onCancelPlanSupport={() => void onToggleSupport(null)}
                onStartTeamSync={handleStartWithErrorCatch}
                onStopTeamSync={handleStopWithErrorCatch}
              />
            </>
          ) : (
            <div className="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/35 p-8 text-center">
              <DownloadCloud className="h-9 w-9 text-sky-400/75" />
              <h3 className="mt-3 text-sm font-semibold text-slate-200">
                请先选择或导入一份刷本剧本
              </h3>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                自动配队将依据所选剧本的从者、礼装与御主礼装自动配置游戏编队。可在上方下拉框选择本地剧本，或前往实战主控台导入 Chaldea 链接。
              </p>
              <button
                type="button"
                onClick={() => onNavigate("dashboard")}
                className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-sky-500"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                前往实战主控台导入剧本
              </button>
            </div>
          )}
        </div>

        {/* Right Live Screen Preview & Logs Column */}
        <aside className="min-w-0 space-y-3">
          {!deviceStatus.connected && (
            <section className="rounded-2xl border border-amber-500/35 bg-amber-500/10 p-3.5 text-xs text-amber-100">
              <div className="flex items-center gap-2 font-semibold text-amber-200">
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                尚未连接 ADB 设备
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-amber-100/85">
                启动自动配队前请先连接模拟器或真机，并确保游戏处于目标副本的「编队确认页」。
              </p>
              <div className="mt-2.5 flex items-center gap-2">
                <button
                  type="button"
                  onClick={onScanDevices}
                  className="inline-flex items-center gap-1 rounded-lg bg-amber-500 px-2.5 py-1.5 text-[11px] font-bold text-slate-950 transition hover:bg-amber-400"
                >
                  <Radar className="h-3.5 w-3.5" /> 扫描连接设备
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate("dashboard")}
                  className="rounded-lg border border-amber-400/40 bg-slate-950/60 px-2.5 py-1.5 text-[11px] font-medium text-amber-100 transition hover:bg-slate-900"
                >
                  回主控台连接
                </button>
              </div>
            </section>
          )}

          <LiveMonitorCards
            deviceStatus={deviceStatus}
            activePlanId={activePlan?.plan_id ?? null}
            wsState={wsState}
            logs={logs}
            isActiveRunning={farmingRunning || isTeamSyncRunning}
            onError={setError}
            disconnectedHint="连接 ADB 设备后可实时查看自动配队画面"
            logHeightClass="h-60"
          />
        </aside>
      </div>
    </div>
  );
}
