import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Crown,
  HelpCircle,
  Loader2,
  ShieldAlert,
  Sparkles,
  Square,
  Users,
  Wand2,
  X,
} from "lucide-react";
import { ToggleSwitch } from "./GameIcons";
import type {
  AutoTeamConfig,
  BattlePlan,
  PersistedSettings,
  SupportPolicy,
  TeamSyncStatus,
} from "../types/api";

interface AutoTeamTutorialModalProps {
  open: boolean;
  onClose: () => void;
}

export function AutoTeamTutorialModal({ open, onClose }: AutoTeamTutorialModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-sky-500/45 bg-slate-900 p-5 shadow-2xl shadow-black/70">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/40">
              <Wand2 className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-100">自动配队使用须知</h3>
              <p className="text-[11px] text-slate-400">
                开始前请确认以下 3 项准备，避免误覆盖队伍或中途拦截
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
            aria-label="关闭教程"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-2.5 text-xs leading-relaxed text-slate-200">
          <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
            <div className="font-semibold text-sky-300">
              1. 提前打开到「副本编队确认页」并选好目标队伍
            </div>
            <p className="mt-1 text-slate-300">
              自动配队<strong>仅在进入副本后的编队确认页</strong>使用。请先选完助战进入编队页，
              并左右切换到<strong>希望被覆盖的队伍编号</strong>，再启动自动配队。
            </p>
          </div>

          <div className="rounded-xl border border-amber-500/30 bg-amber-500/8 p-3">
            <div className="font-semibold text-amber-200">
              2. 提前调整好「助战栏（SUPPORT）」位置
            </div>
            <p className="mt-1 text-slate-300">
              • 选择<strong>保留助战</strong>时，请先在游戏编队页把助战栏放到剧本指定的助战槽位；
              <br />• 选择<strong>取消助战（改为自出）</strong>时，请把游戏强制助战栏移到剧本空位（如 6 号位）；
              <br />• 若助战栏位置不符或发生冲突，脚本将<strong>直接弹窗告知并停机</strong>，不会盲目覆盖。
            </p>
          </div>

          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/8 p-3">
            <div className="font-semibold text-emerald-200">
              3. 空位保留蹭羁绊从者；缺角色 / 缺礼装 / 超 COST 均自动停机
            </div>
            <p className="mt-1 text-slate-300">
              • 剧本中<strong>空余槽位</strong>上原本放置的从者（通常用于蹭羁绊）默认<strong>不作调整</strong>；
              若导致总 COST 超出上限，脚本会立即弹窗提示并停机；
              <br />• 若本地 Box 未识别到匹配角色或礼装（含满破要求），也会立即<strong>弹窗并停机</strong>；
              全部完成并通过复核后会停留在编队页，绝不自动点出击。
            </p>
          </div>
        </div>

        <div className="mt-4 flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-xl bg-sky-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-sky-400"
          >
            我知道了，进入自动配队
          </button>
        </div>
      </div>
    </div>
  );
}

interface AutoTeamPanelProps {
  plan: BattlePlan;
  settings: PersistedSettings;
  deviceConnected: boolean;
  farmingRunning: boolean;
  teamSyncStatus: TeamSyncStatus;
  onUpdateSettings: (patch: Partial<PersistedSettings>) => Promise<void> | void;
  onUpdatePlanAutoTeam: (patch: Partial<AutoTeamConfig>) => Promise<void> | void;
  onCancelPlanSupport: () => Promise<void> | void;
  onStartTeamSync: (payload: {
    plan_id: string;
    support_policy: SupportPolicy;
    sync_ce: boolean;
    respect_member_ce_toggle: boolean;
    require_mlb_ce: boolean;
    sync_mystic_code: boolean;
    use_box_filter: boolean;
  }) => Promise<void> | void;
  onStopTeamSync: () => Promise<void> | void;
}

export function AutoTeamPanel({
  plan,
  settings,
  deviceConnected,
  farmingRunning,
  teamSyncStatus,
  onUpdateSettings,
  onUpdatePlanAutoTeam,
  onCancelPlanSupport,
  onStartTeamSync,
  onStopTeamSync,
}: AutoTeamPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const [tutorialOpen, setTutorialOpen] = useState(false);

  const supportMember = plan.team.find((m) => m.is_support) ?? null;
  const occupiedSlots = plan.team.filter((m) => m.slot >= 0 && m.slot < 6).length;
  const defaultPolicy: SupportPolicy =
    supportMember != null || occupiedSlots >= 6 ? "keep" : "self_replace";
  const planAutoTeam: AutoTeamConfig = {
    support_policy: plan.auto_team?.support_policy ?? defaultPolicy,
    sync_ce: plan.auto_team?.sync_ce ?? true,
    respect_member_ce_toggle: plan.auto_team?.respect_member_ce_toggle ?? true,
    require_mlb_ce: plan.auto_team?.require_mlb_ce ?? true,
    sync_mystic_code: plan.auto_team?.sync_mystic_code ?? (plan.mystic_code != null),
    keep_empty_slot_servants: plan.auto_team?.keep_empty_slot_servants ?? true,
  };

  const supportPolicy: SupportPolicy = planAutoTeam.support_policy;
  const syncCe = planAutoTeam.sync_ce;
  const respectMemberCeToggle = planAutoTeam.respect_member_ce_toggle;
  const requireMlbCe = planAutoTeam.require_mlb_ce;
  const syncMc = planAutoTeam.sync_mystic_code;

  const isRunning = teamSyncStatus.state === "running" || teamSyncStatus.state === "stopping";
  const fullTeamCancelConflict = supportPolicy === "self_replace" && occupiedSlots >= 6;
  const keepMissingSupport = supportPolicy === "keep" && !supportMember && plan.assist.slot == null;

  const handleSelectSupportPolicy = async (nextPolicy: SupportPolicy) => {
    if (nextPolicy === "self_replace" && (supportMember != null || plan.assist.slot != null)) {
      // Clearing support slot also persists support_policy="self_replace" & keeps pre-battle check aligned
      await onCancelPlanSupport();
      return;
    }
    await onUpdatePlanAutoTeam({ support_policy: nextPolicy });
  };

  const handleToggleExpand = () => {
    const next = !expanded;
    setExpanded(next);
    if (next && !settings.auto_team_tutorial_seen) {
      setTutorialOpen(true);
    }
  };

  const handleCloseTutorial = () => {
    setTutorialOpen(false);
    if (!settings.auto_team_tutorial_seen) {
      void onUpdateSettings({ auto_team_tutorial_seen: true });
    }
  };

  const handleStartClick = () => {
    if (!plan.plan_id) return;
    void onStartTeamSync({
      plan_id: plan.plan_id,
      support_policy: supportPolicy,
      sync_ce: syncCe,
      respect_member_ce_toggle: respectMemberCeToggle,
      require_mlb_ce: requireMlbCe,
      sync_mystic_code: syncMc,
      use_box_filter: true,
    });
  };

  const progressPct =
    teamSyncStatus.state === "finished"
      ? 100
      : teamSyncStatus.total_steps > 0
        ? Math.min(100, Math.round((teamSyncStatus.step_index / teamSyncStatus.total_steps) * 100))
        : 0;

  return (
    <>
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-3.5">
        {/* Header Bar — clicking expands section & triggers first-time tutorial */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={handleToggleExpand}
            className="flex min-w-0 flex-1 items-center gap-2 text-left"
          >
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-xl bg-sky-500/15 text-sky-300 ring-1 ring-sky-400/30">
              <Wand2 className="h-3.5 w-3.5" />
            </span>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold text-slate-100">自动配队（按剧本同步游戏编队）</span>
                <span className="rounded-md border border-slate-700/80 bg-slate-950/80 px-1.5 py-0.5 text-[10px] text-slate-400">
                  仅编队确认页
                </span>
                {isRunning && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/20 px-2 py-0.5 text-[10px] font-semibold text-sky-200">
                    <Loader2 className="h-2.5 w-2.5 animate-spin" />
                    执行中 {teamSyncStatus.step_index}/{teamSyncStatus.total_steps || "?"}
                  </span>
                )}
                {!isRunning && teamSyncStatus.state === "finished" && teamSyncStatus.plan_id === plan.plan_id && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                    <CheckCircle2 className="h-2.5 w-2.5" /> 已同步
                  </span>
                )}
              </div>
              <p className="truncate text-[11px] text-slate-400">
                按设定自动调整从者、礼装与御主礼装；缺角色/礼装或助战栏位置不符时自动弹窗停机
              </p>
            </div>
          </button>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={() => setTutorialOpen(true)}
              title="查看自动配队使用须知"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950/80 px-2 py-1 text-[11px] text-slate-300 transition hover:border-sky-500/50 hover:text-sky-200"
            >
              <HelpCircle className="h-3.5 w-3.5 text-sky-400" />
              须知
            </button>
            <button
              type="button"
              onClick={handleToggleExpand}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950/80 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-slate-700 hover:bg-slate-800"
            >
              {expanded ? (
                <>
                  收起 <ChevronUp className="h-3.5 w-3.5" />
                </>
              ) : (
                <>
                  展开配置 <ChevronDown className="h-3.5 w-3.5" />
                </>
              )}
            </button>
          </div>
        </div>

        {/* Expanded Config & Action Area */}
        {expanded && (
          <div className="mt-3 space-y-3 border-t border-slate-800/80 pt-3">
            <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
              {/* Support Policy */}
              <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-slate-200">
                    <Crown className="h-3.5 w-3.5 text-amber-400" />
                    助战槽策略
                  </span>
                  <span className="text-[10px] text-slate-400">
                    {supportMember
                      ? `剧本助战：${supportMember.slot + 1} 号位（${supportMember.name_cn || supportMember.name || `#${supportMember.svt_id}`}）`
                      : "剧本未标助战位"}
                  </span>
                </div>
                <div className="mt-2 grid grid-cols-2 gap-1.5">
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => void handleSelectSupportPolicy("keep")}
                    className={`rounded-xl border px-2.5 py-2 text-left transition ${
                      supportPolicy === "keep"
                        ? "border-sky-400/65 bg-sky-500/20 text-sky-100"
                        : "border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    }`}
                  >
                    <div className="text-xs font-semibold">保留助战</div>
                    <div className="mt-0.5 text-[10px] opacity-80">
                      助战栏须在剧本助战槽位，仅配其余槽位
                    </div>
                  </button>
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => void handleSelectSupportPolicy("self_replace")}
                    className={`rounded-xl border px-2.5 py-2 text-left transition ${
                      supportPolicy === "self_replace"
                        ? "border-amber-400/65 bg-amber-500/20 text-amber-100"
                        : "border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    }`}
                  >
                    <div className="text-xs font-semibold">取消助战（改为自出）</div>
                    <div className="mt-0.5 text-[10px] opacity-80">
                      同步解除本剧本助战标记并自出，助战栏须放空位
                    </div>
                  </button>
                </div>
              </div>

              {/* CE & Mystic Code Toggles */}
              <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/60 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-semibold text-slate-200">审查并同步礼装</div>
                    <div className="text-[10px] text-slate-400">
                      开启后在本地礼装 Box 搜索装备，缺失同样弹窗停机
                    </div>
                  </div>
                  <ToggleSwitch
                    checked={syncCe}
                    disabled={isRunning}
                    onChange={(checked) => void onUpdatePlanAutoTeam({ sync_ce: checked })}
                  />
                </div>

                {syncCe && (
                  <div className="flex flex-wrap items-center gap-2 pt-0.5">
                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() =>
                        void onUpdatePlanAutoTeam({
                          respect_member_ce_toggle: !respectMemberCeToggle,
                        })
                      }
                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                        respectMemberCeToggle
                          ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <Users className="h-3 w-3" /> 遵循单角色礼装开关
                    </button>
                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() =>
                        void onUpdatePlanAutoTeam({
                          require_mlb_ce: !requireMlbCe,
                        })
                      }
                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                        requireMlbCe
                          ? "border-amber-400/50 bg-amber-500/15 text-amber-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <Sparkles className="h-3 w-3" /> 剧本满破时要求满破
                    </button>
                  </div>
                )}

                <div className="flex items-center justify-between border-t border-slate-800/80 pt-2">
                  <div>
                    <div className="font-semibold text-slate-200">同步御主礼装</div>
                    <div className="text-[10px] text-slate-400">
                      {plan.mystic_code
                        ? `目标：${plan.mystic_code.name_cn || plan.mystic_code.name || `#${plan.mystic_code.mc_id}`}`
                        : "当前剧本未指定御主礼装"}
                    </div>
                  </div>
                  <ToggleSwitch
                    checked={syncMc}
                    disabled={isRunning || !plan.mystic_code}
                    onChange={(checked) => void onUpdatePlanAutoTeam({ sync_mystic_code: checked })}
                  />
                </div>
              </div>
            </div>

            {/* Inline Precheck Guard Hints */}
            {(fullTeamCancelConflict || keepMissingSupport) && (
              <div className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div>
                  {fullTeamCancelConflict
                    ? "当前剧本已占满 6 个槽位，而副本出击确认页强制保留 1 个助战栏，无法取消助战。请改用「保留助战」或使用含空位的 3~5 人剧本。"
                    : "当前设为「保留助战」，但剧本尚未指定助战槽位。请先在上方编队卡片点击「设助战」，或切为「取消助战（改为自出）」。"}
                </div>
              </div>
            )}

            {/* Launch Bar + Live Progress */}
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex items-center gap-2 text-[11px] text-slate-400">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400/80" />
                <span>
                  请确保游戏停在<strong>希望被覆盖的队伍确认页</strong>并已调好助战栏位置
                </span>
              </div>

              <div className="flex items-center gap-2">
                {isRunning && (
                  <button
                    type="button"
                    onClick={() => void onStopTeamSync()}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/50 bg-rose-500/20 px-3 py-2 text-xs font-semibold text-rose-100 transition hover:bg-rose-500/35"
                  >
                    <Square className="h-3.5 w-3.5" /> 停止配队
                  </button>
                )}
                <button
                  type="button"
                  disabled={
                    isRunning ||
                    farmingRunning ||
                    !deviceConnected ||
                    !plan.plan_id ||
                    fullTeamCancelConflict ||
                    keepMissingSupport
                  }
                  onClick={handleStartClick}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-500 px-4 py-2 text-xs font-bold text-slate-950 shadow-md shadow-sky-950/50 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {isRunning ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" /> 正在自动配队...
                    </>
                  ) : (
                    <>
                      <Wand2 className="h-3.5 w-3.5" /> 一键自动配队
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Live Progress Strip when active or finished/alerted */}
            {teamSyncStatus.state !== "idle" && (
              <div className="rounded-xl border border-slate-800/80 bg-slate-950/75 p-2.5 text-[11px]">
                <div className="flex items-center justify-between gap-2 text-slate-200">
                  <span className="truncate font-medium">
                    {teamSyncStatus.current_step_label || teamSyncStatus.last_message}
                  </span>
                  {teamSyncStatus.total_steps > 0 && (
                    <span className="shrink-0 font-mono text-sky-300">
                      {teamSyncStatus.step_index}/{teamSyncStatus.total_steps}
                    </span>
                  )}
                </div>
                <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      teamSyncStatus.state === "paused_alert"
                        ? "bg-amber-400"
                        : teamSyncStatus.state === "error"
                          ? "bg-rose-500"
                          : "bg-gradient-to-r from-sky-400 to-emerald-400"
                    }`}
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      <AutoTeamTutorialModal open={tutorialOpen} onClose={handleCloseTutorial} />
    </>
  );
}
