import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Bell,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Crown,
  Flame,
  Heart,
  HelpCircle,
  Loader2,
  Play,
  ShieldAlert,
  Sparkles,
  Square,
  Swords,
  Users,
  Wand2,
  X,
} from "lucide-react";
import { api } from "../lib/api";
import { ToggleSwitch } from "./GameIcons";
import type {
  AutoTeamConfig,
  BattlePlan,
  BondOptimizationResult,
  PersistedSettings,
  PostSyncAction,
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
                开始前请确认以下准备，避免误覆盖队伍或中途拦截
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
              3. 自动筛选最优羁绊礼装（免手动维护 Box）
            </div>
            <p className="mt-1 text-slate-300">
              • 开启后勾选需要替换为羁绊礼装的槽位，可单独标记<strong>已满绊</strong>（不计收益）与<strong>优先 ATK</strong>；
              <br />• 配队时自动通过游戏内筛选器勾选<strong>五星（可选含四星）+ 絆アップ</strong>扫描你实际拥有的羁绊礼装，并 OCR 读取当前队伍 <strong>TOTAL COST</strong>，自动求解羁绊最大化且优先给前排/指定打手配高 ATK 礼装的编队。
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
  const [bondPreview, setBondPreview] = useState<BondOptimizationResult | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  const supportMember = plan.team.find((m) => m.is_support) ?? null;
  const supportSlot = supportMember?.slot ?? plan.assist.slot ?? null;
  const occupiedSlots = plan.team.filter((m) => m.slot >= 0 && m.slot < 6).length;
  const defaultPolicy: SupportPolicy =
    supportMember != null || occupiedSlots >= 6 ? "keep" : "self_replace";

  const planAutoTeam: Required<AutoTeamConfig> = {
    support_policy: plan.auto_team?.support_policy ?? defaultPolicy,
    sync_ce: plan.auto_team?.sync_ce ?? true,
    respect_member_ce_toggle: plan.auto_team?.respect_member_ce_toggle ?? true,
    require_mlb_ce: plan.auto_team?.require_mlb_ce ?? true,
    sync_mystic_code: plan.auto_team?.sync_mystic_code ?? (plan.mystic_code != null),
    keep_empty_slot_servants: plan.auto_team?.keep_empty_slot_servants ?? true,
    auto_bond_ce: plan.auto_team?.auto_bond_ce ?? false,
    bond_ce_slots: plan.auto_team?.bond_ce_slots ?? [],
    bond_grand_reward_slots: plan.auto_team?.bond_grand_reward_slots ?? [],
    bond_full_slots: plan.auto_team?.bond_full_slots ?? [],
    bond_atk_priority_slots: plan.auto_team?.bond_atk_priority_slots ?? [],
    bond_excluded_ce_ids: plan.auto_team?.bond_excluded_ce_ids ?? [],
    bond_prefer_frontline_atk: plan.auto_team?.bond_prefer_frontline_atk ?? true,
    bond_include_4star: plan.auto_team?.bond_include_4star ?? true,
    bond_base_points: plan.auto_team?.bond_base_points ?? null,
    post_sync_action: plan.auto_team?.post_sync_action ?? "stop_and_notify",
  };

  const supportPolicy: SupportPolicy = planAutoTeam.support_policy;
  const syncCe = planAutoTeam.sync_ce;
  const respectMemberCeToggle = planAutoTeam.respect_member_ce_toggle;
  const requireMlbCe = planAutoTeam.require_mlb_ce;
  const syncMc = planAutoTeam.sync_mystic_code;
  const autoBondCe = planAutoTeam.auto_bond_ce;
  const bondCeSlots = planAutoTeam.bond_ce_slots;
  const bondGrandRewardSlots = planAutoTeam.bond_grand_reward_slots;
  const bondFullSlots = planAutoTeam.bond_full_slots;
  const bondAtkPrioritySlots = planAutoTeam.bond_atk_priority_slots;
  const bondExcludedCeIds = planAutoTeam.bond_excluded_ce_ids;
  const bondPreferFrontlineAtk = planAutoTeam.bond_prefer_frontline_atk;
  const bondInclude4Star = planAutoTeam.bond_include_4star;
  const bondBasePoints = planAutoTeam.bond_base_points;
  const postSyncAction: PostSyncAction = planAutoTeam.post_sync_action;

  const effectiveSupportSlot = supportPolicy === "keep" ? supportSlot : null;
  const memberBySlot = useMemo(() => {
    const map = new Map<number, (typeof plan.team)[number]>();
    for (const m of plan.team) map.set(m.slot, m);
    return map;
  }, [plan.team]);

  const ownGrandSlots = useMemo(() => {
    const set = new Set<number>();
    for (const m of plan.team) {
      if (m.is_grand && m.slot !== effectiveSupportSlot && m.slot >= 0 && m.slot < 6) {
        set.add(m.slot);
      }
    }
    return set;
  }, [effectiveSupportSlot, plan.team]);

  const unreviewedSlots = useMemo(() => {
    const out: number[] = [];
    for (let s = 0; s < 6; s += 1) {
      if (s === effectiveSupportSlot || ownGrandSlots.has(s)) continue;
      const m = memberBySlot.get(s);
      if (!m || m.ce_id == null || m.check_ce === false) {
        out.push(s);
      }
    }
    return out;
  }, [effectiveSupportSlot, memberBySlot, ownGrandSlots]);

  const defaultGrandRewardSlots = useMemo(() => {
    const out: number[] = [];
    for (const s of ownGrandSlots) {
      const m = memberBySlot.get(s);
      if (!m || m.reward_ce_id == null || m.check_reward_ce === false) {
        out.push(s);
      }
    }
    return out.sort((a, b) => a - b);
  }, [memberBySlot, ownGrandSlots]);

  const cleanBondSlots = useMemo(
    () => bondCeSlots.filter((s) => s >= 0 && s < 6 && s !== effectiveSupportSlot),
    [bondCeSlots, effectiveSupportSlot],
  );

  const cleanGrandRewardSlots = useMemo(
    () =>
      bondGrandRewardSlots.filter(
        (s) => s >= 0 && s < 6 && s !== effectiveSupportSlot && ownGrandSlots.has(s),
      ),
    [bondGrandRewardSlots, effectiveSupportSlot, ownGrandSlots],
  );

  const totalBondTargetCount = cleanBondSlots.length + cleanGrandRewardSlots.length;

  // Fetch live theoretical preview when expanded & bond CE mode is enabled
  const previewKey = `${plan.plan_id ?? ""}|${cleanBondSlots.join(",")}|${cleanGrandRewardSlots.join(",")}|${bondFullSlots.join(",")}|${bondAtkPrioritySlots.join(",")}|${bondExcludedCeIds.join(",")}|${bondPreferFrontlineAtk}|${bondInclude4Star}|${bondBasePoints ?? ""}`;

  useEffect(() => {
    const planId = plan.plan_id;
    if (!expanded || !autoBondCe || !planId || totalBondTargetCount === 0) {
      setBondPreview(null);
      return;
    }
    let cancelled = false;
    setPreviewLoading(true);
    const timer = window.setTimeout(() => {
      void api
        .previewBondCe({
          plan_id: planId,
          bond_ce_slots: cleanBondSlots,
          bond_grand_reward_slots: cleanGrandRewardSlots,
          bond_full_slots: bondFullSlots,
          bond_atk_priority_slots: bondAtkPrioritySlots,
          bond_excluded_ce_ids: bondExcludedCeIds,
          bond_prefer_frontline_atk: bondPreferFrontlineAtk,
          bond_include_4star: bondInclude4Star,
          bond_base_points: bondBasePoints,
        })
        .then((res) => {
          if (!cancelled) setBondPreview(res);
        })
        .catch(() => {
          if (!cancelled) setBondPreview(null);
        })
        .finally(() => {
          if (!cancelled) setPreviewLoading(false);
        });
    }, 150);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [expanded, autoBondCe, previewKey, totalBondTargetCount]);

  const isRunning = teamSyncStatus.state === "running" || teamSyncStatus.state === "stopping";
  const fullTeamCancelConflict = supportPolicy === "self_replace" && occupiedSlots >= 6;
  const keepMissingSupport = supportPolicy === "keep" && !supportMember && plan.assist.slot == null;
  const bondNoSlotsSelected = autoBondCe && totalBondTargetCount === 0;

  const liveBondResult =
    teamSyncStatus.plan_id === plan.plan_id && teamSyncStatus.bond_optimization
      ? teamSyncStatus.bond_optimization
      : null;

  const handleSelectSupportPolicy = async (nextPolicy: SupportPolicy) => {
    if (nextPolicy === "self_replace" && (supportMember != null || plan.assist.slot != null)) {
      await onCancelPlanSupport();
      return;
    }
    await onUpdatePlanAutoTeam({ support_policy: nextPolicy });
  };

  const handleToggleAutoBondCe = (checked: boolean) => {
    if (checked && totalBondTargetCount === 0) {
      // Smart default: pre-select non-support, non-grand unreviewed/empty slots + own Grand reward slots
      const planOnlyUnreviewed = plan.team
        .filter(
          (m) =>
            m.slot !== effectiveSupportSlot &&
            !ownGrandSlots.has(m.slot) &&
            (m.ce_id == null || m.check_ce === false),
        )
        .map((m) => m.slot)
        .sort((a, b) => a - b);
      const initialNormal = planOnlyUnreviewed.length > 0 ? planOnlyUnreviewed : unreviewedSlots;
      void onUpdatePlanAutoTeam({
        auto_bond_ce: true,
        bond_ce_slots: initialNormal,
        bond_grand_reward_slots: defaultGrandRewardSlots,
      });
      return;
    }
    void onUpdatePlanAutoTeam({ auto_bond_ce: checked });
  };

  const toggleSlotInList = (
    field:
      | "bond_ce_slots"
      | "bond_grand_reward_slots"
      | "bond_full_slots"
      | "bond_atk_priority_slots",
    list: number[],
    slot: number,
  ) => {
    const exists = list.includes(slot);
    const next = exists ? list.filter((s) => s !== slot) : [...list, slot].sort((a, b) => a - b);
    const patch: Partial<AutoTeamConfig> = { [field]: next };
    if (
      (field === "bond_ce_slots" || field === "bond_grand_reward_slots") &&
      exists &&
      bondAtkPrioritySlots.includes(slot)
    ) {
      patch.bond_atk_priority_slots = bondAtkPrioritySlots.filter((s) => s !== slot);
    }
    void onUpdatePlanAutoTeam(patch);
  };

  const handleToggleExcludeCe = (ceId: number) => {
    const exists = bondExcludedCeIds.includes(ceId);
    const next = exists
      ? bondExcludedCeIds.filter((id) => id !== ceId)
      : [...bondExcludedCeIds, ceId].sort((a, b) => a - b);
    void onUpdatePlanAutoTeam({ bond_excluded_ce_ids: next });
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
      auto_bond_ce: autoBondCe,
      bond_ce_slots: cleanBondSlots,
      bond_grand_reward_slots: cleanGrandRewardSlots,
      bond_full_slots: bondFullSlots,
      bond_atk_priority_slots: bondAtkPrioritySlots,
      bond_excluded_ce_ids: bondExcludedCeIds,
      bond_prefer_frontline_atk: bondPreferFrontlineAtk,
      bond_include_4star: bondInclude4Star,
      bond_base_points: bondBasePoints,
      post_sync_action: postSyncAction,
    });
  };

  const progressPct =
    teamSyncStatus.state === "finished"
      ? 100
      : teamSyncStatus.total_steps > 0
        ? Math.min(100, Math.round((teamSyncStatus.step_index / teamSyncStatus.total_steps) * 100))
        : 0;

  const displayedBondOpt = liveBondResult ?? bondPreview;

  return (
    <>
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-3.5">
        {/* Header Bar */}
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
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-sm font-semibold text-slate-100">
                  自动配队（按剧本同步游戏编队）
                </span>
                <span className="rounded-md border border-slate-700/80 bg-slate-950/80 px-1.5 py-0.5 text-[10px] text-slate-400">
                  仅编队确认页
                </span>
                {autoBondCe && totalBondTargetCount > 0 && (
                  <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/40 bg-rose-500/15 px-2 py-0.5 text-[10px] font-semibold text-rose-200">
                    <Heart className="h-2.5 w-2.5" /> 自动羁绊礼装 {totalBondTargetCount} 槽
                    {cleanGrandRewardSlots.length > 0 ? "（含冠位奖励槽）" : ""}
                  </span>
                )}
                {isRunning && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/20 px-2 py-0.5 text-[10px] font-semibold text-sky-200">
                    <Loader2 className="h-2.5 w-2.5 animate-spin" />
                    执行中 {teamSyncStatus.step_index}/{teamSyncStatus.total_steps || "?"}
                  </span>
                )}
                {!isRunning &&
                  teamSyncStatus.state === "finished" &&
                  teamSyncStatus.plan_id === plan.plan_id && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                      <CheckCircle2 className="h-2.5 w-2.5" /> 已同步
                    </span>
                  )}
              </div>
              <p className="truncate text-[11px] text-slate-400">
                按设定同步从者、固定礼装、最优羁绊礼装与御主礼装；缺角色或助战栏位置不符时自动弹窗停机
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

              {/* Fixed CE & Mystic Code Toggles */}
              <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/60 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <div>
                    <div className="font-semibold text-slate-200">审查并同步固定礼装</div>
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

            {/* Optimal Bond CE Auto-Selection & Slot Picker Card */}
            <div className="rounded-xl border border-rose-500/25 bg-slate-950/65 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-rose-500/15 text-rose-300 ring-1 ring-rose-400/30">
                    <Heart className="h-3.5 w-3.5" />
                  </span>
                  <div>
                    <div className="font-semibold text-slate-100">
                      自动筛选最优羁绊礼装（实时扫 Box + OCR COST）
                    </div>
                    <div className="text-[10px] text-slate-400">
                      执行时自动在游戏礼装筛选器勾选 5★{bondInclude4Star ? "/4★" : ""} + 絆アップ 获取已有礼装并按 COST 上限求最大羁绊收益
                    </div>
                  </div>
                </div>
                <ToggleSwitch
                  checked={autoBondCe}
                  disabled={isRunning}
                  onChange={handleToggleAutoBondCe}
                />
              </div>

              {autoBondCe && (
                <div className="mt-3 space-y-2.5 border-t border-slate-800/80 pt-2.5">
                  {/* Slot Picker Header */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-slate-300">
                      点选要替换为羁绊礼装的位置（冠位槽默认点选 0 COST「奖励槽」，也可叠加勾选「通常」双羁绊自动装备）：
                    </span>
                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() =>
                        void onUpdatePlanAutoTeam({
                          bond_ce_slots: unreviewedSlots,
                          bond_grand_reward_slots: defaultGrandRewardSlots,
                        })
                      }
                      className="rounded-lg border border-slate-700/80 bg-slate-900 px-2 py-0.5 text-[10px] font-medium text-sky-300 transition hover:border-sky-500/50 hover:bg-sky-500/10"
                    >
                      一键选全部不审查/空位 ({unreviewedSlots.length + defaultGrandRewardSlots.length})
                    </button>
                  </div>

                  {/* 6-Slot Interactive Grid */}
                  <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 xl:grid-cols-6">
                    {[0, 1, 2, 3, 4, 5].map((slot) => {
                      const member = memberBySlot.get(slot) ?? null;
                      const isSup = slot === effectiveSupportSlot;
                      const isGrand = !isSup && ownGrandSlots.has(slot);
                      const selectedNormal = !isSup && cleanBondSlots.includes(slot);
                      const selectedGrandReward =
                        isGrand && cleanGrandRewardSlots.includes(slot);
                      const selected = selectedNormal || selectedGrandReward;
                      const isFullBond = !isSup && bondFullSlots.includes(slot);
                      const isAtkPrio = selected && bondAtkPrioritySlots.includes(slot);
                      const slotLabel = slot < 3 ? `前排 ${slot + 1}` : `后排 ${slot + 1}`;
                      const svtName = member
                        ? member.name_cn || member.name || `#${member.svt_id}`
                        : "空位";

                      return (
                        <div
                          key={slot}
                          className={`rounded-xl border p-2 transition ${
                            isSup
                              ? "border-amber-500/25 bg-amber-950/15 opacity-60"
                              : selectedGrandReward
                                ? "border-amber-400/70 bg-amber-500/12"
                                : selectedNormal
                                  ? "border-rose-400/60 bg-rose-500/12"
                                  : isGrand
                                    ? "border-amber-500/35 bg-slate-900/65 hover:border-amber-400/55"
                                    : "border-slate-800 bg-slate-900/60 hover:border-slate-700"
                          }`}
                        >
                          <button
                            type="button"
                            disabled={isRunning || isSup}
                            title={
                              isGrand
                                ? "冠位从者：点选后自动优化并装备 0 COST「奖励提升槽（報酬アップ枠）」（可在下方另行勾选「通常」槽）"
                                : undefined
                            }
                            onClick={() =>
                              isGrand
                                ? toggleSlotInList(
                                    "bond_grand_reward_slots",
                                    cleanGrandRewardSlots,
                                    slot,
                                  )
                                : toggleSlotInList("bond_ce_slots", cleanBondSlots, slot)
                            }
                            className="flex w-full items-center gap-1.5 text-left disabled:cursor-not-allowed"
                          >
                            {member?.face_asset ? (
                              <img
                                src={member.face_asset}
                                alt={svtName}
                                className={`h-7 w-7 shrink-0 rounded-md object-cover ring-1 ${
                                  isGrand ? "ring-amber-400/80" : "ring-slate-700"
                                }`}
                              />
                            ) : (
                              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-slate-800 font-mono text-[10px] text-slate-500">
                                {slot + 1}
                              </div>
                            )}
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center justify-between gap-1">
                                <span className="inline-flex items-center gap-0.5 font-mono text-[10px] text-slate-400">
                                  {isGrand && <Crown className="h-2.5 w-2.5 text-amber-400" />}
                                  {slotLabel}
                                </span>
                                {isSup ? (
                                  <span className="rounded bg-amber-500/20 px-1 text-[9px] text-amber-300">
                                    助战
                                  </span>
                                ) : isGrand ? (
                                  selectedGrandReward && selectedNormal ? (
                                    <span className="rounded bg-amber-500/25 px-1 text-[9px] font-semibold text-amber-200">
                                      双羁绊
                                    </span>
                                  ) : selectedGrandReward ? (
                                    <span className="rounded bg-amber-500/25 px-1 text-[9px] font-semibold text-amber-200">
                                      奖励0C
                                    </span>
                                  ) : selectedNormal ? (
                                    <span className="rounded bg-rose-500/25 px-1 text-[9px] font-semibold text-rose-200">
                                      通常替
                                    </span>
                                  ) : (
                                    <span className="text-[9px] text-amber-400/75">冠位保留</span>
                                  )
                                ) : selectedNormal ? (
                                  <span className="rounded bg-rose-500/25 px-1 text-[9px] font-semibold text-rose-200">
                                    替换
                                  </span>
                                ) : (
                                  <span className="text-[9px] text-slate-500">保留</span>
                                )}
                              </div>
                              <div className="truncate text-[11px] font-medium text-slate-200">
                                {svtName}
                              </div>
                            </div>
                          </button>

                          {!isSup && (
                            <div className="mt-1.5 flex items-center gap-1 border-t border-slate-800/70 pt-1.5">
                              {isGrand && (
                                <button
                                  type="button"
                                  disabled={isRunning}
                                  onClick={() =>
                                    toggleSlotInList("bond_ce_slots", cleanBondSlots, slot)
                                  }
                                  title="勾选后同时把该冠位的「通常礼装」也替换为最优羁绊礼装（消耗 COST，双羁绊）"
                                  className={`rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
                                    selectedNormal
                                      ? "border-rose-400/60 bg-rose-500/20 text-rose-200"
                                      : "border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200"
                                  }`}
                                >
                                  通常
                                </button>
                              )}
                              <button
                                type="button"
                                disabled={isRunning}
                                onClick={() =>
                                  toggleSlotInList("bond_full_slots", bondFullSlots, slot)
                                }
                                title={
                                  member
                                    ? "标记该从者已满绊：计算羁绊收益时不计入该角色"
                                    : "标记该空位已满绊或未上阵从者：计算羁绊收益时不计入（实机配队时也会自动检测该槽是否上阵并识别空位从者）"
                                }
                                className={`flex-1 rounded-md border px-1 py-0.5 text-[10px] font-medium transition ${
                                  isFullBond
                                    ? "border-amber-400/60 bg-amber-500/20 text-amber-200"
                                    : "border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                <Flame className="mr-0.5 inline h-2.5 w-2.5" />
                                {member ? "满绊" : "满/空"}
                              </button>
                              <button
                                type="button"
                                disabled={isRunning || !selected}
                                onClick={() =>
                                  toggleSlotInList(
                                    "bond_atk_priority_slots",
                                    bondAtkPrioritySlots,
                                    slot,
                                  )
                                }
                                title="优先为该位置分配纯 ATK / 高 ATK 羁绊礼装"
                                className={`flex-1 rounded-md border px-1 py-0.5 text-[10px] font-medium transition disabled:cursor-not-allowed disabled:opacity-35 ${
                                  isAtkPrio
                                    ? "border-sky-400/60 bg-sky-500/20 text-sky-200"
                                    : "border-slate-800 bg-slate-950/60 text-slate-400 hover:text-slate-200"
                                }`}
                              >
                                <Swords className="mr-0.5 inline h-2.5 w-2.5" />
                                ATK
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  {/* Strategy Chips & Base Bond Points */}
                  <div className="flex flex-wrap items-center gap-2 pt-0.5">
                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() =>
                        void onUpdatePlanAutoTeam({
                          bond_prefer_frontline_atk: !bondPreferFrontlineAtk,
                        })
                      }
                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                        bondPreferFrontlineAtk
                          ? "border-sky-400/50 bg-sky-500/15 text-sky-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <Swords className="h-3 w-3" /> 前排优先高 ATK 礼装
                    </button>

                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() =>
                        void onUpdatePlanAutoTeam({
                          bond_include_4star: !bondInclude4Star,
                        })
                      }
                      title="开启后筛选 5★+4★+絆アップ，可在低基础羁绊或 COST 吃紧时自动选用 +50 肖像礼装（5 COST）"
                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                        bondInclude4Star
                          ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      <Sparkles className="h-3 w-3" /> 含 4★ (+50 肖像 / 5 COST)
                    </button>

                    <label className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/90 px-2 py-1 text-[11px] text-slate-300">
                      <span>基础羁绊</span>
                      <input
                        type="number"
                        min={1}
                        max={50000}
                        disabled={isRunning}
                        value={bondBasePoints ?? ""}
                        placeholder={String(plan.quest?.bond ?? 1318)}
                        onChange={(e) => {
                          const raw = e.target.value.trim();
                          const val = raw === "" ? null : Math.max(1, Number(raw) || 0);
                          void onUpdatePlanAutoTeam({ bond_base_points: val });
                        }}
                        className="w-16 rounded border border-slate-700/80 bg-slate-950 px-1.5 py-0.5 text-right font-mono text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-sky-400 focus:outline-none"
                      />
                    </label>
                  </div>

                  {/* Excluded/Protected CEs Strip */}
                  {bondExcludedCeIds.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/65 px-2 py-1.5 text-[10px]">
                      <span className="font-medium text-slate-400">已排除保护礼装（不选用）：</span>
                      {bondExcludedCeIds.map((cid) => {
                        const info = displayedBondOpt?.excluded_ces?.find((e) => e.ce_id === cid);
                        return (
                          <button
                            key={cid}
                            type="button"
                            disabled={isRunning}
                            onClick={() => handleToggleExcludeCe(cid)}
                            title="点击取消排除"
                            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-slate-200 transition hover:border-rose-400/50 hover:text-rose-200"
                          >
                            <span>{info?.ce_name ?? `#${cid}`}</span>
                            <X className="h-2.5 w-2.5" />
                          </button>
                        );
                      })}
                      <button
                        type="button"
                        disabled={isRunning}
                        onClick={() => void onUpdatePlanAutoTeam({ bond_excluded_ce_ids: [] })}
                        className="ml-auto text-sky-400 hover:text-sky-300"
                      >
                        清空
                      </button>
                    </div>
                  )}

                  {/* Optimization Preview / Live Result Strip */}
                  {totalBondTargetCount > 0 && (
                    <div className="rounded-xl border border-slate-800/80 bg-slate-900/70 p-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <span className="font-semibold text-slate-200">
                          {liveBondResult
                            ? "本次实测最优羁绊配装"
                            : "理论最优预览（执行时按 Box 实有礼装与 OCR COST 动态重算）"}
                        </span>
                        {previewLoading ? (
                          <span className="inline-flex items-center gap-1 text-slate-400">
                            <Loader2 className="h-3 w-3 animate-spin" /> 计算中...
                          </span>
                        ) : (
                          displayedBondOpt && (
                            <span className="font-mono text-[10px] text-emerald-300">
                              总羁绊增益 +{displayedBondOpt.total_bond_gain.toFixed(0)} · 普通槽 COST{" "}
                              {displayedBondOpt.total_ce_cost}
                              {displayedBondOpt.available_cost_budget != null
                                ? `/${displayedBondOpt.available_cost_budget}`
                                : ""}
                            </span>
                          )
                        )}
                      </div>

                      {displayedBondOpt && displayedBondOpt.assignments.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5">
                          {displayedBondOpt.assignments.map((a) => {
                            const isGrandRewardAssign = a.slot_kind === "grand_reward";
                            return (
                              <div
                                key={`${a.slot}-${a.slot_kind ?? "normal"}`}
                                className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-1 text-[10px] ${
                                  isGrandRewardAssign
                                    ? "border-amber-400/45 bg-amber-950/25"
                                    : "border-slate-800 bg-slate-950/80"
                                }`}
                              >
                                <span
                                  className={`inline-flex items-center gap-0.5 rounded px-1 py-0.5 font-mono font-semibold ${
                                    isGrandRewardAssign
                                      ? "bg-amber-500/20 text-amber-200"
                                      : "bg-slate-800 text-slate-200"
                                  }`}
                                >
                                  {isGrandRewardAssign && <Crown className="h-2.5 w-2.5" />}
                                  {a.slot + 1}号位{isGrandRewardAssign ? "·奖励0C" : ""}
                                </span>
                                {a.ce_asset && (
                                  <img
                                    src={a.ce_asset}
                                    alt={a.ce_name}
                                    className="h-5 w-5 rounded object-cover"
                                  />
                                )}
                                <span className="font-semibold text-rose-200">{a.ce_name}</span>
                                <span className="text-slate-400">
                                  {a.trait_label_cn}
                                  {a.rate_percent > 0 ? ` +${a.rate_percent}%` : ""}
                                  {a.add_flat > 0 ? ` +${a.add_flat}` : ""}
                                </span>
                                <span className="rounded bg-sky-500/15 px-1 text-sky-300">
                                  {a.atk_tier_label}
                                </span>
                                <span className="font-mono text-emerald-300">
                                  +{a.marginal_gain.toFixed(0)}
                                </span>
                                {!isRunning && (
                                  <button
                                    type="button"
                                    onClick={() => handleToggleExcludeCe(a.ce_id)}
                                    title={`排除「${a.ce_name}」（保护挂好友/保留礼装不自动占用）`}
                                    className="rounded p-0.5 text-slate-500 transition hover:bg-slate-800 hover:text-rose-300"
                                    aria-label={`排除礼装 ${a.ce_name}`}
                                  >
                                    <X className="h-2.5 w-2.5" />
                                  </button>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {displayedBondOpt?.counted_servants &&
                        displayedBondOpt.counted_servants.length > 0 && (
                          <div className="mt-1.5 text-[10px] text-slate-400">
                            计入收益从者（{displayedBondOpt.counted_servants.length} 人）：
                            {displayedBondOpt.counted_servants
                              .map((s) => `${s.slot + 1}号位 ${s.name}`)
                              .join(" · ")}
                          </div>
                        )}

                      {displayedBondOpt?.grand_reward_hints &&
                        displayedBondOpt.grand_reward_hints.length > 0 && (
                          <div className="mt-1.5 rounded-lg border border-amber-400/40 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-100">
                            <div className="flex items-center gap-1 font-semibold text-amber-300">
                              <Crown className="h-3 w-3" />
                              冠位奖励槽（0 COST）自动配装（通过冠位三礼装弹窗自动装备到「報酬アップ枠」）：
                            </div>
                            {displayedBondOpt.grand_reward_hints.map((gh) => (
                              <div key={`${gh.slot}-${gh.ce_id}`} className="mt-0.5">
                                · {gh.slot + 1}号位冠位「{gh.name}」→{" "}
                                {gh.auto_equipped ? (
                                  <span className="text-emerald-300">
                                    已自动装备「{gh.ce_name}」[{gh.atk_tier_label}, +
                                    {gh.marginal_gain.toFixed(0)}]
                                  </span>
                                ) : gh.already_equipped ? (
                                  <span className="text-emerald-300">
                                    已佩戴「{gh.ce_name}」[{gh.atk_tier_label}, +
                                    {gh.marginal_gain.toFixed(0)}]
                                  </span>
                                ) : (
                                  <span>
                                    将自动装备「{gh.ce_name}」[
                                    {gh.atk_tier_label}, +{gh.marginal_gain.toFixed(0)}]
                                  </span>
                                )}
                              </div>
                            ))}
                          </div>
                        )}

                      {displayedBondOpt?.form_hints && displayedBondOpt.form_hints.length > 0 && (
                        <div className="mt-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-200">
                          <div className="font-semibold text-amber-300">
                            形态调整提示（请手动调整战斗形象以吃满本次加成）：
                          </div>
                          {displayedBondOpt.form_hints.map((fh) => (
                            <div key={`${fh.slot}-${fh.svt_id}`} className="mt-0.5">
                              · {fh.slot + 1}号位「{fh.name}」→ 【{fh.recommended_form}】
                              {fh.is_costume ? "（若未解锁该灵衣则加成不生效）" : ""}（触发
                              {fh.triggered_ces.map((c) => `「${c}」`).join("、")}，+
                              {fh.extra_bond_gain.toFixed(0)}）
                            </div>
                          ))}
                        </div>
                      )}

                      {displayedBondOpt &&
                        displayedBondOpt.warnings.filter((w) => !w.startsWith("形态调整提示："))
                          .length > 0 && (
                          <div className="mt-1.5 text-[10px] text-amber-300">
                            {displayedBondOpt.warnings
                              .filter((w) => !w.startsWith("形态调整提示："))
                              .join("；")}
                          </div>
                        )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Post-Sync Completion Action Selector */}
            <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                  {postSyncAction === "start_battle" ? (
                    <Play className="h-3.5 w-3.5 text-emerald-400" />
                  ) : (
                    <Bell className="h-3.5 w-3.5 text-sky-400" />
                  )}
                  配队完成后动作
                </div>
                <span className="text-[10px] text-slate-400">
                  {postSyncAction === "start_battle"
                    ? "复核通过后按右侧当前刷本设置直接出击"
                    : "复核通过后停在编队页并弹窗通知确认"}
                </span>
              </div>
              <div className="mt-2 grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() =>
                    void onUpdatePlanAutoTeam({ post_sync_action: "stop_and_notify" })
                  }
                  className={`rounded-xl border px-2.5 py-2 text-left transition ${
                    postSyncAction === "stop_and_notify"
                      ? "border-sky-400/65 bg-sky-500/20 text-sky-100"
                      : "border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-semibold">
                    <Bell className="h-3.5 w-3.5 shrink-0" />
                    停机弹窗告知
                  </div>
                  <div className="mt-0.5 text-[10px] opacity-80">
                    配队完成后停在编队确认页并弹窗提示，确认后再手动开刷
                  </div>
                </button>
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() =>
                    void onUpdatePlanAutoTeam({ post_sync_action: "start_battle" })
                  }
                  className={`rounded-xl border px-2.5 py-2 text-left transition ${
                    postSyncAction === "start_battle"
                      ? "border-emerald-400/65 bg-emerald-500/20 text-emerald-100"
                      : "border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-semibold">
                    <Play className="h-3.5 w-3.5 shrink-0" />
                    直接进入战斗
                  </div>
                  <div className="mt-0.5 text-[10px] opacity-80">
                    终态复核通过后自动点击出击开始周回（若识别异常仍安全停机）
                  </div>
                </button>
              </div>
            </div>

            {/* Inline Precheck Guard Hints */}
            {(fullTeamCancelConflict || keepMissingSupport || bondNoSlotsSelected) && (
              <div className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div>
                  {fullTeamCancelConflict
                    ? "当前剧本已占满 6 个槽位，而副本出击确认页强制保留 1 个助战栏，无法取消助战。请改用「保留助战」或使用含空位的 3~5 人剧本。"
                    : keepMissingSupport
                      ? "当前设为「保留助战」，但剧本尚未指定助战槽位。请先在上方编队卡片点击「设助战」，或切为「取消助战（改为自出）」。"
                      : "已开启「自动筛选最优羁绊礼装」，请在上方至少点选 1 个需要替换礼装的槽位。"}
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
                    keepMissingSupport ||
                    bondNoSlotsSelected
                  }
                  onClick={handleStartClick}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-500 px-4 py-2 text-xs font-bold text-slate-950 shadow-md shadow-sky-950/50 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {isRunning ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" /> 正在自动配队...
                    </>
                  ) : postSyncAction === "start_battle" ? (
                    <>
                      <Play className="h-3.5 w-3.5" /> 一键配队并开刷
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
