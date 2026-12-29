import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  BookmarkCheck,
  Camera,
  Check,
  CheckCircle2,
  Download,
  DownloadCloud,
  Eye,
  HelpCircle,
  Link2,
  Loader2,
  Play,
  PlugZap,
  Radar,
  Save,
  SlidersHorizontal,
  Square,
  Swords,
  Terminal,
  Unplug,
  X,
  Zap,
} from "lucide-react";
import { api } from "../lib/api";
import { ChaldeaLauncher } from "../components/ChaldeaLauncher";
import { TeamGrid } from "../components/TeamGrid";
import { AutoTeamPanel } from "../components/AutoTeamPanel";
import { AssistAndTeamCheckCard } from "../components/AssistAndTeamCheckCard";
import { AppleIcon, CardEmblem, NpSwordIcon, ToggleSwitch } from "../components/GameIcons";
import type {
  AssistFilter,
  AtlasSyncSummary,
  AutoTeamConfig,
  BattlePlan,
  CardMissPolicy,
  ChaldeaBrowserStatus,
  ChaldeaSite,
  DeviceStatus,
  EngineStatus,
  PersistedSettings,
  PlanSummary,
  PostSyncAction,
  ServerRegion,
  SupportPolicy,
  TeamCheckConfig,
  TeamSyncStatus,
} from "../types/api";

interface DashboardPageProps {
  settings: PersistedSettings;
  onSettingsSaved: (next: PersistedSettings) => void;
  activePlan: BattlePlan | null;
  plans: PlanSummary[];
  deviceStatus: DeviceStatus;
  onDeviceStatusChange: (status: DeviceStatus) => void;
  onSelectPlan: (plan: BattlePlan | null) => void;
  onRefreshPlans: () => Promise<void>;
  onNavigate: (nav: "workbench" | "devices" | "cache") => void;
  onScanDevices: () => void;
  onOpenHelp: () => void;
  chaldeaStatus: ChaldeaBrowserStatus | null;
  openingChaldea: boolean;
  onOpenChaldea: (site?: ChaldeaSite) => void;
  onSwitchChaldeaSite: (site: ChaldeaSite) => void;
}

const APPLE_TYPES = [
  { id: "gold", label: "金果", title: "黄金果实（全回复）", ring: "border-amber-400/70 bg-amber-500/15 text-amber-200" },
  { id: "silver", label: "银果", title: "白银果实（50%回复）", ring: "border-slate-300/60 bg-slate-400/15 text-slate-100" },
  { id: "blue", label: "蓝果", title: "青铜果实（40AP）", ring: "border-sky-400/70 bg-sky-500/15 text-sky-200" },
  { id: "copper", label: "铜果", title: "赤铜果实（10AP）", ring: "border-orange-400/70 bg-orange-500/15 text-orange-200" },
  { id: "rainbow", label: "圣晶", title: "圣晶石（全回复）", ring: "border-fuchsia-400/70 bg-fuchsia-500/15 text-fuchsia-200" },
];

const STAGE_LABELS: Record<string, string> = {
  idle: "待命",
  unknown: "过渡中",
  loading: "加载中",
  connecting: "连接中",
  assist: "助战选人",
  team: "编队校验",
  battle_main: "释放技能",
  battle_cards: "选卡出击",
  settlement: "战斗结算",
  apple: "体力回复",
  data_update: "数据更新",
};

export function DashboardPage({
  settings,
  onSettingsSaved,
  activePlan,
  plans,
  deviceStatus,
  onDeviceStatusChange,
  onSelectPlan,
  onRefreshPlans,
  onNavigate,
  onScanDevices,
  onOpenHelp,
  chaldeaStatus,
  openingChaldea,
  onOpenChaldea,
  onSwitchChaldeaSite,
}: DashboardPageProps) {
  const [shareInput, setShareInput] = useState("");
  const [importing, setImporting] = useState(false);
  const [connectingDevice, setConnectingDevice] = useState(false);
  const [savingPlan, setSavingPlan] = useState(false);
  const [planDirty, setPlanDirty] = useState(false);
  const [settingsSavedFlash, setSettingsSavedFlash] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [syncInfo, setSyncInfo] = useState<AtlasSyncSummary | null>(null);

  const [deviceSerial, setDeviceSerial] = useState(
    deviceStatus.serial ?? settings.last_device_serial ?? "",
  );
  const [wsState, setWsState] = useState("连接中");
  const [debugOverlay, setDebugOverlay] = useState(true);
  const [frameTick, setFrameTick] = useState(0);
  const [logs, setLogs] = useState<string[]>([]);
  const [exportingLogs, setExportingLogs] = useState(false);
  const [exportLogHint, setExportLogHint] = useState<string | null>(null);
  const [alertModal, setAlertModal] = useState<{
    title: string;
    detail: string;
    reason?: string;
  } | null>(null);
  const [noticeModal, setNoticeModal] = useState<{
    id: number;
    title: string;
    detail: string;
    reason?: string;
  } | null>(null);
  const dismissedNoticeIdRef = useRef<number>(0);
  const onDeviceStatusChangeRef = useRef(onDeviceStatusChange);
  onDeviceStatusChangeRef.current = onDeviceStatusChange;
  const [engineStatus, setEngineStatus] = useState<EngineStatus>({
    state: "idle",
    plan_id: null,
    plan_name: null,
    runs_completed: 0,
    target_runs: 0,
    current_stage: "unknown",
    current_wave: null,
    current_turn: 0,
    avg_run_sec: 0,
    stuck_restarts: 0,
    last_message: "空闲",
    last_error: null,
  });
  const [teamSyncStatus, setTeamSyncStatus] = useState<TeamSyncStatus>({
    state: "idle",
    plan_id: null,
    plan_name: null,
    step_index: 0,
    total_steps: 0,
    current_step_label: null,
    slots_updated: [],
    ces_updated: [],
    mc_updated: false,
    last_message: "空闲",
    last_error: null,
  });

  const isRunning = engineStatus.state === "running" || engineStatus.state === "stopping";
  const isTeamSyncRunning =
    teamSyncStatus.state === "running" || teamSyncStatus.state === "stopping";

  useEffect(() => {
    void api
      .getEngineStatus()
      .then((st) => {
        setEngineStatus(st);
        if (st.state === "paused_alert" && st.alert_title) {
          setAlertModal({
            title: st.alert_title,
            detail: st.alert_detail || st.last_error || "",
            reason: st.alert_reason || undefined,
          });
        }
        if (
          st.state === "running" &&
          st.notice_id &&
          st.notice_title &&
          st.notice_id > dismissedNoticeIdRef.current
        ) {
          setNoticeModal({
            id: st.notice_id,
            title: st.notice_title,
            detail: st.notice_detail || "",
            reason: st.notice_reason || undefined,
          });
        }
      })
      .catch(() => undefined);
    void api
      .getTeamSyncStatus()
      .then((ts) => {
        setTeamSyncStatus(ts);
        if (ts.state === "paused_alert" && ts.alert_title) {
          setAlertModal({
            title: ts.alert_title,
            detail: ts.alert_detail || ts.last_error || "",
            reason: ts.alert_reason || undefined,
          });
        }
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if ((!isRunning && !isTeamSyncRunning) || !deviceStatus.connected) return;
    const timer = window.setInterval(() => setFrameTick((t) => t + 1), 1500);
    return () => window.clearInterval(timer);
  }, [isRunning, isTeamSyncRunning, deviceStatus.connected]);

  const handleStartBattle = async () => {
    if (!activePlan?.plan_id) {
      setError("请先选择或导入一个刷本剧本");
      return;
    }
    if (!deviceStatus.connected) {
      setError("请先在顶部点击「连接」连接 ADB 设备");
      return;
    }
    setError(null);
    try {
      if (planDirty) {
        await handleSavePlan();
      }
      const next = await api.startEngine({
        plan_id: activePlan.plan_id,
        target_runs: settings.target_runs,
        apple_priority: settings.apple_priority,
        allow_other_apple: settings.allow_other_apple,
        clear_ap_after_target: settings.clear_ap_after_target,
        stop_on_full_bond: settings.stop_on_full_bond,
        on_card_miss: settings.on_card_miss,
      });
      setAlertModal(null);
      setNoticeModal(null);
      dismissedNoticeIdRef.current = 0;
      setEngineStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStopBattle = async () => {
    try {
      const next = await api.stopEngine();
      setEngineStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStartTeamSync = async (payload: {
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
  }) => {
    if (!deviceStatus.connected) {
      setError("请先在顶部点击「连接」连接 ADB 设备");
      return;
    }
    setError(null);
    try {
      if (planDirty) {
        await handleSavePlan();
      }
      const next = await api.startTeamSync(payload);
      setAlertModal(null);
      setTeamSyncStatus(next);
      // Reload plan in case startTeamSync aligned support or check_ce toggles
      if (activePlan?.plan_id) {
        const refreshed = await api.getPlan(activePlan.plan_id).catch(() => null);
        if (refreshed) onSelectPlan(refreshed);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStopTeamSync = async () => {
    try {
      const next = await api.stopTeamSync();
      setTeamSyncStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExportDebugLogs = async () => {
    setExportingLogs(true);
    setExportLogHint(null);
    try {
      const res = await api.exportDebugLogs(activePlan?.plan_id ?? null);
      const blob = new Blob([res.content], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = res.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setExportLogHint(
        res.saved_rel_path
          ? `已导出 ${res.entry_count} 条详细日志（已备份至 ${res.saved_rel_path}）`
          : `已导出 ${res.entry_count} 条详细日志`,
      );
      window.setTimeout(() => setExportLogHint(null), 6000);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingLogs(false);
    }
  };

  const handleQuickConnectToggle = async () => {
    setError(null);
    if (deviceStatus.connected) {
      const next = await api.disconnectDevice();
      onDeviceStatusChange(next);
      return;
    }
    if (!deviceSerial.trim()) return;
    setConnectingDevice(true);
    try {
      const next = await api.connectDevice({
        serial: deviceSerial.trim(),
        server: settings.server,
        prefer_droidcast: true,
      });
      onDeviceStatusChange(next);
      setFrameTick((t) => t + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setConnectingDevice(false);
    }
  };

  useEffect(() => {
    if (deviceStatus.connected && deviceStatus.serial) {
      setDeviceSerial(deviceStatus.serial);
    }
  }, [deviceStatus.connected, deviceStatus.serial]);

  useEffect(() => {
    if (!deviceStatus.connected) {
      setDeviceSerial(settings.last_device_serial ?? "");
    }
  }, [deviceStatus.connected, settings.last_device_serial]);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/monitor`);
    ws.onopen = () => setWsState("就绪");
    ws.onclose = () => setWsState("断开");
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.status) {
          const nextStatus = data.status as EngineStatus;
          setEngineStatus(nextStatus);
          if (nextStatus.state === "paused_alert" && nextStatus.alert_title) {
            setAlertModal({
              title: nextStatus.alert_title,
              detail: nextStatus.alert_detail || nextStatus.last_error || "",
              reason: nextStatus.alert_reason || undefined,
            });
          }
          if (
            nextStatus.state === "running" &&
            nextStatus.notice_id &&
            nextStatus.notice_title &&
            nextStatus.notice_id > dismissedNoticeIdRef.current
          ) {
            setNoticeModal({
              id: nextStatus.notice_id,
              title: nextStatus.notice_title,
              detail: nextStatus.notice_detail || "",
              reason: nextStatus.notice_reason || undefined,
            });
          } else if (!nextStatus.notice_reason) {
            setNoticeModal((prev) => (prev?.reason === "droidcast_degraded" ? null : prev));
          }
        }
        if (data.team_sync_status) {
          const nextTeamSync = data.team_sync_status as TeamSyncStatus;
          setTeamSyncStatus(nextTeamSync);
          if (nextTeamSync.state === "paused_alert" && nextTeamSync.alert_title) {
            setAlertModal({
              title: nextTeamSync.alert_title,
              detail: nextTeamSync.alert_detail || nextTeamSync.last_error || "",
              reason: nextTeamSync.alert_reason || undefined,
            });
          }
        }
        if (data.completed_modal && data.completed_modal.title) {
          setAlertModal({
            title: String(data.completed_modal.title),
            detail: String(data.completed_modal.detail || data.message || ""),
            reason: String(data.completed_modal.reason || "auto_team_completed"),
          });
        }
        if (data.type === "alert" && data.title) {
          setAlertModal({
            title: String(data.title),
            detail: String(data.detail || data.message || ""),
            reason: data.reason ? String(data.reason) : undefined,
          });
        }
        if (data.type === "notice" && data.title) {
          const nid = Number(data.notice_id ?? 0);
          if (nid === 0 || nid > dismissedNoticeIdRef.current) {
            setNoticeModal({
              id: nid,
              title: String(data.title),
              detail: String(data.detail || data.message || ""),
              reason: data.reason ? String(data.reason) : undefined,
            });
          }
          void api
            .getDeviceStatus()
            .then((st) => onDeviceStatusChangeRef.current(st))
            .catch(() => undefined);
        }
        if (data.message) {
          setLogs((prev) =>
            [`[${new Date().toLocaleTimeString()}] ${data.message}`, ...prev].slice(0, 60),
          );
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, []);

  const persistSettingPatch = async (patch: Partial<PersistedSettings>) => {
    const next = { ...settings, ...patch };
    const saved = await api.updateSettings(next);
    onSettingsSaved(saved);
    setSettingsSavedFlash(true);
    setTimeout(() => setSettingsSavedFlash(false), 1200);
  };

  const handleImport = async () => {
    if (!shareInput.trim()) return;
    setImporting(true);
    setError(null);
    try {
      const resp = await api.importLaplaceShare({
        share_input: shareInput.trim(),
        server: settings.server,
        download_assets: true,
        auto_save: true,
      });
      onSelectPlan(resp.plan);
      setSyncInfo(resp.sync);
      setPlanDirty(false);
      setShareInput("");
      await onRefreshPlans();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  const handleLoadPlan = async (planId: string) => {
    if (!planId) return;
    setError(null);
    try {
      const loaded = await api.getPlan(planId);
      onSelectPlan(loaded);
      setPlanDirty(false);
      setSyncInfo(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleToggleSupport = async (slot: number | null) => {
    if (!activePlan?.plan_id) return;
    if (planDirty) {
      await api.savePlan(activePlan.plan_id, activePlan);
    }
    const updated = await api.setPlanSupport(activePlan.plan_id, slot, null);
    onSelectPlan(updated);
    setPlanDirty(false);
  };

  const handleToggleCheckCe = (
    slot: number,
    enabled: boolean,
    field: "check_ce" | "check_bond_ce" | "check_reward_ce" = "check_ce",
  ) => {
    if (!activePlan) return;
    onSelectPlan({
      ...activePlan,
      team: activePlan.team.map((m) => (m.slot === slot ? { ...m, [field]: enabled } : m)),
    });
    setPlanDirty(true);
  };

  const handleChangeAssist = (next: AssistFilter) => {
    if (!activePlan) return;
    onSelectPlan({ ...activePlan, assist: next });
    setPlanDirty(true);
  };

  const handleChangeTeamCheck = (next: TeamCheckConfig) => {
    if (!activePlan) return;
    onSelectPlan({ ...activePlan, team_check: next });
    setPlanDirty(true);
  };

  const handleUpdatePlanAutoTeam = async (patch: Partial<AutoTeamConfig>) => {
    if (!activePlan) return;
    const base: AutoTeamConfig = {
      support_policy:
        activePlan.auto_team?.support_policy ??
        (activePlan.team.some((m) => m.is_support) ? "keep" : "self_replace"),
      sync_ce: activePlan.auto_team?.sync_ce ?? true,
      respect_member_ce_toggle: activePlan.auto_team?.respect_member_ce_toggle ?? true,
      require_mlb_ce: activePlan.auto_team?.require_mlb_ce ?? true,
      sync_mystic_code: activePlan.auto_team?.sync_mystic_code ?? activePlan.mystic_code != null,
      keep_empty_slot_servants: activePlan.auto_team?.keep_empty_slot_servants ?? true,
      auto_bond_ce: activePlan.auto_team?.auto_bond_ce ?? false,
      bond_ce_slots: activePlan.auto_team?.bond_ce_slots ?? [],
      bond_full_slots: activePlan.auto_team?.bond_full_slots ?? [],
      bond_atk_priority_slots: activePlan.auto_team?.bond_atk_priority_slots ?? [],
      bond_prefer_frontline_atk: activePlan.auto_team?.bond_prefer_frontline_atk ?? true,
      bond_include_4star: activePlan.auto_team?.bond_include_4star ?? true,
      bond_base_points: activePlan.auto_team?.bond_base_points ?? null,
      post_sync_action: activePlan.auto_team?.post_sync_action ?? "stop_and_notify",
    };
    const nextPlan: BattlePlan = {
      ...activePlan,
      auto_team: { ...base, ...patch },
    };
    onSelectPlan(nextPlan);
    if (nextPlan.plan_id) {
      try {
        const saved = await api.savePlan(nextPlan.plan_id, nextPlan);
        onSelectPlan(saved);
        setPlanDirty(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
        setPlanDirty(true);
      }
    } else {
      setPlanDirty(true);
    }
  };

  const handleSavePlan = async () => {
    if (!activePlan?.plan_id) return;
    setSavingPlan(true);
    try {
      const saved = await api.savePlan(activePlan.plan_id, activePlan);
      onSelectPlan(saved);
      setPlanDirty(false);
      await onRefreshPlans();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingPlan(false);
    }
  };

  const toggleApple = (appleId: string) => {
    const exists = settings.apple_priority.includes(appleId);
    const next = exists
      ? settings.apple_priority.filter((a) => a !== appleId)
      : [...settings.apple_priority, appleId];
    void persistSettingPatch({ apple_priority: next });
  };

  return (
    <div className="min-w-0 space-y-3">
      {/* Top All-in-One Bar: ADB Quick Connect + Server + Plan Picker + Chaldea Import */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-3 backdrop-blur-md">
        <div className="grid grid-cols-1 gap-2.5 lg:grid-cols-[auto_minmax(0,1fr)]">
          {/* ADB & Server Quick Controls */}
          <div data-tour="tour-adb" className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/80 px-2.5 py-1.5">
              <span
                className={`h-2 w-2 shrink-0 rounded-full ${
                  deviceStatus.connected ? "bg-emerald-400" : "bg-amber-400"
                }`}
                title={
                  deviceStatus.connected
                    ? `已连接 ${deviceStatus.serial ?? ""}${
                        deviceStatus.model ? ` · ${deviceStatus.model}` : ""
                      } (${deviceStatus.capture_backend} ${deviceStatus.last_capture_ms}ms)`
                    : "未连接 ADB 设备"
                }
              />
              <PlugZap className="h-3.5 w-3.5 shrink-0 text-sky-400" />
              {deviceStatus.connected ? (
                <div
                  className="flex max-w-[200px] items-center gap-1.5 overflow-hidden text-xs"
                  title={[
                    deviceStatus.serial || deviceSerial,
                    deviceStatus.model ? `型号：${deviceStatus.model}` : null,
                    `${deviceStatus.capture_backend} · ${deviceStatus.width}×${deviceStatus.height} · ${deviceStatus.last_capture_ms}ms`,
                  ]
                    .filter(Boolean)
                    .join(" | ")}
                >
                  <span className="truncate font-mono font-medium text-emerald-200">
                    {deviceStatus.serial || deviceSerial || "已连接设备"}
                  </span>
                  {deviceStatus.model && (
                    <span className="hidden shrink-0 truncate rounded bg-slate-800/90 px-1.5 py-0.5 text-[10px] text-slate-300 xl:inline-block xl:max-w-[76px]">
                      {deviceStatus.model}
                    </span>
                  )}
                </div>
              ) : (
                <input
                  type="text"
                  value={deviceSerial}
                  onChange={(e) => setDeviceSerial(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void handleQuickConnectToggle();
                  }}
                  onBlur={() =>
                    void persistSettingPatch({ last_device_serial: deviceSerial.trim() || null })
                  }
                  placeholder="输入设备地址"
                  className="w-36 bg-transparent font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:outline-none"
                />
              )}
              <button
                type="button"
                disabled={connectingDevice}
                onClick={() => void handleQuickConnectToggle()}
                className={`inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-semibold transition ${
                  deviceStatus.connected
                    ? "bg-rose-500/20 text-rose-200 hover:bg-rose-500/30"
                    : "bg-sky-600 text-white hover:bg-sky-500"
                }`}
              >
                {connectingDevice ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : deviceStatus.connected ? (
                  <Unplug className="h-3 w-3" />
                ) : null}
                {deviceStatus.connected ? "断开" : "连接"}
              </button>
              <button
                type="button"
                onClick={onScanDevices}
                title="跳转到设备与调试并自动扫描模拟器/真机"
                className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-slate-800 px-2 py-1 text-[11px] text-slate-300 transition hover:bg-slate-700 hover:text-sky-200"
              >
                <Radar className="h-3 w-3 text-sky-400" />
                扫描
              </button>
            </div>

            <select
              value={settings.server}
              onChange={(e) => void persistSettingPatch({ server: e.target.value as ServerRegion })}
              className="rounded-xl border border-slate-700/80 bg-slate-950/90 px-2.5 py-2 text-xs font-semibold text-sky-200 focus:border-sky-400 focus:outline-none"
            >
              <option value="JP">日服 JP</option>
              <option value="CN">国服 CN</option>
            </select>
          </div>

          {/* Local Plan Selector + New Chaldea Share Link Import */}
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <div data-tour="tour-import" className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
              <select
                value={activePlan?.plan_id ?? ""}
                onChange={(e) => void handleLoadPlan(e.target.value)}
                className="max-w-[220px] shrink-0 rounded-xl border border-slate-700/80 bg-slate-950/90 px-2.5 py-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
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

              <div className="flex min-w-[200px] flex-1 items-center gap-1.5 rounded-xl border border-slate-700/80 bg-slate-950/90 px-2.5 py-1.5 focus-within:border-sky-400">
                <Link2 className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                <input
                  type="text"
                  value={shareInput}
                  onChange={(e) => setShareInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void handleImport();
                  }}
                  placeholder="粘贴 Chaldea 分享链接（支持 ?data= 或 ?id=）直接导入..."
                  className="w-full bg-transparent text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => void handleImport()}
                  disabled={importing || !shareInput.trim()}
                  className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-sky-600 px-3 py-1 text-xs font-semibold text-white transition hover:bg-sky-500 disabled:opacity-40"
                >
                  {importing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <DownloadCloud className="h-3.5 w-3.5" />
                  )}
                  导入
                </button>
              </div>
            </div>

            <ChaldeaLauncher
              status={chaldeaStatus}
              opening={openingChaldea}
              compact
              hasPlanShareLink={Boolean(activePlan?.source_url)}
              onOpen={onOpenChaldea}
              onSwitchSite={onSwitchChaldeaSite}
            />

            <button
              type="button"
              data-tour="tour-help"
              onClick={onOpenHelp}
              title="使用教程与帮助"
              aria-label="使用教程与帮助"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-slate-700/80 bg-slate-950/90 text-slate-300 transition hover:border-sky-400/60 hover:bg-sky-500/15 hover:text-sky-200"
            >
              <HelpCircle className="h-4 w-4" />
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-2.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}
        {syncInfo && (
          <div className="mt-2.5 flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5 text-xs text-emerald-200">
            <BookmarkCheck className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
            <span>
              已同步 Atlas：从者 {syncInfo.servants_synced.length} 名 · 礼装{" "}
              {syncInfo.equips_synced.length} 张 · 新下载 {syncInfo.assets_downloaded} 项 / 缓存命中{" "}
              {syncInfo.assets_from_cache} 项
            </span>
          </div>
        )}
      </section>

      {/* Main 2-Column All-in-One Mission Control */}
      <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-[minmax(0,1fr)_316px]">
        {/* Left Main Area: Team + Assist/TeamCheck Rules + Compact Turn Overview */}
        <div data-tour="tour-workspace" className="min-w-0 space-y-3">
          {activePlan ? (
            <>
              {/* Plan Title Bar */}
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

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleSavePlan()}
                    disabled={!planDirty || savingPlan}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/50 bg-sky-500/20 px-3 py-1.5 text-xs font-semibold text-sky-100 transition hover:bg-sky-500/30 disabled:opacity-40"
                  >
                    {savingPlan ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Save className="h-3.5 w-3.5" />
                    )}
                    {planDirty ? "保存修改" : "已保存"}
                  </button>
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
              </div>

              {activePlan.warnings.length > 0 && (
                <div className="flex items-start gap-2 rounded-2xl border border-amber-500/35 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <div className="space-y-0.5">
                    {activePlan.warnings.map((w, i) => (
                      <div key={i}>{w}</div>
                    ))}
                  </div>
                </div>
              )}

              {/* 6-slot Team Formation */}
              <TeamGrid
                team={activePlan.team}
                mysticCode={activePlan.mystic_code}
                checkOwnPolicy={activePlan.team_check.check_own_servants}
                supportRequireGrand={Boolean(activePlan.assist.require_grand)}
                onToggleSupport={(slot) => void handleToggleSupport(slot)}
                onToggleCheckCe={handleToggleCheckCe}
              />

              {/* Auto-Team Formation Builder Panel + First-Time Tutorial */}
              <AutoTeamPanel
                plan={activePlan}
                settings={settings}
                deviceConnected={deviceStatus.connected}
                farmingRunning={isRunning}
                teamSyncStatus={teamSyncStatus}
                onUpdateSettings={persistSettingPatch}
                onUpdatePlanAutoTeam={handleUpdatePlanAutoTeam}
                onCancelPlanSupport={() => void handleToggleSupport(null)}
                onStartTeamSync={handleStartTeamSync}
                onStopTeamSync={handleStopTeamSync}
              />

              {/* Assist Filter + Pre-battle Team Check Rules */}
              <AssistAndTeamCheckCard
                assist={activePlan.assist}
                teamCheck={activePlan.team_check}
                team={activePlan.team}
                mysticCode={activePlan.mystic_code}
                onChangeAssist={handleChangeAssist}
                onChangeTeamCheck={handleChangeTeamCheck}
              />

              {/* Visual Turn Overview Strip + Per-Run Granular Skill & Card Progress Bar */}
              <section className="rounded-2xl border border-slate-800/90 bg-slate-900/60 p-3.5">
                {(() => {
                  type PipelineStep = {
                    key: string;
                    label: string;
                    kind: "assist" | "team" | "turn_skills" | "turn_cards" | "settlement";
                    turnIndex?: number;
                    actionCount?: number;
                  };
                  const pipelineSteps: PipelineStep[] = [
                    { key: "assist", label: "助战", kind: "assist" },
                    { key: "team", label: "编队", kind: "team" },
                  ];
                  for (const t of activePlan.turns) {
                    if (t.actions.length > 0) {
                      pipelineSteps.push({
                        key: `t${t.turn_index}-skills`,
                        label: `T${t.turn_index} 技能`,
                        kind: "turn_skills",
                        turnIndex: t.turn_index,
                        actionCount: t.actions.length,
                      });
                    }
                    pipelineSteps.push({
                      key: `t${t.turn_index}-cards`,
                      label: `T${t.turn_index} 选卡`,
                      kind: "turn_cards",
                      turnIndex: t.turn_index,
                    });
                  }
                  pipelineSteps.push({ key: "settlement", label: "结算", kind: "settlement" });

                  const activeTurnNum = engineStatus.current_turn;
                  const activeStage = engineStatus.current_stage;
                  const inCardsPhase =
                    activeStage === "battle_cards" || (engineStatus.current_card_index ?? 0) > 0;
                  const actIdx = engineStatus.current_action_index ?? 0;
                  const actTotal = engineStatus.current_turn_actions ?? 0;
                  const cardIdx = engineStatus.current_card_index ?? 0;

                  // Determine active granular milestone index in this single run (-1 when idle)
                  let activeStepIdx = -1;
                  if (engineStatus.state === "finished") {
                    activeStepIdx = pipelineSteps.length;
                  } else if (isRunning || engineStatus.state === "paused_alert") {
                    if (activeStage === "assist" || activeStage === "apple") {
                      activeStepIdx = 0;
                    } else if (activeStage === "team") {
                      activeStepIdx = 1;
                    } else if (activeStage === "settlement") {
                      activeStepIdx = pipelineSteps.length - 1;
                    } else if (activeTurnNum > 0) {
                      const clampedTurn = Math.min(activePlan.turns.length, activeTurnNum);
                      const skillStepIdx = pipelineSteps.findIndex(
                        (s) => s.kind === "turn_skills" && s.turnIndex === clampedTurn,
                      );
                      const cardStepIdx = pipelineSteps.findIndex(
                        (s) => s.kind === "turn_cards" && s.turnIndex === clampedTurn,
                      );
                      if (inCardsPhase || skillStepIdx === -1) {
                        activeStepIdx = cardStepIdx >= 0 ? cardStepIdx : pipelineSteps.length - 2;
                      } else {
                        activeStepIdx = skillStepIdx;
                      }
                    } else {
                      activeStepIdx = 0;
                    }
                  }

                  // Compute fine-grained single-run percentage (0..100%) accurate to skill & card taps
                  let stepPct = 0;
                  if (engineStatus.state === "finished") {
                    stepPct = 100;
                  } else if (activeStepIdx >= 0 && activeStepIdx < pipelineSteps.length) {
                    const curStep = pipelineSteps[activeStepIdx];
                    let subStep = 0.4;
                    if (curStep.kind === "turn_skills") {
                      const denom = Math.max(1, actTotal || curStep.actionCount || 1);
                      subStep =
                        engineStatus.current_action_label === "进入选卡"
                          ? 0.98
                          : Math.min(0.95, Math.max(0.12, actIdx / denom));
                    } else if (curStep.kind === "turn_cards") {
                      subStep = cardIdx > 0 ? Math.min(0.98, cardIdx / 3) : 0.25;
                    } else if (curStep.kind === "settlement") {
                      subStep = 0.85;
                    }
                    stepPct = Math.min(
                      100,
                      Math.max(0, ((activeStepIdx + subStep) / pipelineSteps.length) * 100),
                    );
                  }

                  const liveStepText =
                    engineStatus.state === "idle"
                      ? "待命"
                      : engineStatus.state === "finished"
                        ? "本轮完成"
                        : engineStatus.state === "paused_alert"
                          ? "已暂停"
                          : engineStatus.state === "error"
                            ? "异常"
                            : activeTurnNum > 0 && inCardsPhase
                              ? `T${activeTurnNum} 选卡 ${cardIdx > 0 ? `${cardIdx}/3` : ""}${
                                  engineStatus.current_card_label
                                    ? ` · ${engineStatus.current_card_label}`
                                    : ""
                                }`.trim()
                              : activeTurnNum > 0 && activeStage === "battle_main"
                                ? engineStatus.current_action_label === "进入选卡"
                                  ? `T${activeTurnNum} · 进入选卡`
                                  : `T${activeTurnNum} 技能 ${actIdx}/${actTotal}${
                                      engineStatus.current_action_label
                                        ? ` · ${engineStatus.current_action_label}`
                                        : ""
                                    }`
                                : STAGE_LABELS[activeStage] ?? activeStage;

                  const formatCompactAction = (
                    act: BattlePlan["turns"][number]["actions"][number],
                  ): { label: string; icon: string | null } => {
                    if (act.kind === "enemy_target") {
                      return { label: `集火敌${act.enemy_index + 1}`, icon: null };
                    }
                    if (act.kind === "order_change") {
                      return {
                        label: `换人 ${act.front_slot + 1}↔${act.back_slot + 1}`,
                        icon: act.skill_icon ?? null,
                      };
                    }
                    const tgt =
                      act.needs_ally_target && act.ally_target != null
                        ? `→${act.ally_target + 1}`
                        : "";
                    if (act.source === "master") {
                      return {
                        label: `御主S${act.skill_index + 1}${tgt}`,
                        icon: act.skill_icon ?? null,
                      };
                    }
                    return {
                      label: `${(act.slot ?? 0) + 1}号S${act.skill_index + 1}${tgt}`,
                      icon: act.skill_icon ?? null,
                    };
                  };

                  const activeTurnPlan =
                    (isRunning || engineStatus.state === "paused_alert") && activeTurnNum > 0
                      ? activePlan.turns.find((t) => t.turn_index === activeTurnNum) ?? null
                      : null;

                  return (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <NpSwordIcon className="h-4 w-4 text-sky-400" />
                          <h3 className="text-xs font-semibold tracking-wide text-slate-200">
                            回合轴速览
                          </h3>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                            {activePlan.turns.length}T
                          </span>
                          <span
                            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                              isRunning
                                ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40"
                                : engineStatus.state === "paused_alert"
                                  ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/40"
                                  : engineStatus.state === "finished"
                                    ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/40"
                                    : "bg-slate-800/80 text-slate-400"
                            }`}
                          >
                            {isRunning && (
                              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-400" />
                            )}
                            {liveStepText}
                          </span>
                        </div>

                        <button
                          type="button"
                          onClick={() => onNavigate("workbench")}
                          className="inline-flex items-center gap-0.5 text-[11px] text-sky-400 hover:underline"
                        >
                          精调 <ArrowUpRight className="h-3 w-3" />
                        </button>
                      </div>

                      {/* Per-Run Granular Progress Track + Skill/Card Milestone Nodes */}
                      <div className="mt-2.5">
                        <div className="h-1.5 overflow-hidden rounded-full bg-slate-950/90 ring-1 ring-slate-800/90">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              engineStatus.state === "paused_alert"
                                ? "bg-gradient-to-r from-amber-500 to-orange-400"
                                : engineStatus.state === "error"
                                  ? "bg-rose-500"
                                  : "bg-gradient-to-r from-sky-500 via-cyan-400 to-emerald-400"
                            }`}
                            style={{ width: `${stepPct}%` }}
                          />
                        </div>
                        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1">
                          {pipelineSteps.map((step, idx) => {
                            const done = activeStepIdx > idx;
                            const active = activeStepIdx === idx;
                            return (
                              <span
                                key={step.key}
                                className={`inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-[10px] font-medium transition ${
                                  active
                                    ? engineStatus.state === "paused_alert"
                                      ? "bg-amber-500/25 font-bold text-amber-200 ring-1 ring-amber-400/45"
                                      : step.kind === "turn_cards"
                                        ? "bg-amber-500/20 font-bold text-amber-100 ring-1 ring-amber-400/45"
                                        : "bg-sky-500/25 font-bold text-sky-100 ring-1 ring-sky-400/45"
                                    : done
                                      ? "bg-emerald-500/15 text-emerald-300"
                                      : "text-slate-500"
                                }`}
                              >
                                {done && <Check className="h-2.5 w-2.5" />}
                                {step.label}
                              </span>
                            );
                          })}
                        </div>

                        {/* Live Per-Skill & Per-Card Execution Strip for Active Turn */}
                        {activeTurnPlan && (
                          <div className="mt-2 flex flex-wrap items-center gap-1 rounded-xl border border-slate-800/90 bg-slate-950/75 px-2.5 py-1.5 text-[10px]">
                            <span className="mr-0.5 font-mono font-bold text-sky-300">
                              T{activeTurnPlan.turn_index}
                            </span>
                            {activeTurnPlan.actions.map((act, aIdx) => {
                              const stepNo = aIdx + 1;
                              const isActDone =
                                inCardsPhase ||
                                engineStatus.current_action_label === "进入选卡" ||
                                actIdx > stepNo;
                              const isActNow =
                                !inCardsPhase &&
                                engineStatus.current_action_label !== "进入选卡" &&
                                actIdx === stepNo;
                              const info = formatCompactAction(act);
                              return (
                                <span
                                  key={`act-${stepNo}`}
                                  className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-medium transition ${
                                    isActNow
                                      ? "border-sky-400/70 bg-sky-500/25 text-sky-100 shadow-sm shadow-sky-500/20"
                                      : isActDone
                                        ? "border-emerald-500/35 bg-emerald-500/12 text-emerald-300"
                                        : "border-slate-800 bg-slate-900/70 text-slate-500"
                                  }`}
                                >
                                  {info.icon && (
                                    <img
                                      src={info.icon}
                                      alt=""
                                      className="h-3 w-3 rounded-sm object-cover"
                                    />
                                  )}
                                  {isActDone && <Check className="h-2.5 w-2.5 text-emerald-400" />}
                                  {isActNow && (
                                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-300" />
                                  )}
                                  {info.label}
                                </span>
                              );
                            })}
                            {activeTurnPlan.actions.length > 0 && (
                              <span className="px-0.5 text-slate-600">→</span>
                            )}
                            {[0, 1, 2].map((cSlot) => {
                              const cNo = cSlot + 1;
                              const liveLabel = engineStatus.current_turn_cards?.[cSlot];
                              const plannedRule = activeTurnPlan.cards.slots[cSlot];
                              const fallbackLabel = plannedRule
                                ? plannedRule.kind === "np"
                                  ? `${(plannedRule.servant_slot ?? 0) + 1}号宝具`
                                  : `${(plannedRule.servant_slot ?? 0) + 1}号${plannedRule.preferred_color ?? "卡"}`
                                : `卡#${cNo}`;
                              const isCardDone = inCardsPhase && cardIdx > cNo;
                              const isCardNow = inCardsPhase && cardIdx === cNo;
                              return (
                                <span
                                  key={`card-${cNo}`}
                                  className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-medium transition ${
                                    isCardNow
                                      ? "border-amber-400/75 bg-amber-500/25 text-amber-100 shadow-sm shadow-amber-500/20"
                                      : isCardDone
                                        ? "border-emerald-500/35 bg-emerald-500/12 text-emerald-300"
                                        : "border-slate-800 bg-slate-900/70 text-slate-500"
                                  }`}
                                >
                                  {isCardDone && <Check className="h-2.5 w-2.5 text-emerald-400" />}
                                  {isCardNow && (
                                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-300" />
                                  )}
                                  {liveLabel || fallbackLabel}
                                </span>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </>
                  );
                })()}

                <div className="mt-2.5 grid grid-cols-1 gap-2.5 md:grid-cols-3">
                  {activePlan.turns.map((turn) => {
                    const isActiveTurn =
                      (isRunning || engineStatus.state === "paused_alert") &&
                      engineStatus.current_turn === turn.turn_index;
                    const isDoneTurn =
                      (isRunning || engineStatus.state === "finished") &&
                      (engineStatus.state === "finished" ||
                        engineStatus.current_turn > turn.turn_index);
                    const turnInCards =
                      isActiveTurn &&
                      (engineStatus.current_stage === "battle_cards" ||
                        (engineStatus.current_card_index ?? 0) > 0);
                    const curActIdx = engineStatus.current_action_index ?? 0;
                    const curCardIdx = engineStatus.current_card_index ?? 0;
                    return (
                      <div
                        key={turn.turn_index}
                        className={`rounded-xl border p-2.5 text-xs transition ${
                          isActiveTurn
                            ? "border-sky-400/70 bg-sky-500/12 shadow-md shadow-sky-500/10"
                            : isDoneTurn
                              ? "border-emerald-500/35 bg-emerald-500/8"
                              : "border-slate-800/90 bg-slate-950/70"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1 font-mono text-xs font-bold text-sky-300">
                            T{turn.turn_index}
                            {turn.expected_wave && (
                              <span className="rounded bg-slate-800/90 px-1 py-0.5 text-[9px] font-medium text-slate-300">
                                W{turn.expected_wave}
                              </span>
                            )}
                            {isDoneTurn && <Check className="h-3 w-3 text-emerald-400" />}
                            {isActiveTurn && (
                              <span
                                className={`rounded px-1 py-0.5 text-[9px] font-semibold ${
                                  turnInCards
                                    ? "bg-amber-500/30 text-amber-100"
                                    : "bg-sky-500/30 text-sky-100"
                                }`}
                              >
                                {turnInCards
                                  ? `选卡 ${curCardIdx}/3`
                                  : `技能 ${curActIdx}/${turn.actions.length}`}
                              </span>
                            )}
                          </span>
                          {/* Mini per-action icon strip with live done/active highlights */}
                          <div className="flex flex-wrap items-center justify-end gap-0.5">
                            {turn.actions.slice(0, 7).map((act, si) => {
                              const stepNo = si + 1;
                              const actDone =
                                isDoneTurn ||
                                (isActiveTurn &&
                                  (turnInCards ||
                                    engineStatus.current_action_label === "进入选卡" ||
                                    curActIdx > stepNo));
                              const actNow =
                                isActiveTurn &&
                                !turnInCards &&
                                engineStatus.current_action_label !== "进入选卡" &&
                                curActIdx === stepNo;
                              const icon = "skill_icon" in act ? act.skill_icon : null;
                              const ringCls = actNow
                                ? "border-sky-400 ring-1 ring-sky-400/70 animate-pulse"
                                : actDone
                                  ? "border-emerald-400/75 opacity-100"
                                  : isActiveTurn
                                    ? "border-slate-700/80 opacity-50"
                                    : "border-slate-700/80";
                              return icon ? (
                                <img
                                  key={si}
                                  src={icon}
                                  alt=""
                                  className={`h-4 w-4 rounded border bg-slate-900 ${ringCls}`}
                                />
                              ) : (
                                <span
                                  key={si}
                                  className={`inline-flex h-4 min-w-[16px] items-center justify-center rounded border bg-slate-900 px-0.5 font-mono text-[8px] text-slate-300 ${ringCls}`}
                                  title={
                                    act.kind === "enemy_target"
                                      ? `切集火→敌${act.enemy_index + 1}`
                                      : act.kind === "order_change"
                                        ? "换人"
                                        : `S${act.skill_index + 1}`
                                  }
                                >
                                  {act.kind === "enemy_target"
                                    ? `敌${act.enemy_index + 1}`
                                    : act.kind === "order_change"
                                      ? "换"
                                      : `S${act.skill_index + 1}`}
                                </span>
                              );
                            })}
                            {turn.actions.length > 7 && (
                              <span className="ml-0.5 font-mono text-[9px] text-slate-400">
                                +{turn.actions.length - 7}
                              </span>
                            )}
                            {turn.actions.length === 0 && (
                              <span className="text-[10px] text-slate-600">无技</span>
                            )}
                          </div>
                        </div>

                        {/* Visual 3-Card Row with Servant Mini-Avatars + Live Card Selection Highlights */}
                        <div className="mt-2 grid grid-cols-3 gap-1.5">
                          {turn.cards.slots.map((slot, idx) => {
                            const cNo = idx + 1;
                            const cardDone = isDoneTurn || (turnInCards && curCardIdx > cNo);
                            const cardNow = turnInCards && curCardIdx === cNo;
                            const member =
                              activePlan.team.find(
                                (m) =>
                                  (slot.svt_id != null && m.svt_id === slot.svt_id) ||
                                  (slot.servant_slot != null && m.slot === slot.servant_slot),
                              ) ?? null;
                            return (
                              <div
                                key={idx}
                                className={`relative flex items-center gap-1 rounded-lg border px-1.5 py-1 transition ${
                                  cardNow
                                    ? "border-amber-300 bg-amber-500/25 ring-1 ring-amber-400/70"
                                    : cardDone
                                      ? "border-emerald-400/60 bg-emerald-500/15"
                                      : slot.kind === "np"
                                        ? "border-amber-400/50 bg-amber-500/15"
                                        : slot.preferred_color === "B"
                                          ? "border-rose-500/35 bg-rose-500/12"
                                          : slot.preferred_color === "A"
                                            ? "border-blue-500/35 bg-blue-500/12"
                                            : "border-emerald-500/35 bg-emerald-500/12"
                                }`}
                                title={`${member?.name_cn || member?.name || ""} ${
                                  slot.kind === "np" ? "宝具" : slot.preferred_color
                                }${slot.required ? "（必选）" : "（补卡）"}`}
                              >
                                {member?.face_asset ? (
                                  <img
                                    src={member.face_asset}
                                    alt=""
                                    className="h-5 w-5 shrink-0 rounded object-cover"
                                  />
                                ) : (
                                  <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded bg-slate-800 font-mono text-[9px] text-slate-300">
                                    {(slot.servant_slot ?? 0) + 1}
                                  </span>
                                )}
                                <CardEmblem
                                  color={slot.preferred_color}
                                  isNp={slot.kind === "np"}
                                  size="xs"
                                />
                                {cardDone ? (
                                  <Check className="ml-auto h-3 w-3 text-emerald-300" />
                                ) : slot.kind === "command" && slot.required ? (
                                  <span className="ml-auto rounded bg-amber-400/25 px-1 text-[8px] font-bold text-amber-200">
                                    必
                                  </span>
                                ) : null}
                                {slot.prefer_crit && (
                                  <span className="text-[9px] text-amber-300">★</span>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            </>
          ) : (
            <div className="flex min-h-[380px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/35 p-8 text-center">
              <DownloadCloud className="h-9 w-9 text-sky-400/75" />
              <h3 className="mt-3 text-sm font-semibold text-slate-200">
                在顶部选择本地剧本，或粘贴 Chaldea 链接一键开刷
              </h3>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                导入后将自动从 Atlas Academy 拉取所需立绘与技能元数据，并自动推导助战技能等级与配队检测规则。
              </p>
            </div>
          )}
        </div>

        {/* Right Launch & Live Monitor Column */}
        <aside className="min-w-0 space-y-3">
          {/* Farming Settings + Primary Launch Button */}
          <section data-tour="tour-launch" className="rounded-2xl border border-slate-800/90 bg-slate-900/75 p-3.5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">刷本设置与启动</h3>
              {settingsSavedFlash && (
                <span className="inline-flex items-center gap-1 text-[11px] text-emerald-300">
                  <Check className="h-3 w-3" /> 已保存
                </span>
              )}
            </div>

            {/* Target Runs */}
            <div className="mt-3">
              <div className="flex items-center justify-between text-xs text-slate-300">
                <span>刷本次数</span>
                <input
                  type="number"
                  min={1}
                  max={9999}
                  value={settings.target_runs}
                  onChange={(e) =>
                    void persistSettingPatch({ target_runs: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-right font-mono text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
                />
              </div>
              <div className="mt-2 grid grid-cols-5 gap-1">
                {[1, 5, 10, 20, 50].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => void persistSettingPatch({ target_runs: n })}
                    className={`rounded-lg py-1 font-mono text-[11px] transition ${
                      settings.target_runs === n
                        ? "bg-sky-500/30 font-bold text-sky-100 ring-1 ring-sky-400/50"
                        : "bg-slate-950 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                    }`}
                  >
                    {n}次
                  </button>
                ))}
              </div>
            </div>

            {/* Visual FGO Apple Priority Grid */}
            <div className="mt-3.5">
              <div className="flex items-center justify-between text-xs text-slate-300">
                <span>体力回复</span>
                <span className="text-[10px] text-slate-500">点击排序消耗</span>
              </div>
              <div className="mt-2 grid grid-cols-5 gap-1.5">
                {APPLE_TYPES.map((apple) => {
                  const orderIdx = settings.apple_priority.indexOf(apple.id);
                  const selected = orderIdx !== -1;
                  return (
                    <button
                      key={apple.id}
                      type="button"
                      title={apple.title}
                      onClick={() => toggleApple(apple.id)}
                      className={`relative flex flex-col items-center justify-center rounded-xl border p-1.5 transition ${
                        selected
                          ? `${apple.ring} shadow-sm`
                          : "border-slate-800/80 bg-slate-950/60 text-slate-500 opacity-50 grayscale hover:opacity-80 hover:grayscale-0"
                      }`}
                    >
                      {selected && (
                        <span className="absolute -right-1 -top-1 flex h-4 w-4 items-center justify-center rounded-full bg-sky-500 font-mono text-[9px] font-bold text-white shadow">
                          {orderIdx + 1}
                        </span>
                      )}
                      <AppleIcon appleId={apple.id} size="h-8 w-8" />
                      <span className="mt-0.5 text-[10px] font-semibold leading-none">
                        {apple.label}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Compact Icon Toggles */}
            <div className="mt-3.5 space-y-2 text-xs text-slate-300">
              <div className="flex items-center justify-between rounded-xl border border-slate-800/70 bg-slate-950/60 px-3 py-2">
                <div className="flex items-center gap-2">
                  <Zap className="h-3.5 w-3.5 text-sky-400" />
                  <span>刷满后清自然体</span>
                </div>
                <ToggleSwitch
                  checked={settings.clear_ap_after_target}
                  onChange={(checked) => void persistSettingPatch({ clear_ap_after_target: checked })}
                />
              </div>
              <div className="flex items-center justify-between rounded-xl border border-slate-800/70 bg-slate-950/60 px-3 py-2">
                <div className="flex items-center gap-2">
                  <img
                    src="/icons/bond_cup.png"
                    alt="羁绊"
                    className="h-4 w-4 shrink-0 object-contain"
                  />
                  <span>满羁绊自动停机</span>
                </div>
                <ToggleSwitch
                  checked={settings.stop_on_full_bond}
                  onChange={(checked) => void persistSettingPatch({ stop_on_full_bond: checked })}
                />
              </div>

              {/* Visual Card Miss Strategy Selector */}
              <div className="rounded-xl border border-slate-800/70 bg-slate-950/60 p-2.5">
                <div className="mb-2 px-0.5 text-xs font-medium text-slate-300">
                  补刀/无指定发卡时策略
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {(
                    [
                      {
                        key: "max_damage" as CardMissPolicy,
                        label: "伤害最大化",
                        icon: Swords,
                      },
                      {
                        key: "stop_and_alert" as CardMissPolicy,
                        label: "停机弹窗",
                        icon: AlertTriangle,
                      },
                    ] as const
                  ).map((opt) => {
                    const active = (settings.on_card_miss ?? "max_damage") === opt.key;
                    const Icon = opt.icon;
                    return (
                      <button
                        key={opt.key}
                        type="button"
                        onClick={() => void persistSettingPatch({ on_card_miss: opt.key })}
                        className={`flex items-center justify-center gap-1.5 rounded-lg border px-2.5 py-2 transition ${
                          active
                            ? opt.key === "stop_and_alert"
                              ? "border-amber-400/60 bg-amber-500/20 text-amber-100"
                              : "border-sky-400/60 bg-sky-500/20 text-sky-100"
                            : "border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5 shrink-0" />
                        <span className="text-xs font-semibold">{opt.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Launch Buttons */}
            <div className="mt-4 grid grid-cols-[1fr_auto] gap-2">
              <button
                type="button"
                disabled={
                  isRunning ||
                  isTeamSyncRunning ||
                  !deviceStatus.connected ||
                  !activePlan?.plan_id
                }
                onClick={() => void handleStartBattle()}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 to-teal-600 px-4 py-2.5 text-xs font-bold text-white shadow-lg shadow-emerald-950/50 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-45"
              >
                {isRunning ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> 运行中 ({engineStatus.runs_completed}/
                    {engineStatus.target_runs})
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" /> 开始刷本
                  </>
                )}
              </button>
              <button
                type="button"
                disabled={!isRunning}
                onClick={() => void handleStopBattle()}
                className="inline-flex items-center justify-center rounded-xl border border-rose-500/50 bg-rose-500/20 px-3 py-2.5 text-rose-100 transition hover:bg-rose-500/35 disabled:cursor-not-allowed disabled:opacity-35"
                title="停止刷本"
              >
                <Square className="h-4 w-4" />
              </button>
            </div>

            {/* Overall Runs Progress Bar + Remaining Count */}
            {(() => {
              const targetRuns = Math.max(
                1,
                isRunning || engineStatus.runs_completed > 0
                  ? engineStatus.target_runs || settings.target_runs
                  : settings.target_runs,
              );
              const doneRuns = engineStatus.runs_completed;
              const remainingRuns = Math.max(0, targetRuns - doneRuns);
              const overallPct =
                engineStatus.state === "finished"
                  ? 100
                  : Math.min(100, (doneRuns / targetRuns) * 100);
              return (
                <div className="mt-3 rounded-xl border border-slate-800/80 bg-slate-950/70 p-2.5 text-[11px]">
                  <div className="flex items-center justify-between text-slate-300">
                    <span className="font-mono">
                      已刷 <strong className="text-emerald-300">{doneRuns}</strong>
                      <span className="text-slate-500"> / {targetRuns}</span>
                    </span>
                    <span className="font-mono text-sky-300">
                      剩余 <strong>{remainingRuns}</strong> 次
                    </span>
                  </div>
                  <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-slate-800/90">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        engineStatus.state === "paused_alert"
                          ? "bg-gradient-to-r from-amber-500 to-orange-400"
                          : engineStatus.state === "error"
                            ? "bg-rose-500"
                            : "bg-gradient-to-r from-sky-400 to-emerald-400"
                      }`}
                      style={{ width: `${overallPct}%` }}
                    />
                  </div>
                  {(isRunning || engineStatus.last_error || engineStatus.state === "paused_alert") && (
                    <div className="mt-1.5 truncate text-[10px] text-slate-400">
                      {engineStatus.last_error || engineStatus.last_message}
                    </div>
                  )}
                </div>
              );
            })()}
          </section>

          {/* Compact Live Screen Preview */}
          <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-3.5">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap font-semibold text-slate-200">
                <Activity className="h-3.5 w-3.5 shrink-0 text-sky-400" /> 实时画面
              </span>
              <div className="flex shrink-0 items-center gap-1.5">
                <label className="inline-flex shrink-0 cursor-pointer items-center gap-1 whitespace-nowrap text-[11px] text-slate-400">
                  <Eye className="h-3 w-3 shrink-0" />
                  <input
                    type="checkbox"
                    checked={debugOverlay}
                    onChange={(e) => {
                      setDebugOverlay(e.target.checked);
                      setFrameTick((t) => t + 1);
                    }}
                    className="h-3 w-3 accent-sky-500"
                  />
                  识别框
                </label>
                {deviceStatus.connected && (
                  <button
                    type="button"
                    onClick={() => setFrameTick((t) => t + 1)}
                    className="shrink-0 rounded bg-slate-800 p-1 text-slate-300 hover:text-sky-300"
                    title="刷新截屏"
                  >
                    <Camera className="h-3 w-3" />
                  </button>
                )}
                <span className="shrink-0 whitespace-nowrap rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] leading-tight text-emerald-300">
                  WS {wsState}
                </span>
              </div>
            </div>
            {deviceStatus.connected && (
              <div className="mt-1.5 flex items-center justify-between gap-2 font-mono text-[10px]">
                <span
                  className={`inline-flex min-w-0 items-center gap-1.5 truncate ${
                    deviceStatus.capture_backend === "adb_screencap"
                      ? "text-amber-300"
                      : "text-emerald-300"
                  }`}
                  title={
                    deviceStatus.capture_backend === "adb_screencap"
                      ? "当前处于兼容截屏模式（较慢），建议在周回结束后重新连接设备以恢复 DroidCast"
                      : "高速截屏通道正常"
                  }
                >
                  <span
                    className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                      deviceStatus.capture_backend === "adb_screencap"
                        ? "bg-amber-400"
                        : "bg-emerald-400"
                    }`}
                  />
                  {deviceStatus.capture_backend} · {deviceStatus.last_capture_ms}ms
                </span>
                {deviceStatus.width > 0 && deviceStatus.height > 0 && (
                  <span className="shrink-0 whitespace-nowrap text-slate-500">
                    {deviceStatus.width}×{deviceStatus.height}
                  </span>
                )}
              </div>
            )}
            <div className="mt-2.5 flex aspect-video flex-col items-center justify-center overflow-hidden rounded-xl border border-dashed border-slate-800 bg-slate-950/80 text-center">
              {deviceStatus.connected ? (
                <img
                  src={`/api/devices/screenshot?overlay=${
                    debugOverlay ? "true" : "false"
                  }&plan_id=${encodeURIComponent(activePlan?.plan_id ?? "")}&t=${frameTick}`}
                  alt="Live Preview"
                  className="h-full w-full object-contain"
                />
              ) : (
                <>
                  <span className="text-[11px] text-slate-400">点击顶部「连接」接入 ADB 实机画面</span>
                  <span className="mt-0.5 text-[10px] text-slate-600">
                    调试叠加：{debugOverlay ? "开" : "关"}
                  </span>
                </>
              )}
            </div>
          </section>

          {/* Compact Event Stream */}
          <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                <Terminal className="h-3.5 w-3.5 text-sky-400" /> 实时日志
              </div>
              <button
                type="button"
                disabled={exportingLogs}
                onClick={() => void handleExportDebugLogs()}
                title="导出详细调试日志（包含画面映射参数、剧本筛选配置与逐条识别打分）"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-800/80 px-2 py-1 text-[10px] font-medium text-slate-200 transition hover:border-sky-500/50 hover:bg-sky-500/15 hover:text-sky-200 disabled:opacity-50"
              >
                {exportingLogs ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Download className="h-3 w-3 text-sky-400" />
                )}
                导出日志
              </button>
            </div>
            {exportLogHint && (
              <div className="mt-1.5 truncate rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-[10px] text-emerald-200" title={exportLogHint}>
                {exportLogHint}
              </div>
            )}
            <div className="mt-2 h-32 space-y-1 overflow-y-auto rounded-xl bg-slate-950/80 p-2.5 font-mono text-[10px] text-slate-400">
              {logs.length === 0 ? (
                <div>等待状态推送...</div>
              ) : (
                logs.map((line, idx) => (
                  <div key={idx} className="leading-relaxed text-slate-300">
                    {line}
                  </div>
                ))
              )}
            </div>
          </section>
        </aside>
      </div>

      {/* Stop / Pause / Completion Alert Modal */}
      {alertModal && (() => {
        const isTeamCompleted = alertModal.reason === "auto_team_completed";
        const isFullBond =
          !isTeamCompleted &&
          (alertModal.reason === "full_bond" || alertModal.title.includes("羁绊"));
        const alertSubtitle = isTeamCompleted
          ? "自动配队已完成并通过复核 · 已停在编队确认页"
          : isFullBond
            ? "检测到从者羁绊已满 · 已按设置自动停机"
            : alertModal.reason === "data_update"
              ? "检测到游戏数据更新 · 已安全暂停"
              : alertModal.reason === "battle_defeat"
                ? "检测到战斗失败（团灭续关弹窗） · 已安全暂停"
                : alertModal.reason === "screen_stuck"
                  ? "画面长时间无变化 · 已安全暂停"
                  : alertModal.reason?.startsWith("auto_team_support") ||
                      alertModal.reason === "auto_team_wrong_screen" ||
                      alertModal.reason === "auto_team_no_plan_support"
                    ? "自动配队前置条件未满足 · 已安全停机"
                    : alertModal.reason?.startsWith("auto_team_")
                      ? "自动配队识别异常 · 已安全停机"
                      : "检测到校验/选卡异常 · 已安全暂停";
        return (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
            <div
              className={`w-full max-w-md rounded-2xl border bg-slate-900 p-5 shadow-2xl shadow-black/60 ${
                isTeamCompleted ? "border-emerald-500/55" : "border-amber-500/50"
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <div
                    className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ring-1 ${
                      isTeamCompleted
                        ? "bg-emerald-500/20 text-emerald-300 ring-emerald-400/40"
                        : "bg-amber-500/20 text-amber-300 ring-amber-400/40"
                    }`}
                  >
                    {isTeamCompleted ? (
                      <CheckCircle2 className="h-5 w-5" />
                    ) : isFullBond ? (
                      <img
                        src="/icons/bond_cup.png"
                        alt="满羁绊"
                        className="h-5 w-5 object-contain"
                      />
                    ) : (
                      <AlertTriangle className="h-5 w-5" />
                    )}
                  </div>
                  <div>
                    <div
                      className={`text-sm font-bold ${
                        isTeamCompleted ? "text-emerald-100" : "text-amber-100"
                      }`}
                    >
                      {alertModal.title}
                    </div>
                    <div className="text-[11px] text-slate-400">{alertSubtitle}</div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setAlertModal(null)}
                  className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="mt-4 whitespace-pre-line rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs leading-relaxed text-slate-200">
                {alertModal.detail}
              </div>

              <div className="mt-4 flex flex-wrap justify-end gap-2">
                {isTeamCompleted && deviceStatus.connected && activePlan?.plan_id && !isRunning && (
                  <button
                    type="button"
                    onClick={() => {
                      setAlertModal(null);
                      void handleStartBattle();
                    }}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-emerald-400"
                  >
                    <Play className="h-3.5 w-3.5" /> 立即开始刷本
                  </button>
                )}
                {alertModal.title.includes("指令卡") && (
                  <button
                    type="button"
                    onClick={() => {
                      void persistSettingPatch({ on_card_miss: "max_damage" });
                      setAlertModal(null);
                    }}
                    className="rounded-xl border border-sky-500/40 bg-sky-500/15 px-3 py-2 text-xs font-medium text-sky-200 transition hover:bg-sky-500/25"
                  >
                    切换为「伤害最大化选卡」
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setAlertModal(null)}
                  className={`rounded-xl px-4 py-2 text-xs font-bold transition ${
                    isTeamCompleted
                      ? "border border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700"
                      : "bg-amber-500 text-slate-950 hover:bg-amber-400"
                  }`}
                >
                  知道了
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {/* Non-Blocking Fallback Notice Modal (does NOT interrupt background farming) */}
      {noticeModal && !alertModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl border border-sky-500/50 bg-slate-900 p-5 shadow-2xl shadow-black/60">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/40">
                  <AlertTriangle className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-sm font-bold text-sky-100">{noticeModal.title}</div>
                  <div className="mt-0.5 inline-flex items-center gap-1.5 text-[11px] text-emerald-300">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
                    后台刷本仍在继续 · 未被打断
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  dismissedNoticeIdRef.current = Math.max(
                    dismissedNoticeIdRef.current,
                    noticeModal.id,
                  );
                  setNoticeModal(null);
                }}
                className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 whitespace-pre-line rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs leading-relaxed text-slate-200">
              {noticeModal.detail}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] text-slate-400">
                关闭此提示不会影响当前周回执行
              </span>
              <button
                type="button"
                onClick={() => {
                  dismissedNoticeIdRef.current = Math.max(
                    dismissedNoticeIdRef.current,
                    noticeModal.id,
                  );
                  setNoticeModal(null);
                }}
                className="rounded-xl bg-sky-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-sky-400"
              >
                我知道了（继续后台刷本）
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
