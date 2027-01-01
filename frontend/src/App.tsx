import { useCallback, useEffect, useRef, useState } from "react";
import {
  Database,
  HelpCircle,
  LayoutDashboard,
  Loader2,
  RefreshCw,
  SlidersHorizontal,
  Smartphone,
  Wand2,
} from "lucide-react";
import { ApiNetworkError, api } from "./lib/api";
import { specialSkillIssue } from "./lib/specialSkills";
import { AutoTeamTutorialModal } from "./components/AutoTeamTutorialModal";
import { ChaldeaShareModal } from "./components/ChaldeaShareModal";
import {
  MonitorAlertModals,
  type AlertModalState,
  type NoticeModalState,
} from "./components/MonitorAlertModals";
import { SpotlightTour } from "./components/SpotlightTour";
import { TutorialModal } from "./components/TutorialModal";
import { UpdateModal } from "./components/UpdateModal";
import { AutoTeamPage } from "./pages/AutoTeamPage";
import { DashboardPage } from "./pages/DashboardPage";
import { WorkbenchPage } from "./pages/WorkbenchPage";
import { DevicesPage } from "./pages/DevicesPage";
import { CacheSettingsPage } from "./pages/CacheSettingsPage";
import type {
  AutoTeamConfig,
  BattlePlan,
  ChaldeaBrowserStatus,
  ChaldeaSite,
  DeviceStatus,
  EngineStatus,
  PersistedSettings,
  PlanSummary,
  PostSyncAction,
  SupportPolicy,
  TeamSyncStatus,
  UpdateCheckResult,
  UpdateProgress,
} from "./types/api";

type NavKey = "dashboard" | "auto_team" | "workbench" | "devices" | "cache";

interface UpdateNoticeState {
  text: string;
  title: string;
  tone: "info" | "error";
}

function formatUpdateCheckError(err: unknown): UpdateNoticeState {
  if (err instanceof ApiNetworkError) {
    return {
      text: "本地服务断开，请重试",
      title: "本地后台服务连接中断或网络刚切换，请重试；若仍失败请重启软件，或检查代理设置是否跳过 127.0.0.1",
      tone: "error",
    };
  }
  const raw = err instanceof Error ? err.message : "检查更新失败";
  if (/超时|timeout/i.test(raw)) {
    return {
      text: "连接超时，请检查代理",
      title: raw,
      tone: "error",
    };
  }
  if (/代理|proxy/i.test(raw)) {
    return {
      text: "代理异常，请检查设置",
      title: raw,
      tone: "error",
    };
  }
  if (/无法连接|connecterror|getaddrinfo|network/i.test(raw)) {
    return {
      text: "无法连接 GitHub",
      title: raw,
      tone: "error",
    };
  }
  return {
    text: raw,
    title: raw,
    tone: "error",
  };
}

const NAV_ITEMS: { key: NavKey; label: string; hint: string; icon: typeof LayoutDashboard }[] = [
  { key: "dashboard", label: "实战主控台", hint: "一站式启动", icon: LayoutDashboard },
  { key: "auto_team", label: "自动配队", hint: "编队 / 羁绊礼装", icon: Wand2 },
  { key: "workbench", label: "剧本精调", hint: "回合与策略", icon: SlidersHorizontal },
  { key: "devices", label: "设备与调试", hint: "ADB / 画面", icon: Smartphone },
  { key: "cache", label: "缓存与设置", hint: "Atlas / 代理", icon: Database },
];

export default function App() {
  const [nav, setNav] = useState<NavKey>("dashboard");
  // Keep unsaved edits across page switches. Starts load the plan by ID from disk.
  const [activePlan, setPlan] = useState<BattlePlan | null>(null);
  const [planDirty, setPlanDirty] = useState(false);
  const setActivePlan = useCallback((plan: BattlePlan | null, dirty = false) => {
    setPlan(plan);
    setPlanDirty(dirty);
  }, []);
  const [plans, setPlans] = useState<PlanSummary[]>([]);
  const [deviceStatus, setDeviceStatus] = useState<DeviceStatus>({
    connected: false,
    serial: null,
    server: "JP",
    capture_backend: "none",
    width: 0,
    height: 0,
    last_capture_ms: 0,
    error: null,
  });
  const [settings, setSettings] = useState<PersistedSettings>({
    server: "JP",
    proxy: null,
    adb_path: null,
    last_device_serial: null,
    target_runs: 10,
    apple_priority: ["gold", "silver", "blue", "copper"],
    allow_other_apple: true,
    clear_ap_after_target: false,
    stop_on_full_bond: true,
    on_card_miss: "max_damage",
    tutorial_seen: true,
    auto_team_tutorial_seen: true,
    auto_check_update: true,
    auto_download_update: true,
    preload_chaldea_browser: true,
  });
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [plansLoaded, setPlansLoaded] = useState(false);
  const [chaldeaSiteReady, setChaldeaSiteReady] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [tourOpen, setTourOpen] = useState(false);
  const [autoTeamTutorialOpen, setAutoTeamTutorialOpen] = useState(false);
  const [autoTeamTutorialFirstVisit, setAutoTeamTutorialFirstVisit] = useState(false);
  const [autoScanDevices, setAutoScanDevices] = useState(false);
  const [appVersion, setAppVersion] = useState("0.1.0");
  const [updateInfo, setUpdateInfo] = useState<UpdateCheckResult | null>(null);
  const [updateProgress, setUpdateProgress] = useState<UpdateProgress | null>(null);
  const [updateOpen, setUpdateOpen] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updateNotice, setUpdateNotice] = useState<UpdateNoticeState | null>(null);
  const [chaldeaStatus, setChaldeaStatus] = useState<ChaldeaBrowserStatus | null>(null);
  const [openingChaldea, setOpeningChaldea] = useState(false);
  const [wsState, setWsState] = useState("连接中");
  const [logs, setLogs] = useState<string[]>([]);
  const [alertModal, setAlertModal] = useState<AlertModalState | null>(null);
  const [noticeModal, setNoticeModal] = useState<NoticeModalState | null>(null);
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
  const dismissedNoticeIdRef = useRef<number>(0);
  const autoCheckedRef = useRef(false);
  const autoDownloadRequestedVersionRef = useRef<string | null>(null);
  const updateNoticeTimerRef = useRef<number | null>(null);
  const initialPreloadDoneRef = useRef(false);
  const lastPreloadKeyRef = useRef<string | null>(null);

  const isEngineRunning = engineStatus.state === "running" || engineStatus.state === "stopping";
  const isTeamSyncRunning =
    teamSyncStatus.state === "running" || teamSyncStatus.state === "stopping";

  const showUpdateNotice = useCallback((notice: UpdateNoticeState, durationMs: number) => {
    if (updateNoticeTimerRef.current !== null) {
      window.clearTimeout(updateNoticeTimerRef.current);
    }
    setUpdateNotice(notice);
    updateNoticeTimerRef.current = window.setTimeout(() => {
      setUpdateNotice(null);
      updateNoticeTimerRef.current = null;
    }, durationMs);
  }, []);

  useEffect(() => {
    return () => {
      if (updateNoticeTimerRef.current !== null) {
        window.clearTimeout(updateNoticeTimerRef.current);
      }
    };
  }, []);

  const startBackgroundDownloadIfNeeded = useCallback(
    (res: UpdateCheckResult, currentProg: UpdateProgress | null) => {
      if (!res.has_update || !res.download_url) return;
      if (autoDownloadRequestedVersionRef.current === res.latest_version) return;
      if (
        currentProg &&
        currentProg.latest_version === res.latest_version &&
        (currentProg.state === "downloading" ||
          currentProg.state === "verifying" ||
          currentProg.state === "extracting" ||
          currentProg.state === "downloaded" ||
          currentProg.state === "restarting")
      ) {
        autoDownloadRequestedVersionRef.current = res.latest_version;
        return;
      }
      autoDownloadRequestedVersionRef.current = res.latest_version;
      void api
        .downloadUpdate({
          download_url: res.download_url,
          latest_version: res.latest_version,
        })
        .then(setUpdateProgress)
        .catch(() => {
          autoDownloadRequestedVersionRef.current = null;
        });
    },
    [],
  );

  const refreshPlans = async () => {
    try {
      const list = await api.listPlans();
      setPlans(list);
      if (!activePlan && list.length > 0) {
        const first = await api.getPlan(list[0].plan_id);
        setActivePlan(first);
      }
    } catch {
      // ignore initial error
    } finally {
      setPlansLoaded(true);
    }
  };

  useEffect(() => {
    void api
      .getHealth()
      .then((h) => setAppVersion(h.version))
      .catch(() => undefined);
    void Promise.all([
      api.getSettings().catch(() => null),
      api.getUpdateStatus().catch(() => null),
    ]).then(([loaded, cachedUpdate]) => {
      if (cachedUpdate) {
        if (cachedUpdate.check) {
          setUpdateInfo(cachedUpdate.check);
          autoCheckedRef.current = true;
        }
        if (cachedUpdate.progress && cachedUpdate.progress.state !== "idle") {
          setUpdateProgress(cachedUpdate.progress);
        }
      }
      if (loaded) {
        setSettings(loaded);
        if (!loaded.tutorial_seen) {
          setNav("dashboard");
          setTourOpen(true);
        }
      }
      setSettingsLoaded(true);
    });
    void api
      .getDeviceStatus()
      .then(setDeviceStatus)
      .catch(() => undefined);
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
    void api
      .detectChaldeaSite(false)
      .then(setChaldeaStatus)
      .catch(() => undefined)
      .finally(() => setChaldeaSiteReady(true));
    void refreshPlans();
  }, []);

  // Show Auto-Team tutorial automatically on first entry into the new auto_team tab
  useEffect(() => {
    if (nav === "auto_team" && settingsLoaded && !settings.auto_team_tutorial_seen) {
      setAutoTeamTutorialFirstVisit(true);
      setAutoTeamTutorialOpen(true);
    }
  }, [nav, settingsLoaded, settings.auto_team_tutorial_seen]);

  // Shared Monitor WebSocket (stays connected across all tabs)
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
            .then((st) => setDeviceStatus(st))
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

  // Poll Chaldea subwindow status & captured clipboard share links while subwindow is open
  useEffect(() => {
    if (!chaldeaStatus?.is_open) return;
    const timer = window.setInterval(() => {
      void api
        .getChaldeaStatus()
        .then(setChaldeaStatus)
        .catch(() => undefined);
    }, 900);
    return () => window.clearInterval(timer);
  }, [chaldeaStatus?.is_open]);

  // Lightly poll until hidden background preload finishes so status badge/tooltip updates
  useEffect(() => {
    if (chaldeaStatus?.is_open || chaldeaStatus?.preload_state !== "loading") return;
    let ticks = 0;
    const timer = window.setInterval(() => {
      ticks += 1;
      if (ticks > 20) {
        window.clearInterval(timer);
        return;
      }
      void api
        .getChaldeaStatus()
        .then(setChaldeaStatus)
        .catch(() => undefined);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [chaldeaStatus?.is_open, chaldeaStatus?.preload_state]);

  // Silent background preload of Chaldea WebView:
  // - On startup: wait 2.5s after IP site detection + initial plan load (avoids competing with first paint)
  // - On plan import/switch or enabling setting: wait 450ms debounce; backend defers automatically if farming
  useEffect(() => {
    if (!settingsLoaded || !plansLoaded || !chaldeaSiteReady) return;
    if (!settings.preload_chaldea_browser) {
      lastPreloadKeyRef.current = null;
      return;
    }
    if (chaldeaStatus?.mode && chaldeaStatus.mode !== "webview") return;
    if (chaldeaStatus?.is_open) return;

    const targetSite = chaldeaStatus?.current_site;
    const shareUrl = activePlan?.source_url ?? null;
    const planId = activePlan?.plan_id ?? null;
    const preloadKey = `${targetSite ?? "auto"}|${planId ?? ""}|${shareUrl ?? ""}`;
    if (
      lastPreloadKeyRef.current === preloadKey &&
      chaldeaStatus?.preload_state !== "idle"
    ) {
      return;
    }

    const delayMs = initialPreloadDoneRef.current ? 450 : 2500;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      initialPreloadDoneRef.current = true;
      lastPreloadKeyRef.current = preloadKey;
      void api
        .preloadChaldeaWindow({
          site: targetSite,
          share_url: shareUrl,
          plan_id: planId,
        })
        .then((next) => {
          if (!cancelled) {
            setChaldeaStatus(next);
          }
        })
        .catch(() => {
          if (!cancelled) {
            lastPreloadKeyRef.current = null;
          }
        });
    }, delayMs);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    settingsLoaded,
    plansLoaded,
    chaldeaSiteReady,
    settings.preload_chaldea_browser,
    chaldeaStatus?.mode,
    chaldeaStatus?.is_open,
    chaldeaStatus?.current_site,
    chaldeaStatus?.preload_state,
    activePlan?.plan_id,
    activePlan?.source_url,
  ]);

  // Silent background update check on startup (or when enabled in settings)
  useEffect(() => {
    if (!settingsLoaded || !settings.auto_check_update || autoCheckedRef.current) {
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      autoCheckedRef.current = true;
      void api
        .checkUpdate()
        .then((res) => {
          if (cancelled) return;
          setUpdateInfo(res);
        })
        .catch(() => undefined);
    }, 1200);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [settingsLoaded, settings.auto_check_update]);

  // If update is already known and user enables background download, start downloading silently
  useEffect(() => {
    if (
      settingsLoaded &&
      settings.auto_check_update &&
      settings.auto_download_update &&
      updateInfo?.has_update &&
      (!updateProgress || updateProgress.state === "idle")
    ) {
      startBackgroundDownloadIfNeeded(updateInfo, updateProgress);
    }
  }, [
    settingsLoaded,
    settings.auto_check_update,
    settings.auto_download_update,
    updateInfo,
    updateProgress,
    startBackgroundDownloadIfNeeded,
  ]);

  // Poll updater progress while downloading / verifying / extracting
  useEffect(() => {
    if (!updateProgress) return;
    if (
      updateProgress.state !== "downloading" &&
      updateProgress.state !== "verifying" &&
      updateProgress.state !== "extracting"
    ) {
      return;
    }
    const intervalMs = updateOpen ? 350 : 900;
    const timer = window.setInterval(() => {
      void api
        .getUpdateProgress()
        .then(setUpdateProgress)
        .catch(() => {
          setUpdateProgress((prev) =>
            prev && prev.auto_install
              ? {
                  ...prev,
                  state: "restarting",
                  percent: 100,
                  message: "正在替换程序文件并重启 LaplacePilot...",
                }
              : prev,
          );
        });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [updateProgress, updateOpen]);

  const handleManualCheckUpdate = async () => {
    if (updateInfo?.has_update) {
      setUpdateOpen(true);
      return;
    }
    setCheckingUpdate(true);
    if (updateNoticeTimerRef.current !== null) {
      window.clearTimeout(updateNoticeTimerRef.current);
      updateNoticeTimerRef.current = null;
    }
    setUpdateNotice(null);
    try {
      const res = await api.checkUpdate();
      setUpdateInfo(res);
      autoCheckedRef.current = true;
      if (res.has_update) {
        setUpdateOpen(true);
        if (settings.auto_download_update) {
          startBackgroundDownloadIfNeeded(res, updateProgress);
        }
      } else {
        const text = `已是最新 v${res.current_version}`;
        showUpdateNotice(
          { text, title: res.message || text, tone: "info" },
          3500,
        );
      }
    } catch (err) {
      showUpdateNotice(formatUpdateCheckError(err), 4500);
    } finally {
      setCheckingUpdate(false);
    }
  };

  const handleDeviceStatusChange = useCallback((status: DeviceStatus) => {
    setDeviceStatus(status);
    if (status.connected && status.serial) {
      setSettings((prev) =>
        prev.last_device_serial === status.serial && prev.server === status.server
          ? prev
          : {
              ...prev,
              last_device_serial: status.serial,
              server: status.server,
            },
      );
    }
  }, []);

  const handleOpenDeviceScan = useCallback(() => {
    setAutoScanDevices(true);
    setNav("devices");
  }, []);

  const handleAutoScanConsumed = useCallback(() => {
    setAutoScanDevices(false);
  }, []);

  const handleOpenHelp = () => {
    setTourOpen(false);
    setHelpOpen(true);
  };

  const handleSettingsSaved = useCallback((next: PersistedSettings) => {
    setSettings(next);
    if (!next.preload_chaldea_browser) {
      void api
        .getChaldeaStatus()
        .then(setChaldeaStatus)
        .catch(() => undefined);
    }
  }, []);

  const handleOpenChaldea = async (site?: ChaldeaSite) => {
    setOpeningChaldea(true);
    try {
      const next = await api.openChaldeaWindow({
        site,
        share_url: activePlan?.source_url ?? null,
        plan_id: activePlan?.plan_id ?? null,
      });
      setChaldeaStatus(next);
    } catch {
      // ignore; user can retry
    } finally {
      setOpeningChaldea(false);
    }
  };

  const handleSwitchChaldeaSite = async (site: ChaldeaSite) => {
    try {
      const next = await api.switchChaldeaSite(site, {
        share_url: activePlan?.source_url ?? null,
        plan_id: activePlan?.plan_id ?? null,
      });
      setChaldeaStatus(next);
    } catch {
      // ignore
    }
  };

  const handleDismissChaldeaShare = (captureId: string) => {
    void api
      .dismissChaldeaShare(captureId)
      .then(setChaldeaStatus)
      .catch(() => undefined);
  };

  const handleImportedChaldeaShare = (plan: BattlePlan) => {
    setActivePlan(plan);
    void refreshPlans();
  };

  const handleStartTour = () => {
    setHelpOpen(false);
    setNav("dashboard");
    setTourOpen(true);
  };

  const handleFinishTour = () => {
    setTourOpen(false);
    if (!settings.tutorial_seen) {
      const next = { ...settings, tutorial_seen: true };
      setSettings(next);
      void api
        .updateSettings(next)
        .then(setSettings)
        .catch(() => undefined);
    }
  };

  const persistSettingPatch = useCallback(
    async (patch: Partial<PersistedSettings>) => {
      const next = { ...settings, ...patch };
      const saved = await api.updateSettings(next);
      handleSettingsSaved(saved);
      return saved;
    },
    [settings, handleSettingsSaved],
  );

  const handleCloseAutoTeamTutorial = () => {
    setAutoTeamTutorialOpen(false);
    setAutoTeamTutorialFirstVisit(false);
    if (!settings.auto_team_tutorial_seen) {
      const next = { ...settings, auto_team_tutorial_seen: true };
      setSettings(next);
      void api
        .updateSettings(next)
        .then(setSettings)
        .catch(() => undefined);
    }
  };

  const handleOpenAutoTeamTutorial = () => {
    setAutoTeamTutorialFirstVisit(false);
    setAutoTeamTutorialOpen(true);
  };

  const savePendingPlan = async () => {
    if (activePlan?.plan_id && planDirty) {
      const saved = await api.savePlan(activePlan.plan_id, activePlan);
      setActivePlan(saved);
      await refreshPlans();
    }
  };

  const handleStartBattle = async () => {
    if (!activePlan?.plan_id) {
      throw new Error("请先选择或导入一个刷本剧本");
    }
    if (!deviceStatus.connected) {
      throw new Error("请先在顶部点击「连接」连接 ADB 设备");
    }
    const issue = specialSkillIssue(activePlan);
    if (issue) throw new Error(issue);
    await savePendingPlan();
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
  };

  const handleStopBattle = async () => {
    const next = await api.stopEngine();
    setEngineStatus(next);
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
      throw new Error("请先连接 ADB 设备");
    }
    if (payload.post_sync_action === "start_battle") {
      const issue = specialSkillIssue(activePlan);
      if (issue) throw new Error(issue);
    }
    await savePendingPlan();
    const next = await api.startTeamSync(payload);
    setAlertModal(null);
    setTeamSyncStatus(next);
    if (activePlan?.plan_id) {
      const refreshed = await api.getPlan(activePlan.plan_id).catch(() => null);
      if (refreshed) setActivePlan(refreshed);
    }
  };

  const handleStopTeamSync = async () => {
    const next = await api.stopTeamSync();
    setTeamSyncStatus(next);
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
      bond_grand_reward_slots: activePlan.auto_team?.bond_grand_reward_slots ?? [],
      bond_full_slots: activePlan.auto_team?.bond_full_slots ?? [],
      bond_atk_priority_slots: activePlan.auto_team?.bond_atk_priority_slots ?? [],
      bond_excluded_ce_ids: activePlan.auto_team?.bond_excluded_ce_ids ?? [],
      bond_prefer_frontline_atk: activePlan.auto_team?.bond_prefer_frontline_atk ?? true,
      bond_include_4star: activePlan.auto_team?.bond_include_4star ?? true,
      bond_base_points: activePlan.auto_team?.bond_base_points ?? null,
      post_sync_action: activePlan.auto_team?.post_sync_action ?? "stop_and_notify",
    };
    const nextPlan: BattlePlan = {
      ...activePlan,
      auto_team: { ...base, ...patch },
    };
    setActivePlan(nextPlan, true);
    if (nextPlan.plan_id) {
      const saved = await api.savePlan(nextPlan.plan_id, nextPlan);
      setActivePlan(saved);
    }
  };

  const handleToggleSupport = async (slot: number | null) => {
    if (!activePlan?.plan_id) return;
    await savePendingPlan();
    const updated = await api.setPlanSupport(activePlan.plan_id, slot, null);
    setActivePlan(updated);
  };

  const handleToggleCheckCeImmediate = async (
    slot: number,
    enabled: boolean,
    field: "check_ce" | "check_bond_ce" | "check_reward_ce" = "check_ce",
  ) => {
    if (!activePlan) return;
    const nextPlan: BattlePlan = {
      ...activePlan,
      team: activePlan.team.map((m) => (m.slot === slot ? { ...m, [field]: enabled } : m)),
    };
    setActivePlan(nextPlan, true);
    if (nextPlan.plan_id) {
      const saved = await api.savePlan(nextPlan.plan_id, nextPlan);
      setActivePlan(saved);
    }
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden md:flex-row">
      {/* Sidebar */}
      <aside className="flex shrink-0 flex-row items-center justify-between border-b border-slate-800/90 bg-slate-950/90 px-3.5 py-2.5 md:w-44 md:flex-col md:items-stretch md:justify-start md:border-r md:border-b-0 md:p-3.5">
        <div className="flex items-center gap-2.5 md:pb-5">
          <img
            src="/app-icon.png"
            alt="LaplacePilot"
            className="h-9 w-9 shrink-0 rounded-xl shadow-lg shadow-sky-500/20"
          />
          <div>
            <div className="text-sm font-bold tracking-tight text-white">LaplacePilot</div>
            <div className="text-[10px] text-slate-400">FGO 智能刷本终端</div>
          </div>
        </div>

        <nav className="flex flex-row gap-1.5 md:flex-col">
          {NAV_ITEMS.map(({ key, label, hint, icon: Icon }) => {
            const active = nav === key;
            const showRunningDot =
              (key === "dashboard" && isEngineRunning) ||
              (key === "auto_team" && isTeamSyncRunning);
            return (
              <button
                key={key}
                type="button"
                onClick={() => setNav(key)}
                className={`flex items-center gap-2.5 rounded-xl px-3 py-2 text-left transition ${
                  active
                    ? "bg-sky-500/20 text-sky-100 ring-1 ring-sky-400/35"
                    : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-sky-400" : "text-slate-500"}`} />
                <div className="hidden min-w-0 flex-1 md:block">
                  <div className="flex items-center gap-1.5 text-xs font-semibold leading-tight">
                    <span className="truncate">{label}</span>
                    {showRunningDot && (
                      <span
                        className={`h-1.5 w-1.5 shrink-0 animate-pulse rounded-full ${
                          key === "dashboard" ? "bg-emerald-400" : "bg-sky-400"
                        }`}
                      />
                    )}
                  </div>
                  <div className="text-[10px] text-slate-500">{hint}</div>
                </div>
                <span className="text-xs font-medium md:hidden">{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="mt-auto hidden space-y-2 pt-6 md:block">
          <button
            type="button"
            onClick={handleOpenHelp}
            className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-slate-800/90 bg-slate-900/70 px-3 py-2 text-xs font-medium text-slate-300 transition hover:border-sky-500/40 hover:bg-sky-500/10 hover:text-sky-200"
          >
            <HelpCircle className="h-3.5 w-3.5 text-sky-400" />
            使用帮助
          </button>
          <div className="rounded-xl border border-slate-800/80 bg-slate-900/60 p-3 text-[11px] text-slate-400">
            <div className="flex items-center justify-between">
              <span>当前服务器</span>
              <span className="font-mono font-semibold text-sky-300">{settings.server}</span>
            </div>
            <div className="mt-1 flex items-center justify-between">
              <span>已存剧本</span>
              <span className="font-mono text-slate-300">{plans.length} 套</span>
            </div>
            <div className="mt-2 flex items-center justify-between gap-1 border-t border-slate-800/80 pt-2">
              <span className="font-mono text-[10px] text-slate-500">v{appVersion}</span>
              <button
                type="button"
                disabled={checkingUpdate}
                onClick={() => void handleManualCheckUpdate()}
                title={
                  updateInfo?.has_update
                    ? `发现新版本 v${updateInfo.latest_version}${
                        updateProgress?.state === "downloaded"
                          ? "（已在后台下载就绪，点击立即安装或下次启动自动更新）"
                          : updateProgress?.state === "downloading" ||
                              updateProgress?.state === "verifying" ||
                              updateProgress?.state === "extracting"
                            ? `（后台下载中 ${Math.round(updateProgress.percent)}%）`
                            : "（点击查看更新详情）"
                      }`
                    : "检查 GitHub 最新版本"
                }
                className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md px-1.5 py-0.5 text-[10px] font-medium transition ${
                  updateInfo?.has_update
                    ? "bg-gradient-to-r from-emerald-500/30 to-sky-500/30 font-semibold text-emerald-200 ring-1 ring-emerald-400/75 shadow-sm shadow-emerald-500/30 hover:from-emerald-500/40 hover:to-sky-500/40"
                    : "text-slate-400 hover:bg-slate-800 hover:text-sky-200"
                }`}
              >
                {checkingUpdate ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : updateInfo?.has_update ? (
                  <span className="relative flex h-2 w-2 items-center justify-center">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                    <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-emerald-300" />
                  </span>
                ) : (
                  <RefreshCw className="h-3 w-3" />
                )}
                {updateInfo?.has_update ? "发现新版本" : "检查更新"}
              </button>
            </div>
            {updateInfo?.has_update &&
              updateProgress &&
              (updateProgress.state === "downloading" ||
                updateProgress.state === "verifying" ||
                updateProgress.state === "extracting") && (
                <div className="mt-1.5 space-y-1">
                  <div className="flex items-center justify-between text-[10px] text-sky-300">
                    <span className="truncate">
                      {updateProgress.state === "downloading" ? "后台下载中" : "正在校验解压"}
                    </span>
                    <span className="font-mono">{Math.round(updateProgress.percent)}%</span>
                  </div>
                  <div className="h-1 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-emerald-400 to-sky-400 transition-all duration-300"
                      style={{ width: `${Math.min(100, Math.max(6, updateProgress.percent))}%` }}
                    />
                  </div>
                </div>
              )}
            {updateInfo?.has_update && updateProgress?.state === "downloaded" && (
              <button
                type="button"
                onClick={() => setUpdateOpen(true)}
                className="mt-1.5 block w-full truncate text-left text-[10px] text-emerald-300 hover:underline"
                title={`v${updateInfo.latest_version} 已在后台下载就绪，点击立即安装（或下次启动时自动安装）`}
              >
                v{updateInfo.latest_version} 已下载就绪
              </button>
            )}
            {updateNotice && (
              <div
                className={`mt-1.5 truncate text-[10px] leading-tight ${
                  updateNotice.tone === "error" ? "text-amber-300" : "text-sky-300"
                }`}
                title={updateNotice.title}
              >
                {updateNotice.text}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="min-w-0 flex-1 overflow-y-auto overflow-x-hidden p-3.5 md:p-4">
        {nav === "dashboard" && (
          <DashboardPage
            planDirty={planDirty}
            settings={settings}
            onSettingsSaved={handleSettingsSaved}
            activePlan={activePlan}
            plans={plans}
            deviceStatus={deviceStatus}
            onDeviceStatusChange={handleDeviceStatusChange}
            onSelectPlan={setActivePlan}
            onRefreshPlans={refreshPlans}
            onNavigate={(target) => setNav(target)}
            onScanDevices={handleOpenDeviceScan}
            onOpenHelp={handleOpenHelp}
            chaldeaStatus={chaldeaStatus}
            openingChaldea={openingChaldea}
            onOpenChaldea={(site) => void handleOpenChaldea(site)}
            onSwitchChaldeaSite={(site) => void handleSwitchChaldeaSite(site)}
            engineStatus={engineStatus}
            teamSyncStatus={teamSyncStatus}
            wsState={wsState}
            logs={logs}
            onStartBattle={handleStartBattle}
            onStopBattle={handleStopBattle}
          />
        )}
        {nav === "auto_team" && (
          <AutoTeamPage
            settings={settings}
            activePlan={activePlan}
            plans={plans}
            deviceStatus={deviceStatus}
            farmingRunning={isEngineRunning}
            teamSyncStatus={teamSyncStatus}
            wsState={wsState}
            logs={logs}
            onSelectPlan={setActivePlan}
            onUpdateSettings={(patch) => void persistSettingPatch(patch)}
            onUpdatePlanAutoTeam={handleUpdatePlanAutoTeam}
            onToggleSupport={handleToggleSupport}
            onToggleCheckCe={handleToggleCheckCeImmediate}
            onStartTeamSync={handleStartTeamSync}
            onStopTeamSync={handleStopTeamSync}
            onOpenTutorial={handleOpenAutoTeamTutorial}
            onNavigate={(target) => setNav(target)}
            onScanDevices={handleOpenDeviceScan}
          />
        )}
        {nav === "workbench" && (
          <WorkbenchPage
            dirty={planDirty}
            defaultServer={settings.server}
            activePlan={activePlan}
            onSelectPlan={setActivePlan}
            chaldeaStatus={chaldeaStatus}
            openingChaldea={openingChaldea}
            onOpenChaldea={(site) => void handleOpenChaldea(site)}
            onSwitchChaldeaSite={(site) => void handleSwitchChaldeaSite(site)}
          />
        )}
        {nav === "devices" && (
          <DevicesPage
            settings={settings}
            activePlan={activePlan}
            deviceStatus={deviceStatus}
            onDeviceStatusChange={handleDeviceStatusChange}
            autoScanOnMount={autoScanDevices}
            onAutoScanConsumed={handleAutoScanConsumed}
          />
        )}
        {nav === "cache" && (
          <CacheSettingsPage
            settings={settings}
            onSettingsSaved={handleSettingsSaved}
            updateInfo={updateInfo}
            updateProgress={updateProgress}
            chaldeaStatus={chaldeaStatus}
            onOpenUpdateModal={() => setUpdateOpen(true)}
          />
        )}
      </main>

      <TutorialModal
        open={helpOpen}
        onClose={() => setHelpOpen(false)}
        onStartTour={handleStartTour}
      />
      <AutoTeamTutorialModal
        open={autoTeamTutorialOpen}
        isFirstVisit={autoTeamTutorialFirstVisit}
        onClose={handleCloseAutoTeamTutorial}
      />
      <SpotlightTour open={tourOpen} onFinish={handleFinishTour} />
      <UpdateModal
        open={updateOpen}
        info={updateInfo}
        progress={updateProgress}
        onProgressChange={setUpdateProgress}
        onClose={() => setUpdateOpen(false)}
      />
      <ChaldeaShareModal
        share={chaldeaStatus?.pending_share ?? null}
        defaultServer={settings.server}
        onImported={handleImportedChaldeaShare}
        onDismiss={handleDismissChaldeaShare}
      />
      <MonitorAlertModals
        alertModal={alertModal}
        noticeModal={noticeModal}
        canQuickStartBattle={Boolean(
          deviceStatus.connected && activePlan?.plan_id && !isEngineRunning && !specialSkillIssue(activePlan),
        )}
        onCloseAlert={() => setAlertModal(null)}
        onStartBattleAfterTeamSync={() => {
          setNav("dashboard");
          void handleStartBattle().catch(() => undefined);
        }}
        onNavigateAutoTeam={() => setNav("auto_team")}
        onSwitchCardMissMaxDamage={() => {
          void persistSettingPatch({ on_card_miss: "max_damage" }).catch(() => undefined);
        }}
        onDismissNotice={(id) => {
          dismissedNoticeIdRef.current = Math.max(dismissedNoticeIdRef.current, id);
          setNoticeModal(null);
        }}
      />
    </div>
  );
}
