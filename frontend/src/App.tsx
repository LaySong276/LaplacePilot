import { useEffect, useState } from "react";
import {
  ArrowUpCircle,
  Database,
  HelpCircle,
  LayoutDashboard,
  Loader2,
  RefreshCw,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
} from "lucide-react";
import { api } from "./lib/api";
import { SpotlightTour } from "./components/SpotlightTour";
import { TutorialModal } from "./components/TutorialModal";
import { UpdateModal } from "./components/UpdateModal";
import { DashboardPage } from "./pages/DashboardPage";
import { WorkbenchPage } from "./pages/WorkbenchPage";
import { DevicesPage } from "./pages/DevicesPage";
import { CacheSettingsPage } from "./pages/CacheSettingsPage";
import type {
  BattlePlan,
  DeviceStatus,
  PersistedSettings,
  PlanSummary,
  UpdateCheckResult,
} from "./types/api";

type NavKey = "dashboard" | "workbench" | "devices" | "cache";

const NAV_ITEMS: { key: NavKey; label: string; hint: string; icon: typeof LayoutDashboard }[] = [
  { key: "dashboard", label: "实战主控台", hint: "一站式启动", icon: LayoutDashboard },
  { key: "workbench", label: "剧本精调", hint: "回合与策略", icon: SlidersHorizontal },
  { key: "devices", label: "设备与调试", hint: "ADB / 画面", icon: Smartphone },
  { key: "cache", label: "缓存与设置", hint: "Atlas / 代理", icon: Database },
];

export default function App() {
  const [nav, setNav] = useState<NavKey>("dashboard");
  const [activePlan, setActivePlan] = useState<BattlePlan | null>(null);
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
  });
  const [helpOpen, setHelpOpen] = useState(false);
  const [tourOpen, setTourOpen] = useState(false);
  const [appVersion, setAppVersion] = useState("0.1.0");
  const [updateInfo, setUpdateInfo] = useState<UpdateCheckResult | null>(null);
  const [updateOpen, setUpdateOpen] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updateNotice, setUpdateNotice] = useState<string | null>(null);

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
    }
  };

  useEffect(() => {
    void api
      .getHealth()
      .then((h) => setAppVersion(h.version))
      .catch(() => undefined);
    void api
      .getSettings()
      .then((loaded) => {
        setSettings(loaded);
        if (!loaded.tutorial_seen) {
          setNav("dashboard");
          setTourOpen(true);
        } else {
          // Silent background update check on startup when not in first-time tour
          window.setTimeout(() => {
            void api
              .checkUpdate()
              .then((res) => {
                setUpdateInfo(res);
                if (res.has_update) {
                  setUpdateOpen(true);
                }
              })
              .catch(() => undefined);
          }, 1800);
        }
      })
      .catch(() => undefined);
    void api
      .getDeviceStatus()
      .then(setDeviceStatus)
      .catch(() => undefined);
    void refreshPlans();
  }, []);

  const handleManualCheckUpdate = async () => {
    setCheckingUpdate(true);
    setUpdateNotice(null);
    try {
      const res = await api.checkUpdate();
      setUpdateInfo(res);
      if (res.has_update) {
        setUpdateOpen(true);
      } else {
        setUpdateNotice(res.message || `已是最新 v${res.current_version}`);
        window.setTimeout(() => setUpdateNotice(null), 3500);
      }
    } catch (err) {
      setUpdateNotice(err instanceof Error ? err.message : "检查更新失败");
      window.setTimeout(() => setUpdateNotice(null), 4000);
    } finally {
      setCheckingUpdate(false);
    }
  };

  const handleOpenHelp = () => {
    setTourOpen(false);
    setHelpOpen(true);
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

  return (
    <div className="flex h-screen flex-col overflow-hidden md:flex-row">
      {/* Sidebar */}
      <aside className="flex shrink-0 flex-row items-center justify-between border-b border-slate-800/90 bg-slate-950/90 px-3.5 py-2.5 md:w-44 md:flex-col md:items-stretch md:justify-start md:border-r md:border-b-0 md:p-3.5">
        <div className="flex items-center gap-2.5 md:pb-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-indigo-600 shadow-lg shadow-sky-500/25">
            <Sparkles className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">LaplacePilot</div>
            <div className="text-[10px] text-slate-400">FGO 智能刷本终端</div>
          </div>
        </div>

        <nav className="flex flex-row gap-1.5 md:flex-col">
          {NAV_ITEMS.map(({ key, label, hint, icon: Icon }) => {
            const active = nav === key;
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
                <div className="hidden md:block">
                  <div className="text-xs font-semibold leading-tight">{label}</div>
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
            <div className="mt-2 flex items-center justify-between border-t border-slate-800/80 pt-2">
              <span className="font-mono text-[10px] text-slate-500">v{appVersion}</span>
              <button
                type="button"
                disabled={checkingUpdate}
                onClick={() => void handleManualCheckUpdate()}
                className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-medium transition ${
                  updateInfo?.has_update
                    ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40 hover:bg-emerald-500/30"
                    : "text-slate-400 hover:bg-slate-800 hover:text-sky-200"
                }`}
              >
                {checkingUpdate ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : updateInfo?.has_update ? (
                  <ArrowUpCircle className="h-3 w-3" />
                ) : (
                  <RefreshCw className="h-3 w-3" />
                )}
                {updateInfo?.has_update ? `v${updateInfo.latest_version}` : "检查更新"}
              </button>
            </div>
            {updateNotice && (
              <div className="mt-1.5 truncate text-[10px] text-sky-300" title={updateNotice}>
                {updateNotice}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="min-w-0 flex-1 overflow-y-auto overflow-x-hidden p-3.5 md:p-4">
        {nav === "dashboard" && (
          <DashboardPage
            settings={settings}
            onSettingsSaved={setSettings}
            activePlan={activePlan}
            plans={plans}
            deviceStatus={deviceStatus}
            onDeviceStatusChange={setDeviceStatus}
            onSelectPlan={setActivePlan}
            onRefreshPlans={refreshPlans}
            onNavigate={(target) => setNav(target)}
            onOpenHelp={handleOpenHelp}
          />
        )}
        {nav === "workbench" && (
          <WorkbenchPage
            defaultServer={settings.server}
            activePlan={activePlan}
            onSelectPlan={setActivePlan}
          />
        )}
        {nav === "devices" && (
          <DevicesPage
            settings={settings}
            activePlan={activePlan}
            deviceStatus={deviceStatus}
            onDeviceStatusChange={setDeviceStatus}
          />
        )}
        {nav === "cache" && (
          <CacheSettingsPage settings={settings} onSettingsSaved={setSettings} />
        )}
      </main>

      <TutorialModal
        open={helpOpen}
        onClose={() => setHelpOpen(false)}
        onStartTour={handleStartTour}
      />
      <SpotlightTour open={tourOpen} onFinish={handleFinishTour} />
      <UpdateModal
        open={updateOpen}
        info={updateInfo}
        onClose={() => setUpdateOpen(false)}
      />
    </div>
  );
}
