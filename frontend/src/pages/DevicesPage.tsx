import { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  Eye,
  Loader2,
  PlugZap,
  RefreshCw,
  ScanEye,
  Smartphone,
  Unplug,
} from "lucide-react";
import { api } from "../lib/api";
import type {
  AdbDeviceInfo,
  BattlePlan,
  DeviceStatus,
  FrameAnalysisResult,
  PersistedSettings,
} from "../types/api";

interface DevicesPageProps {
  settings: PersistedSettings;
  activePlan: BattlePlan | null;
  deviceStatus: DeviceStatus;
  onDeviceStatusChange: (status: DeviceStatus) => void;
  autoScanOnMount?: boolean;
  onAutoScanConsumed?: () => void;
}

export function DevicesPage({
  settings,
  activePlan,
  deviceStatus,
  onDeviceStatusChange,
  autoScanOnMount = false,
  onAutoScanConsumed,
}: DevicesPageProps) {
  const [devices, setDevices] = useState<AdbDeviceInfo[]>([]);
  const [serialInput, setSerialInput] = useState(
    deviceStatus.serial ?? settings.last_device_serial ?? "",
  );
  const [preferDroidcast, setPreferDroidcast] = useState(true);
  const [scanning, setScanning] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [overlay, setOverlay] = useState(true);
  const [autoRefresh, setAutoRefresh] = useState(false);
  const [frameTick, setFrameTick] = useState(0);
  const [analysis, setAnalysis] = useState<FrameAnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const autoScanTriggeredRef = useRef(false);

  useEffect(() => {
    if (deviceStatus.connected && deviceStatus.serial) {
      setSerialInput(deviceStatus.serial);
    }
  }, [deviceStatus.connected, deviceStatus.serial]);

  useEffect(() => {
    if (!autoRefresh || !deviceStatus.connected) return;
    const timer = window.setInterval(() => setFrameTick((t) => t + 1), 1200);
    return () => window.clearInterval(timer);
  }, [autoRefresh, deviceStatus.connected]);

  const handleScan = useCallback(async () => {
    setScanning(true);
    setError(null);
    try {
      const resp = await api.scanDevices(true);
      setDevices(resp.devices);
      if (resp.devices.length > 0 && !deviceStatus.connected) {
        setSerialInput(resp.devices[0].serial);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setScanning(false);
    }
  }, [deviceStatus.connected]);

  useEffect(() => {
    if (!autoScanOnMount || autoScanTriggeredRef.current) return;
    autoScanTriggeredRef.current = true;
    onAutoScanConsumed?.();
    void handleScan();
  }, [autoScanOnMount, onAutoScanConsumed, handleScan]);

  const handleConnect = async (targetSerial?: string) => {
    const serial = (targetSerial ?? serialInput).trim();
    if (!serial) return;
    setConnecting(true);
    setError(null);
    try {
      const status = await api.connectDevice({
        serial,
        server: settings.server,
        prefer_droidcast: preferDroidcast,
      });
      setSerialInput(serial);
      onDeviceStatusChange(status);
      setFrameTick((t) => t + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setConnecting(false);
    }
  };

  const handleDisconnect = async () => {
    setAutoRefresh(false);
    const status = await api.disconnectDevice();
    onDeviceStatusChange(status);
    setAnalysis(null);
  };

  const handleAnalyze = async () => {
    if (!deviceStatus.connected) return;
    setAnalyzing(true);
    setError(null);
    try {
      const resp = await api.analyzeScreen(activePlan?.plan_id);
      onDeviceStatusChange(resp.stats);
      setAnalysis(resp.analysis);
      setFrameTick((t) => t + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setAnalyzing(false);
    }
  };

  const screenshotUrl = deviceStatus.connected
    ? `/api/devices/screenshot?overlay=${overlay ? "true" : "false"}&plan_id=${encodeURIComponent(
        activePlan?.plan_id ?? "",
      )}&t=${frameTick}`
    : null;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
      {/* Left: ADB Connection & Device List */}
      <div className="space-y-4">
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Smartphone className="h-4 w-4 text-sky-400" />
              <h3 className="text-sm font-semibold text-slate-100">ADB / DroidCast 连接</h3>
            </div>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                deviceStatus.connected
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "bg-slate-800 text-slate-400"
              }`}
            >
              {deviceStatus.connected ? "已连接" : "未连接"}
            </span>
          </div>

          <div className="mt-2 text-[11px] text-slate-400">
            ADB 路径：
            <span className="font-mono text-slate-300">
              {deviceStatus.adb_path || deviceStatus.adb_error || "自动探测"}
            </span>
          </div>

          <div className="mt-3 space-y-2.5">
            <input
              type="text"
              value={serialInput}
              onChange={(e) => setSerialInput(e.target.value)}
              placeholder="输入设备地址，或点击下方「扫描设备」"
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
            />

            <label className="flex cursor-pointer items-center justify-between rounded-xl bg-slate-950/60 px-3 py-2 text-xs text-slate-300">
              <span>优先启用 DroidCast 高速截屏</span>
              <input
                type="checkbox"
                checked={preferDroidcast}
                onChange={(e) => setPreferDroidcast(e.target.checked)}
                className="h-3.5 w-3.5 accent-sky-500"
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => void handleScan()}
                disabled={scanning}
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
              >
                {scanning ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" />
                )}
                扫描模拟器/真机
              </button>

              {deviceStatus.connected ? (
                <button
                  type="button"
                  onClick={() => void handleDisconnect()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-rose-600/80 px-3 py-2 text-xs font-semibold text-white hover:bg-rose-500"
                >
                  <Unplug className="h-3.5 w-3.5" /> 断开连接
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleConnect()}
                  disabled={connecting || !serialInput.trim()}
                  className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-sky-600 px-3 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50"
                >
                  {connecting ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <PlugZap className="h-3.5 w-3.5" />
                  )}
                  连接设备
                </button>
              )}
            </div>
          </div>

          {error && (
            <div className="mt-3 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          )}

          {deviceStatus.connected && (
            <div className="mt-3 grid grid-cols-3 gap-2 rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-center text-[11px]">
              <div>
                <div className="text-slate-500">截屏通道</div>
                <div className="mt-0.5 font-mono font-semibold text-emerald-300">
                  {deviceStatus.capture_backend}
                </div>
              </div>
              <div>
                <div className="text-slate-500">分辨率</div>
                <div className="mt-0.5 font-mono text-slate-200">
                  {deviceStatus.width}×{deviceStatus.height}
                </div>
              </div>
              <div>
                <div className="text-slate-500">截屏耗时</div>
                <div className="mt-0.5 font-mono text-sky-300">
                  {deviceStatus.last_capture_ms} ms
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Discovered Devices */}
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-4">
          <div className="text-xs font-semibold text-slate-200">
            已发现设备（{devices.length}）
          </div>
          <div className="mt-2.5 space-y-2">
            {scanning && devices.length === 0 ? (
              <div className="flex items-center justify-center gap-2 rounded-xl border border-dashed border-sky-500/40 bg-sky-500/5 p-4 text-xs text-sky-300">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                正在扫描本机模拟器与 USB 设备...
              </div>
            ) : devices.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
                点击“扫描模拟器/真机”自动探测雷电 / MuMu / 蓝叠 / USB 设备
              </div>
            ) : (
              devices.map((dev) => {
                const isCurrent = deviceStatus.connected && deviceStatus.serial === dev.serial;
                return (
                  <div
                    key={dev.serial}
                    className={`flex items-center justify-between rounded-xl border px-3 py-2 text-xs ${
                      isCurrent
                        ? "border-emerald-500/40 bg-emerald-500/10"
                        : "border-slate-800 bg-slate-950/70"
                    }`}
                  >
                    <div className="min-w-0 pr-2">
                      <div className="truncate font-mono font-semibold text-slate-100">
                        {dev.serial}
                      </div>
                      <div className="truncate text-[10px] text-slate-400">
                        状态：{dev.state}
                        {dev.model ? ` · ${dev.model}` : ""}
                      </div>
                    </div>
                    {isCurrent ? (
                      <span className="shrink-0 rounded-lg bg-emerald-500/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-300">
                        已连接
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={connecting}
                        onClick={() => void handleConnect(dev.serial)}
                        className="shrink-0 rounded-lg bg-sky-600/80 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                      >
                        连接
                      </button>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </section>
      </div>

      {/* Right: Large Live Viewport + Vision Debug Inspector */}
      <div className="space-y-4">
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <ScanEye className="h-4 w-4 text-sky-400" />
              <span>实机画面与视觉识别叠加调试</span>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 text-slate-300">
                <Eye className="h-3.5 w-3.5 text-sky-400" />
                <input
                  type="checkbox"
                  checked={overlay}
                  onChange={(e) => {
                    setOverlay(e.target.checked);
                    setFrameTick((t) => t + 1);
                  }}
                  className="h-3.5 w-3.5 accent-sky-500"
                />
                识别框叠加
              </label>

              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1 text-slate-300">
                <input
                  type="checkbox"
                  checked={autoRefresh}
                  disabled={!deviceStatus.connected}
                  onChange={(e) => setAutoRefresh(e.target.checked)}
                  className="h-3.5 w-3.5 accent-emerald-500"
                />
                自动刷新
              </label>

              <button
                type="button"
                disabled={!deviceStatus.connected}
                onClick={() => setFrameTick((t) => t + 1)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700 disabled:opacity-40"
              >
                <Camera className="h-3.5 w-3.5" /> 抓帧
              </button>

              <button
                type="button"
                disabled={!deviceStatus.connected || analyzing}
                onClick={() => void handleAnalyze()}
                className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-3 py-1 font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
              >
                {analyzing ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <ScanEye className="h-3.5 w-3.5" />
                )}
                分析当前画面
              </button>
            </div>
          </div>

          <div className="mt-3 flex aspect-video items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
            {screenshotUrl ? (
              <img
                src={screenshotUrl}
                alt="Live FGO Screen"
                className="h-full w-full object-contain"
              />
            ) : (
              <div className="text-center text-xs text-slate-500">
                连接左侧 ADB 设备后，即可在此查看实机截图与 NP / 技能 CD / 5 张指令卡实时识别框
              </div>
            )}
          </div>
        </section>

        {/* Structured Vision Analysis Output */}
        {analysis && (
          <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-4 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              <span className="rounded-lg bg-sky-500/20 px-2.5 py-1 font-semibold text-sky-200">
                当前阶段：{analysis.stage}
              </span>
              {analysis.wave != null && (
                <span className="rounded-lg bg-emerald-500/20 px-2.5 py-1 text-emerald-200">
                  面数：{analysis.wave} / {analysis.total_waves ?? "?"}
                </span>
              )}
              {analysis.np_gauges.length > 0 && (
                <span className="rounded-lg bg-amber-500/20 px-2.5 py-1 font-mono text-amber-200">
                  NP：{analysis.np_gauges.map((v) => (v == null ? "-" : `${v}%`)).join(" / ")}
                </span>
              )}
              {analysis.skills_available.length > 0 && (
                <span className="rounded-lg bg-slate-800 px-2.5 py-1 font-mono text-slate-300">
                  技能可用：{analysis.skills_available.map((ok, i) => (ok ? `S${i + 1}` : "·")).join(" ")}
                </span>
              )}
            </div>

            {analysis.cards.length > 0 && (
              <div className="mt-3 grid grid-cols-5 gap-2">
                {analysis.cards.map((c) => (
                  <div
                    key={c.index}
                    className="rounded-xl border border-slate-800 bg-slate-950/70 p-2 text-center"
                  >
                    <div className="font-mono font-bold text-slate-200">
                      #{c.index + 1} · {c.color ?? "?"}
                    </div>
                    <div className="mt-0.5 text-[11px] text-sky-300">
                      {c.servant_slot != null ? `前排 ${c.servant_slot + 1}` : "未匹配从者"}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">
                      {c.affinity} {c.sealed ? "· 封印" : ""} {c.is_support_card ? "· 助战" : ""}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
