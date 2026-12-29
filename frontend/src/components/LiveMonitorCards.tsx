import { useEffect, useState } from "react";
import { Activity, Camera, Download, Eye, Loader2, Terminal } from "lucide-react";
import { api } from "../lib/api";
import type { DeviceStatus } from "../types/api";

interface LiveMonitorCardsProps {
  deviceStatus: DeviceStatus;
  activePlanId: string | null;
  wsState: string;
  logs: string[];
  isActiveRunning: boolean;
  externalFrameTick?: number;
  onError?: (message: string) => void;
  disconnectedHint?: string;
  logHeightClass?: string;
}

export function LiveMonitorCards({
  deviceStatus,
  activePlanId,
  wsState,
  logs,
  isActiveRunning,
  externalFrameTick = 0,
  onError,
  disconnectedHint = "点击顶部「连接」接入 ADB 实机画面",
  logHeightClass = "h-32",
}: LiveMonitorCardsProps) {
  const [debugOverlay, setDebugOverlay] = useState(true);
  const [frameTick, setFrameTick] = useState(0);
  const [exportingLogs, setExportingLogs] = useState(false);
  const [exportLogHint, setExportLogHint] = useState<string | null>(null);

  useEffect(() => {
    if (!isActiveRunning || !deviceStatus.connected) return;
    const timer = window.setInterval(() => setFrameTick((t) => t + 1), 1500);
    return () => window.clearInterval(timer);
  }, [isActiveRunning, deviceStatus.connected]);

  const handleExportDebugLogs = async () => {
    setExportingLogs(true);
    setExportLogHint(null);
    try {
      const res = await api.exportDebugLogs(activePlanId);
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
      onError?.(err instanceof Error ? err.message : String(err));
    } finally {
      setExportingLogs(false);
    }
  };

  const combinedTick = frameTick + externalFrameTick;

  return (
    <>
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
              }&plan_id=${encodeURIComponent(activePlanId ?? "")}&t=${combinedTick}`}
              alt="Live Preview"
              className="h-full w-full object-contain"
            />
          ) : (
            <>
              <span className="text-[11px] text-slate-400">{disconnectedHint}</span>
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
          <div
            className="mt-1.5 truncate rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-[10px] text-emerald-200"
            title={exportLogHint}
          >
            {exportLogHint}
          </div>
        )}
        <div
          className={`mt-2 ${logHeightClass} space-y-1 overflow-y-auto rounded-xl bg-slate-950/80 p-2.5 font-mono text-[10px] text-slate-400`}
        >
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
    </>
  );
}
