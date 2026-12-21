import { useEffect, useState } from "react";
import { Activity, Eye, Play, Square, Terminal } from "lucide-react";
import type { BattlePlan } from "../types/api";

interface MonitorPageProps {
  activePlan: BattlePlan | null;
}

export function MonitorPage({ activePlan }: MonitorPageProps) {
  const [wsState, setWsState] = useState("连接中...");
  const [debugOverlay, setDebugOverlay] = useState(true);
  const [targetRuns, setTargetRuns] = useState(10);
  const [logs, setLogs] = useState<string[]>([]);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/monitor`);
    ws.onopen = () => setWsState("已连接");
    ws.onclose = () => setWsState("已断开");
    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.message) {
          setLogs((prev) => [`[${new Date().toLocaleTimeString()}] ${data.message}`, ...prev].slice(0, 80));
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, []);

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[300px_1fr_320px]">
      {/* Run Controls */}
      <section className="space-y-4 rounded-2xl border border-slate-800/90 bg-slate-900/65 p-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-100">周回控制</h3>
          <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] text-emerald-300">
            WS {wsState}
          </span>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs">
          <div className="text-slate-400">当前剧本</div>
          <div className="mt-1 font-semibold text-slate-100">
            {activePlan ? activePlan.name : "未选择剧本（请先在作战室导入）"}
          </div>
        </div>

        <label className="block text-xs text-slate-300">
          <span>目标周回次数</span>
          <input
            type="number"
            min={1}
            max={9999}
            value={targetRuns}
            onChange={(e) => setTargetRuns(Number(e.target.value) || 1)}
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
          />
        </label>

        <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800 bg-slate-950/50 px-3 py-2.5 text-xs text-slate-300">
          <span className="inline-flex items-center gap-2">
            <Eye className="h-4 w-4 text-sky-400" /> 显示识别框叠加层
          </span>
          <input
            type="checkbox"
            checked={debugOverlay}
            onChange={(e) => setDebugOverlay(e.target.checked)}
            className="h-4 w-4 accent-sky-500"
          />
        </label>

        <div className="grid grid-cols-2 gap-2.5 pt-2">
          <button
            type="button"
            disabled
            className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-emerald-600/40 px-3 py-2.5 text-xs font-semibold text-emerald-100/70 cursor-not-allowed"
            title="将在 M3/M4 接入实机引擎后启用"
          >
            <Play className="h-3.5 w-3.5" /> 开始刷本
          </button>
          <button
            type="button"
            disabled
            className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-rose-600/30 px-3 py-2.5 text-xs font-semibold text-rose-200/60 cursor-not-allowed"
          >
            <Square className="h-3.5 w-3.5" /> 停止
          </button>
        </div>
      </section>

      {/* Live Preview Viewport */}
      <section className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-900/65 p-4">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span className="inline-flex items-center gap-1.5 font-semibold text-slate-200">
            <Activity className="h-4 w-4 text-sky-400" /> 实时画面监控（16:9 自适应）
          </span>
          <span>叠加调试：{debugOverlay ? "开启" : "关闭"}</span>
        </div>
        <div className="mt-3 flex aspect-video flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/80 text-center">
          <p className="text-xs font-medium text-slate-300">尚未连接 ADB / DroidCast 设备</p>
          <p className="mt-1 text-[11px] text-slate-500">
            M3 接入实时截屏流后，这里将展示游戏画面与 NP / 指令卡 / 助战实时识别框
          </p>
        </div>
      </section>

      {/* Event Logs */}
      <section className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-900/65 p-4">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <Terminal className="h-4 w-4 text-sky-400" /> 运行事件流
        </div>
        <div className="mt-3 flex-1 space-y-1.5 overflow-y-auto rounded-xl bg-slate-950/80 p-3 font-mono text-[11px] text-slate-400">
          {logs.length === 0 ? (
            <div>等待事件...</div>
          ) : (
            logs.map((line, i) => (
              <div key={i} className="leading-relaxed text-slate-300">
                {line}
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
