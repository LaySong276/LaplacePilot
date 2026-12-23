import { useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowUpCircle,
  CheckCircle2,
  Download,
  ExternalLink,
  Loader2,
  RefreshCw,
  X,
} from "lucide-react";
import { api } from "../lib/api";
import type { UpdateCheckResult, UpdateProgress } from "../types/api";

interface UpdateModalProps {
  open: boolean;
  info: UpdateCheckResult | null;
  progress: UpdateProgress | null;
  onProgressChange: (next: UpdateProgress | null) => void;
  onClose: () => void;
}

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${Math.round(bytes / 1024)} KB`;
}

export function UpdateModal({
  open,
  info,
  progress,
  onProgressChange,
  onClose,
}: UpdateModalProps) {
  const [starting, setStarting] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const isActiveTransfer =
    progress?.state === "downloading" ||
    progress?.state === "verifying" ||
    progress?.state === "extracting";

  const isBackgroundDownloading = Boolean(isActiveTransfer && !progress?.auto_install);

  const isInstalling = Boolean(
    starting ||
      progress?.state === "restarting" ||
      (isActiveTransfer && progress?.auto_install),
  );

  const isDownloaded = Boolean(
    info &&
      progress?.state === "downloaded" &&
      progress.latest_version === info.latest_version,
  );

  const isManualReady = progress?.state === "ready_manual";

  useEffect(() => {
    if (!open) {
      setErrMsg(null);
    }
  }, [open]);

  if (!open || !info) return null;

  const handleStartAutoUpdate = async () => {
    if (!info.download_url) return;
    setErrMsg(null);
    setStarting(true);
    try {
      const next = await api.applyUpdate({
        download_url: info.download_url,
        latest_version: info.latest_version,
      });
      onProgressChange(next);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  const primaryButtonLabel =
    progress?.state === "restarting"
      ? "正在重启..."
      : isInstalling
        ? "更新中..."
        : isDownloaded
          ? "立即安装并重启"
          : isBackgroundDownloading
            ? "下载完成后立即重启更新"
            : progress?.state === "error"
              ? "重试下载并重启更新"
              : "立即下载并重启更新";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      onClick={() => {
        if (!isInstalling) onClose();
      }}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-900 shadow-2xl shadow-black/60"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 bg-slate-950/60 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-sky-600 text-white shadow-md shadow-sky-500/20">
              <ArrowUpCircle className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-bold text-white">
                  {info.has_update ? "发现新版本" : "版本检查"}
                </h2>
                <span className="rounded-full border border-emerald-400/35 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                  v{info.current_version} → v{info.latest_version}
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                {info.asset_name
                  ? `${info.asset_name}${info.asset_size ? ` · ${formatBytes(info.asset_size)}` : ""}`
                  : info.release_name || info.message}
              </p>
            </div>
          </div>

          {!isInstalling && (
            <button
              type="button"
              onClick={onClose}
              aria-label="关闭更新弹窗"
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* Body */}
        <div className="space-y-3.5 px-5 py-4">
          {info.release_notes && (
            <div className="max-h-48 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/65 p-3 text-xs leading-relaxed text-slate-300 whitespace-pre-wrap">
              {info.release_notes}
            </div>
          )}

          <div className="rounded-xl border border-sky-500/20 bg-sky-500/10 px-3 py-2 text-[11px] text-sky-200">
            自动更新会自动保留你的本地 <code className="font-mono text-sky-100">data/</code>{" "}
            目录（已保存剧本、缓存与设置均不会丢失）。下载完成后可立即重启安装，或直接关闭软件——下次启动时会自动安装并启动新版本。
          </div>

          {/* Live Download / Extract / Downloaded / Restart Progress */}
          {progress && progress.state !== "idle" && (
            <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/75 p-3">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="flex items-center gap-1.5 font-medium text-slate-200">
                  {progress.state === "error" ? (
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                  ) : progress.state === "downloaded" ||
                    progress.state === "ready_manual" ||
                    progress.state === "restarting" ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  ) : (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-sky-400" />
                  )}
                  <span>{progress.message}</span>
                </span>
                <span className="shrink-0 font-mono text-[11px] text-sky-300">
                  {Math.round(progress.percent)}%
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    progress.state === "error"
                      ? "bg-rose-500"
                      : progress.state === "downloaded" ||
                          progress.state === "restarting" ||
                          progress.state === "ready_manual"
                        ? "bg-emerald-500"
                        : "bg-gradient-to-r from-sky-500 to-cyan-400"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(4, progress.percent))}%` }}
                />
              </div>
              {progress.total_bytes > 0 && progress.state === "downloading" && (
                <div className="flex justify-between font-mono text-[10px] text-slate-400">
                  <span>{formatBytes(progress.downloaded_bytes)}</span>
                  <span>{formatBytes(progress.total_bytes)}</span>
                </div>
              )}
            </div>
          )}

          {errMsg && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              {errMsg}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-slate-800 bg-slate-950/60 px-5 py-3">
          {info.html_url ? (
            <a
              href={info.html_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-xs text-slate-400 transition hover:text-sky-300"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              GitHub 发布页
            </a>
          ) : (
            <span />
          )}

          <div className="flex items-center gap-2">
            {!isInstalling && (
              <button
                type="button"
                onClick={onClose}
                className="rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs text-slate-200 transition hover:bg-slate-700"
              >
                {isManualReady
                  ? "关闭"
                  : isDownloaded
                    ? "下次启动自动安装"
                    : isBackgroundDownloading
                      ? "后台继续下载"
                      : "稍后更新"}
              </button>
            )}

            {info.has_update && info.download_url && !isManualReady && (
              <button
                type="button"
                disabled={isInstalling}
                onClick={() => void handleStartAutoUpdate()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white shadow-md shadow-emerald-500/20 transition hover:bg-emerald-500 disabled:opacity-50"
              >
                {isInstalling ? (
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                ) : isDownloaded ? (
                  <ArrowUpCircle className="h-3.5 w-3.5" />
                ) : (
                  <Download className="h-3.5 w-3.5" />
                )}
                {primaryButtonLabel}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
