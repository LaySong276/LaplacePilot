import { useEffect, useState } from "react";
import { DownloadCloud, Link2, Loader2, Sparkles, X } from "lucide-react";
import { api } from "../lib/api";
import type {
  BattlePlan,
  CapturedChaldeaShare,
  ServerRegion,
} from "../types/api";

interface ChaldeaShareModalProps {
  share: CapturedChaldeaShare | null;
  defaultServer: ServerRegion;
  onImported: (plan: BattlePlan) => void;
  onDismiss: (captureId: string) => void;
}

export function ChaldeaShareModal({
  share,
  defaultServer,
  onImported,
  onDismiss,
}: ChaldeaShareModalProps) {
  const [server, setServer] = useState<ServerRegion>(defaultServer);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setServer(defaultServer);
  }, [defaultServer]);

  useEffect(() => {
    setError(null);
  }, [share?.capture_id]);

  if (!share) return null;

  const handleConfirmImport = async () => {
    setImporting(true);
    setError(null);
    try {
      const resp = await api.importLaplaceShare({
        share_input: share.share_input,
        server,
        download_assets: true,
        auto_save: true,
      });
      onImported(resp.plan);
      onDismiss(share.capture_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg overflow-hidden rounded-2xl border border-sky-500/35 bg-slate-900 shadow-2xl shadow-sky-950/60">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800/90 bg-slate-950/70 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/35">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-100">
                检测到 Chaldea 战斗模拟分享链接
              </h3>
              <p className="text-[11px] text-slate-400">
                已从剪贴板自动捕获，确认后将解码并同步 Atlas 素材生成刷本剧本
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={importing}
            onClick={() => onDismiss(share.capture_id)}
            className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200 disabled:opacity-40"
            title="忽略"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-3.5 px-5 py-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="rounded-md border border-sky-500/30 bg-sky-500/15 px-2 py-0.5 font-medium text-sky-200">
              {share.kind === "short_id" ? "云端短链" : "完整模拟数据"}
            </span>
            {share.share_id !== null && (
              <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-slate-200">
                ID #{share.share_id}
              </span>
            )}
            {share.turns_count !== null && (
              <span className="rounded-md bg-emerald-500/15 px-2 py-0.5 font-mono text-emerald-200">
                {share.turns_count}T 流程
              </span>
            )}
            {share.quest_id !== null && (
              <span className="rounded-md bg-slate-800 px-2 py-0.5 font-mono text-slate-300">
                关卡 #{share.quest_id}
              </span>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
            <div className="mb-1 flex items-center gap-1.5 text-[11px] font-medium text-slate-400">
              <Link2 className="h-3.5 w-3.5 text-sky-400" />
              <span>捕获到的分享链接</span>
            </div>
            <div
              className="break-all font-mono text-[11px] leading-relaxed text-slate-300 line-clamp-3"
              title={share.share_input}
            >
              {share.share_input}
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 rounded-xl border border-slate-800/80 bg-slate-950/50 px-3.5 py-2.5">
            <div>
              <div className="text-xs font-semibold text-slate-200">目标服务器数据</div>
              <div className="text-[11px] text-slate-400">
                决定从 Atlas Academy 拉取日服或国服从者/礼装名称与图标
              </div>
            </div>
            <select
              value={server}
              disabled={importing}
              onChange={(e) => setServer(e.target.value as ServerRegion)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-sky-200 focus:border-sky-400 focus:outline-none"
            >
              <option value="JP">日服 (JP)</option>
              <option value="CN">国服 (CN)</option>
            </select>
          </div>

          {error && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2.5 border-t border-slate-800/90 bg-slate-950/50 px-5 py-3">
          <button
            type="button"
            disabled={importing}
            onClick={() => onDismiss(share.capture_id)}
            className="rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-300 transition hover:bg-slate-800 disabled:opacity-40"
          >
            忽略此次
          </button>
          <button
            type="button"
            disabled={importing}
            onClick={() => void handleConfirmImport()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-sky-500/20 transition hover:brightness-110 disabled:opacity-50"
          >
            {importing ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                正在同步并导入...
              </>
            ) : (
              <>
                <DownloadCloud className="h-3.5 w-3.5" />
                确认导入剧本
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
