import { ExternalLink, Globe, Loader2 } from "lucide-react";
import type { ChaldeaBrowserStatus, ChaldeaSite } from "../types/api";

interface ChaldeaLauncherProps {
  status: ChaldeaBrowserStatus | null;
  opening: boolean;
  compact?: boolean;
  hasPlanShareLink?: boolean;
  onOpen: (site?: ChaldeaSite) => void;
  onSwitchSite: (site: ChaldeaSite) => void;
}

export function ChaldeaLauncher({
  status,
  opening,
  compact = false,
  hasPlanShareLink = false,
  onOpen,
  onSwitchSite,
}: ChaldeaLauncherProps) {
  const currentSite: ChaldeaSite = status?.current_site ?? "cn";
  const isOpen = Boolean(status?.is_open);
  const ipRegion = status?.ip_region;

  const regionHint = ipRegion?.detected
    ? `IP 自动识别：${ipRegion.country_code}（默认${ipRegion.default_site === "cn" ? "国内镜像" : "海外主站"}）`
    : "默认国内镜像（未检测到海外 IP）";

  const preloadHint =
    !isOpen && status?.mode === "webview"
      ? status.preload_state === "ready"
        ? " · 已在后台预载就绪"
        : status.preload_state === "loading"
          ? " · 后台预载中"
          : status.preload_state === "deferred"
            ? " · 刷本中已延后预载"
            : ""
      : "";

  const openTitle = hasPlanShareLink
    ? `打开内置 Chaldea 模拟小窗（将默认载入当前编队的分享链接，复制新链接后将自动弹窗提示导入）· ${regionHint}${preloadHint}`
    : `打开内置 Chaldea 战斗模拟小窗（复制分享链接后将自动弹窗提示导入）· ${regionHint}${preloadHint}`;

  return (
    <div className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-indigo-500/35 bg-indigo-500/10 p-1">
      <button
        type="button"
        disabled={opening}
        onClick={() => onOpen(currentSite)}
        title={openTitle}
        className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500/25 px-2.5 py-1 text-xs font-semibold text-indigo-100 transition hover:bg-indigo-500/35 disabled:opacity-50"
      >
        {opening ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-300" />
        ) : (
          <ExternalLink className="h-3.5 w-3.5 text-indigo-300" />
        )}
        <span>{isOpen ? "切回 Chaldea" : compact ? "Chaldea 模拟" : "打开 Chaldea 模拟器"}</span>
        {isOpen && (
          <span
            className="h-1.5 w-1.5 rounded-full bg-emerald-400"
            title="小窗已打开，正在监听分享链接"
          />
        )}
      </button>

      <div
        className="inline-flex items-center rounded-lg bg-slate-950/70 p-0.5 text-[11px]"
        title={regionHint}
      >
        <Globe className="mx-1 h-3 w-3 text-slate-500" />
        <button
          type="button"
          onClick={() => onSwitchSite("cn")}
          className={`rounded-md px-1.5 py-0.5 font-medium transition ${
            currentSite === "cn"
              ? "bg-sky-500/30 text-sky-100"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          国内
        </button>
        <button
          type="button"
          onClick={() => onSwitchSite("global")}
          className={`rounded-md px-1.5 py-0.5 font-medium transition ${
            currentSite === "global"
              ? "bg-sky-500/30 text-sky-100"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          海外
        </button>
      </div>
    </div>
  );
}
