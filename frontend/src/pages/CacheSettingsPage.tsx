import { useEffect, useState } from "react";
import { ArrowUpCircle, Check, Database, Globe, RefreshCw, Save, Sparkles, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import { ToggleSwitch } from "../components/GameIcons";
import type {
  CachedEntityRow,
  ChaldeaBrowserStatus,
  PersistedSettings,
  ServerRegion,
  UpdateCheckResult,
  UpdateProgress,
} from "../types/api";

interface CacheSettingsPageProps {
  settings: PersistedSettings;
  onSettingsSaved: (next: PersistedSettings) => void;
  updateInfo?: UpdateCheckResult | null;
  updateProgress?: UpdateProgress | null;
  chaldeaStatus?: ChaldeaBrowserStatus | null;
  onOpenUpdateModal?: () => void;
}

export function CacheSettingsPage({
  settings,
  onSettingsSaved,
  updateInfo,
  updateProgress,
  chaldeaStatus,
  onOpenUpdateModal,
}: CacheSettingsPageProps) {
  const [form, setForm] = useState<PersistedSettings>(settings);
  const [savedNotice, setSavedNotice] = useState(false);
  const [updateSavedNotice, setUpdateSavedNotice] = useState(false);
  const [chaldeaSavedNotice, setChaldeaSavedNotice] = useState(false);
  const [entities, setEntities] = useState<CachedEntityRow[]>([]);
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [aliasDraft, setAliasDraft] = useState("");

  useEffect(() => {
    setForm((prev) => ({
      ...prev,
      server: settings.server,
      proxy: settings.proxy,
    }));
  }, [settings.server, settings.proxy]);

  const loadCache = async () => {
    try {
      const rows = await api.listCacheEntities();
      setEntities(rows);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    void loadCache();
  }, []);

  const handleSaveSettings = async () => {
    const saved = await api.updateSettings({
      ...settings,
      server: form.server,
      proxy: form.proxy?.trim() ? form.proxy.trim() : null,
    });
    onSettingsSaved(saved);
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2000);
  };

  const handleToggleUpdateSetting = async (
    patch: Partial<Pick<PersistedSettings, "auto_check_update" | "auto_download_update">>,
  ) => {
    const saved = await api.updateSettings({
      ...settings,
      ...patch,
    });
    onSettingsSaved(saved);
    setForm((prev) => ({ ...prev, ...patch }));
    setUpdateSavedNotice(true);
    setTimeout(() => setUpdateSavedNotice(false), 2000);
  };

  const handleToggleChaldeaPreload = async (checked: boolean) => {
    const saved = await api.updateSettings({
      ...settings,
      preload_chaldea_browser: checked,
    });
    onSettingsSaved(saved);
    setForm((prev) => ({ ...prev, preload_chaldea_browser: checked }));
    setChaldeaSavedNotice(true);
    setTimeout(() => setChaldeaSavedNotice(false), 2000);
  };

  const handleSaveAlias = async (row: CachedEntityRow) => {
    await api.setEntityAlias(row.entity_type, row.entity_id, aliasDraft);
    setEditingKey(null);
    await loadCache();
  };

  const handleDeleteCache = async (row: CachedEntityRow) => {
    await api.deleteCacheEntity(row.entity_type, row.entity_id);
    await loadCache();
  };

  return (
    <div className="space-y-6">
      {/* Network & Server Settings */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Globe className="h-4 w-4 text-sky-400" />
          <span>服务器与网络代理设置（Atlas Academy DB）</span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          <label className="block text-xs text-slate-300">
            <span>默认服务器</span>
            <select
              value={form.server}
              onChange={(e) => setForm({ ...form, server: e.target.value as ServerRegion })}
              className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
            >
              <option value="JP">日服 (JP)</option>
              <option value="CN">国服 (CN)</option>
            </select>
          </label>

          <label className="block text-xs text-slate-300">
            <span>本地 HTTP / SOCKS5 代理（留空则自动读取系统环境变量）</span>
            <input
              type="text"
              value={form.proxy ?? ""}
              onChange={(e) => setForm({ ...form, proxy: e.target.value })}
              placeholder="例如 http://127.0.0.1:端口 或 socks5://127.0.0.1:端口"
              className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 focus:border-sky-400 focus:outline-none"
            />
          </label>
        </div>

        <div className="mt-4 flex items-center gap-3">
          <button
            type="button"
            onClick={() => void handleSaveSettings()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-sky-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-sky-500"
          >
            <Save className="h-3.5 w-3.5" /> 保存设置
          </button>
          {savedNotice && (
            <span className="inline-flex items-center gap-1 text-xs text-emerald-300">
              <Check className="h-3.5 w-3.5" /> 已保存
            </span>
          )}
        </div>
      </section>

      {/* Chaldea Background Preload Settings */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-5">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            <span>内置 Chaldea 模拟器设置</span>
          </div>
          {chaldeaSavedNotice && (
            <span className="inline-flex items-center gap-1 text-xs text-emerald-300">
              <Check className="h-3.5 w-3.5" /> 已保存
            </span>
          )}
        </div>

        <div className="mt-4">
          <div className="flex items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-3">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2 text-xs font-semibold text-slate-100">
                <span>后台预载 Chaldea 模拟器</span>
                {settings.preload_chaldea_browser && chaldeaStatus && (
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                      chaldeaStatus.mode !== "webview"
                        ? "bg-slate-800 text-slate-400"
                        : chaldeaStatus.preload_state === "ready"
                          ? "bg-emerald-500/20 text-emerald-300"
                          : chaldeaStatus.preload_state === "loading"
                            ? "bg-sky-500/20 text-sky-300"
                            : chaldeaStatus.preload_state === "deferred"
                              ? "bg-amber-500/20 text-amber-300"
                              : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {chaldeaStatus.mode !== "webview"
                      ? "外部浏览器模式不支持预载"
                      : chaldeaStatus.preload_state === "ready"
                        ? "后台已就绪"
                        : chaldeaStatus.preload_state === "loading"
                          ? "后台预载中..."
                          : chaldeaStatus.preload_state === "deferred"
                            ? "刷本中已延后"
                            : "等待预载"}
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">
                开启后，启动程序完成线路识别会延迟 2~3 秒在后台静默预载当前编队的 Chaldea 分享页与 FGO 数据库（不弹窗、不抢焦点）；导入或切换编队时也会在非刷本状态下后台预热，刷本中会自动让行。常驻隐藏页面约占 150~300 MB 内存，低配设备可随时关闭以释放内存。
              </p>
            </div>
            <ToggleSwitch
              checked={settings.preload_chaldea_browser}
              onChange={(checked) => void handleToggleChaldeaPreload(checked)}
            />
          </div>
        </div>
      </section>

      {/* Auto-Update Settings */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-5">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <ArrowUpCircle className="h-4 w-4 text-emerald-400" />
            <span>软件自动更新设置</span>
          </div>
          {updateSavedNotice && (
            <span className="inline-flex items-center gap-1 text-xs text-emerald-300">
              <Check className="h-3.5 w-3.5" /> 已保存
            </span>
          )}
        </div>

        <div className="mt-4 space-y-3">
          <div className="flex items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-3">
            <div className="min-w-0">
              <div className="text-xs font-semibold text-slate-100">
                启动时自动在后台检查更新
              </div>
              <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">
                开启后，启动软件会自动在后台检测 GitHub 新版本；若发现更新，不弹窗打断操作，而是将左下角【检查更新】替换为高亮的【发现新版本】按钮。
              </p>
            </div>
            <ToggleSwitch
              checked={settings.auto_check_update}
              onChange={(checked) =>
                void handleToggleUpdateSetting({ auto_check_update: checked })
              }
            />
          </div>

          <div
            className={`flex items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-3 transition ${
              settings.auto_check_update ? "" : "opacity-55"
            }`}
          >
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-100">
                <span>发现新版本时默认在后台下载更新包</span>
                {!settings.auto_check_update && (
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-normal text-slate-400">
                    需先开启自动检查更新
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">
                检测到新版本后自动在后台静默下载并校验更新包（不会自动重启或影响当前刷本）；下载完成后可点击左下角【发现新版本】立即重启安装，或在下次启动软件时自动安装并以新版本启动。
              </p>
            </div>
            <ToggleSwitch
              checked={settings.auto_download_update}
              disabled={!settings.auto_check_update}
              onChange={(checked) =>
                void handleToggleUpdateSetting({ auto_download_update: checked })
              }
            />
          </div>

          {updateInfo?.has_update && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs">
              <div className="flex items-center gap-2 text-emerald-200">
                <ArrowUpCircle className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>
                  已发现新版本 <strong className="font-mono">v{updateInfo.latest_version}</strong>
                  {updateProgress?.state === "downloaded"
                    ? "（已在后台下载完成，可立即安装或下次启动时自动更新）"
                    : updateProgress?.state === "downloading" ||
                        updateProgress?.state === "verifying" ||
                        updateProgress?.state === "extracting"
                      ? `（后台下载中 ${Math.round(updateProgress.percent)}%）`
                      : ""}
                </span>
              </div>
              {onOpenUpdateModal && (
                <button
                  type="button"
                  onClick={onOpenUpdateModal}
                  className="rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-emerald-500"
                >
                  查看并安装
                </button>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Cached Atlas Entities */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Database className="h-4 w-4 text-sky-400" />
            <span>Atlas 按需本地缓存（{entities.length} 条记录）</span>
          </div>
          <button
            type="button"
            onClick={() => void loadCache()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" /> 刷新列表
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {entities.map((row) => {
            const key = `${row.entity_type}:${row.entity_id}:${row.region}`;
            const isEditing = editingKey === key;

            return (
              <div
                key={key}
                className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3"
              >
                {row.thumbnail ? (
                  <img
                    src={row.thumbnail}
                    alt=""
                    className="h-11 w-11 shrink-0 rounded-lg object-cover ring-1 ring-slate-700"
                  />
                ) : (
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-[10px] uppercase text-slate-400">
                    {row.entity_type}
                  </div>
                )}

                <div className="min-w-0 flex-1 text-xs">
                  <div className="truncate font-semibold text-slate-100">
                    {row.alias_name || row.name_cn || row.name || `#${row.entity_id}`}
                  </div>
                  <div className="mt-0.5 flex items-center gap-1.5 text-[10px] text-slate-400">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono uppercase">
                      {row.entity_type}
                    </span>
                    <span>#{row.entity_id}</span>
                    <span className="text-sky-300">{row.region}</span>
                    <span>· {row.asset_count} 图</span>
                  </div>

                  {isEditing ? (
                    <div className="mt-1.5 flex items-center gap-1.5">
                      <input
                        type="text"
                        value={aliasDraft}
                        onChange={(e) => setAliasDraft(e.target.value)}
                        placeholder="输入自定义中文别名"
                        className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-100"
                      />
                      <button
                        type="button"
                        onClick={() => void handleSaveAlias(row)}
                        className="rounded bg-sky-600 px-2 py-0.5 text-[10px] text-white"
                      >
                        存
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => {
                        setEditingKey(key);
                        setAliasDraft(row.alias_name || row.name_cn || row.name || "");
                      }}
                      className="mt-1 text-[10px] text-sky-400 hover:underline"
                    >
                      设置中文别名
                    </button>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => void handleDeleteCache(row)}
                  className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-500/20 hover:text-rose-300"
                  title="清除该条目缓存"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
