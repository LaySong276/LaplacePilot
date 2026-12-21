import { useEffect, useState } from "react";
import { Check, Database, Globe, RefreshCw, Save, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import type { CachedEntityRow, PersistedSettings, ServerRegion } from "../types/api";

interface CacheSettingsPageProps {
  settings: PersistedSettings;
  onSettingsSaved: (next: PersistedSettings) => void;
}

export function CacheSettingsPage({ settings, onSettingsSaved }: CacheSettingsPageProps) {
  const [form, setForm] = useState<PersistedSettings>(settings);
  const [savedNotice, setSavedNotice] = useState(false);
  const [entities, setEntities] = useState<CachedEntityRow[]>([]);
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [aliasDraft, setAliasDraft] = useState("");

  useEffect(() => {
    setForm(settings);
  }, [settings]);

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
      ...form,
      proxy: form.proxy?.trim() ? form.proxy.trim() : null,
    });
    onSettingsSaved(saved);
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 2000);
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
