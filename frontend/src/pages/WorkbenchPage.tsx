import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookmarkCheck,
  DownloadCloud,
  FolderOpen,
  Link2,
  Loader2,
  Save,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api } from "../lib/api";
import { specialSkillIssue } from "../lib/specialSkills";
import { ChaldeaLauncher } from "../components/ChaldeaLauncher";
import { TeamGrid } from "../components/TeamGrid";
import { TurnTimeline } from "../components/TurnTimeline";
import { AssistAndTeamCheckCard } from "../components/AssistAndTeamCheckCard";
import type {
  AssistFilter,
  AtlasSyncSummary,
  BattlePlan,
  ChaldeaBrowserStatus,
  ChaldeaSite,
  PlanSummary,
  ServerRegion,
  TeamCheckConfig,
  TurnPlan,
} from "../types/api";

interface WorkbenchPageProps {
  defaultServer: ServerRegion;
  activePlan: BattlePlan | null;
  dirty: boolean;
  onSelectPlan: (plan: BattlePlan | null, dirty?: boolean) => void;
  chaldeaStatus: ChaldeaBrowserStatus | null;
  openingChaldea: boolean;
  onOpenChaldea: (site?: ChaldeaSite) => void;
  onSwitchChaldeaSite: (site: ChaldeaSite) => void;
}

export function WorkbenchPage({
  defaultServer,
  activePlan,
  onSelectPlan,
  dirty,
  chaldeaStatus,
  openingChaldea,
  onOpenChaldea,
  onSwitchChaldeaSite,
}: WorkbenchPageProps) {
  const [shareInput, setShareInput] = useState("");
  const [server, setServer] = useState<ServerRegion>(defaultServer);
  const [importing, setImporting] = useState(false);
  const [saving, setSaving] = useState(false);
  const skillIssue = specialSkillIssue(activePlan);
  const [error, setError] = useState<string | null>(null);
  const [syncInfo, setSyncInfo] = useState<AtlasSyncSummary | null>(null);
  const [plans, setPlans] = useState<PlanSummary[]>([]);

  useEffect(() => {
    setServer(defaultServer);
  }, [defaultServer]);

  const refreshPlans = async () => {
    try {
      const list = await api.listPlans();
      setPlans(list);
      if (!activePlan && list.length > 0) {
        const first = await api.getPlan(list[0].plan_id);
        onSelectPlan(first);
      }
    } catch {
      // ignore initial load error
    }
  };

  useEffect(() => {
    void refreshPlans();
  }, [activePlan?.plan_id]);

  const handleImport = async () => {
    if (!shareInput.trim()) return;
    setImporting(true);
    setError(null);
    try {
      const resp = await api.importLaplaceShare({
        share_input: shareInput.trim(),
        server,
        download_assets: true,
        auto_save: true,
      });
      onSelectPlan(resp.plan);
      setSyncInfo(resp.sync);
      setShareInput("");
      await refreshPlans();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  const handleLoadPlan = async (planId: string) => {
    setError(null);
    try {
      const loaded = await api.getPlan(planId);
      onSelectPlan(loaded);
      setSyncInfo(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeletePlan = async (planId: string) => {
    await api.deletePlan(planId);
    if (activePlan?.plan_id === planId) {
      onSelectPlan(null);
    }
    await refreshPlans();
  };

  const handleToggleSupport = async (slot: number | null) => {
    if (!activePlan?.plan_id) return;
    if (dirty) {
      await api.savePlan(activePlan.plan_id, activePlan);
    }
    const updated = await api.setPlanSupport(activePlan.plan_id, slot, null);
    onSelectPlan(updated);
  };

  const handleToggleCheckCe = (
    slot: number,
    enabled: boolean,
    field: "check_ce" | "check_bond_ce" | "check_reward_ce" = "check_ce",
  ) => {
    if (!activePlan) return;
    onSelectPlan({
      ...activePlan,
      team: activePlan.team.map((m) => (m.slot === slot ? { ...m, [field]: enabled } : m)),
    }, true);
  };

  const handleChangeAssist = (next: AssistFilter) => {
    if (!activePlan) return;
    onSelectPlan({ ...activePlan, assist: next }, true);
  };

  const handleChangeTeamCheck = (next: TeamCheckConfig) => {
    if (!activePlan) return;
    onSelectPlan({ ...activePlan, team_check: next }, true);
  };

  const handleUpdateTurn = (turnIndex: number, updater: (t: TurnPlan) => TurnPlan) => {
    if (!activePlan) return;
    onSelectPlan({
      ...activePlan,
      turns: activePlan.turns.map((t) => (t.turn_index === turnIndex ? updater(t) : t)),
    }, true);
  };

  const handleSave = async () => {
    if (!activePlan?.plan_id) return;
    setSaving(true);
    try {
      const saved = await api.savePlan(activePlan.plan_id, activePlan);
      onSelectPlan(saved);
      await refreshPlans();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[260px_minmax(0,1fr)]">
      {/* Left Saved Plans Column */}
      <aside className="flex flex-col rounded-2xl border border-slate-800/90 bg-slate-900/60 p-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <FolderOpen className="h-4 w-4 text-sky-400" />
            <span>已保存剧本</span>
          </div>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-400">
            {plans.length}
          </span>
        </div>

        <div className="mt-3 space-y-2 overflow-y-auto">
          {plans.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-800 p-4 text-center text-xs text-slate-500">
              粘贴右侧 Chaldea 分享链接即可生成你的第一份自动刷本剧本
            </div>
          ) : (
            plans.map((item) => {
              const selected = activePlan?.plan_id === item.plan_id;
              return (
                <div
                  key={item.plan_id}
                  onClick={() => void handleLoadPlan(item.plan_id)}
                  className={`group cursor-pointer rounded-xl border p-2.5 transition ${
                    selected
                      ? "border-sky-500/60 bg-sky-500/15"
                      : "border-slate-800/80 bg-slate-950/40 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-semibold text-slate-100">
                        {item.name}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 text-[10px] text-slate-400">
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-sky-300">
                          {item.server}
                        </span>
                        <span>{item.turns_count}T</span>
                        {item.is_crit_team && (
                          <span className="text-amber-300">暴击队</span>
                        )}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeletePlan(item.plan_id);
                      }}
                      className="rounded p-1 text-slate-500 opacity-0 transition hover:bg-rose-500/20 hover:text-rose-300 group-hover:opacity-100"
                      title="删除剧本"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  {item.servant_faces.some(Boolean) && (
                    <div className="mt-2 flex items-center gap-1">
                      {item.servant_faces.map(
                        (face, idx) =>
                          face && (
                            <img
                              key={idx}
                              src={face}
                              alt=""
                              className="h-6 w-6 rounded-md object-cover ring-1 ring-slate-700"
                            />
                          ),
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Workbench Area */}
      <div className="min-w-0 space-y-4">
        {/* Chaldea Laplace Import Bar */}
        <section className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-4 backdrop-blur-md">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Link2 className="h-4 w-4 text-sky-400" />
              <span>从 Chaldea Laplace 战斗模拟链接导入打法</span>
            </div>
            <ChaldeaLauncher
              status={chaldeaStatus}
              opening={openingChaldea}
              hasPlanShareLink={Boolean(activePlan?.source_url)}
              onOpen={onOpenChaldea}
              onSwitchSite={onSwitchChaldeaSite}
            />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            可点击右上角打开内置 Chaldea 模拟小窗配队，模拟完点击「分享/复制链接」即会自动弹窗确认导入；也可直接粘贴{" "}
            <code className="text-sky-300">link.chaldea.center/laplace/share?data=...</code> 链接。
          </p>

          <div className="mt-3 flex flex-col gap-2.5 sm:flex-row">
            <input
              type="text"
              value={shareInput}
              onChange={(e) => setShareInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void handleImport();
              }}
              placeholder="在此粘贴 Chaldea 战斗模拟分享链接或 data=G... 字符串"
              className="flex-1 rounded-xl border border-slate-700/80 bg-slate-950/90 px-3.5 py-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400 focus:outline-none"
            />
            <select
              value={server}
              onChange={(e) => setServer(e.target.value as ServerRegion)}
              className="rounded-xl border border-slate-700/80 bg-slate-950/90 px-3 py-2.5 text-xs font-medium text-slate-200 focus:border-sky-400 focus:outline-none"
            >
              <option value="JP">日服 (JP)</option>
              <option value="CN">国服 (CN)</option>
            </select>
            <button
              type="button"
              onClick={() => void handleImport()}
              disabled={importing || !shareInput.trim()}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 px-4 py-2.5 text-xs font-semibold text-white shadow-lg shadow-sky-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {importing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" /> 同步并编译中...
                </>
              ) : (
                <>
                  <DownloadCloud className="h-4 w-4" /> 一键导入编译
                </>
              )}
            </button>
          </div>

          {error && (
            <div className="mt-3 rounded-xl border border-rose-500/40 bg-rose-500/15 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          )}

          {syncInfo && (
            <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
              <BookmarkCheck className="h-4 w-4 shrink-0 text-emerald-400" />
              <span>
                Atlas 同步完成：从者 {syncInfo.servants_synced.length} 名、礼装{" "}
                {syncInfo.equips_synced.length} 张、新下载素材 {syncInfo.assets_downloaded} 项、命中缓存{" "}
                {syncInfo.assets_from_cache} 项
              </span>
            </div>
          )}
        </section>

        {/* Active Plan Details */}
        {activePlan ? (
          <div className="space-y-5">
            {/* Plan Header + Save */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800/90 bg-slate-900/60 px-4 py-3">
              <div className="min-w-0 flex-1">
                <input
                  type="text"
                  value={activePlan.name}
                  onChange={(e) => {
                    onSelectPlan({ ...activePlan, name: e.target.value }, true);
                  }}
                  className="w-full bg-transparent text-base font-bold text-slate-100 focus:outline-none"
                />
                {activePlan.quest && (
                  <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    <span>
                      关卡：{activePlan.quest.name_cn || activePlan.quest.name || `#${activePlan.quest.quest_id}`}
                    </span>
                    {activePlan.quest.spot_name && <span>· {activePlan.quest.spot_name}</span>}
                    {activePlan.quest.waves && <span>· {activePlan.quest.waves} 面</span>}
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={() => void handleSave()}
                disabled={!dirty || saving}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/50 bg-sky-500/20 px-3.5 py-2 text-xs font-semibold text-sky-100 transition hover:bg-sky-500/30 disabled:opacity-40"
              >
                {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                {dirty ? "保存微调" : "已保存"}
              </button>
            </div>

            {/* Warnings */}
            {skillIssue && (
              <div role="alert" className="rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
                {skillIssue}
              </div>
            )}
            {activePlan.warnings.length > 0 && (
              <div className="flex items-start gap-2.5 rounded-2xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div className="space-y-1">
                  {activePlan.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                </div>
              </div>
            )}

            {/* Team Formation Grid */}
            <TeamGrid
              team={activePlan.team}
              mysticCode={activePlan.mystic_code}
              checkOwnPolicy={activePlan.team_check.check_own_servants}
              supportRequireGrand={Boolean(activePlan.assist.require_grand)}
              onToggleSupport={(slot) => void handleToggleSupport(slot)}
              onToggleCheckCe={handleToggleCheckCe}
              onAppendChange={(slot, levels) => {
                onSelectPlan({
                  ...activePlan,
                  team: activePlan.team.map(m => m.slot === slot ? { ...m, min_append_lvs: levels } : m),
                }, true);
              }}
            />

            {/* Assist Filter + Team Check Rules */}
            <AssistAndTeamCheckCard
              server={activePlan.server}
              assist={activePlan.assist}
              teamCheck={activePlan.team_check}
              team={activePlan.team}
              mysticCode={activePlan.mystic_code}
              onChangeAssist={handleChangeAssist}
              onChangeTeamCheck={handleChangeTeamCheck}
            />

            {/* Turn Timeline */}
            <TurnTimeline
              turns={activePlan.turns}
              team={activePlan.team}
              onUpdateTurn={handleUpdateTurn}
            />
          </div>
        ) : (
          <div className="flex min-h-[320px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/30 p-8 text-center">
            <Sparkles className="h-8 w-8 text-sky-400/70" />
            <h3 className="mt-3 text-sm font-semibold text-slate-200">作战室准备就绪</h3>
            <p className="mt-1 max-w-md text-xs text-slate-400">
              在上方输入框粘贴 Chaldea Laplace 战斗模拟分享链接，即可自动拉取 Atlas Academy 立绘与技能图标并生成可视化刷本剧本。
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
