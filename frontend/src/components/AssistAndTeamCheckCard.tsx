import {
  Crown,
  Image as ImageIcon,
  ShieldCheck,
  Sparkles,
  UserCheck,
  Users,
} from "lucide-react";
import { AppendEditor } from "./PassiveSkillsDetails";
import { ClassIcon, MysticCodePortrait, NpSwordIcon } from "./GameIcons";
import type {
  AssistFilter,
  CheckPolicy,
  MysticCodePlan,
  ServerRegion,
  TeamCheckConfig,
  TeamMember,
} from "../types/api";

interface AssistAndTeamCheckCardProps {
  server: ServerRegion;
  assist: AssistFilter;
  teamCheck: TeamCheckConfig;
  team?: TeamMember[];
  mysticCode?: MysticCodePlan | null;
  onChangeAssist: (next: AssistFilter) => void;
  onChangeTeamCheck: (next: TeamCheckConfig) => void;
}

const ASSIST_MODES: { value: AssistFilter["mode"]; label: string }[] = [
  { value: "servant_ce", label: "从者+礼装" },
  { value: "servant_only", label: "仅从者" },
  { value: "ce_only", label: "仅礼装" },
  { value: "any", label: "不限" },
];

const POLICY_OPTIONS: { value: CheckPolicy; label: string }[] = [
  { value: "auto", label: "自动" },
  { value: "always", label: "必检" },
  { value: "never", label: "跳过" },
];

export function AssistAndTeamCheckCard({
  server,
  assist,
  teamCheck,
  team = [],
  mysticCode = null,
  onChangeAssist,
  onChangeTeamCheck,
}: AssistAndTeamCheckCardProps) {
  const supportMember =
    team.find((m) => m.is_support) ??
    (assist.slot != null ? team.find((m) => m.slot === assist.slot) : undefined);

  const supportUsedInScript =
    teamCheck.script_uses_support_skill ||
    teamCheck.script_uses_support_np ||
    teamCheck.script_uses_support_cards;

  const effectiveCheckMc =
    teamCheck.check_mystic_code === "always" ||
    (teamCheck.check_mystic_code === "auto" && teamCheck.script_uses_master_skill);

  const effectiveCheckSupport =
    teamCheck.check_support_servant === "always" ||
    (teamCheck.check_support_servant === "auto" &&
      (supportUsedInScript || assist.mode === "servant_ce" || assist.mode === "servant_only"));

  const effectiveCheckOwn = teamCheck.check_own_servants !== "never";
  const ownCeTotal = team
    .filter((m) => !m.is_support)
    .reduce((acc, m) => {
      let n = m.ce_id != null ? 1 : 0;
      if (m.is_grand && m.bond_ce_id != null) n += 1;
      if (m.is_grand && m.reward_ce_id != null) n += 1;
      return acc + n;
    }, 0);
  const ownCeEnabledCount = team
    .filter((m) => !m.is_support)
    .reduce((acc, m) => {
      let n = m.ce_id != null && (m.check_ce ?? true) ? 1 : 0;
      if (m.is_grand && m.bond_ce_id != null && (m.check_bond_ce ?? true)) n += 1;
      if (m.is_grand && m.reward_ce_id != null && (m.check_reward_ce ?? true)) n += 1;
      return acc + n;
    }, 0);
  const ownStatusLabel = !effectiveCheckOwn
    ? "跳过"
    : `${teamCheck.check_own_servants === "always" ? "每局核对" : "首局核对"}${
        ownCeTotal > 0 ? ` · 礼装 ${ownCeEnabledCount}/${ownCeTotal}` : ""
      }`;

  const skillLvs = [
    assist.min_skill_lvs[0] ?? 0,
    assist.min_skill_lvs[1] ?? 0,
    assist.min_skill_lvs[2] ?? 0,
  ];

  const updateSkillLv = (idx: number, val: number) => {
    const next = [...skillLvs];
    next[idx] = Math.max(0, Math.min(10, val));
    onChangeAssist({ ...assist, min_skill_lvs: next });
  };

  return (
    <div className="grid grid-cols-1 gap-3.5 xl:grid-cols-2">
      {/* Assist Filter Card */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Crown className="h-4 w-4 text-amber-400" />
            <h3 className="text-sm font-semibold text-slate-100">助战筛选</h3>
          </div>

          {/* Visual Target Preview (Portrait + Class + CE) */}
          {(supportMember || assist.svt_name) && (
            <div className="flex items-center gap-1.5 rounded-xl border border-amber-400/30 bg-amber-500/10 px-2 py-1">
              {supportMember?.face_asset && (
                <img
                  src={supportMember.face_asset}
                  alt={assist.svt_name ?? "助战"}
                  className="h-6 w-6 rounded-md object-cover"
                />
              )}
              <ClassIcon className={assist.class_name ?? supportMember?.class_name} size="h-4 w-4" />
              <span className="max-w-[90px] truncate text-[11px] font-semibold text-amber-100">
                {assist.svt_name || supportMember?.name_cn || supportMember?.name}
              </span>
              {supportMember?.ce_asset && (
                <img
                  src={supportMember.ce_asset}
                  alt={assist.ce_name ?? "礼装"}
                  title={assist.ce_name ?? undefined}
                  className="ml-0.5 h-6 w-6 rounded-md object-cover ring-1 ring-slate-700"
                />
              )}
            </div>
          )}
        </div>

        {/* 4 Match Mode Pills */}
        <div className="mt-2.5 grid grid-cols-4 gap-1.5">
          {ASSIST_MODES.map((m) => {
            const active = assist.mode === m.value;
            return (
              <button
                key={m.value}
                type="button"
                onClick={() => onChangeAssist({ ...assist, mode: m.value })}
                className={`rounded-xl border px-2 py-1.5 text-center text-[11px] font-semibold transition ${
                  active
                    ? "border-sky-400/70 bg-sky-500/20 text-sky-100 shadow-sm shadow-sky-500/10"
                    : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                {m.label}
              </button>
            );
          })}
        </div>

        {/* Compact Skill Level Tiles */}
        {(assist.mode === "servant_only" || assist.mode === "servant_ce") && (
          <div className="mt-2.5 space-y-2 rounded-xl border border-slate-800 bg-slate-950/40 p-2.5 text-xs text-slate-300">
            <label className="flex cursor-pointer items-center gap-2 font-medium text-slate-100">
              <input
                type="checkbox"
                checked={assist.check_append_lvs ?? false}
                onChange={(e) =>
                  onChangeAssist({ ...assist, check_append_lvs: e.target.checked })
                }
              />
              助战被动确认满10
            </label>
            {assist.check_append_lvs && (
              <>
                <p className="text-[11px] text-slate-400">
                  {assist.append_lvs_override ? "自定义满10项" : "沿用剧本建议"} · 剧本{" "}
                  {assist.min_append_lvs.length ? assist.min_append_lvs.slice(0, 5).join("/") : "未提供"}
                </p>
                <AppendEditor
                  levels={assist.append_lvs_override ?? assist.min_append_lvs}
                  suggested={assist.min_append_lvs}
                  hint="助战筛选时自动切换被动视图核对被动 1~5 是否满 10 级，未满自动跳过；无法读取时停机提示。"
                  onEdit={(levels) => onChangeAssist({ ...assist, append_lvs_override: levels })}
                />
                {assist.append_lvs_override && (
                  <button
                    type="button"
                    className="text-[11px] text-sky-300 transition hover:text-sky-200"
                    onClick={() => onChangeAssist({ ...assist, append_lvs_override: null })}
                  >
                    恢复沿用剧本建议
                  </button>
                )}
              </>
            )}
          </div>
        )}
        {assist.mode !== "any" && assist.mode !== "ce_only" && (
          <div className="mt-2.5 grid grid-cols-3 gap-2">
            {[0, 1, 2].map((idx) => {
              const isUsed = assist.used_skill_indices.includes(idx);
              const lv = skillLvs[idx];
              return (
                <div
                  key={idx}
                  title="0 表示忽略该技能等级；剧本使用到的技能默认 10 级"
                  className={`flex items-center justify-between rounded-xl border px-2.5 py-1.5 text-xs ${
                    lv > 0
                      ? "border-sky-500/45 bg-sky-500/12"
                      : "border-slate-800/80 bg-slate-950/55"
                  }`}
                >
                  <div className="flex items-center gap-1">
                    <span className="font-mono font-bold text-slate-200">S{idx + 1}</span>
                    {isUsed && (
                      <span
                        className="h-1.5 w-1.5 rounded-full bg-sky-400"
                        title="剧本使用了该技能"
                      />
                    )}
                  </div>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={lv}
                    onChange={(e) => updateSkillLv(idx, Number(e.target.value) || 0)}
                    className="w-10 rounded-md border border-slate-700/80 bg-slate-950 px-1 py-0.5 text-right font-mono text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
                  />
                </div>
              );
            })}
          </div>
        )}

        {/* Grand + NP Level + Full CE + Friend Compact Visual Chips */}
        <div className="mt-2.5 flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => {
              const nextGrand = !assist.require_grand;
              onChangeAssist({
                ...assist,
                require_grand: nextGrand,
                check_bond_ce: nextGrand ? assist.check_bond_ce : false,
                require_bond_np50: nextGrand ? assist.require_bond_np50 : false,
                check_reward_ce: nextGrand ? assist.check_reward_ce : false,
              });
            }}
            className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1 text-[11px] font-semibold transition ${
              assist.require_grand
                ? "border-cyan-400/60 bg-cyan-500/20 text-cyan-100"
                : "border-slate-800 bg-slate-950/65 text-slate-400 hover:text-slate-200"
            }`}
            title="开启后仅选择带 Grand Servant 冠位标识的助战，并在编队界面复核冠位状态"
          >
            <Sparkles className="h-3.5 w-3.5" /> 仅限冠位
          </button>

          {assist.require_grand && (
            <button
              type="button"
              onClick={() =>
                onChangeAssist({
                  ...assist,
                  require_bond_np50: !assist.require_bond_np50,
                })
              }
              className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1 text-[11px] font-medium transition ${
                assist.require_bond_np50
                  ? "border-amber-400/55 bg-amber-500/20 text-amber-200"
                  : "border-slate-800 bg-slate-950/65 text-slate-400 hover:text-slate-200"
              }`}
              title="要求冠位助战的羁绊礼装已切换为初始 NP 50% 效果（橙色剑标）"
            >
              羁绊NP50%
            </button>
          )}

          {assist.mode !== "any" && assist.mode !== "ce_only" && (
            <div className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-950/65 px-2 py-1">
              <button
                type="button"
                onClick={() => onChangeAssist({ ...assist, check_td_lv: !assist.check_td_lv })}
                className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-semibold transition ${
                  assist.check_td_lv
                    ? "bg-amber-500/25 text-amber-200"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <NpSwordIcon className="h-3.5 w-3.5" /> 宝具
              </button>
              <div className="inline-flex gap-0.5">
                {[1, 2, 3, 4, 5].map((lv) => (
                  <button
                    key={lv}
                    type="button"
                    disabled={!assist.check_td_lv}
                    onClick={() => onChangeAssist({ ...assist, min_td_lv: lv })}
                    className={`h-5 w-5 rounded font-mono text-[10px] transition ${
                      assist.check_td_lv && assist.min_td_lv === lv
                        ? "bg-amber-400 font-bold text-slate-950"
                        : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 disabled:opacity-30"
                    }`}
                  >
                    {lv}
                  </button>
                ))}
              </div>
            </div>
          )}

          {assist.mode !== "any" && assist.mode !== "servant_only" && (
            <button
              type="button"
              onClick={() =>
                onChangeAssist({ ...assist, require_full_ce: !assist.require_full_ce })
              }
              className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1 text-[11px] font-medium transition ${
                assist.require_full_ce
                  ? "border-amber-400/50 bg-amber-500/20 text-amber-200"
                  : "border-slate-800 bg-slate-950/65 text-slate-400 hover:text-slate-200"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" /> 满破礼装
            </button>
          )}

          <button
            type="button"
            onClick={() => onChangeAssist({ ...assist, only_friend: !assist.only_friend })}
            className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1 text-[11px] font-medium transition ${
              assist.only_friend
                ? "border-sky-400/50 bg-sky-500/20 text-sky-200"
                : "border-slate-800 bg-slate-950/65 text-slate-400 hover:text-slate-200"
            }`}
          >
            <UserCheck className="h-3.5 w-3.5" /> 仅好友
          </button>
          <button
            type="button"
            aria-pressed={assist.check_full_class_board ?? false}
            disabled={server !== "JP" && !assist.check_full_class_board}
            title="仅支持日服 16:9 助战列表，需单独显示金色 +62。冠位分数不参与。"
            onClick={() =>
              onChangeAssist({ ...assist, check_full_class_board: !assist.check_full_class_board })
            }
            className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1 text-[11px] font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${
              assist.check_full_class_board
                ? "border-amber-400/50 bg-amber-500/20 text-amber-200"
                : "border-slate-800 bg-slate-950/65 text-slate-400 hover:text-slate-200"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" /> 检测普通满树
          </button>
        </div>
        {assist.check_full_class_board && (
          <p className="mt-1.5 text-[11px] text-amber-200">
            仅支持日服 16:9。请从助战列表开始，仅选择单独显示金色 +62 的助战。
          </p>
        )}

        {/* Independent 3-CE Toggles for Grand Support (order-independent across all 3 CE slots) */}
        {assist.require_grand &&
          (assist.ce_id != null || assist.bond_ce_id != null || assist.reward_ce_id != null) && (
            <div className="mt-2.5 rounded-xl border border-cyan-500/25 bg-cyan-950/20 p-2">
              <div className="flex items-center justify-between text-[10px] text-cyan-200/80">
                <span className="font-semibold">冠位助战三礼装独立校验</span>
                <span className="text-slate-400">3 槽位置可互换</span>
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {assist.ce_id != null && (
                  <button
                    type="button"
                    onClick={() => {
                      const nextVal = !(assist.check_ce ?? true);
                      const nextMode =
                        nextVal && assist.mode === "servant_only" ? "servant_ce" : assist.mode;
                      onChangeAssist({ ...assist, mode: nextMode, check_ce: nextVal });
                    }}
                    className={`inline-flex max-w-full items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                      (assist.check_ce ?? true) && assist.mode !== "servant_only"
                        ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                        : "border-slate-800 bg-slate-950/60 text-slate-500 hover:text-slate-300"
                    }`}
                    title={`常规礼装：${assist.ce_name || `#${assist.ce_id}`}（不限三槽位置）`}
                  >
                    <span className="shrink-0 text-[10px] opacity-75">礼装1</span>
                    <span className="max-w-[96px] truncate">
                      {assist.ce_name || `#${assist.ce_id}`}
                    </span>
                  </button>
                )}
                {assist.bond_ce_id != null && (
                  <button
                    type="button"
                    onClick={() =>
                      onChangeAssist({ ...assist, check_bond_ce: !assist.check_bond_ce })
                    }
                    className={`inline-flex max-w-full items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                      assist.check_bond_ce
                        ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                        : "border-slate-800 bg-slate-950/60 text-slate-500 hover:text-slate-300"
                    }`}
                    title={`羁绊礼装：${assist.bond_ce_name || `#${assist.bond_ce_id}`}（不限三槽位置）`}
                  >
                    <span className="shrink-0 text-[10px] opacity-75">羁绊</span>
                    <span className="max-w-[96px] truncate">
                      {assist.bond_ce_name || `#${assist.bond_ce_id}`}
                    </span>
                  </button>
                )}
                {assist.reward_ce_id != null && (
                  <button
                    type="button"
                    onClick={() =>
                      onChangeAssist({ ...assist, check_reward_ce: !assist.check_reward_ce })
                    }
                    className={`inline-flex max-w-full items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-medium transition ${
                      assist.check_reward_ce
                        ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-200"
                        : "border-slate-800 bg-slate-950/60 text-slate-500 hover:text-slate-300"
                    }`}
                    title={`奖励礼装：${assist.reward_ce_name || `#${assist.reward_ce_id}`}（不限三槽位置）`}
                  >
                    <span className="shrink-0 text-[10px] opacity-75">奖励</span>
                    <span className="max-w-[96px] truncate">
                      {assist.reward_ce_name || `#${assist.reward_ce_id}`}
                    </span>
                  </button>
                )}
              </div>
            </div>
          )}
      </section>

      {/* Team Verification Rules Card — Scannable Visual Rows */}
      <section className="rounded-2xl border border-slate-800/90 bg-slate-900/65 p-3.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">进本校验</h3>
          </div>
          <span
            className="text-[10px] text-slate-500"
            title="「自动」模式会根据剧本是否用到御主技能或助战行动来决定是否校验"
          >
            自动 = 按需校验
          </span>
        </div>

        <div className="mt-2.5 space-y-2">
          {/* Mystic Code */}
          <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-slate-950/55 px-2.5 py-2">
            <div className="flex min-w-0 items-center gap-2">
              {mysticCode?.figure_asset ? (
                <MysticCodePortrait
                  src={mysticCode.figure_asset}
                  alt="MC"
                  className="h-8 w-8 ring-1 ring-slate-700"
                />
              ) : (
                <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-slate-400">
                  <ImageIcon className="h-3.5 w-3.5" />
                </span>
              )}
              <div className="min-w-0">
                <div className="text-xs font-semibold text-slate-200">御主礼装</div>
                <span
                  className={`inline-flex items-center gap-1 text-[10px] ${
                    effectiveCheckMc ? "text-emerald-300" : "text-slate-500"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      effectiveCheckMc ? "bg-emerald-400" : "bg-slate-600"
                    }`}
                  />
                  {effectiveCheckMc ? "将校验" : "跳过"}
                </span>
              </div>
            </div>
            <div className="inline-flex shrink-0 rounded-lg border border-slate-800 bg-slate-900 p-0.5">
              {POLICY_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() =>
                    onChangeTeamCheck({ ...teamCheck, check_mystic_code: opt.value })
                  }
                  className={`rounded-md px-2 py-1 text-[11px] transition ${
                    teamCheck.check_mystic_code === opt.value
                      ? "bg-sky-500/25 font-semibold text-sky-100"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Support Servant */}
          <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-slate-950/55 px-2.5 py-2">
            <div className="flex min-w-0 items-center gap-2">
              {supportMember?.face_asset ? (
                <img
                  src={supportMember.face_asset}
                  alt="SUP"
                  className="h-7 w-7 shrink-0 rounded-lg object-cover ring-1 ring-amber-400/40"
                />
              ) : (
                <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-amber-400">
                  <Crown className="h-3.5 w-3.5" />
                </span>
              )}
              <div className="min-w-0">
                <div className="text-xs font-semibold text-slate-200">助战从者</div>
                <span
                  className={`inline-flex items-center gap-1 text-[10px] ${
                    effectiveCheckSupport ? "text-emerald-300" : "text-slate-500"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      effectiveCheckSupport ? "bg-emerald-400" : "bg-slate-600"
                    }`}
                  />
                  {effectiveCheckSupport ? "将校验" : "跳过"}
                </span>
              </div>
            </div>
            <div className="inline-flex shrink-0 rounded-lg border border-slate-800 bg-slate-900 p-0.5">
              {POLICY_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() =>
                    onChangeTeamCheck({ ...teamCheck, check_support_servant: opt.value })
                  }
                  className={`rounded-md px-2 py-1 text-[11px] transition ${
                    teamCheck.check_support_servant === opt.value
                      ? "bg-sky-500/25 font-semibold text-sky-100"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Own Servants */}
          <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800/80 bg-slate-950/55 px-2.5 py-2">
            <div className="flex min-w-0 items-center gap-2">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-800 text-sky-300">
                <Users className="h-3.5 w-3.5" />
              </span>
              <div className="min-w-0">
                <div className="text-xs font-semibold text-slate-200">己方编队</div>
                <span
                  className={`inline-flex items-center gap-1 text-[10px] ${
                    effectiveCheckOwn ? "text-emerald-300" : "text-slate-500"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      effectiveCheckOwn ? "bg-emerald-400" : "bg-slate-600"
                    }`}
                  />
                  {ownStatusLabel}
                </span>
              </div>
            </div>
            <div className="inline-flex shrink-0 rounded-lg border border-slate-800 bg-slate-900 p-0.5">
              {POLICY_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() =>
                    onChangeTeamCheck({ ...teamCheck, check_own_servants: opt.value })
                  }
                  className={`rounded-md px-2 py-1 text-[11px] transition ${
                    teamCheck.check_own_servants === opt.value
                      ? "bg-sky-500/25 font-semibold text-sky-100"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
