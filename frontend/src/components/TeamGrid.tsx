import { ClassBoardDetails } from "./ClassBoardDetails";
import { CommandCodesDetails } from "./CommandCodesDetails";
import { PassiveSkillsDetails } from "./PassiveSkillsDetails";
import { useRef } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Crown,
  Shield,
  ShieldCheck,
  ShieldOff,
  Sparkles,
  UserCheck,
} from "lucide-react";
import { ClassIcon, MysticCodePortrait } from "./GameIcons";
import type { CheckPolicy, MysticCodePlan, TeamMember } from "../types/api";

export type TeamCeCheckField = "check_ce" | "check_bond_ce" | "check_reward_ce";

interface TeamGridProps {
  team: TeamMember[];
  mysticCode: MysticCodePlan | null;
  checkOwnPolicy?: CheckPolicy;
  supportRequireGrand?: boolean;
  onAppendChange?: (slot: number, levels: number[]) => void;
  onToggleSupport: (slot: number | null) => void;
  onToggleCheckCe?: (slot: number, enabled: boolean, field?: TeamCeCheckField) => void;
}

export function TeamGrid({
  team,
  mysticCode,
  checkOwnPolicy = "auto",
  supportRequireGrand,
  onAppendChange,
  onToggleSupport,
  onToggleCheckCe,
}: TeamGridProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const slots = [0, 1, 2, 3, 4, 5].map((idx) => team.find((m) => m.slot === idx) ?? null);

  const scrollByCards = (dir: -1 | 1) => {
    scrollRef.current?.scrollBy({ left: dir * 260, behavior: "smooth" });
  };

  return (
    <div className="min-w-0 w-full space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Shield className="h-4 w-4 text-sky-400" />
          <h3 className="text-sm font-semibold tracking-wide text-slate-200">编队</h3>
          <div className="ml-0.5 inline-flex items-center gap-1">
            <button
              type="button"
              onClick={() => scrollByCards(-1)}
              className="flex h-6 w-6 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/80 text-slate-400 transition hover:border-slate-700 hover:text-slate-100"
              title="向左滑动查看前排"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => scrollByCards(1)}
              className="flex h-6 w-6 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/80 text-slate-400 transition hover:border-slate-700 hover:text-slate-100"
              title="向右滑动查看后排"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {mysticCode && (
          <div className="flex items-center gap-2.5 rounded-xl border border-amber-500/25 bg-amber-500/10 px-2.5 py-1">
            {mysticCode.figure_asset && (
              <MysticCodePortrait
                src={mysticCode.figure_asset}
                alt={mysticCode.name_cn ?? mysticCode.name ?? "御主礼装"}
                className="h-9 w-9 ring-1 ring-amber-400/40"
              />
            )}
            <div className="text-xs leading-tight">
              <div className="font-semibold text-amber-200">
                {mysticCode.name_cn || mysticCode.name || `MC #${mysticCode.mc_id}`}
              </div>
              <div className="text-[10px] text-amber-300/75">Lv.{mysticCode.level}</div>
            </div>
            <div className="ml-0.5 flex items-center gap-1">
              {mysticCode.skill_icons.map(
                (icon, i) =>
                  icon && (
                    <img
                      key={i}
                      src={icon}
                      alt={`MC S${i + 1}`}
                      className="h-6 w-6 rounded border border-slate-600/70 bg-slate-900"
                    />
                  ),
              )}
            </div>
          </div>
        )}
      </div>

      {/* Horizontal Scrollable Spacious Team Strip */}
      <div
        ref={scrollRef}
        className="flex w-full max-w-full gap-2.5 overflow-x-auto pb-1.5 [scrollbar-color:#334155_transparent] [scrollbar-width:thin]"
      >
        {slots.map((member, idx) => {
          if (!member) {
            return (
              <div
                key={idx}
                className="flex min-h-[150px] w-[132px] shrink-0 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800/80 bg-slate-900/25 p-2.5 text-xs text-slate-600"
              >
                <span className="font-mono text-xs">{idx < 3 ? `前排 ${idx + 1}` : `后排 ${idx + 1}`}</span>
                <span className="mt-1 text-[11px]">空位</span>
              </div>
            );
          }

          const displayName = member.name_cn || member.name || `#${member.svt_id}`;
          const ceName = member.ce_name_cn || member.ce_name;
          const bondCeName = member.bond_ce_name_cn || member.bond_ce_name;
          const rewardCeName = member.reward_ce_name_cn || member.reward_ce_name;
          const isEffectiveGrand = member.is_support
            ? (supportRequireGrand ?? member.is_grand)
            : member.is_grand;

          return (
            <div
              key={idx}
              className={`group relative flex w-[228px] shrink-0 flex-col justify-between rounded-2xl border p-3 transition-all ${
                member.is_support
                  ? "border-amber-400/60 bg-gradient-to-b from-amber-500/15 to-slate-900/90 shadow-lg shadow-amber-500/10"
                  : isEffectiveGrand
                    ? "border-cyan-400/55 bg-gradient-to-b from-cyan-500/12 to-slate-900/90 shadow-lg shadow-cyan-500/10"
                    : "border-slate-800/90 bg-slate-900/70 hover:border-sky-500/40"
              }`}
            >
              {/* Top Row: Slot badge + Grand badge + Support toggle */}
              <div className="flex items-center justify-between gap-1.5">
                <div className="flex items-center gap-1.5">
                  <span className="rounded-md bg-slate-800/90 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-300">
                    {idx < 3 ? `前排 ${idx + 1}` : `后排 ${idx + 1}`}
                  </span>
                  {isEffectiveGrand && (
                    <span
                      className="inline-flex items-center gap-0.5 rounded-md border border-cyan-400/50 bg-cyan-500/20 px-1.5 py-0.5 text-[10px] font-bold text-cyan-200"
                      title={
                        member.is_support
                          ? "冠位助战（Grand Servant）：助战筛选与进本前将校验冠位状态"
                          : "冠位从者（Grand Servant）：进本前将校验冠位状态"
                      }
                    >
                      <Sparkles className="h-2.5 w-2.5" /> 冠位
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => onToggleSupport(member.is_support ? null : member.slot)}
                  className={`flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    member.is_support
                      ? "bg-amber-400/25 text-amber-200 ring-1 ring-amber-400/50"
                      : "bg-slate-800/70 text-slate-400 opacity-80 hover:bg-sky-500/20 hover:text-sky-200 group-hover:opacity-100"
                  }`}
                  title={member.is_support ? "取消助战标记" : "将该槽位设为助战"}
                >
                  {member.is_support ? (
                    <>
                      <Crown className="h-3 w-3" /> 助战
                    </>
                  ) : (
                    <>
                      <UserCheck className="h-3 w-3" /> 设助战
                    </>
                  )}
                </button>
              </div>

              {/* Portrait + Gold Class Emblem + Spacious Stats */}
              <div className="mt-3 flex items-center gap-3">
                <div className="relative shrink-0">
                  {member.face_asset ? (
                    <img
                      src={member.face_asset}
                      alt={displayName}
                      className="h-14 w-14 rounded-xl object-cover ring-1 ring-slate-700"
                    />
                  ) : (
                    <div className="flex h-14 w-14 items-center justify-center rounded-xl bg-slate-800 text-xs text-slate-500">
                      SVT
                    </div>
                  )}
                  {member.class_name && (
                    <div className="absolute -bottom-1 -right-1 rounded-full bg-slate-950/90 p-0.5 ring-1 ring-slate-700/80">
                      <ClassIcon className={member.class_name} size="h-4.5 w-4.5" />
                    </div>
                  )}
                </div>

                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-bold text-slate-100" title={displayName}>
                    {displayName}
                  </div>
                  <div className="mt-1.5 flex items-center gap-1.5 whitespace-nowrap font-mono text-[11px]">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-200">
                      Lv.{member.lv}
                    </span>
                    <span className="rounded bg-amber-500/20 px-1.5 py-0.5 font-semibold text-amber-200">
                      宝{member.td_lv}
                    </span>
                  </div>
                  <div className="mt-1.5 whitespace-nowrap font-mono text-[11px] text-slate-400">
                    {member.skill_lvs.join(" / ")}
                  </div>
                </div>
              </div>

              <PassiveSkillsDetails member={member} skipped={checkOwnPolicy === "never"} onChange={onAppendChange} />
              {/* Craft Essence Bar */}
              <div className="mt-3 flex items-center gap-1.5 rounded-xl border border-slate-800/90 bg-slate-950/65 px-2.5 py-1.5">
                {member.ce_asset ? (
                  <img
                    src={member.ce_asset}
                    alt={ceName ?? "礼装"}
                    className="h-7 w-7 shrink-0 rounded-md object-cover"
                  />
                ) : (
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-slate-800/80 text-[10px] text-slate-500">
                    —
                  </div>
                )}
                <div className="min-w-0 flex-1">
                  <div className="truncate text-xs text-slate-200" title={ceName ?? "无礼装"}>
                    {ceName || (member.ce_id ? `#${member.ce_id}` : "无礼装")}
                  </div>
                </div>
                {member.ce_id && member.ce_limit_break && (
                  <span
                    className="inline-flex shrink-0 items-center gap-0.5 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300"
                    title="满破礼装"
                  >
                    <Sparkles className="h-3 w-3" /> 满
                  </span>
                )}
                {!member.is_support &&
                  (() => {
                    const hasCe = member.ce_id != null;
                    const checkCe = member.check_ce ?? true;
                    const ownCheckSkipped = checkOwnPolicy === "never";

                    if (!hasCe) {
                      return (
                        <button
                          type="button"
                          disabled
                          className="inline-flex shrink-0 cursor-not-allowed items-center gap-0.5 rounded-md border border-slate-800/80 bg-slate-900/50 px-1.5 py-0.5 text-[10px] font-medium text-slate-500"
                          title="剧本未指定礼装，进本时视为不限礼装，不会拦截"
                        >
                          <ShieldOff className="h-3 w-3" /> 不限
                        </button>
                      );
                    }

                    return (
                      <button
                        type="button"
                        aria-pressed={checkCe}
                        onClick={() => onToggleCheckCe?.(member.slot, !checkCe)}
                        className={`inline-flex shrink-0 items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
                          checkCe
                            ? ownCheckSkipped
                              ? "border-slate-700/80 bg-slate-800/70 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                              : "border-emerald-400/45 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25"
                            : "border-slate-800 bg-slate-900/80 text-slate-500 hover:border-slate-700 hover:text-slate-300"
                        }`}
                        title={
                          checkCe
                            ? ownCheckSkipped
                              ? "该礼装进本校验已开启，但「进本校验 → 己方编队」当前设为跳过（点击关闭）"
                              : "进本前校验该角色礼装是否匹配（点击关闭）"
                            : "已关闭：进本前不校验该角色礼装（点击开启）"
                        }
                      >
                        {checkCe ? (
                          <>
                            <ShieldCheck className="h-3 w-3" /> 校验
                          </>
                        ) : (
                          <>
                            <ShieldOff className="h-3 w-3" /> 跳过
                          </>
                        )}
                      </button>
                    );
                  })()}
              </div>

              {/* Grand Extra CE Slots (Bond CE / NP50% & Reward CE) with independent check toggles */}
              {isEffectiveGrand &&
                (member.bond_ce_id || member.grand_bond_np50 || member.reward_ce_id) && (
                  <div className="mt-1.5 space-y-1">
                    {(member.bond_ce_id || member.grand_bond_np50) && (
                      <div className="flex items-center gap-1.5 rounded-lg border border-cyan-500/25 bg-cyan-950/30 px-2 py-1 text-[11px]">
                        {member.bond_ce_asset ? (
                          <img
                            src={member.bond_ce_asset}
                            alt={bondCeName ?? "羁绊礼装"}
                            className="h-5 w-5 shrink-0 rounded object-cover"
                          />
                        ) : (
                          <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded bg-cyan-900/60 text-[9px] text-cyan-200">
                            绊
                          </span>
                        )}
                        <span className="min-w-0 flex-1 truncate text-slate-300" title={bondCeName ?? "羁绊礼装"}>
                          {bondCeName || "羁绊礼装"}
                        </span>
                        {member.grand_bond_np50 && (
                          <span
                            className="shrink-0 rounded bg-amber-500/25 px-1 py-0.5 font-mono text-[9px] font-bold text-amber-200"
                            title="冠位羁绊礼装已切换为初始 NP 50% 充能"
                          >
                            NP50%
                          </span>
                        )}
                        {!member.is_support && member.bond_ce_id != null && (() => {
                          const enabled = member.check_bond_ce ?? true;
                          const ownCheckSkipped = checkOwnPolicy === "never";
                          return (
                            <button
                              type="button"
                              aria-pressed={enabled}
                              onClick={() => onToggleCheckCe?.(member.slot, !enabled, "check_bond_ce")}
                              className={`inline-flex shrink-0 items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
                                enabled
                                  ? ownCheckSkipped
                                    ? "border-slate-700/80 bg-slate-800/70 text-slate-400 hover:text-slate-200"
                                    : "border-emerald-400/45 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25"
                                  : "border-slate-800 bg-slate-900/80 text-slate-500 hover:text-slate-300"
                              }`}
                              title="独立控制是否校验该冠位从者的羁绊礼装（不限三槽位置）"
                            >
                              {enabled ? (
                                <>
                                  <ShieldCheck className="h-3 w-3" /> 校验
                                </>
                              ) : (
                                <>
                                  <ShieldOff className="h-3 w-3" /> 跳过
                                </>
                              )}
                            </button>
                          );
                        })()}
                      </div>
                    )}
                    {member.reward_ce_id && (
                      <div className="flex items-center gap-1.5 rounded-lg border border-slate-800/80 bg-slate-950/50 px-2 py-1 text-[11px]">
                        {member.reward_ce_asset ? (
                          <img
                            src={member.reward_ce_asset}
                            alt={rewardCeName ?? "奖励礼装"}
                            className="h-5 w-5 shrink-0 rounded object-cover"
                          />
                        ) : (
                          <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded bg-slate-800 text-[9px] text-slate-400">
                            奖
                          </span>
                        )}
                        <span className="min-w-0 flex-1 truncate text-slate-300" title={rewardCeName ?? "奖励礼装"}>
                          {rewardCeName || `#${member.reward_ce_id}`}
                        </span>
                        {member.reward_ce_limit_break && (
                          <span className="shrink-0 rounded bg-amber-500/20 px-1 py-0.5 text-[9px] font-semibold text-amber-300">
                            满
                          </span>
                        )}
                        {!member.is_support && (() => {
                          const enabled = member.check_reward_ce ?? true;
                          const ownCheckSkipped = checkOwnPolicy === "never";
                          return (
                            <button
                              type="button"
                              aria-pressed={enabled}
                              onClick={() => onToggleCheckCe?.(member.slot, !enabled, "check_reward_ce")}
                              className={`inline-flex shrink-0 items-center gap-0.5 rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition ${
                                enabled
                                  ? ownCheckSkipped
                                    ? "border-slate-700/80 bg-slate-800/70 text-slate-400 hover:text-slate-200"
                                    : "border-emerald-400/45 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25"
                                  : "border-slate-800 bg-slate-900/80 text-slate-500 hover:text-slate-300"
                              }`}
                              title="独立控制是否校验该冠位从者的奖励礼装（不限三槽位置）"
                            >
                              {enabled ? (
                                <>
                                  <ShieldCheck className="h-3 w-3" /> 校验
                                </>
                              ) : (
                                <>
                                  <ShieldOff className="h-3 w-3" /> 跳过
                                </>
                              )}
                            </button>
                          );
                        })()}
                      </div>
                    )}
                  </div>
                )}
              <div className="mt-2 flex flex-col">
                <ClassBoardDetails member={member} />
                <CommandCodesDetails ids={member.command_code_ids} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
