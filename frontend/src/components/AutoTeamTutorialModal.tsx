import { useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Crown,
  Heart,
  ShieldCheck,
  Sparkles,
  Wand2,
  X,
} from "lucide-react";

export interface AutoTeamTutorialModalProps {
  open: boolean;
  isFirstVisit?: boolean;
  onClose: () => void;
}

interface AutoTeamTutorialStep {
  id: string;
  shortTitle: string;
  title: string;
  subtitle: string;
  icon: typeof Wand2;
  accent: string;
  items: { label: string; desc: string }[];
  tip: string;
}

const AUTO_TEAM_TUTORIAL_STEPS: AutoTeamTutorialStep[] = [
  {
    id: "prepare",
    shortTitle: "前置准备",
    title: "1. 进入副本编队确认页并摆好助战栏",
    subtitle: "避免误覆盖常用队伍，确保助战栏位置与剧本一致",
    icon: Crown,
    accent: "from-sky-500/20 to-cyan-500/10 border-sky-400/35 text-sky-300",
    items: [
      {
        label: "停在副本编队确认页",
        desc: "自动配队仅在进入副本后的「编队确认页」使用。请先选好助战进入编队页，并左右切换到希望被覆盖的队伍编号。",
      },
      {
        label: "「保留助战」时的助战栏",
        desc: "请先在游戏编队页将助战栏（SUPPORT）放到剧本指定的助战槽位，脚本会保留该槽位，仅自动替换其余自出槽位。",
      },
      {
        label: "「取消助战（改为自出）」时的助战栏",
        desc: "请把游戏强制保留的助战栏移到剧本空位（如 6 号位），脚本会自动解除本剧本助战标记并按自出槽位配置。",
      },
    ],
    tip: "安全保护：若当前不在编队确认页、助战栏位置不符或发生冲突，脚本会直接弹窗告知并安全停机，绝不盲目覆盖。",
  },
  {
    id: "bond",
    shortTitle: "羁绊与礼装",
    title: "2. 固定礼装同步与最优羁绊礼装求解",
    subtitle: "免手动维护 Box，实时扫描已有礼装并按 COST 求最大羁绊收益",
    icon: Heart,
    accent: "from-rose-500/20 to-amber-500/10 border-rose-400/35 text-rose-300",
    items: [
      {
        label: "同步固定礼装与御主礼装",
        desc: "可按需开启「审查并同步固定礼装」与「同步御主礼装」，并支持遵循上方编队中单个角色的礼装开关与满破要求。",
      },
      {
        label: "自动筛选最优羁绊礼装",
        desc: "开启后点选要替换羁绊礼装的槽位（冠位从者默认点选 0 COST 奖励槽，也可叠加勾选「通常」槽双羁绊），并可标记「满绊」与「ATK 优先」。",
      },
      {
        label: "实时扫 Box + OCR 读取 COST",
        desc: "执行时会自动在游戏礼装筛选器勾选 5★（可选含 4★）+ 絆アップ 识别已有礼装，结合当前队伍 TOTAL COST 动态计算最优配装。",
      },
    ],
    tip: "小贴士：在理论最优预览中点击任意礼装右侧的「×」，可将其加入排除保护列表，避免占用已挂好友的礼装。",
  },
  {
    id: "execute",
    shortTitle: "执行与开刷",
    title: "3. 选择配队完成后动作并一键启动",
    subtitle: "配队全程终态复核，支持确认后手动开刷或直接进本",
    icon: ShieldCheck,
    accent: "from-emerald-500/20 to-teal-500/10 border-emerald-400/35 text-emerald-300",
    items: [
      {
        label: "停机弹窗告知（推荐初次使用）",
        desc: "配队完成并通过终态复核后停在编队确认页并弹窗通知，确认无误后可在弹窗内一键点「立即开始刷本」。",
      },
      {
        label: "直接进入战斗",
        desc: "确认流程熟悉后可切换此模式：终态复核通过后将按主控台的刷本次数与苹果策略自动点击出击开始周回。",
      },
      {
        label: "实时画面与日志监控",
        desc: "右侧实时画面与事件日志会同步展示当前配队步骤与识别状态；若缺角色、缺满破礼装或识别异常均会自动停机提醒。",
      },
    ],
    tip: "小贴士：今后随时可点击页面右上角的「使用教程」按钮再次查看本说明。",
  },
];

export function AutoTeamTutorialModal({
  open,
  isFirstVisit = false,
  onClose,
}: AutoTeamTutorialModalProps) {
  const [stepIdx, setStepIdx] = useState(0);

  useEffect(() => {
    if (open) {
      setStepIdx(0);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowRight") {
        setStepIdx((prev) => Math.min(AUTO_TEAM_TUTORIAL_STEPS.length - 1, prev + 1));
      } else if (e.key === "ArrowLeft") {
        setStepIdx((prev) => Math.max(0, prev - 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const step = AUTO_TEAM_TUTORIAL_STEPS[stepIdx];
  const StepIcon = step.icon;
  const isFirst = stepIdx === 0;
  const isLast = stepIdx === AUTO_TEAM_TUTORIAL_STEPS.length - 1;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-sky-500/45 bg-slate-900 shadow-2xl shadow-black/70"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-slate-800/90 bg-slate-950/65 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500/25 to-cyan-500/20 text-sky-300 ring-1 ring-sky-400/40">
              <Wand2 className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-bold text-white">自动配队使用教程</h2>
                <span className="rounded-full border border-sky-400/35 bg-sky-500/15 px-2 py-0.5 text-[10px] font-semibold text-sky-300">
                  {isFirstVisit ? "首次使用指引" : "功能须知"}
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                3 步掌握自动配队与最优羁绊礼装，安全省心不误覆盖队伍
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭教程"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Step Navigation Pills */}
        <div className="grid grid-cols-3 gap-1.5 border-b border-slate-800/80 bg-slate-950/35 px-5 py-2.5">
          {AUTO_TEAM_TUTORIAL_STEPS.map((s, idx) => {
            const active = idx === stepIdx;
            const visited = idx < stepIdx;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => setStepIdx(idx)}
                className={`flex items-center justify-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "border-sky-400/55 bg-sky-500/20 text-sky-100"
                    : visited
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/15"
                      : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                <span
                  className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-[10px] font-bold ${
                    active
                      ? "bg-sky-400 text-slate-950"
                      : visited
                        ? "bg-emerald-500/30 text-emerald-200"
                        : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {idx + 1}
                </span>
                <span className="truncate">{s.shortTitle}</span>
              </button>
            );
          })}
        </div>

        {/* Active Step Content */}
        <div className="space-y-3.5 px-5 py-4">
          <div
            className={`flex items-center gap-3.5 rounded-xl border bg-gradient-to-r p-3.5 ${step.accent}`}
          >
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-950/60 ring-1 ring-white/10">
              <StepIcon className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <h3 className="text-sm font-bold text-white">{step.title}</h3>
              <p className="mt-0.5 text-xs text-slate-300/90">{step.subtitle}</p>
            </div>
          </div>

          <div className="space-y-2.5">
            {step.items.map((item) => (
              <div
                key={item.label}
                className="flex items-start gap-2.5 rounded-xl border border-slate-800/80 bg-slate-950/55 px-3.5 py-2.5"
              >
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
                <div className="min-w-0 text-xs leading-relaxed">
                  <span className="font-semibold text-slate-100">{item.label}：</span>
                  <span className="text-slate-300">{item.desc}</span>
                </div>
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-sky-500/25 bg-sky-500/10 px-3.5 py-2 text-[11px] leading-relaxed text-sky-200">
            {step.tip}
          </div>
        </div>

        {/* Footer Controls */}
        <div className="flex items-center justify-between border-t border-slate-800/90 bg-slate-950/65 px-5 py-3">
          <button
            type="button"
            onClick={onClose}
            className="text-xs text-slate-400 transition hover:text-slate-200"
          >
            {isFirstVisit ? "跳过教程" : "关闭"}
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isFirst}
              onClick={() => setStepIdx((prev) => Math.max(0, prev - 1))}
              className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-800/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-35"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              上一步
            </button>
            {isLast ? (
              <button
                type="button"
                onClick={onClose}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-500 px-4 py-1.5 text-xs font-bold text-slate-950 shadow-md shadow-sky-500/25 transition hover:brightness-110"
              >
                <Sparkles className="h-3.5 w-3.5" />
                我知道了，进入自动配队
              </button>
            ) : (
              <button
                type="button"
                onClick={() =>
                  setStepIdx((prev) => Math.min(AUTO_TEAM_TUTORIAL_STEPS.length - 1, prev + 1))
                }
                className="inline-flex items-center gap-1 rounded-xl bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white shadow-md shadow-sky-500/25 transition hover:bg-sky-500"
              >
                下一步
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
