import { useEffect, useState } from "react";
import {
  BookOpen,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Compass,
  Link2,
  Play,
  PlugZap,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";

interface TutorialModalProps {
  open: boolean;
  onClose: () => void;
  onStartTour?: () => void;
}

interface TutorialStep {
  id: string;
  shortTitle: string;
  title: string;
  subtitle: string;
  icon: typeof PlugZap;
  accent: string;
  items: { label: string; desc: string }[];
  tip: string;
}

const TUTORIAL_STEPS: TutorialStep[] = [
  {
    id: "connect",
    shortTitle: "连接设备",
    title: "1. 连接模拟器与游戏区服",
    subtitle: "支持雷电 / MuMu 等主流安卓模拟器（推荐 16:9 分辨率）",
    icon: PlugZap,
    accent: "from-sky-500/20 to-cyan-500/10 border-sky-400/35 text-sky-300",
    items: [
      {
        label: "开启 ADB 调试",
        desc: "在模拟器设置中打开 ADB 调试；程序已内置 adb 与 DroidCast 高速截屏，无需额外环境。",
      },
      {
        label: "一键连接",
        desc: "在主控台顶部填入设备地址后点击「连接」即可接入；也可先点「调试」自动扫描本机已启动的模拟器。",
      },
      {
        label: "切换日服 / 国服",
        desc: "在顶部选择对应区服（JP / CN），程序会自动匹配对应语言的界面模板与离线文字识别模型。",
      },
    ],
    tip: "小贴士：顶部绿点亮起即表示连接成功，右侧「实时画面」可随时确认当前识别状态。",
  },
  {
    id: "import",
    shortTitle: "导入剧本",
    title: "2. 粘贴 Chaldea 链接导入打法",
    subtitle: "告别手动录入技能轴，直接复原战斗模拟操作",
    icon: Link2,
    accent: "from-indigo-500/20 to-violet-500/10 border-indigo-400/35 text-indigo-300",
    items: [
      {
        label: "复制分享链接",
        desc: "在 Chaldea Laplace 模拟器排好队伍与 3T 操作后，点击分享并复制完整链接。",
      },
      {
        label: "按需同步图源",
        desc: "粘贴到顶部输入框点「导入」，程序会自动从 Atlas Academy 拉取本队所需头像与礼装并缓存本地。",
      },
      {
        label: "指定助战位",
        desc: "在编队条点击任意从者右上角「设助战」，即可切换该位置为助战从者（支持全再临阶段识别）。",
      },
    ],
    tip: "小贴士：已导入的剧本会自动保存在本地下拉菜单中，下次打开可直接切换，如需微调可进入「剧本精调」。",
  },
  {
    id: "filter",
    shortTitle: "助战与校验",
    title: "3. 配置助战筛选与进本校验",
    subtitle: "图像初筛 + 本地离线 OCR 双重确认，防误选更安心",
    icon: ShieldCheck,
    accent: "from-amber-500/20 to-orange-500/10 border-amber-400/35 text-amber-300",
    items: [
      {
        label: "智能助战筛选",
        desc: "支持「从者+礼装 / 仅从者 / 仅礼装 / 不限」、满破礼装、宝具数与仅好友；剧本用到的技能默认要求 10 级，并会自动切到对应职阶栏。",
      },
      {
        label: "按需进本校验",
        desc: "「自动」模式下若剧本未用到御主技能或助战则自动跳过校验；切为「必检」将在出击前强制核对御主礼装与助战。",
      },
      {
        label: "补刀 / 缺卡策略",
        desc: "未发到指定暴击/指令卡时，可选「伤害最大化」自动红首/暴击兜底，或「停机弹窗」停留选卡页人工处理。",
      },
    ],
    tip: "小贴士：修改助战筛选或编队后，记得点击剧本标题栏右侧的「保存」按钮持久化改动。",
  },
  {
    id: "run",
    shortTitle: "启动刷本",
    title: "4. 一键开刷与异常停机保护",
    subtitle: "实时追踪周回步进进度，遇异常自动暂停绝不盲点",
    icon: Play,
    accent: "from-emerald-500/20 to-teal-500/10 border-emerald-400/35 text-emerald-300",
    items: [
      {
        label: "设置次数与苹果",
        desc: "在右侧面板设定目标刷本次数，点击金/银/蓝/铜苹果图标即可按点击顺序设置体力回复优先级。",
      },
      {
        label: "直接点击开始刷本",
        desc: "游戏停在「助战选择」「编队确认」或「战斗界面」均可直接启动，回合轴上方会实时显示当前步进与剩余次数。",
      },
      {
        label: "多重安全拦截",
        desc: "检测到「データ更新 / 数据更新」、御主礼装或助战不符、满羁绊（开启时）均会自动停止并弹窗提示。",
      },
    ],
    tip: "小贴士：随时点击主界面右上角的「?」按钮可再次打开本使用指南。",
  },
];

export function TutorialModal({ open, onClose, onStartTour }: TutorialModalProps) {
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
        setStepIdx((prev) => Math.min(TUTORIAL_STEPS.length - 1, prev + 1));
      } else if (e.key === "ArrowLeft") {
        setStepIdx((prev) => Math.max(0, prev - 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const step = TUTORIAL_STEPS[stepIdx];
  const StepIcon = step.icon;
  const isFirst = stepIdx === 0;
  const isLast = stepIdx === TUTORIAL_STEPS.length - 1;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-900 shadow-2xl shadow-black/60"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-slate-800/90 bg-slate-950/60 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-indigo-600 shadow-md shadow-sky-500/25">
              <BookOpen className="h-4 w-4 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-bold text-white">LaplacePilot 使用帮助</h2>
                <span className="rounded-full border border-sky-400/35 bg-sky-500/15 px-2 py-0.5 text-[10px] font-semibold text-sky-300">
                  快速手册
                </span>
              </div>
              <p className="text-[11px] text-slate-400">4 步完成从模拟器连接到全自动 3T 刷本</p>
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
        <div className="grid grid-cols-4 gap-1.5 border-b border-slate-800/80 bg-slate-950/30 px-5 py-2.5">
          {TUTORIAL_STEPS.map((s, idx) => {
            const active = idx === stepIdx;
            const visited = idx < stepIdx;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => setStepIdx(idx)}
                className={`flex items-center justify-center gap-1.5 rounded-xl border px-2 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "border-sky-400/50 bg-sky-500/20 text-sky-100"
                    : visited
                      ? "border-emerald-500/25 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/15"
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
        <div className="space-y-4 px-5 py-4">
          <div className={`flex items-center gap-3.5 rounded-xl border bg-gradient-to-r p-3.5 ${step.accent}`}>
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

          <div className="rounded-xl border border-sky-500/20 bg-sky-500/10 px-3.5 py-2 text-[11px] leading-relaxed text-sky-200">
            {step.tip}
          </div>
        </div>

        {/* Footer Controls */}
        <div className="flex items-center justify-between border-t border-slate-800/90 bg-slate-950/60 px-5 py-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={onClose}
              className="text-xs text-slate-400 transition hover:text-slate-200"
            >
              关闭
            </button>
            {onStartTour && (
              <button
                type="button"
                onClick={onStartTour}
                className="inline-flex items-center gap-1 rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-xs font-medium text-sky-300 transition hover:bg-sky-500/20 hover:text-sky-100"
              >
                <Compass className="h-3.5 w-3.5" />
                重新体验点击引导
              </button>
            )}
          </div>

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
                className="inline-flex items-center gap-1 rounded-xl bg-sky-600 px-4 py-1.5 text-xs font-semibold text-white shadow-md shadow-sky-500/25 transition hover:bg-sky-500"
              >
                <Sparkles className="h-3.5 w-3.5" />
                我知道了
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setStepIdx((prev) => Math.min(TUTORIAL_STEPS.length - 1, prev + 1))}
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
