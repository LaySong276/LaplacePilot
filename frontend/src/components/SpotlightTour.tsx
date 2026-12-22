import { useCallback, useEffect, useLayoutEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  MousePointerClick,
  X,
} from "lucide-react";

export interface TourStepDef {
  selector: string;
  title: string;
  description: string;
  placement?: "bottom" | "top" | "left" | "right";
}

const TOUR_STEPS: TourStepDef[] = [
  {
    selector: '[data-tour="tour-adb"]',
    title: "1. 连接模拟器与区服",
    description:
      "先点「扫描」自动扫描本机模拟器，或手动填入设备地址后点击「连接」，并在右侧选择日服 JP 或国服 CN。",
    placement: "bottom",
  },
  {
    selector: '[data-tour="tour-import"]',
    title: "2. 一键导入 Chaldea 剧本",
    description:
      "粘贴 Chaldea 战斗模拟分享链接并点「导入」，程序会自动按需拉取本队从者与礼装图源；已存剧本可在左侧随时切换。",
    placement: "bottom",
  },
  {
    selector: '[data-tour="tour-workspace"]',
    title: "3. 编队、助战与进本校验",
    description:
      "导入剧本后，可在此指定助战位、调整助战筛选（内置图像+离线 OCR 双重防误选）以及御主/助战进本校验规则。",
    placement: "right",
  },
  {
    selector: '[data-tour="tour-launch"]',
    title: "4. 刷本设置与一键启动",
    description:
      "设定刷本次数、点击苹果图标排序体力回复、选择补刀/缺卡策略，游戏停在助战/编队/战斗界面均可点击「开始刷本」。",
    placement: "left",
  },
  {
    selector: '[data-tour="tour-help"]',
    title: "5. 随时呼出使用帮助",
    description:
      "以后随时可以点击右上角这个「?」按钮查看完整使用手册，或再次体验本点击引导。",
    placement: "bottom",
  },
];

interface SpotlightTourProps {
  open: boolean;
  onFinish: () => void;
}

interface BoxRect {
  top: number;
  left: number;
  width: number;
  height: number;
}

const PAD = 8;
const CARD_W = 340;
const CARD_EST_H = 195;

export function SpotlightTour({ open, onFinish }: SpotlightTourProps) {
  const [stepIdx, setStepIdx] = useState(0);
  const [rect, setRect] = useState<BoxRect | null>(null);
  const [viewport, setViewport] = useState({ w: window.innerWidth, h: window.innerHeight });

  useEffect(() => {
    if (open) {
      setStepIdx(0);
    }
  }, [open]);

  const measureTarget = useCallback(() => {
    if (!open) return;
    const step = TOUR_STEPS[stepIdx];
    const el = step ? document.querySelector<HTMLElement>(step.selector) : null;
    setViewport({ w: window.innerWidth, h: window.innerHeight });
    if (!el) {
      setRect(null);
      return;
    }
    const r = el.getBoundingClientRect();
    setRect({
      top: Math.max(4, r.top - PAD),
      left: Math.max(4, r.left - PAD),
      width: Math.min(window.innerWidth - 8, r.width + PAD * 2),
      height: Math.min(window.innerHeight - 8, r.height + PAD * 2),
    });
  }, [open, stepIdx]);

  useLayoutEffect(() => {
    if (!open) return;
    const step = TOUR_STEPS[stepIdx];
    const el = step ? document.querySelector<HTMLElement>(step.selector) : null;
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
    }
    measureTarget();
    const t1 = window.setTimeout(measureTarget, 120);
    const t2 = window.setTimeout(measureTarget, 320);
    window.addEventListener("resize", measureTarget);
    window.addEventListener("scroll", measureTarget, true);
    return () => {
      window.clearTimeout(t1);
      window.clearTimeout(t2);
      window.removeEventListener("resize", measureTarget);
      window.removeEventListener("scroll", measureTarget, true);
    };
  }, [open, stepIdx, measureTarget]);

  const handleNext = useCallback(() => {
    if (stepIdx >= TOUR_STEPS.length - 1) {
      onFinish();
    } else {
      setStepIdx((prev) => prev + 1);
    }
  }, [stepIdx, onFinish]);

  const handlePrev = useCallback(() => {
    setStepIdx((prev) => Math.max(0, prev - 1));
  }, []);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onFinish();
      } else if (e.key === "ArrowRight" || e.key === "Enter") {
        e.preventDefault();
        handleNext();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        handlePrev();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onFinish, handleNext, handlePrev]);

  if (!open) return null;

  const step = TOUR_STEPS[stepIdx];
  const isFirst = stepIdx === 0;
  const isLast = stepIdx === TOUR_STEPS.length - 1;

  // Compute non-clipping popover coordinates around the highlighted target
  const computeCardStyle = (): React.CSSProperties => {
    const margin = 16;
    if (!rect) {
      return {
        top: Math.max(margin, (viewport.h - CARD_EST_H) / 2),
        left: Math.max(margin, (viewport.w - CARD_W) / 2),
        width: CARD_W,
      };
    }

    const gap = 14;
    const pref = step.placement ?? "bottom";
    let top = rect.top + rect.height + gap;
    let left = rect.left;

    if (pref === "left" && rect.left - gap - CARD_W >= margin) {
      left = rect.left - gap - CARD_W;
      top = rect.top + Math.min(48, Math.max(0, (rect.height - CARD_EST_H) / 4));
    } else if (pref === "right" && rect.left + rect.width + gap + CARD_W <= viewport.w - margin) {
      left = rect.left + rect.width + gap;
      top = rect.top + Math.min(48, Math.max(0, (rect.height - CARD_EST_H) / 4));
    } else if (pref === "top" && rect.top - gap - CARD_EST_H >= margin) {
      top = rect.top - gap - CARD_EST_H;
      left = rect.left;
    } else {
      // Prefer below if space fits, otherwise above, otherwise centered inside safe area
      if (rect.top + rect.height + gap + CARD_EST_H <= viewport.h - margin) {
        top = rect.top + rect.height + gap;
      } else if (rect.top - gap - CARD_EST_H >= margin) {
        top = rect.top - gap - CARD_EST_H;
      } else if (rect.left - gap - CARD_W >= margin) {
        left = rect.left - gap - CARD_W;
        top = Math.max(margin, rect.top);
      } else {
        top = Math.max(margin, viewport.h - CARD_EST_H - margin);
      }
    }

    // Clamp horizontally & vertically inside viewport
    left = Math.min(Math.max(margin, left), viewport.w - CARD_W - margin);
    top = Math.min(Math.max(margin, top), viewport.h - CARD_EST_H - margin);

    return { top, left, width: CARD_W };
  };

  const computeBadgeClass = (): string => {
    if (!rect) return "-top-3 right-2.5";
    // For narrow targets (e.g. icon buttons like "?"), place badge to the side so it never cramps or covers the icon
    if (rect.width < 110) {
      if (rect.left >= 110) {
        return "right-[calc(100%+8px)] top-1/2 -translate-y-1/2";
      }
      if (viewport.w - (rect.left + rect.width) >= 110) {
        return "left-[calc(100%+8px)] top-1/2 -translate-y-1/2";
      }
    }
    // Avoid clipping past the top edge of the viewport
    if (rect.top < 14) {
      return "top-1.5 right-2.5";
    }
    return "-top-3 right-2.5";
  };

  return (
    <div className="fixed inset-0 z-50">
      {/* SVG Spotlight Mask Backdrop */}
      <svg
        className="pointer-events-auto fixed inset-0 h-full w-full"
        width={viewport.w}
        height={viewport.h}
        onClick={handleNext}
      >
        <defs>
          <mask id="laplace-tour-mask">
            <rect x="0" y="0" width={viewport.w} height={viewport.h} fill="white" />
            {rect && (
              <rect
                x={rect.left}
                y={rect.top}
                width={rect.width}
                height={rect.height}
                rx="14"
                ry="14"
                fill="black"
              />
            )}
          </mask>
        </defs>
        <rect
          x="0"
          y="0"
          width={viewport.w}
          height={viewport.h}
          fill="rgba(2, 6, 23, 0.76)"
          mask="url(#laplace-tour-mask)"
        />
      </svg>

      {/* Highlighted Target Ring + Clickable Hotspot */}
      {rect && (
        <button
          type="button"
          onClick={handleNext}
          aria-label={`点击高亮区域继续：${step.title}`}
          style={{
            top: rect.top,
            left: rect.left,
            width: rect.width,
            height: rect.height,
          }}
          className="fixed z-50 cursor-pointer rounded-[14px] border-2 border-sky-400 bg-sky-400/[0.03] shadow-[0_0_0_4px_rgba(56,189,248,0.18),0_0_28px_rgba(56,189,248,0.35)] transition-all duration-300 focus:outline-none"
        >
          <span
            className={`absolute ${computeBadgeClass()} inline-flex w-max items-center gap-1 whitespace-nowrap rounded-full border border-sky-300/60 bg-sky-500 px-2 py-0.5 text-[10px] font-bold leading-none text-slate-950 shadow-md`}
          >
            <MousePointerClick className="h-3 w-3 shrink-0 animate-bounce" />
            <span>{isLast ? "点击完成" : "点击继续"}</span>
          </span>
        </button>
      )}

      {/* Floating Callout Card */}
      <div
        style={computeCardStyle()}
        className="fixed z-[60] rounded-2xl border border-sky-400/45 bg-slate-900/95 p-4 shadow-2xl shadow-black/75 backdrop-blur-md transition-all duration-300"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2">
            <img
              src="/app-icon.png"
              alt="LaplacePilot"
              className="h-7 w-7 shrink-0 rounded-lg shadow"
            />
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                新手点击引导 · {stepIdx + 1} / {TOUR_STEPS.length}
              </div>
              <h3 className="text-sm font-bold text-white">{step.title}</h3>
            </div>
          </div>
          <button
            type="button"
            onClick={onFinish}
            aria-label="跳过引导"
            className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="mt-2.5 text-xs leading-relaxed text-slate-300">{step.description}</p>

        {/* Progress Dots */}
        <div className="mt-3.5 flex items-center gap-1.5">
          {TOUR_STEPS.map((s, idx) => (
            <button
              key={s.selector}
              type="button"
              aria-label={`跳至第 ${idx + 1} 步`}
              onClick={() => setStepIdx(idx)}
              className={`h-1.5 rounded-full transition-all ${
                idx === stepIdx
                  ? "w-6 bg-sky-400"
                  : idx < stepIdx
                    ? "w-2 bg-emerald-400/70"
                    : "w-2 bg-slate-700 hover:bg-slate-600"
              }`}
            />
          ))}
        </div>

        {/* Action Row */}
        <div className="mt-3.5 flex items-center justify-between border-t border-slate-800 pt-3">
          <button
            type="button"
            onClick={onFinish}
            className="text-xs text-slate-400 transition hover:text-slate-200"
          >
            跳过引导
          </button>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={isFirst}
              onClick={handlePrev}
              className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-xs text-slate-200 transition hover:bg-slate-700 disabled:opacity-35"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              上一步
            </button>
            <button
              type="button"
              onClick={handleNext}
              className="inline-flex items-center gap-1 rounded-xl bg-sky-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-md shadow-sky-500/25 transition hover:bg-sky-500"
            >
              {isLast ? "开始使用" : "下一步"}
              {!isLast && <ChevronRight className="h-3.5 w-3.5" />}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
