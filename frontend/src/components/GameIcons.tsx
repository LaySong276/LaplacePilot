import { Shield } from "lucide-react";
import type { CardColor } from "../types/api";

/** Authentic FGO Noble Phantasm emblem: hilt-up, downward-pointing ceremonial sword. */
export function NpSwordIcon({ className = "h-3.5 w-3.5" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`${className} shrink-0`}
      aria-hidden="true"
    >
      {/* Pommel */}
      <circle cx="12" cy="3" r="1.6" fill="currentColor" />
      {/* Grip */}
      <rect x="11.05" y="4.2" width="1.9" height="3.8" rx="0.6" fill="currentColor" />
      {/* Flanged Crossguard (slightly swept FGO style) */}
      <path
        d="M5.5 7.4L7.2 9.4H16.8L18.5 7.4L16.4 7.9H7.6L5.5 7.4Z"
        fill="currentColor"
      />
      {/* Tapered Blade pointing straight down */}
      <path
        d="M9.7 9.6H14.3L13.7 18.2L12 22.2L10.3 18.2L9.7 9.6Z"
        fill="currentColor"
      />
      {/* Subtle center fuller line */}
      <path
        d="M12 10.6V18.8"
        stroke="rgba(15,23,42,0.45)"
        strokeWidth="1.1"
        strokeLinecap="round"
      />
    </svg>
  );
}

const CLASS_ICON_SET = new Set([
  "saber",
  "archer",
  "lancer",
  "rider",
  "caster",
  "assassin",
  "berserker",
  "shielder",
  "ruler",
  "alterEgo",
  "avenger",
  "moonCancer",
  "foreigner",
  "pretender",
  "beast",
]);

export function ClassIcon({
  className,
  size = "h-5 w-5",
}: {
  className?: string | null;
  size?: string;
}) {
  if (!className) return null;
  const normalized = className.trim();
  // Atlas className values are camelCase (e.g. alterEgo, moonCancer, pretender, berserker)
  const matched =
    CLASS_ICON_SET.has(normalized)
      ? normalized
      : Array.from(CLASS_ICON_SET).find((k) => k.toLowerCase() === normalized.toLowerCase());

  if (!matched) {
    return (
      <span
        className={`inline-flex items-center justify-center rounded-full bg-slate-800 text-sky-300 ${size}`}
        title={className}
      >
        <Shield className="h-3 w-3" />
      </span>
    );
  }

  return (
    <img
      src={`/icons/classes/${matched}.png`}
      alt={matched}
      title={matched}
      className={`${size} shrink-0 object-contain drop-shadow`}
    />
  );
}

export function AppleIcon({
  appleId,
  size = "h-8 w-8",
  className = "",
}: {
  appleId: string;
  size?: string;
  className?: string;
}) {
  return (
    <img
      src={`/icons/apple_${appleId}.png`}
      alt={appleId}
      className={`${size} shrink-0 object-contain drop-shadow ${className}`}
    />
  );
}

export function CardEmblem({
  color,
  isNp = false,
  size = "sm",
}: {
  color: CardColor | null;
  isNp?: boolean;
  size?: "xs" | "sm" | "md";
}) {
  const dim =
    size === "xs"
      ? "h-4 w-4 text-[9px]"
      : size === "md"
        ? "h-7 w-7 text-xs"
        : "h-5 w-5 text-[10px]";

  if (isNp) {
    const ring =
      color === "B"
        ? "from-rose-500 via-amber-400 to-red-600 ring-amber-300/80"
        : color === "A"
          ? "from-blue-500 via-sky-400 to-indigo-600 ring-amber-300/80"
          : color === "Q"
            ? "from-emerald-500 via-teal-400 to-green-600 ring-amber-300/80"
            : "from-amber-400 to-orange-600 ring-amber-300/80";
    return (
      <span
        className={`inline-flex ${dim} shrink-0 items-center justify-center rounded-full bg-gradient-to-br ${ring} font-black text-white shadow ring-1`}
        title="宝具卡"
      >
        <NpSwordIcon className={size === "xs" ? "h-3 w-3" : size === "md" ? "h-4.5 w-4.5" : "h-3.5 w-3.5"} />
      </span>
    );
  }

  const palette =
    color === "B"
      ? "from-rose-500 to-red-700 ring-rose-300/60"
      : color === "A"
        ? "from-blue-500 to-indigo-700 ring-sky-300/60"
        : "from-emerald-500 to-teal-700 ring-emerald-300/60";

  return (
    <span
      className={`inline-flex ${dim} shrink-0 items-center justify-center rounded-full bg-gradient-to-br ${palette} font-black text-white shadow ring-1`}
      title={color === "B" ? "Buster 红卡" : color === "A" ? "Arts 蓝卡" : "Quick 绿卡"}
    >
      {color ?? "?"}
    </span>
  );
}

export function MysticCodePortrait({
  src,
  alt,
  className = "h-9 w-9 ring-1 ring-amber-400/40",
}: {
  src: string;
  alt: string;
  className?: string;
}) {
  // FGO Mystic Code figure PNGs are 1024x1024 with Master standing in the left half (x: 0..52%).
  // Anchoring top-left at ~1.82x zooms cleanly into the upper-body waist-up bust (0..55% x 0..55%).
  return (
    <div className={`relative shrink-0 overflow-hidden rounded-lg bg-slate-900/90 ${className}`}>
      <img
        src={src}
        alt={alt}
        className="h-full w-full max-w-none origin-top-left scale-[1.82] object-contain"
      />
    </div>
  );
}

export function ToggleSwitch({
  checked,
  onChange,
  disabled = false,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
        checked ? "bg-sky-500" : "bg-slate-700"
      }`}
    >
      <span
        className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform ${
          checked ? "translate-x-4.5" : "translate-x-1"
        }`}
      />
    </button>
  );
}
