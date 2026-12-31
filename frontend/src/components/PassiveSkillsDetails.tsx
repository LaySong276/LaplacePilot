import type { TeamMember } from "../types/api";

interface EditorProps {
  levels: number[] | null | undefined;
  suggested: number[];
  hint?: string;
  onEdit: (levels: number[]) => void;
}

export function AppendEditor({ levels, suggested, hint, onEdit }: EditorProps) {
  const slots = [0, 1, 2, 3, 4];
  const values = slots.map((i) => ((levels?.[i] ?? 0) > 0 ? 10 : 0));
  const hasSuggestedFull = slots.some((i) => (suggested[i] ?? 0) >= 10);

  return (
    <div className="space-y-1.5 text-[11px] text-slate-300">
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="text-slate-400">确认满10（点击各位置开关）</span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            className="text-sky-300 transition hover:text-sky-200 disabled:text-slate-500"
            disabled={!hasSuggestedFull}
            onClick={() => onEdit(slots.map((i) => ((suggested[i] ?? 0) >= 10 ? 10 : 0)))}
          >
            采用剧本满10
          </button>
          <button
            type="button"
            className="text-sky-300 transition hover:text-sky-200"
            onClick={() => onEdit(slots.map(() => 0))}
          >
            全部忽略
          </button>
        </div>
      </div>
      <div className="grid grid-cols-5 gap-1">
        {values.map((lv, i) => {
          const active = lv >= 10;
          return (
            <button
              key={i}
              type="button"
              aria-pressed={active}
              onClick={() => onEdit(values.map((v, j) => (i === j ? (active ? 0 : 10) : v)))}
              className={`flex flex-col items-center rounded-lg border px-1 py-1 text-center transition ${
                active
                  ? "border-sky-400/65 bg-sky-500/20 text-sky-100"
                  : "border-slate-800 bg-slate-950/65 text-slate-400 hover:border-slate-700 hover:text-slate-200"
              }`}
              title={`被动${i + 1}：${active ? "确认满10（点击忽略）" : "当前忽略（点击开启确认满10）"}`}
            >
              <span className="font-medium">被动{i + 1}</span>
              <span className={`text-[10px] ${active ? "font-semibold text-sky-300" : "text-slate-500"}`}>
                {active ? "确认满10" : "忽略"}
              </span>
            </button>
          );
        })}
      </div>
      <p className="text-[10px] text-slate-400">
        {hint ?? "进本编队页自动等待被动条轮播核对满 10 级，无法读取时停机提示。"}
      </p>
    </div>
  );
}

interface DetailsProps {
  member: TeamMember;
  skipped: boolean;
  onChange?: (slot: number, levels: number[]) => void;
}

export function PassiveSkillsDetails({ member, skipped, onChange }: DetailsProps) {
  const allowed = member.allowed_extra_skills ?? [];
  const disabled = member.disabled_extra_skills ?? [];
  const conflicts = allowed.filter((id) => disabled.includes(id));
  const skills = member.custom_passives ?? [];
  const levels = member.custom_passive_lvs ?? [];
  const mismatch = skills.length !== levels.length;
  return (
    <details className="mt-2 space-y-1.5 text-[11px] text-slate-300 [overflow-wrap:anywhere]">
      <summary className="cursor-pointer text-sky-300">
        被动技能 · {member.append_lvs.length ? member.append_lvs.slice(0, 5).join("/") : "未提供"}
        {(mismatch || conflicts.length > 0) && <span className="text-amber-300"> ⚠</span>}
      </summary>
      <div className="grid grid-cols-5 gap-1 text-center">
        {[0, 1, 2, 3, 4].map((i) => (
          <div key={i} className="rounded bg-slate-950/60 py-1">
            <div className="text-[10px] text-slate-400">被动{i + 1}</div>
            {member.append_lvs[i] ?? "—"}
          </div>
        ))}
      </div>
      {!member.is_support && onChange && (
        <>
          {skipped && <p className="text-amber-300">己方编队设为跳过，当前不检查</p>}
          <AppendEditor
            levels={member.min_append_lvs}
            suggested={member.append_lvs}
            onEdit={(nextLevels) => onChange(member.slot, nextLevels)}
          />
        </>
      )}
      {allowed.length > 0 && <p>启用 ID {allowed.join("、")}</p>}
      {disabled.length > 0 && <p>禁用 ID {disabled.join("、")}</p>}
      {conflicts.length > 0 && <p className="text-amber-300">同时启用和禁用 ID {conflicts.join("、")}</p>}
      {mismatch && <p className="text-amber-300">自定义技能与等级数量不一致</p>}
      {(skills.length > 0 || levels.length > 0) && <p>自定义被动 · 仅模拟</p>}
      {skills.map((skill, i) => (
        <details key={i}>
          <summary className="cursor-pointer">
            {(typeof skill.name === "string" && skill.name) || `#${skill.id ?? "未知"}`}
            {" · "}
            {levels[i] == null ? "等级未提供" : `Lv.${levels[i]}`}
          </summary>
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap">{JSON.stringify(skill, null, 2)}</pre>
        </details>
      ))}
      {levels.length > skills.length && <p>未匹配等级 {levels.slice(skills.length).join("、")}</p>}
    </details>
  );
}
