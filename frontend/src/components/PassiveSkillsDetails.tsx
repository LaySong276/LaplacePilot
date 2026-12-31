import type { TeamMember } from "../types/api";

interface EditorProps {
  levels: number[] | null | undefined;
  suggested: number[];
  onEdit: (levels: number[]) => void;
}

export function AppendEditor({ levels, suggested, onEdit }: EditorProps) {
  const slots = [0, 1, 2, 3, 4];
  const values = slots.map(i => levels?.[i] ?? 0);
  return (
    <div className="space-y-1 text-[11px] text-slate-300">
      <div className="flex flex-wrap justify-between gap-1">
        <span>最低等级 · 0 忽略</span>
        <button type="button" className="text-sky-300 disabled:text-slate-500"
          disabled={!suggested.length || suggested.some(v => v < 0 || v > 10)}
          onClick={() => onEdit(slots.map(i => suggested[i] ?? 0))}>采用剧本等级</button>
        <button type="button" className="text-sky-300" onClick={() => onEdit(slots.map(() => 0))}>全部忽略</button>
      </div>
      <div className="grid grid-cols-5 gap-1">
        {values.map((lv, i) => (
          <label key={i} className="text-center">AS{i + 1}
            <select className="w-full rounded bg-slate-800 py-1" value={lv}
              onChange={e => onEdit(values.map((v, j) => i === j ? Number(e.target.value) : v))}>
              {Array.from({ length: 11 }, (_, n) => <option key={n}>{n}</option>)}
            </select>
          </label>
        ))}
      </div>
      <p className="text-amber-300">暂不支持自动读取，设定下限后将停机提示人工核对。</p>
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
  const conflicts = allowed.filter(id => disabled.includes(id));
  const skills = member.custom_passives ?? [];
  const levels = member.custom_passive_lvs ?? [];
  const mismatch = skills.length !== levels.length;
  return (
    <details className="mt-2 space-y-1.5 text-[11px] text-slate-300 [overflow-wrap:anywhere]">
      <summary className="cursor-pointer text-sky-300">
        被动技能 · 追加 {member.append_lvs.length ? member.append_lvs.slice(0, 5).join("/") : "未提供"}
        {(mismatch || conflicts.length > 0) && <span className="text-amber-300"> ⚠</span>}
      </summary>
      <div className="grid grid-cols-5 gap-1 text-center">
        {[0,1,2,3,4].map(i => (
          <div key={i} className="rounded bg-slate-950/60 py-1">
            <div className="text-slate-400">AS{i+1}</div>{member.append_lvs[i] ?? "未提供"}
          </div>
        ))}
      </div>
      {!member.is_support && onChange && (
        <>
          {skipped && <p className="text-amber-300">己方编队设为跳过，当前不检查</p>}
          <AppendEditor levels={member.min_append_lvs} suggested={member.append_lvs}
            onEdit={levels => onChange(member.slot, levels)} />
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
            {typeof skill.name === "string" && skill.name || `#${skill.id ?? "未知"}`}
            {" · "}{levels[i] == null ? "等级未提供" : `Lv.${levels[i]}`}
          </summary>
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap">{JSON.stringify(skill, null, 2)}</pre>
        </details>
      ))}
      {levels.length > skills.length && <p>未匹配等级 {levels.slice(skills.length).join("、")}</p>}
    </details>
  );
}
