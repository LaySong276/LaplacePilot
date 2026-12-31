import { useRef } from "react";
import type { TeamMember } from "../types/api";

function display(value: unknown) {
  return typeof value === "string" && value ? value : JSON.stringify(value);
}

function nodeCount(value: unknown) {
  if (Array.isArray(value)) return `${value.length} 节点`;
  return value == null ? "未提供" : "格式未知";
}

function NodeList({ title, nodes }: { title: string; nodes: unknown }) {
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1 font-medium text-slate-100">{title} {nodeCount(nodes)}</legend>
      {Array.isArray(nodes) ? (
        <div className="flex flex-wrap gap-1">
          {nodes.map((id, i) => (
            <span key={i} className="rounded bg-slate-800 px-2 py-1 font-mono break-all">
              {display(id)}
            </span>
          ))}
        </div>
      ) : nodes != null && <p className="break-all">{display(nodes)}</p>}
    </fieldset>
  );
}

export function ClassBoardDetails({ member }: { member: TeamMember }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const board = member.class_board_data;
  if (board == null) {
    return <p className="text-[11px] text-slate-400">天赋树 · 未提供</p>;
  }

  const { classBoardSquares: normal, grandClassBoardSquares: grand,
    classStatistics: stats, grandBondEquipSkillChange: bond } = board;
  const full = Array.isArray(normal) && normal.length === 62 &&
    normal.every((id) => Number.isInteger(id) && id >= 1 && id <= 62) && new Set(normal).size === 62;
  const summary = normal != null || grand != null
    ? `普通 ${full ? "满树 (+62)" : nodeCount(normal)} · 冠位 ${nodeCount(grand)}`
    : stats != null ? "仅提供统计数据" : "无节点明细";
  const toggle = typeof bond === "boolean" ? (bond ? "开" : "关") : display(bond) ?? "未提供";
  const name = member.name_cn || member.name || `#${member.svt_id}`;

  return (
    <>
      <button type="button" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}
        className="rounded-lg bg-sky-500/10 px-2 py-1 text-left text-[11px] text-sky-200 hover:bg-sky-500/20">
        <span className="flex justify-between font-medium">模拟天赋树<span>查看 ›</span></span>
        {summary}
      </button>
      <dialog ref={dialog} aria-label={`${name} 天赋树`}
        className="m-auto max-h-[85vh] w-[32rem] rounded-2xl border border-slate-700 bg-slate-900 p-0 text-xs leading-relaxed text-slate-300 backdrop:bg-black/60">
        <div className="sticky top-0 flex items-center justify-between bg-slate-900 px-5 py-3">
          <h4 className="text-sm font-semibold text-sky-200">{name} · 天赋树</h4>
          <button type="button" onClick={() => dialog.current?.close()} className="rounded bg-slate-700 px-3 py-1">关闭</button>
        </div>
        <div className="space-y-3 px-5 pb-5">
          <p>以下为作者的模拟配置，不代表通关要求。普通节点不会触发冠位检查。开启冠位模拟后，冠位节点、额外礼装或冠位关卡均可使冠位生效。</p>
          <div className="rounded-lg bg-slate-800 p-2 break-all">
            <p>剧本冠位判定 · {member.is_grand ? "是" : "否"}</p>
            <p>羁绊礼装技能变更 · 模拟{toggle} · NP 50% {member.grand_bond_np50 ? "生效" : "未生效"}</p>
          </div>
          <p>满树检测仅用于助战筛选，只看普通树 +62，不检查己方或冠位树。</p>
          <details>
            <summary className="cursor-pointer text-sky-200">原始节点 ID</summary>
            <NodeList title="普通" nodes={normal} />
            <NodeList title="冠位" nodes={grand} />
          </details>
          {stats != null && (
            <details>
              <summary className="cursor-pointer text-sky-200">
                统计项{typeof stats === "object" && ` · ${Object.keys(stats).length} 条`}
              </summary>
              <pre className="whitespace-pre-wrap break-all">{JSON.stringify(stats, null, 2)}</pre>
            </details>
          )}
        </div>
      </dialog>
    </>
  );
}
