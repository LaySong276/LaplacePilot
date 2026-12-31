import type { TeamMember } from "../types/api";

export function CommandCodesDetails({ ids }: { ids: TeamMember["command_code_ids"] }) {
  const style = "mt-2 border-t border-slate-700/60 pt-2 text-xs text-slate-300";
  if (ids == null) {
    return (
      <div className={style + " flex justify-between"}>
        指令卡纹章
        <span className="text-slate-400" title="可重新导入含纹章的分享链接生成新剧本">
          未提供
        </span>
      </div>
    );
  }

  const validLength = ids.length === 5;
  return (
    <details className={style}>
      <summary className="cursor-pointer hover:text-sky-300">
        指令卡纹章
        <span className={validLength ? "float-right text-sky-300" : "float-right text-amber-300"}>
          {validLength ? `${ids.filter(id => id != null).length} / 5` : `槽数异常（${ids.length}）`}
        </span>
      </summary>
      <p className="my-2 text-[11px] text-slate-400">
        {validLength ? "按分享顺序显示原始 ID，需人工核对" : "应为 5 槽，保留原数据，不参与核对"}
      </p>
      <ol className="max-h-40 overflow-y-auto">
        {ids.map((id, index) => (
          <li key={index} className="flex justify-between gap-2 py-1">
            <span className="shrink-0 text-slate-400">槽 {index + 1}</span>
            {id == null
              ? <span className="text-slate-400">空槽</span>
              : <span className="break-all font-mono">ID {id}</span>}
          </li>
        ))}
      </ol>
    </details>
  );
}
