import { AlertTriangle, CheckCircle2, Play, Wand2, X } from "lucide-react";

const TEAM_MISMATCH_ALERT_REASONS = new Set([
  "mystic_code_mismatch",
  "support_servant_mismatch",
  "support_grand_mismatch",
  "own_servant_mismatch",
  "own_grand_mismatch",
  "own_ce_mismatch",
]);

export interface AlertModalState {
  title: string;
  detail: string;
  reason?: string;
}

export interface NoticeModalState {
  id: number;
  title: string;
  detail: string;
  reason?: string;
}

interface MonitorAlertModalsProps {
  alertModal: AlertModalState | null;
  noticeModal: NoticeModalState | null;
  canQuickStartBattle: boolean;
  onCloseAlert: () => void;
  onStartBattleAfterTeamSync: () => void;
  onNavigateAutoTeam: () => void;
  onSwitchCardMissMaxDamage: () => void;
  onDismissNotice: (id: number) => void;
}

export function MonitorAlertModals({
  alertModal,
  noticeModal,
  canQuickStartBattle,
  onCloseAlert,
  onStartBattleAfterTeamSync,
  onNavigateAutoTeam,
  onSwitchCardMissMaxDamage,
  onDismissNotice,
}: MonitorAlertModalsProps) {
  return (
    <>
      {/* Stop / Pause / Completion Alert Modal */}
      {alertModal &&
        (() => {
          const isTeamCompleted = alertModal.reason === "auto_team_completed";
          const isTeamMismatch = Boolean(
            alertModal.reason && TEAM_MISMATCH_ALERT_REASONS.has(alertModal.reason),
          );
          const isFullBond =
            !isTeamCompleted &&
            (alertModal.reason === "full_bond" || alertModal.title.includes("羁绊"));
          const alertSubtitle = isTeamCompleted
            ? "自动配队已完成并通过复核 · 已停在编队确认页"
            : isFullBond
              ? "检测到从者羁绊已满 · 已按设置自动停机"
              : alertModal.reason === "data_update"
                ? "检测到游戏数据更新 · 已安全暂停"
                : alertModal.reason === "battle_defeat"
                  ? "检测到战斗失败（团灭续关弹窗） · 已安全暂停"
                  : alertModal.reason === "screen_stuck"
                    ? "画面长时间无变化 · 已安全暂停"
                    : alertModal.reason?.startsWith("auto_team_support") ||
                        alertModal.reason === "auto_team_wrong_screen" ||
                        alertModal.reason === "auto_team_no_plan_support"
                      ? "自动配队前置条件未满足 · 已安全停机"
                      : alertModal.reason?.startsWith("auto_team_")
                        ? "自动配队识别异常 · 已安全停机"
                        : "检测到校验/选卡异常 · 已安全暂停";
          return (
            <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
              <div
                className={`w-full max-w-md rounded-2xl border bg-slate-900 p-5 shadow-2xl shadow-black/60 ${
                  isTeamCompleted ? "border-emerald-500/55" : "border-amber-500/50"
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <div
                      className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ring-1 ${
                        isTeamCompleted
                          ? "bg-emerald-500/20 text-emerald-300 ring-emerald-400/40"
                          : "bg-amber-500/20 text-amber-300 ring-amber-400/40"
                      }`}
                    >
                      {isTeamCompleted ? (
                        <CheckCircle2 className="h-5 w-5" />
                      ) : isFullBond ? (
                        <img
                          src="/icons/bond_cup.png"
                          alt="满羁绊"
                          className="h-5 w-5 object-contain"
                        />
                      ) : (
                        <AlertTriangle className="h-5 w-5" />
                      )}
                    </div>
                    <div>
                      <div
                        className={`text-sm font-bold ${
                          isTeamCompleted ? "text-emerald-100" : "text-amber-100"
                        }`}
                      >
                        {alertModal.title}
                      </div>
                      <div className="text-[11px] text-slate-400">{alertSubtitle}</div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={onCloseAlert}
                    className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>

                <div className="mt-4 whitespace-pre-line rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs leading-relaxed text-slate-200">
                  {alertModal.detail}
                </div>

                <div className="mt-4 flex flex-wrap justify-end gap-2">
                  {isTeamCompleted && canQuickStartBattle && (
                    <button
                      type="button"
                      onClick={() => {
                        onCloseAlert();
                        onStartBattleAfterTeamSync();
                      }}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-emerald-400"
                    >
                      <Play className="h-3.5 w-3.5" /> 立即开始刷本
                    </button>
                  )}
                  {isTeamMismatch && (
                    <button
                      type="button"
                      onClick={() => {
                        onCloseAlert();
                        onNavigateAutoTeam();
                      }}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-sky-500 to-cyan-500 px-3.5 py-2 text-xs font-bold text-slate-950 shadow-md shadow-sky-500/20 transition hover:brightness-110"
                    >
                      <Wand2 className="h-3.5 w-3.5" /> 前往自动配队
                    </button>
                  )}
                  {alertModal.title.includes("指令卡") && (
                    <button
                      type="button"
                      onClick={() => {
                        onSwitchCardMissMaxDamage();
                        onCloseAlert();
                      }}
                      className="rounded-xl border border-sky-500/40 bg-sky-500/15 px-3 py-2 text-xs font-medium text-sky-200 transition hover:bg-sky-500/25"
                    >
                      切换为「伤害最大化选卡」
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={onCloseAlert}
                    className={`rounded-xl px-4 py-2 text-xs font-bold transition ${
                      isTeamCompleted
                        ? "border border-slate-700 bg-slate-800 text-slate-100 hover:bg-slate-700"
                        : "bg-amber-500 text-slate-950 hover:bg-amber-400"
                    }`}
                  >
                    知道了
                  </button>
                </div>
              </div>
            </div>
          );
        })()}

      {/* Non-Blocking Fallback Notice Modal (does NOT interrupt background farming) */}
      {noticeModal && !alertModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/65 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl border border-sky-500/50 bg-slate-900 p-5 shadow-2xl shadow-black/60">
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/40">
                  <AlertTriangle className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-sm font-bold text-sky-100">{noticeModal.title}</div>
                  <div className="mt-0.5 inline-flex items-center gap-1.5 text-[11px] text-emerald-300">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
                    后台刷本仍在继续 · 未被打断
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => onDismissNotice(noticeModal.id)}
                className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-4 whitespace-pre-line rounded-xl border border-slate-800 bg-slate-950/80 p-3 text-xs leading-relaxed text-slate-200">
              {noticeModal.detail}
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] text-slate-400">
                关闭此提示不会影响当前周回执行
              </span>
              <button
                type="button"
                onClick={() => onDismissNotice(noticeModal.id)}
                className="rounded-xl bg-sky-500 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-sky-400"
              >
                我知道了（继续后台刷本）
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
