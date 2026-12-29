import type {
  AdbDeviceInfo,
  BattlePlan,
  BondOptimizationResult,
  CachedEntityRow,
  CardMissPolicy,
  ChaldeaBrowserStatus,
  ChaldeaSite,
  DebugLogExportResponse,
  DeviceStatus,
  EngineStatus,
  FrameAnalysisResult,
  ImportShareResponse,
  PersistedSettings,
  PlanSummary,
  PostSyncAction,
  ServerRegion,
  SupportPolicy,
  TeamSyncStatus,
  UpdateCheckResult,
  UpdateProgress,
  UpdateStatusResponse,
} from "../types/api";

export class ApiNetworkError extends Error {
  constructor(message = "本地服务连接中断，请重试或重启软件") {
    super(message);
    this.name = "ApiNetworkError";
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      ...init,
    });
  } catch (err) {
    if (err instanceof TypeError) {
      throw new ApiNetworkError();
    }
    throw err;
  }
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getSettings: () => request<PersistedSettings>("/api/settings"),

  updateSettings: (settings: PersistedSettings) =>
    request<PersistedSettings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify(settings),
    }),

  importLaplaceShare: (payload: {
    share_input: string;
    server?: ServerRegion;
    download_assets?: boolean;
    force_refresh?: boolean;
    auto_save?: boolean;
  }) =>
    request<ImportShareResponse>("/api/laplace/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listPlans: () => request<PlanSummary[]>("/api/plans"),

  getPlan: (planId: string) => request<BattlePlan>(`/api/plans/${encodeURIComponent(planId)}`),

  savePlan: (planId: string, plan: BattlePlan) =>
    request<BattlePlan>(`/api/plans/${encodeURIComponent(planId)}`, {
      method: "PUT",
      body: JSON.stringify(plan),
    }),

  setPlanSupport: (planId: string, slot: number | null, mode?: string | null) =>
    request<BattlePlan>(`/api/plans/${encodeURIComponent(planId)}/support`, {
      method: "POST",
      body: JSON.stringify({ slot, mode: mode ?? null }),
    }),

  deletePlan: (planId: string) =>
    request<{ deleted: boolean }>(`/api/plans/${encodeURIComponent(planId)}`, {
      method: "DELETE",
    }),

  listCacheEntities: () => request<CachedEntityRow[]>("/api/cache/entities"),

  setEntityAlias: (entity_type: string, entity_id: number, alias_name: string) =>
    request<{ ok: boolean }>("/api/cache/alias", {
      method: "POST",
      body: JSON.stringify({ entity_type, entity_id, alias_name }),
    }),

  deleteCacheEntity: (entity_type: string, entity_id: number) =>
    request<{ deleted: boolean }>(`/api/cache/${encodeURIComponent(entity_type)}/${entity_id}`, {
      method: "DELETE",
    }),

  getDeviceStatus: () => request<DeviceStatus>("/api/devices/status"),

  scanDevices: (probe_emulators = true) =>
    request<{ adb_path: string; devices: AdbDeviceInfo[] }>("/api/devices/scan", {
      method: "POST",
      body: JSON.stringify({ probe_emulators }),
    }),

  connectDevice: (payload: {
    serial: string;
    server?: ServerRegion;
    prefer_droidcast?: boolean;
  }) =>
    request<DeviceStatus>("/api/devices/connect", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  disconnectDevice: () =>
    request<DeviceStatus>("/api/devices/disconnect", { method: "POST" }),

  analyzeScreen: (plan_id?: string | null) =>
    request<{ stats: DeviceStatus; analysis: FrameAnalysisResult }>("/api/devices/analyze", {
      method: "POST",
      body: JSON.stringify({ plan_id: plan_id ?? null }),
    }),

  getEngineStatus: () => request<EngineStatus>("/api/engine/status"),

  startEngine: (payload: {
    plan_id: string;
    target_runs: number;
    apple_priority: string[];
    allow_other_apple: boolean;
    clear_ap_after_target: boolean;
    stop_on_full_bond: boolean;
    on_card_miss?: CardMissPolicy;
  }) =>
    request<EngineStatus>("/api/engine/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  stopEngine: () => request<EngineStatus>("/api/engine/stop", { method: "POST" }),

  getTeamSyncStatus: () => request<TeamSyncStatus>("/api/engine/team-sync/status"),

  startTeamSync: (payload: {
    plan_id: string;
    support_policy: SupportPolicy;
    sync_ce: boolean;
    respect_member_ce_toggle: boolean;
    require_mlb_ce: boolean;
    sync_mystic_code: boolean;
    use_box_filter?: boolean;
    auto_bond_ce?: boolean;
    bond_ce_slots?: number[];
    bond_grand_reward_slots?: number[];
    bond_full_slots?: number[];
    bond_atk_priority_slots?: number[];
    bond_excluded_ce_ids?: number[];
    bond_prefer_frontline_atk?: boolean;
    bond_include_4star?: boolean;
    bond_base_points?: number | null;
    post_sync_action?: PostSyncAction;
  }) =>
    request<TeamSyncStatus>("/api/engine/team-sync/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  previewBondCe: (payload: {
    plan_id: string;
    bond_ce_slots: number[];
    bond_grand_reward_slots?: number[];
    bond_full_slots: number[];
    bond_atk_priority_slots: number[];
    bond_excluded_ce_ids?: number[];
    bond_prefer_frontline_atk: boolean;
    bond_include_4star: boolean;
    bond_base_points?: number | null;
    max_cost?: number | null;
  }) =>
    request<BondOptimizationResult>("/api/engine/bond-ce/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  stopTeamSync: () => request<TeamSyncStatus>("/api/engine/team-sync/stop", { method: "POST" }),

  exportDebugLogs: (plan_id?: string | null) =>
    request<DebugLogExportResponse>("/api/logs/export", {
      method: "POST",
      body: JSON.stringify({ plan_id: plan_id ?? null }),
    }),

  getHealth: () =>
    request<{ status: string; version: string; server: ServerRegion }>("/api/health"),

  checkUpdate: () => request<UpdateCheckResult>("/api/updater/check"),

  getUpdateStatus: () => request<UpdateStatusResponse>("/api/updater/status"),

  downloadUpdate: (payload: { download_url: string; latest_version: string }) =>
    request<UpdateProgress>("/api/updater/download", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  applyUpdate: (payload: { download_url: string; latest_version: string }) =>
    request<UpdateProgress>("/api/updater/apply", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getUpdateProgress: () => request<UpdateProgress>("/api/updater/progress"),

  getChaldeaStatus: () => request<ChaldeaBrowserStatus>("/api/chaldea/status"),

  detectChaldeaSite: (force = false) =>
    request<ChaldeaBrowserStatus>(`/api/chaldea/detect-site?force=${force ? "true" : "false"}`),

  preloadChaldeaWindow: (options?: {
    site?: ChaldeaSite;
    share_url?: string | null;
    plan_id?: string | null;
  }) =>
    request<ChaldeaBrowserStatus>("/api/chaldea/preload", {
      method: "POST",
      body: JSON.stringify(options ?? {}),
    }),

  openChaldeaWindow: (options?: {
    site?: ChaldeaSite;
    share_url?: string | null;
    plan_id?: string | null;
  }) =>
    request<ChaldeaBrowserStatus>("/api/chaldea/open", {
      method: "POST",
      body: JSON.stringify(options ?? {}),
    }),

  switchChaldeaSite: (
    site: ChaldeaSite,
    options?: { share_url?: string | null; plan_id?: string | null },
  ) =>
    request<ChaldeaBrowserStatus>("/api/chaldea/switch-site", {
      method: "POST",
      body: JSON.stringify({ site, ...(options ?? {}) }),
    }),

  closeChaldeaWindow: () =>
    request<ChaldeaBrowserStatus>("/api/chaldea/close", { method: "POST" }),

  dismissChaldeaShare: (capture_id?: string) =>
    request<ChaldeaBrowserStatus>("/api/chaldea/dismiss-share", {
      method: "POST",
      body: JSON.stringify({ capture_id: capture_id ?? null }),
    }),
};
