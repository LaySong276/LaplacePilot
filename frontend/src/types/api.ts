export type ServerRegion = "JP" | "CN";
export type CardColor = "A" | "B" | "Q";
export type FallbackCardMode = "avoid_chain" | "max_damage" | "max_crit_damage" | "np_gain";
export type CardMissPolicy = "max_damage" | "stop_and_alert";
export type CheckPolicy = "auto" | "always" | "never";
export type SupportPolicy = "keep" | "self_replace";
export type PostSyncAction = "stop_and_notify" | "start_battle";

export interface TeamCheckConfig {
  check_own_servants: CheckPolicy;
  check_mystic_code: CheckPolicy;
  check_support_servant: CheckPolicy;
  script_uses_master_skill: boolean;
  script_uses_support_skill: boolean;
  script_uses_support_np: boolean;
  script_uses_support_cards: boolean;
}

export interface AutoTeamConfig {
  support_policy: SupportPolicy;
  sync_ce: boolean;
  respect_member_ce_toggle: boolean;
  require_mlb_ce: boolean;
  sync_mystic_code: boolean;
  keep_empty_slot_servants: boolean;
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
}

export interface BondSlotAssignment {
  slot: number;
  slot_kind?: "normal" | "grand_reward";
  cost_free?: boolean;
  effective_cost?: number;
  manual_apply_required?: boolean;
  ce_id: number;
  ce_name: string;
  rarity: number;
  cost: number;
  is_mlb: boolean;
  rate_percent: number;
  add_flat: number;
  trait_label_cn: string;
  atk_tier: number;
  atk_max: number;
  atk_tier_label: string;
  marginal_gain: number;
  matched_slots: number[];
  atk_priority_slot: boolean;
  ce_asset?: string | null;
}

export interface BondCountedServant {
  slot: number;
  svt_id: number;
  name: string;
  from_empty_slot: boolean;
  identified: boolean;
}

export interface BondFormHint {
  slot: number;
  svt_id: number;
  name: string;
  recommended_form: string;
  is_costume: boolean;
  triggered_ces: string[];
  extra_bond_gain: number;
}

export interface BondGrandRewardHint {
  slot: number;
  svt_id: number;
  name: string;
  ce_id: number;
  ce_name: string;
  is_mlb: boolean;
  atk_tier_label: string;
  marginal_gain: number;
  already_equipped: boolean;
  auto_equipped?: boolean;
}

export interface BondExcludedCeInfo {
  ce_id: number;
  ce_name: string;
}

export interface BondOptimizationResult {
  assignments: BondSlotAssignment[];
  total_bond_gain: number;
  total_ce_cost: number;
  available_cost_budget: number | null;
  base_bond: number;
  eligible_servant_slots: number[];
  counted_servants?: BondCountedServant[];
  unallocated_slots: number[];
  form_hints?: BondFormHint[];
  grand_reward_hints?: BondGrandRewardHint[];
  excluded_ces?: BondExcludedCeInfo[];
  warnings: string[];
  quest_bond?: number | null;
}

export interface QuestInfo {
  quest_id: number;
  phase: number;
  enemy_hash: string | null;
  name: string | null;
  name_cn: string | null;
  spot_name: string | null;
  war_name: string | null;
  waves: number | null;
  bond?: number | null;
}

export interface TeamMember {
  slot: number;
  svt_id: number;
  name: string | null;
  name_cn: string | null;
  class_name: string | null;
  limit_count: number;
  lv: number;
  td_lv: number;
  skill_ids: number[];
  skill_lvs: number[];
  append_lvs: number[];
  min_append_lvs?: number[] | null;
  command_code_ids?: (number | null)[] | null;
  disabled_extra_skills?: number[] | null;
  allowed_extra_skills?: number[] | null;
  custom_passives?: Record<string, unknown>[] | null;
  custom_passive_lvs?: number[] | null;
  ce_id: number | null;
  ce_name: string | null;
  ce_name_cn: string | null;
  ce_limit_break: boolean;
  check_ce?: boolean;
  is_grand?: boolean;
  bond_ce_id?: number | null;
  bond_ce_name?: string | null;
  bond_ce_name_cn?: string | null;
  bond_ce_asset?: string | null;
  check_bond_ce?: boolean;
  grand_bond_np50?: boolean;
  class_board_data?: Record<string, unknown> | null;
  reward_ce_id?: number | null;
  reward_ce_name?: string | null;
  reward_ce_name_cn?: string | null;
  reward_ce_limit_break?: boolean;
  reward_ce_asset?: string | null;
  check_reward_ce?: boolean;
  is_support: boolean;
  support_type: string;
  face_asset: string | null;
  ce_asset: string | null;
}

export interface MysticCodePlan {
  mc_id: number;
  level: number;
  name: string | null;
  name_cn: string | null;
  figure_asset: string | null;
  skill_icons: (string | null)[];
}

export interface AssistFilter {
  mode: "servant_ce" | "ce_only" | "servant_only" | "any";
  slot: number | null;
  svt_id: number | null;
  svt_name: string | null;
  class_name: string | null;
  ce_id: number | null;
  ce_name: string | null;
  check_ce?: boolean;
  require_full_ce: boolean;
  require_grand?: boolean;
  check_full_class_board?: boolean;
  bond_ce_id?: number | null;
  bond_ce_name?: string | null;
  check_bond_ce?: boolean;
  require_bond_np50?: boolean;
  reward_ce_id?: number | null;
  reward_ce_name?: string | null;
  check_reward_ce?: boolean;
  min_skill_lvs: number[];
  used_skill_indices: number[];
  min_append_lvs: number[];
  check_append_lvs?: boolean;
  append_lvs_override?: number[] | null;
  check_td_lv: boolean;
  min_td_lv: number;
  only_friend: boolean;
  inferred_from_share: boolean;
}

export interface SkillAction {
  kind: "skill";
  source: "servant" | "master";
  slot: number | null;
  svt_id: number | null;
  skill_index: number;
  skill_id: number | null;
  skill_name: string | null;
  skill_icon: string | null;
  needs_ally_target: boolean;
  ally_target: number | null;
  special_choice: string | null;
  special_options: string[];
  special_choice_index: number | null;
  special_kind: string | null;
  target_inferred: boolean;
}

export interface OrderChangeAction {
  kind: "order_change";
  master_skill_index: number;
  front_slot: number;
  back_slot: number;
  skill_name: string | null;
  skill_icon: string | null;
}

export interface EnemyTargetAction {
  kind: "enemy_target";
  enemy_index: number;
}

export type TurnAction = SkillAction | OrderChangeAction | EnemyTargetAction;

export interface CardSlotRule {
  kind: "np" | "command" | "any";
  servant_slot: number | null;
  svt_id: number | null;
  preferred_color: CardColor | null;
  prefer_crit: boolean;
  min_crit_rate: number;
  required: boolean;
  priority_cards: string[];
}

export interface CardSelectionPlan {
  slots: CardSlotRule[];
  fallback_mode: FallbackCardMode;
  avoid_same_servant_chain: boolean;
  is_crit_turn: boolean;
  color_first: boolean;
}

export interface TurnPlan {
  turn_index: number;
  expected_wave: number | null;
  active_frontline_svt_ids: (number | null)[];
  actions: TurnAction[];
  cards: CardSelectionPlan;
  notes: string[];
}

export interface BattlePlan {
  unresolved_special_choices?: boolean;
  schema_version: number;
  plan_id: string | null;
  name: string;
  server: ServerRegion;
  source_url: string | null;
  quest: QuestInfo | null;
  mystic_code: MysticCodePlan | null;
  team: TeamMember[];
  team_check: TeamCheckConfig;
  auto_team?: AutoTeamConfig;
  assist: AssistFilter;
  turns: TurnPlan[];
  extra_turn_fallback: FallbackCardMode;
  on_card_miss: CardMissPolicy;
  is_crit_team: boolean;
  warnings: string[];
}

export interface PlanSummary {
  plan_id: string;
  name: string;
  server: ServerRegion;
  quest_name: string | null;
  turns_count: number;
  is_crit_team: boolean;
  updated_at: number;
  servant_faces: (string | null)[];
}

export interface AtlasSyncSummary {
  server: ServerRegion;
  servants_synced: number[];
  equips_synced: number[];
  mc_synced: number | null;
  quest_synced: number[] | null;
  assets_downloaded: number;
  assets_from_cache: number;
  errors: string[];
}

export interface ImportShareResponse {
  plan: BattlePlan;
  sync: AtlasSyncSummary;
}

export interface PersistedSettings {
  server: ServerRegion;
  proxy: string | null;
  adb_path: string | null;
  last_device_serial: string | null;
  target_runs: number;
  apple_priority: string[];
  allow_other_apple: boolean;
  clear_ap_after_target: boolean;
  stop_on_full_bond: boolean;
  on_card_miss: CardMissPolicy;
  tutorial_seen?: boolean;
  auto_team_tutorial_seen?: boolean;
  auto_team_support_policy?: SupportPolicy;
  auto_team_sync_ce?: boolean;
  auto_team_respect_member_ce_toggle?: boolean;
  auto_team_require_mlb_ce?: boolean;
  auto_team_sync_mc?: boolean;
  auto_check_update: boolean;
  auto_download_update: boolean;
  preload_chaldea_browser: boolean;
}

export interface CachedEntityRow {
  entity_type: string;
  entity_id: number;
  region: string;
  fetched_at: number;
  name: string | null;
  name_cn: string | null;
  alias_name: string | null;
  asset_count: number;
  thumbnail: string | null;
}

export interface AdbDeviceInfo {
  serial: string;
  state: string;
  model: string | null;
  product: string | null;
}

export interface DeviceStatus {
  connected: boolean;
  serial: string | null;
  model?: string | null;
  server: ServerRegion;
  capture_backend: string;
  width: number;
  height: number;
  last_capture_ms: number;
  error: string | null;
  adb_path?: string | null;
  adb_error?: string | null;
  degraded_reason?: string | null;
}

export interface CommandCardDetection {
  index: number;
  color: "B" | "A" | "Q" | null;
  servant_slot: number | null;
  svt_id: number | null;
  is_support_card: boolean;
  affinity: "weak" | "resist" | "normal";
  sealed: boolean;
  crit_rate: number;
  servant_score: number;
}

export interface FrameAnalysisResult {
  stage: string;
  wave: number | null;
  total_waves: number | null;
  np_gauges: (number | null)[];
  skills_available: boolean[];
  cards: CommandCardDetection[];
  boxes: {
    label: string;
    rect: number[];
    score: number;
    category: string;
  }[];
}

export interface EngineStatus {
  state: "idle" | "running" | "stopping" | "finished" | "paused_alert" | "error";
  plan_id: string | null;
  plan_name: string | null;
  runs_completed: number;
  target_runs: number;
  current_stage: string;
  current_wave: number | null;
  current_turn: number;
  current_action_index?: number;
  current_turn_actions?: number;
  current_action_label?: string | null;
  current_card_index?: number;
  current_card_label?: string | null;
  current_turn_cards?: string[];
  avg_run_sec: number;
  stuck_restarts: number;
  last_message: string;
  last_error: string | null;
  alert_title?: string | null;
  alert_detail?: string | null;
  alert_reason?: string | null;
  notice_id?: number;
  notice_reason?: string | null;
  notice_title?: string | null;
  notice_detail?: string | null;
}

export interface TeamSyncStatus {
  state: "idle" | "running" | "stopping" | "finished" | "paused_alert" | "error";
  plan_id: string | null;
  plan_name: string | null;
  step_index: number;
  total_steps: number;
  current_step_label: string | null;
  slots_updated: number[];
  ces_updated: number[];
  mc_updated: boolean;
  last_message: string;
  last_error: string | null;
  alert_title?: string | null;
  alert_detail?: string | null;
  alert_reason?: string | null;
  bond_optimization?: BondOptimizationResult | null;
}

export interface UpdateCheckResult {
  repo: string;
  current_version: string;
  latest_version: string;
  has_update: boolean;
  is_frozen: boolean;
  release_name: string;
  release_notes: string;
  published_at: string | null;
  html_url: string | null;
  asset_name: string | null;
  asset_size: number;
  download_url: string | null;
  message: string;
}

export interface UpdateProgress {
  state:
    | "idle"
    | "downloading"
    | "verifying"
    | "extracting"
    | "downloaded"
    | "restarting"
    | "ready_manual"
    | "error";
  latest_version: string | null;
  downloaded_bytes: number;
  total_bytes: number;
  percent: number;
  message: string;
  error: string | null;
  download_path: string | null;
  auto_install?: boolean;
}

export interface UpdateStatusResponse {
  check: UpdateCheckResult | null;
  progress: UpdateProgress;
}

export type ChaldeaSite = "cn" | "global";
export type ChaldeaPreloadState = "idle" | "loading" | "ready" | "deferred";

export interface ChaldeaIpRegion {
  default_site: ChaldeaSite;
  country_code: string | null;
  detected: boolean;
  source: string | null;
}

export interface CapturedChaldeaShare {
  capture_id: string;
  share_input: string;
  kind: "data" | "short_id";
  share_id: number | null;
  quest_id: number | null;
  turns_count: number | null;
  detected_at: number;
}

export interface ChaldeaSiteOption {
  id: ChaldeaSite;
  label: string;
  url: string;
}

export interface ChaldeaBrowserStatus {
  is_open: boolean;
  current_site: ChaldeaSite;
  current_url: string;
  target_share_url?: string | null;
  preload_state?: ChaldeaPreloadState;
  preloaded_url?: string | null;
  mode: "webview" | "browser_app";
  ip_region: ChaldeaIpRegion | null;
  pending_share: CapturedChaldeaShare | null;
  sites: ChaldeaSiteOption[];
}

export interface DebugLogExportResponse {
  filename: string;
  saved_rel_path: string | null;
  entry_count: number;
  content: string;
}



