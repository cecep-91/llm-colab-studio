export type EngineId = "vllm" | "sglang" | "llama_cpp" | "polystrata";

export type GpuTier = "G4" | "H100" | "A100" | "L4" | "T4";

export interface CuratedModel {
  id: string;
  name: string;
  badge: string;
  summary: string;
  weights: string;
  gated?: boolean;
}

export interface GgufQuantOption {
  quant: string;
  filename: string;
  primary_file: string;
  shard_count: number;
  size_gib: number | null;
  bits_per_weight: number | null;
}

export interface SafetensorsVariantOption {
  path: string;
  label: string;
  shard_count: number;
  size_gib: number | null;
  has_config: boolean;
  detected_bits: number | null;
  precision_label: string | null;
  quant_method: string | null;
  fp8_kv_calibrated: boolean;
  arch_known: boolean;
  arch_summary: string | null;
  kv_params: ModelKvParams | null;
  max_position_embeddings: number | null;
}

export interface ModelKvParams {
  num_hidden_layers: number;
  full_attention_layers: number;
  linear_attention_layers: number;
  num_key_value_heads: number;
  head_dim: number;
  is_mla?: boolean;
  mla_kv_dim?: number | null;
  fp8_kv_calibrated: boolean;
  linear_state_gib_per_seq: number;
  quant_method: string | null;
  is_moe: boolean;
  active_param_ratio: number;
  num_experts_per_tok: number | null;
  num_local_experts: number | null;
}

export interface ModelInspection {
  verified: boolean;
  exists: boolean;
  gated: boolean;
  model_id: string;
  subpath?: string;
  subpath_found?: boolean | null;
  format: "gguf" | "safetensors" | "unknown";
  has_gguf?: boolean;
  has_safetensors?: boolean;
  recommended_engine: EngineId;
  detected_bits: number | null;
  precision_label: string | null;
  weights_gib: number | null;
  has_multiple_quants: boolean;
  gguf_quants: GgufQuantOption[];
  gguf_folders?: string[];
  mmproj_files?: string[];
  selected_gguf_quant: string | null;
  safetensors_variants?: SafetensorsVariantOption[];
  selected_safetensors_path?: string | null;
  arch_known: boolean;
  arch_summary: string | null;
  kv_params: ModelKvParams | null;
  max_position_embeddings: number | null;
  warnings: string[];
  error: string | null;
}

export interface RamOffloadPlan {
  supported: boolean | "unknown";
  mode: "weight_layers" | "cpu_offload_gb" | "kv_hicache" | "expert_tier" | null;
  needed: boolean;
  offload_gib: number | null;
  recommended_gpu_layers: number | null;
  recommended_flag: string | null;
  host_ram_gib: number | null;
  fits_with_offload: boolean | null;
  reason: string;
}

export interface TokenSpeedEstimate {
  experimental: boolean;
  known: boolean;
  decode_tps_low: number | null;
  decode_tps_high: number | null;
  bottleneck: "hbm_bandwidth" | "ram_offload_pcie" | "unknown";
  note: string;
}

export interface ConcurrencyResult {
  known: boolean;
  estimate_source?: "curated" | "hf_safetensors" | "hf_gguf" | "unknown";
  unknown_reason?: string | null;
  engine?: EngineId;
  gpu_tier: string;
  total_vram_gib: number;
  usable_vram_gib: number;
  weights_gib: number | null;
  total_model_weights_gib?: number | null;
  overhead_gib: number | null;
  kv_pool_gib: number | null;
  kv_dtype_label: string;
  kv_per_session_gib: number | null;
  recommended_seqs: number | null;
  used_kv_gib: number | null;
  spare_usable_gib: number | null;
  fits_on_gpu?: boolean | null;
  by_gpu: Record<string, number>;
  ram_offload?: RamOffloadPlan;
  token_speed_estimate?: TokenSpeedEstimate;
}

export interface LaunchFlagSpec {
  flag: string;
  aliases: string[];
  type: "bool" | "int" | "float" | "enum" | "model" | "gguf_file" | "served_name";
  min: number | null;
  max: number | null;
  choices: string[] | null;
  managed: boolean;
  description: string;
}

export interface EngineFlagsSchema {
  binary: string[];
  flags: LaunchFlagSpec[];
  managed_flags: string[];
  protected_flags: string[];
}

export interface LaunchCommandSchema {
  engines: Record<EngineId, EngineFlagsSchema>;
  protected_flags: string[];
  forbidden_operators: string[];
  canonical_command?: string;
  current_engine?: EngineId;
  current_command?: string;
}

export interface ParsedLaunchCommand {
  valid: boolean;
  engine: EngineId;
  model: string;
  gguf_file: string | null;
  served_model_name: string | null;
  max_model_len: number | null;
  max_num_seqs: number | null;
  extra_args: string;
  extra_argv: string[];
  argv: string[];
  canonical_command: string;
}

export interface LaunchCommandValidateResponse {
  valid: boolean;
  parsed: ParsedLaunchCommand;
}

export interface ModelInspectResponse {
  inspection: ModelInspection;
  concurrency: ConcurrencyResult;
}

export interface RuntimeConfig {
  autostart: boolean;
  session_name: string;
  engine?: EngineId;
  gpu_chain: string[];
  high_mem: boolean;
  strict_hardware: boolean;
  model: string;
  model_subpath?: string;
  gguf_file?: string;
  gguf_quant?: string;
  mmproj_file?: string;
  enable_vision?: boolean;
  served_model_name: string;
  max_model_len: number;
  auto_concurrency: boolean;
  max_num_seqs: number;
  enable_ram_offload?: boolean;
  extra_vllm_args: string;
  extra_sglang_args?: string;
  extra_llama_args?: string;
  extra_polystrata_args?: string;
  model_meta?: ModelInspection | null;
  retry_interval_sec: number;
  auto_ping_enabled: boolean;
  auto_ping_interval_sec: number;
  min_cu_floor: number;
  auto_stop_on_floor: boolean;
  idle_stop_enabled: boolean;
  idle_stop_minutes: number;
  max_session_hours: number;
  max_session_cu_spend: number;
  auto_tunnel: boolean;
  local_port: number;
}

export interface GpuMetrics {
  name: string;
  mem_used_mib: number;
  mem_total_mib: number;
  util_pct: number;
  mem_util_pct: number;
  temp_c: number;
  power_w: number;
  power_limit_w: number;
  compute_cap: number;
}

export interface VmMetrics {
  cpu_count?: number;
  load_1m?: number;
  load_5m?: number;
  ram_used_gib?: number;
  ram_total_gib?: number;
  disk_used_gib?: number;
  disk_total_gib?: number;
  uptime_sec?: number;
}

export interface TelemetryPoint {
  ts: number;
  time: string;
  vram_pct: number;
  gpu_util_pct: number;
  ram_pct: number;
  temp_c: number;
  ping_ms: number;
}

export interface ColabSessionItem {
  name: string;
  endpoint: string;
  hardware?: string;
  shape?: string;
  region?: string | null;
}

export interface CostGuardState {
  session_started_ts: number | null;
  session_start_cu: number | null;
  last_active_ts: number | null;
  idle_minutes: number;
  session_cu_spent: number;
  session_hours: number;
  last_trigger_reason: string | null;
}

export interface MeasuredTokenSpeed {
  measured_tps: number | null;
  completion_tokens: number | null;
  prompt_tokens?: number | null;
  latency_ms: number | null;
  measured_at: number | null;
  experimental?: boolean;
}

export interface GpuAvailability {
  checked: boolean;
  subscription_tier: string;
  eligible_gpus: string[];
  supported_gpus: Partial<Record<GpuTier, boolean>> & Record<string, boolean>;
  all_gpus?: Partial<Record<GpuTier, boolean>> & Record<string, boolean>;
  has_any_supported_gpu: boolean;
  can_launch: boolean;
  reason: string | null;
}

export interface AuditEntry {
  id: number;
  actor: string;
  action: string;
  detail: string;
  created_at: string;
}

/** User-submitted background actions still running on the server (from /api/state). */
export interface PendingActions {
  refresh: boolean;
  ping: boolean;
  deploy: boolean;
  stop_session: boolean;
}

export interface AppSnapshot {
  viewer: { id: string; email: string; is_superuser: boolean };
  pending_actions?: PendingActions;
  colab_installed: boolean;
  locked_precision: { id: string; label: string; kv_cache_dtype: string; min_vram_gb: number };
  curated_models: CuratedModel[];
  concurrency: ConcurrencyResult;
  launch_command_preview?: string;
  allowed_launch_args?: LaunchCommandSchema;
  env: {
    public_proxy_url: string;
    public_url: string | null;
    has_vllm_api_key: boolean;
    has_hf_token: boolean;
    colab_auth: string;
  };
  config: RuntimeConfig;
  audits: AuditEntry[];
  state: {
    auto_enabled: boolean;
    phase: string;
    last_check_ts: number | null;
    next_retry_ts: number | null;
    assign_attempts: number;
    account: { auth_provider?: string; email?: string; expires_in?: string };
    colab_tos_required: boolean;
    colab_tos_detail: string | null;
    gpu_availability: GpuAvailability;
    usage: {
      balance_cu: number | null;
      usage_rate_hr: number | null;
      active_assignments: number;
      estimated_hours_left: number | null;
      rate_estimated?: boolean;
    };
    sessions: ColabSessionItem[];
    region: string | null;
    cost_guard: CostGuardState;
    token_speed?: MeasuredTokenSpeed | null;
    keepalive: {
      last_ping_ts: number | null;
      ping_count: number;
      latency_ms: number | null;
      status: string;
    };
    remote: {
      gpu: GpuMetrics | null;
      vm: VmMetrics;
      vllm_alive: boolean;
      vllm_ready: boolean;
      vllm_pid: number | null;
      models: string[];
      log_tail: string;
    };
    telemetry_history: TelemetryPoint[];
    tunnel: {
      running: boolean;
      local_url: string | null;
      bind_hosts: string[];
      pid: number | null;
    };
    oauth_flow: {
      pending: boolean;
      auth_url: string | null;
      error: string | null;
    };
    engine_stopped_by_user?: boolean;
    events: Array<{ time: string; level: string; msg: string }>;
    last_error: string | null;
  };
}

export interface RemoteProcessInfo {
  pid: number;
  cpu_pct: number;
  rss_mib: number;
  elapsed: string;
  cmd: string;
}

export interface DevCliTraceEntry {
  ts: number;
  time: string;
  cmd: string;
  returncode: number | null;
  duration_ms: number;
  status: "ok" | "error" | "timeout" | string;
  detail: string;
}

export interface DevSnapshot {
  ts: number;
  phase: string;
  engine: EngineId;
  model: string;
  gguf_file: string;
  served_model_name: string;
  session_name: string;
  session: ColabSessionItem | null;
  tunnel: {
    running: boolean;
    local_url: string | null;
    bind_hosts: string[];
    pid: number | null;
  };
  keepalive: {
    last_ping_ts: number | null;
    ping_count: number;
    latency_ms: number | null;
    status: string;
  };
  last_error: string | null;
  consecutive_deploy_failures: number;
  launch_command: string;
  gpu: GpuMetrics | null;
  vm: VmMetrics;
  vllm_alive: boolean;
  vllm_ready: boolean;
  vllm_pid: number | null;
  vllm_cmdline: string;
  models: string[];
  heartbeat_ts: number | null;
  log_tail: string;
  log_size_bytes: number;
  engine_log_tail: string;
  engine_log_size_bytes: number;
  active_processes: RemoteProcessInfo[];
  workspace: {
    entries: Array<{ name: string; type: "dir" | "file"; size_mib: number | null }>;
    models: Array<{ name: string; size_gib: number }>;
    venvs: Record<string, boolean>;
  };
  events: Array<{ time: string; level: string; msg: string }>;
  cli_trace: DevCliTraceEntry[];
}
