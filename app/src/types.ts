export type GenerationMode = "t2v" | "first_frame" | "last_frame" | "first_last_frame" | "ref2va";
export type LegacyEngineMode = "text_to_video" | "first_frame" | "last_frame" | "first_last_frame" | "reference";
export type PerformanceProfile = "stable" | "balanced" | "turbo";
export type AttentionMode = "auto" | "sdpa" | "sage2";
export type AccelerationMode = "native" | "comfyui_compat";
export type DeliveryPreset = "auto" | "720p_cover";
export type SamplingPreset = "standard" | "turbo_quality" | "turbo_fast";
export type TurboLoraVariant = "auto" | "ckpt500" | "ckpt850_ema" | "lightx2v_rank21" | "lightx2v_ref_rank20";
export type AssetKind = "picture" | "video" | "audio";
export type WorkspaceSection = "studio" | "projects" | "library" | "models" | "settings" | "diagnostics";
export type AssetRole = "subject" | "scene" | "wardrobe" | "action" | "style" | "composition" | "camera" | "edit" | "continuation" | "voice" | "rhythm" | "original_audio";
export type DialogueKind = "dialogue" | "narration";
export type QaStatus = "pending" | "passed" | "warning" | "failed" | "unknown";

export interface ReferenceAsset {
  id: string;
  kind: AssetKind;
  label: string;
  name: string;
  size: number;
  path?: string;
  storageUri?: string;
  url?: string;
  description?: string;
  role: AssetRole;
  useEmbeddedAudio: boolean;
  durationSeconds?: number;
  width?: number;
  height?: number;
}

export interface SpeakerCue {
  id: string;
  speaker: string;
  voice: string;
  language: string;
  text: string;
  startSeconds: number;
  endSeconds: number;
  kind: DialogueKind;
  cutoff: boolean;
}

export interface Shot {
  id: string;
  project_id?: string;
  position?: number;
  title: string;
  prompt: string;
  mode?: GenerationMode;
  duration: number;
  status: "draft" | "queued" | "running" | "done" | "failed";
  seed: number;
  settings?: Record<string, unknown>;
}

export interface ProjectRecord {
  id: string;
  name: string;
  description?: string;
  settings?: Record<string, unknown>;
  shots?: Shot[];
  created_at?: string;
  updated_at?: string;
}

export interface GenerationRequest {
  mode: GenerationMode;
  prompt: string;
  negative_prompt: string;
  width: number;
  height: number;
  frame_count: number;
  fps: 24;
  steps: number;
  sampling_preset: SamplingPreset;
  turbo_lora_variant?: TurboLoraVariant;
  turbo_lora_strength?: number;
  seed: number;
  first_frame?: string;
  last_frame?: string;
  references: Array<{
    id: string;
    kind: AssetKind;
    path: string;
    label: string;
    role?: AssetRole;
    description?: string;
    use_embedded_audio: boolean;
  }>;
  performance_profile: PerformanceProfile;
  attention_mode?: AttentionMode;
  acceleration_mode?: AccelerationMode;
  model_path?: string;
  video_vae_path?: string;
  audio_vae_path?: string;
  delivery_preset?: DeliveryPreset;
  batch_count: number;
  project_id?: string;
  shot_id?: string;
  metadata: Record<string, unknown>;
}

export interface PromptCompileRequest {
  mode: GenerationMode;
  project_id: string;
  prompt: string;
  frame_count: number;
  assets: Array<{ id: string; kind: AssetKind; label: string; role?: AssetRole; description?: string }>;
  custom_skill_id?: string;
  remote_image_asset_ids?: string[];
  provider:
    | { type: "offline" }
    | {
        type: "openai_compatible";
        base_url?: string;
        model?: string;
        api_key?: string;
        timeout_seconds?: number;
      };
  expand: boolean;
  language: string;
  style_skill?: string;
}

export interface PromptSkillCatalogItem {
  id: string;
  title: string;
  description: string;
  category: string;
  allowed_modes?: GenerationMode[];
}

export interface ProjectAssetRecord {
  id: string;
  project_id: string;
  shot_id?: string | null;
  position: number;
  kind: AssetKind;
  role?: AssetRole | null;
  label?: string | null;
  name: string;
  storage_uri?: string | null;
  path?: string | null;
  description?: string | null;
  use_embedded_audio: boolean;
  size?: number;
  metadata?: Record<string, unknown>;
  created_at?: string;
  updated_at?: string;
}

export interface PromptCompileResponse {
  compiled_prompt: string;
  compiler: string;
  fingerprint: string;
  warnings: string[];
}

export interface JobRecord {
  id: string;
  status: string;
  progress?: number;
  stage?: string;
  created_at?: string;
  updated_at?: string;
  finished_at?: string;
  request?: Partial<GenerationRequest>;
  output?: {
    generated_files?: string[];
    metrics?: Record<string, unknown>;
    effective_profile?: Record<string, unknown>;
  } | null;
  error?: { message?: string } | null;
}

export interface LibraryOutput {
  id: string;
  job_id: string | null;
  project_id?: string | null;
  shot_id?: string | null;
  storage_uri?: string | null;
  path?: string | null;
  audio_path?: string | null;
  thumbnail_path?: string | null;
  thumbnail_url?: string | null;
  qa_status: QaStatus | string;
  favorite: boolean;
  rating: number;
  tags: string[];
  metadata: Record<string, unknown>;
  created_at?: string;
  request?: Partial<GenerationRequest> | null;
}

export interface ModelRecord {
  id?: string;
  name?: string;
  path?: string;
  role?: string;
  family?: string;
  size?: number;
  size_bytes?: number;
  fingerprint?: string;
  hash_mode?: string;
  tensor_count?: number;
  status?: string;
  valid?: boolean;
  compatibility?: string;
  error?: string | null;
  scanned_at?: string;
  metadata?: Record<string, unknown>;
}

export type ModelLibraryLayout = "auto" | "comfyui" | "flat";
export type ModelLibrarySource = "managed" | "environment" | "user";
export type ModelLibraryStatus = "ready" | "empty" | "missing";

export interface ModelLibrary {
  id: string;
  path: string;
  name: string;
  layout: ModelLibraryLayout;
  enabled: boolean;
  read_only: boolean;
  priority: number;
  source: ModelLibrarySource;
  exists: boolean;
  status: ModelLibraryStatus;
  model_count: number;
  can_update: boolean;
  can_remove: boolean;
  can_scaffold: boolean;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface ModelLibraryListResponse {
  items: ModelLibrary[];
  total: number;
  config_error?: string | null;
}

export interface ModelLibraryCreateRequest {
  path: string;
  name?: string;
  layout?: ModelLibraryLayout;
  enabled?: boolean;
  priority?: number;
}

export interface ModelLibraryUpdateRequest {
  name?: string;
  layout?: ModelLibraryLayout;
  enabled?: boolean;
  priority?: number;
}

export interface ModelScanResponse {
  roots: string[];
  missing_roots: string[];
  scanned: number;
  skipped_partial: number;
  skipped_links?: number;
  hash_mode: "none" | "quick" | "sha256";
  models: ModelRecord[];
  errors?: string[];
  engine_validation?: Record<string, unknown>;
}

export interface ModelLibraryDirectoriesResponse {
  created: string[];
  existing: string[];
  failed: string[];
}

export interface ModelCatalogArtifact {
  id: string;
  kind: string;
  canonical_path: string;
  size: number;
  sha256: string;
  urls?: string[];
  required_by?: string[];
  aliases?: string[];
  alternate_artifacts?: Array<[number, string] | { size: number; sha256: string }>;
  source_repository?: string | null;
  source_revision?: string | null;
  source_model_repository?: string | null;
  source_model_revision?: string | null;
  recommended_strength?: number | null;
  supported_modes?: GenerationMode[];
  installation?: {
    artifact_id?: string;
    path?: string;
    source_kind?: ModelLibrarySource;
    source_root_id?: string;
    candidates?: string[];
    candidate_details?: Array<{
      path?: string;
      status?: string;
      source_kind?: ModelLibrarySource;
      source_root_id?: string;
      source_priority?: number;
      size?: number;
      expected_size?: number;
      sha256?: string | null;
    }>;
    status?: string;
    size?: number;
    expected_size?: number;
    sha256?: string | null;
    expected_sha256?: string;
  };
}

export interface ModelCatalogResponse {
  available: boolean;
  manifest_version?: number;
  product_version?: string;
  managed_model_dir?: string;
  installed_bytes?: number;
  total_bytes?: number;
  default_pack_id?: string | null;
  packs: Array<{ id: string; version: string; description: string; files: string[] }>;
  artifacts: ModelCatalogArtifact[];
  official_source?: Record<string, unknown>;
  model_source?: Record<string, unknown>;
}

export interface ModelDownloadRecord {
  id: string;
  status: "queued" | "running" | "completed" | "failed" | "canceled" | string;
  progress: number;
  downloaded_bytes: number;
  total_bytes: number;
  current_artifact?: string | null;
  selected?: ModelCatalogArtifact[];
  artifact_states?: Array<Record<string, unknown>> | null;
  validation?: Record<string, unknown> | null;
  error?: { code?: string; message?: string } | null;
  cancel_requested?: boolean;
  created_at?: string;
  updated_at?: string;
}

export interface ImportedAssetResponse {
  id?: string;
  kind?: AssetKind;
  path: string;
  storage_uri?: string;
  name: string;
  size: number;
  mime_type?: string;
  width?: number;
  height?: number;
  duration_seconds?: number;
  format?: string;
  metadata?: Record<string, unknown>;
}

export interface StorageStatus {
  mode?: "installed" | "portable" | string;
  data_root?: string;
  state_root?: string;
  library_root?: string;
  trash_root?: string;
  managed_model_dir?: string;
  model_root?: string;
  cache_root?: string;
  logs_root?: string;
  backup_root?: string;
  database_path?: string;
  free_bytes?: number;
  total_bytes?: number;
  data_free_bytes?: number;
  data_total_bytes?: number;
  library_free_bytes?: number;
  library_total_bytes?: number;
  portable?: boolean;
  [key: string]: unknown;
}

export interface FirstRunStatus {
  required: boolean;
  accepted: boolean;
  eula_version: string;
  storage_mode: "development" | "installed" | "portable" | string;
  acceptance?: {
    accepted_at?: string;
    application_version?: string;
    region?: string;
  } | null;
  checks: {
    runtime: {
      ok: boolean;
      python: string;
      python_bundled: boolean;
      ffmpeg?: string | null;
      ffprobe?: string | null;
      system_fallback_allowed: boolean;
    };
    webview2: { ok: boolean; active: boolean; message: string };
    hardware: {
      ok: boolean;
      tier: "full_720p" | "stable_480p" | "experimental" | string;
      gpu?: { name?: string; driver_version?: string; memory_total_mib?: number };
      memory_total_bytes: number;
      disk_free_bytes: number;
      disk_total_bytes: number;
      recommended_720p: boolean;
    };
    models: {
      ok: boolean;
      installed: number;
      total: number;
      managed_model_dir: string;
      error?: string | null;
    };
  };
}

export interface DirectorSettings {
  enabled: boolean;
  base_url: string;
  model: string;
  has_api_key: boolean;
}

export interface GpuSettingsDevice {
  index: number;
  uuid: string;
  name: string;
  memory_total_mib: number;
  memory_free_mib: number;
}

export interface GpuSettings {
  selector: string;
  source: string;
  effective_visible_device: string | null;
  logical_device: string;
  selected_device: GpuSettingsDevice | null;
  devices: GpuSettingsDevice[];
  applied: boolean;
  restart_required: boolean;
  reason: string | null;
  single_task_policy: "one_gpu_per_process" | string;
  tensor_parallel: boolean;
}

export interface GpuSettingsUpdate {
  selector: string;
}

export interface DirectorSettingsUpdate {
  enabled: boolean;
  base_url: string;
  model: string;
  api_key?: string;
}

export interface RunningHubSettings {
  enabled: boolean;
  has_api_key: boolean;
  upload_endpoint: string;
}

export interface RunningHubSettingsUpdate {
  enabled: boolean;
  api_key?: string;
}

export interface DirectorProviderTestRequest {
  base_url?: string;
  model?: string;
  api_key?: string;
  timeout_seconds?: number;
}

export interface DirectorProviderTestResponse {
  ok: boolean;
  model: string;
  latency_ms: number;
}

export interface HardwareGpuDevice {
  index: number;
  name: string | null;
  driver_version: string | null;
  utilization_percent: number | null;
  memory_total_mib: number | null;
  memory_used_mib: number | null;
  memory_free_mib: number | null;
  temperature_c: number | null;
  power_draw_w: number | null;
  power_limit_w: number | null;
  fan_percent: number | null;
  graphics_clock_mhz: number | null;
}

export interface HardwareSnapshot {
  timestamp: string;
  platform: string;
  uptime_seconds: number | null;
  cpu: {
    name: string | null;
    usage_percent: number | null;
    logical_cores: number | null;
  };
  memory: {
    total_bytes: number | null;
    used_bytes: number | null;
    available_bytes: number | null;
    usage_percent: number | null;
  };
  disks: Array<{
    name: string;
    path: string;
    total_bytes: number | null;
    used_bytes: number | null;
    free_bytes: number | null;
    usage_percent: number | null;
  }>;
  gpu: {
    available: boolean;
    reason?: string;
    devices: HardwareGpuDevice[];
  };
}
