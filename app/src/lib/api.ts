import type {
  AssetKind,
  DirectorProviderTestRequest,
  DirectorProviderTestResponse,
  DirectorSettings,
  DirectorSettingsUpdate,
  FirstRunStatus,
  GenerationRequest,
  GpuSettings,
  GpuSettingsUpdate,
  HardwareSnapshot,
  ImportedAssetResponse,
  LibraryOutput,
  ModelLibrary,
  ModelLibraryCreateRequest,
  ModelLibraryDirectoriesResponse,
  ModelLibraryListResponse,
  ModelLibraryUpdateRequest,
  ModelRecord,
  ModelCatalogResponse,
  ModelDownloadRecord,
  ModelScanResponse,
  ProjectRecord,
  ProjectAssetRecord,
  PromptCompileRequest,
  PromptCompileResponse,
  PromptSkillCatalogItem,
  RunningHubSettings,
  RunningHubSettingsUpdate,
  Shot,
  StorageStatus,
} from "../types";

type Bootstrap = { apiBase: string; token: string };
type QueryValue = string | number | boolean | null | undefined;

function bootstrap(): Bootstrap | null {
  return window.__H3_BOOTSTRAP__ ?? null;
}

function eventUrl(config: Bootstrap): string {
  const url = new URL("/v1/events", config.apiBase);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.searchParams.set("token", config.token);
  return url.toString();
}

function mediaUrl(jobId: string, mediaIndex: number): string {
  return tokenizedUrl(`/v1/jobs/${encodeURIComponent(jobId)}/media/${mediaIndex}`);
}

function tokenizedUrl(path: string): string {
  const config = bootstrap();
  if (!config) return "";
  const url = new URL(path, config.apiBase);
  url.searchParams.set("token", config.token);
  return url.toString();
}

function assetMediaUrl(assetId: string): string {
  return tokenizedUrl(`/v1/assets/${encodeURIComponent(assetId)}/media`);
}

function libraryOutputMediaUrl(outputId: string): string {
  return tokenizedUrl(`/v1/library/outputs/${encodeURIComponent(outputId)}/media`);
}

function libraryOutputThumbnailUrl(outputId: string): string {
  return tokenizedUrl(`/v1/library/outputs/${encodeURIComponent(outputId)}/thumbnail`);
}

function queryString(values: Record<string, QueryValue>): string {
  const query = new URLSearchParams();
  Object.entries(values).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") query.set(key, String(value));
  });
  const encoded = query.toString();
  return encoded ? `?${encoded}` : "";
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const config = bootstrap();
  if (!config) throw new Error("本地推理服务尚未连接");

  const response = await fetch(`${config.apiBase}${path}`, {
    ...init,
    cache: init?.cache ?? "no-store",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${config.token}`,
      ...init?.headers,
    },
  });
  if (!response.ok) {
    const raw = await response.text();
    let detail = raw;
    try {
      const parsed = JSON.parse(raw) as { detail?: string | { message?: string } };
      detail = typeof parsed.detail === "string" ? parsed.detail : parsed.detail?.message ?? raw;
    } catch {
      // Preserve non-JSON error bodies for diagnostics.
    }
    throw new Error(detail || `请求失败 (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export const h3Api = {
  health: () => request<{ status: string; engine: "ready" | "unavailable"; version: string }>("/v1/health"),
  firstRun: () => request<FirstRunStatus>("/v1/first-run"),
  acceptFirstRun: (payload: { accept_eula: boolean; accept_region: boolean; region: string }) =>
    request<FirstRunStatus>("/v1/first-run/accept", { method: "POST", body: JSON.stringify(payload) }),
  capabilities: () => request<Record<string, unknown>>("/v1/capabilities"),
  models: () => request<{ items: ModelRecord[]; total: number }>("/v1/models"),
  modelCatalog: () => request<ModelCatalogResponse>("/v1/models/catalog"),
  createModelDownload: (payload: { artifact_ids?: string[]; pack_id?: string; mode?: string; endpoint?: string }) =>
    request<ModelDownloadRecord>("/v1/models/downloads", { method: "POST", body: JSON.stringify(payload) }),
  getModelDownload: (id: string) => request<ModelDownloadRecord>(`/v1/models/downloads/${encodeURIComponent(id)}`),
  cancelModelDownload: (id: string) => request<ModelDownloadRecord>(`/v1/models/downloads/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  modelLibraries: () => request<ModelLibraryListResponse>("/v1/model-libraries"),
  createModelLibrary: (payload: ModelLibraryCreateRequest) =>
    request<ModelLibrary>("/v1/model-libraries", { method: "POST", body: JSON.stringify(payload) }),
  updateModelLibrary: (id: string, payload: ModelLibraryUpdateRequest) =>
    request<ModelLibrary>(`/v1/model-libraries/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteModelLibrary: (id: string) =>
    request<void>(`/v1/model-libraries/${encodeURIComponent(id)}`, { method: "DELETE" }),
  scanModelLibrary: (id: string, hashMode: "none" | "quick" | "sha256" = "quick") =>
    request<ModelScanResponse>(`/v1/model-libraries/${encodeURIComponent(id)}/scan`, {
      method: "POST",
      body: JSON.stringify({ hash_mode: hashMode }),
    }),
  createModelLibraryDirectories: (id: string, directories?: string[]) =>
    request<ModelLibraryDirectoriesResponse>(`/v1/model-libraries/${encodeURIComponent(id)}/directories`, {
      method: "POST",
      body: JSON.stringify({ directories }),
    }),
  diagnostics: () => request<Record<string, unknown>>("/v1/diagnostics"),
  systemMetrics: () => request<HardwareSnapshot>("/v1/system/metrics"),
  storage: () => request<StorageStatus>("/v1/storage"),
  storageMigrationPreflight: (targetRoot: string) => request<Record<string, unknown>>("/v1/storage/migration/preflight", {
    method: "POST",
    body: JSON.stringify({ target_root: targetRoot }),
  }),
  migrateStorage: (targetRoot: string) => request<Record<string, unknown>>("/v1/storage/migrate", {
    method: "POST",
    body: JSON.stringify({ target_root: targetRoot }),
  }),
  listBackups: () => request<{ items: Array<Record<string, unknown>>; count?: number } | Array<Record<string, unknown>>>("/v1/backups"),
  createBackup: () => request<Record<string, unknown>>("/v1/backups", { method: "POST" }),
  restoreBackup: (id: string) => request<Record<string, unknown>>(`/v1/backups/${encodeURIComponent(id)}/restore`, { method: "POST" }),
  scanRecovery: () => request<Record<string, unknown>>("/v1/recovery/scan"),
  gpuSettings: () => request<GpuSettings>("/v1/settings/gpu"),
  updateGpuSettings: (payload: GpuSettingsUpdate) =>
    request<GpuSettings>("/v1/settings/gpu", { method: "PUT", body: JSON.stringify(payload) }),
  directorSettings: () => request<DirectorSettings>("/v1/settings/director"),
  updateDirectorSettings: (payload: DirectorSettingsUpdate) =>
    request<DirectorSettings>("/v1/settings/director", { method: "PUT", body: JSON.stringify(payload) }),
  deleteDirectorSettings: () => request<DirectorSettings>("/v1/settings/director", { method: "DELETE" }),
  testDirectorSettings: (payload: DirectorProviderTestRequest) =>
    request<DirectorProviderTestResponse>("/v1/settings/director/test", { method: "POST", body: JSON.stringify(payload) }),
  runningHubSettings: () => request<RunningHubSettings>("/v1/settings/runninghub"),
  updateRunningHubSettings: (payload: RunningHubSettingsUpdate) =>
    request<RunningHubSettings>("/v1/settings/runninghub", { method: "PUT", body: JSON.stringify(payload) }),
  deleteRunningHubSettings: () => request<RunningHubSettings>("/v1/settings/runninghub", { method: "DELETE" }),
  scanModels: (hashMode: "none" | "quick" | "sha256" = "quick", paths?: string[]) =>
    request<ModelScanResponse>("/v1/models/scan", { method: "POST", body: JSON.stringify({ hash_mode: hashMode, paths }) }),
  splitGrid: (inputPath: string, projectId?: string) =>
    request<{ items: Array<{ id: string; row: number; column: number; path: string; width: number; height: number; suggested_label: string }> }>(
      "/v1/assets/grid-split",
      { method: "POST", body: JSON.stringify({ input_path: inputPath, project_id: projectId }) },
    ),
  importAsset: (file: File, options?: { projectId?: string; shotId?: string; kind?: AssetKind }) =>
    request<ImportedAssetResponse>("/v1/assets/import", {
      method: "POST",
      headers: {
        "Content-Type": file.type || "application/octet-stream",
        "X-H3-Filename": encodeURIComponent(file.name),
        ...(options?.projectId ? { "X-H3-Project-Id": options.projectId } : {}),
        ...(options?.shotId ? { "X-H3-Shot-Id": options.shotId } : {}),
        ...(options?.kind ? { "X-H3-Asset-Kind": options.kind } : {}),
      },
      body: file,
    }),
  importLocalAsset: (sourcePath: string, options?: { projectId?: string; shotId?: string; kind?: AssetKind }) =>
    request<ImportedAssetResponse>("/v1/assets/import-local", {
      method: "POST",
      body: JSON.stringify({
        source_path: sourcePath,
        project_id: options?.projectId,
        shot_id: options?.shotId,
        kind: options?.kind,
      }),
    }),
  compilePrompt: (payload: PromptCompileRequest) =>
    request<PromptCompileResponse>("/v1/prompts/compile", { method: "POST", body: JSON.stringify(payload) }),
  promptSkills: () => request<{ items: PromptSkillCatalogItem[] }>("/v1/prompts/custom-skills"),
  promptStyles: () => request<{ items: Array<{ id: string; label?: string; name?: string; description?: string }> } | Array<{ id: string; label?: string; name?: string; description?: string }>>("/v1/prompts/styles"),
  createJob: (payload: GenerationRequest) => request<{ id: string }>("/v1/jobs", { method: "POST", body: JSON.stringify(payload) }),
  listJobs: () => request<{ items: unknown[]; count: number }>("/v1/jobs"),
  listEvents: (limit = 300, afterSequence = 0) =>
    request<{ items: Array<Record<string, unknown>>; count: number; last_sequence: number }>(
      `/v1/events/history?limit=${limit}&after_sequence=${afterSequence}`,
    ),
  cancelJob: (id: string) => request<unknown>(`/v1/jobs/${id}/cancel`, { method: "POST" }),
  retryJob: (id: string) => request<unknown>(`/v1/jobs/${id}/retry`, { method: "POST" }),
  listProjects: () => request<{ items: ProjectRecord[]; count?: number } | ProjectRecord[]>("/v1/projects"),
  createProject: (payload: Pick<ProjectRecord, "name"> & Partial<ProjectRecord>) =>
    request<ProjectRecord>("/v1/projects", { method: "POST", body: JSON.stringify(payload) }),
  getProject: (id: string) => request<ProjectRecord>(`/v1/projects/${encodeURIComponent(id)}`),
  updateProject: (id: string, payload: Partial<ProjectRecord>) =>
    request<ProjectRecord>(`/v1/projects/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteProject: (id: string) => request<void>(`/v1/projects/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listShots: (projectId: string) => request<{ items: Shot[]; count?: number } | Shot[]>(`/v1/projects/${encodeURIComponent(projectId)}/shots`),
  createShot: (projectId: string, payload: Partial<Shot>) =>
    request<Shot>(`/v1/projects/${encodeURIComponent(projectId)}/shots`, { method: "POST", body: JSON.stringify(payload) }),
  updateShot: (projectId: string, shotId: string, payload: Partial<Shot>) =>
    request<Shot>(`/v1/projects/${encodeURIComponent(projectId)}/shots/${encodeURIComponent(shotId)}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteShot: (projectId: string, shotId: string) =>
    request<void>(`/v1/projects/${encodeURIComponent(projectId)}/shots/${encodeURIComponent(shotId)}`, { method: "DELETE" }),
  listProjectAssets: (projectId: string) => request<{ items: ProjectAssetRecord[]; count?: number } | ProjectAssetRecord[]>(`/v1/projects/${encodeURIComponent(projectId)}/assets`),
  updateAsset: (
    assetId: string,
    payload: Partial<Pick<ProjectAssetRecord, "position" | "role" | "label" | "description" | "use_embedded_audio" | "shot_id" | "metadata">>,
    keepalive = false,
  ) => request<ProjectAssetRecord>(`/v1/assets/${encodeURIComponent(assetId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
    keepalive,
  }),
  deleteAsset: (assetId: string, deleteFile = false) =>
    request<void>(`/v1/assets/${encodeURIComponent(assetId)}${queryString({ delete_file: deleteFile })}`, { method: "DELETE" }),
  listLibrary: (filters: { q?: string; favorite?: boolean; ratingMin?: number; tag?: string; qaStatus?: string; projectId?: string; sort?: "created_desc"; limit?: number; offset?: number } = {}) =>
    request<{ items: LibraryOutput[]; count?: number } | LibraryOutput[]>(`/v1/library/outputs${queryString({
      q: filters.q,
      favorite: filters.favorite,
      rating_min: filters.ratingMin,
      tag: filters.tag,
      qa_status: filters.qaStatus,
      project_id: filters.projectId,
      sort: filters.sort,
      limit: filters.limit ?? 200,
      offset: filters.offset ?? 0,
    })}`),
  updateLibraryOutput: (id: string, payload: { favorite?: boolean; rating?: number; tags?: string[] }) =>
    request<LibraryOutput>(`/v1/library/outputs/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(payload) }),
  deleteLibraryOutput: (id: string, strategy: "record" | "trash" | "permanent") =>
    request<void>(`/v1/library/outputs/${encodeURIComponent(id)}${queryString({ strategy })}`, { method: "DELETE" }),
  exportProjectUrl: (id: string) => {
    const config = bootstrap();
    if (!config) return "";
    const url = new URL(`/v1/projects/${encodeURIComponent(id)}/export`, config.apiBase);
    url.searchParams.set("token", config.token);
    return url.toString();
  },
  importProject: (file: File) => request<ProjectRecord>("/v1/projects/import", {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream", "X-H3-Filename": encodeURIComponent(file.name) },
    body: file,
  }),
  assetMediaUrl,
  libraryOutputMediaUrl,
  libraryOutputThumbnailUrl,
  mediaUrl,
  subscribeEvents: (onEvent: (event: Record<string, unknown>) => void, onError?: (error: Event) => void) => {
    const config = bootstrap();
    if (!config) throw new Error("本地推理服务尚未连接");
    const socket = new WebSocket(eventUrl(config));
    socket.addEventListener("message", (message) => {
      try {
        onEvent(JSON.parse(String(message.data)) as Record<string, unknown>);
      } catch {
        // Ignore malformed event frames while keeping the queue stream alive.
      }
    });
    if (onError) {
      socket.addEventListener("error", onError);
      socket.addEventListener("close", onError);
    }
    return () => socket.close(1000, "ui_dispose");
  },
};
