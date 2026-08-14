import {
  ArrowDown,
  ArrowUp,
  Boxes,
  ChevronRight,
  CircleAlert,
  FileText,
  Film,
  FolderKanban,
  GripVertical,
  Image as ImageIcon,
  ImagePlus,
  Images,
  Layers3,
  LoaderCircle,
  Music2,
  Play,
  RefreshCw,
  Upload,
  Video,
  WandSparkles,
  X,
} from "lucide-react";
import { isTauri } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import {
  type ChangeEvent,
  type DragEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { h3Api } from "../lib/api";
import { selectedModelIsValid } from "../lib/modelSelection";
import { getStudioModelReadiness } from "../lib/modelReadiness";
import {
  ASSET_ROLES,
  durationForFrameCount,
  frameCountForDuration,
  isPreviewableVideoPath,
  kindForFile,
  kindForPath,
  labelFor,
  MODE_OPTIONS,
  referenceValidation,
  relabelAssets,
  RESOLUTIONS,
  resolutionSize,
  type ResolutionValue,
} from "../lib/product";
import {
  appendMediaDescriptions,
  MAX_REMOTE_PROMPT_IMAGES,
  promptCompileAssetsForMode,
  promptCompileImages,
} from "../lib/promptCompile";
import { buildRef2vaGuidancePrompt } from "../lib/ref2vaPromptSkill";
import { buildStudioGenerationRequest } from "../lib/studioRequest";
import {
  clampStudioLoraStrength,
  clampStudioSteps,
  defaultStudioLoraForMode,
  persistableStudioDraft,
  readStudioDraft,
  studioModelSelectionFromDraft,
  STUDIO_DRAFT_VERSION,
  STUDIO_DURATION_MAX,
  STUDIO_DURATION_MIN,
  STUDIO_LORA_STRENGTH_MAX,
  STUDIO_LORA_STRENGTH_MIN,
  STUDIO_LORA_OPTIONS,
  STUDIO_STEPS_MAX,
  STUDIO_STEPS_MIN,
  studioLoraChoiceAllowedForMode,
  studioLoraChoiceForBackend,
  studioLoraOptionsForMode,
  studioDraftKey,
  type StudioDraft,
  type StudioLoraChoice,
} from "../lib/studioPolicy";
import type {
  AssetKind,
  AssetRole,
  DirectorSettings,
  GenerationMode,
  GenerationRequest,
  ImportedAssetResponse,
  JobRecord,
  LibraryOutput,
  ModelLibrary,
  ModelCatalogResponse,
  ModelRecord,
  ProjectAssetRecord,
  PromptSkillCatalogItem,
  RunningHubSettings,
  ReferenceAsset,
} from "../types";
import { formatBytes, IconButton, QueuePanel, ResultPreview } from "./common";

const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "avif"];
const VIDEO_EXTENSIONS = ["mp4", "mov", "mkv", "webm", "avi", "m4v"];
const AUDIO_EXTENSIONS = ["wav", "mp3", "flac", "m4a", "aac", "ogg"];
const ALL_MEDIA_EXTENSIONS = [...IMAGE_EXTENSIONS, ...VIDEO_EXTENSIONS, ...AUDIO_EXTENSIONS];
const VRAM_CAUTION_PIXELS = 1344 * 768;
const STUDIO_USAGE_METADATA_KEY = "h3_studio_usage";
const MAIN_MODES = ["t2v", "first_frame", "first_last_frame", "ref2va"] as const;
const MODE_ICONS = {
  t2v: FileText,
  first_frame: ImageIcon,
  first_last_frame: Images,
  ref2va: Layers3,
} satisfies Record<(typeof MAIN_MODES)[number], typeof Film>;

const arrayPayload = <T,>(value: { items: T[] } | T[]): T[] => Array.isArray(value) ? value : value.items;

const defaultRole = (kind: AssetKind): AssetRole => kind === "audio" ? "rhythm" : kind === "video" ? "action" : "subject";
const normalizedPath = (value: string | null | undefined) => value?.replace(/\\/g, "/").toLowerCase() ?? "";
const timestamp = (value: string | null | undefined) => {
  const parsed = Date.parse(value ?? "");
  return Number.isFinite(parsed) ? parsed : 0;
};

const assetFromImported = (
  imported: ImportedAssetResponse,
  expectedKind: AssetKind,
  fallback?: ReferenceAsset | null,
): ReferenceAsset => {
  if (!imported.id) throw new Error("素材导入成功但缺少资产标识");
  const kind = imported.kind ?? expectedKind;
  return {
    id: imported.id,
    kind,
    label: fallback?.label ?? labelFor(kind, 1),
    name: imported.name,
    size: imported.size,
    path: imported.path,
    storageUri: imported.storage_uri,
    url: h3Api.assetMediaUrl(imported.id),
    description: fallback?.description,
    role: fallback?.role ?? defaultRole(kind),
    useEmbeddedAudio: fallback?.useEmbeddedAudio ?? false,
    durationSeconds: imported.duration_seconds,
    width: imported.width,
    height: imported.height,
  };
};

const assetFromRecord = (record: ProjectAssetRecord, fallback?: ReferenceAsset | null): ReferenceAsset => {
  const metadata = record.metadata ?? {};
  const numberMetadata = (key: string) => typeof metadata[key] === "number" ? metadata[key] as number : undefined;
  return {
    id: record.id,
    kind: record.kind,
    label: record.label ?? fallback?.label ?? labelFor(record.kind, 1),
    name: record.name,
    size: record.size ?? fallback?.size ?? 0,
    path: record.path ?? undefined,
    storageUri: record.storage_uri ?? undefined,
    url: h3Api.assetMediaUrl(record.id),
    description: record.description ?? fallback?.description,
    role: record.role ?? fallback?.role ?? defaultRole(record.kind),
    useEmbeddedAudio: record.use_embedded_audio ?? fallback?.useEmbeddedAudio ?? false,
    durationSeconds: numberMetadata("duration_seconds") ?? fallback?.durationSeconds,
    width: numberMetadata("width") ?? fallback?.width,
    height: numberMetadata("height") ?? fallback?.height,
  };
};

const matchingAssetRecord = (records: ProjectAssetRecord[], asset: ReferenceAsset) => records.find((record) =>
  record.id === asset.id
  || (asset.storageUri && record.storage_uri === asset.storageUri)
  || (asset.path && normalizedPath(record.path) === normalizedPath(asset.path)),
);

const resolutionControlLabel = (value: string) => {
  const { width, height, pixels } = resolutionSize(value);
  const aspect = width === height ? "1:1" : width < height ? "9:16" : "16:9";
  const configuredMegapixels = RESOLUTIONS.find((item) => item.value === value)?.megapixels;
  return `${aspect} · ${configuredMegapixels ?? (pixels / 1_000_000).toFixed(2)} MP · ${width} × ${height}`;
};

const displayAssetLabel = (label: string) => {
  const match = label.match(/^<([^>]+?)\s+(\d+)>$/);
  return match ? `${match[1]} ${match[2].padStart(2, "0")}` : label.replace(/[<>]/g, "");
};

type AssetPatch = Partial<Pick<ProjectAssetRecord,
  "position" | "role" | "label" | "description" | "use_embedded_audio" | "shot_id" | "metadata"
>>;

type StudioAssetUsage = {
  first_frame: boolean;
  last_frame: boolean;
  reference_position: number | null;
};

const studioAssetUsage = (record: ProjectAssetRecord): StudioAssetUsage | null => {
  const value = record.metadata?.[STUDIO_USAGE_METADATA_KEY];
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const usage = value as Record<string, unknown>;
  const referencePosition = typeof usage.reference_position === "number"
    && Number.isInteger(usage.reference_position)
    && usage.reference_position >= 0
    ? usage.reference_position
    : null;
  return {
    first_frame: usage.first_frame === true,
    last_frame: usage.last_frame === true,
    reference_position: referencePosition,
  };
};

export interface StudioReusePreset {
  nonce: number;
  request: Partial<GenerationRequest>;
}

const hydrateAsset = (asset: ReferenceAsset | null | undefined): ReferenceAsset | null => {
  if (!asset) return null;
  const url = asset.storageUri ? h3Api.assetMediaUrl(asset.id) : undefined;
  return { ...asset, url };
};

const modeLabel = (mode: GenerationMode) => {
  if (mode === "first_frame" || mode === "last_frame") return "图生视频";
  if (mode === "first_last_frame") return "首尾帧生成视频";
  if (mode === "ref2va") return "多模态";
  return "文生视频";
};

const modeSummary = (mode: GenerationMode) => {
  if (mode === "last_frame") return "尾帧收束";
  return MODE_OPTIONS.find((item) => item.id === mode)?.description ?? "";
};

const retriedMediaUrl = (url: string, version: number) => {
  if (!version) return url;
  const next = new URL(url, window.location.href);
  next.searchParams.set("h3_retry", String(version));
  return next.toString();
};

export function StudioView({
  ready,
  serviceReady,
  jobs,
  refreshJobs,
  currentProjectId,
  currentProjectName,
  reusePreset,
  onReuseConsumed,
  onOpenProjects,
  onOpenModels,
  onNotice,
}: {
  ready: boolean;
  serviceReady: boolean;
  jobs: JobRecord[];
  refreshJobs: () => Promise<void>;
  currentProjectId: string;
  currentProjectName: string;
  reusePreset?: StudioReusePreset | null;
  onReuseConsumed?: () => void;
  onOpenProjects: () => void;
  onOpenModels: () => void;
  onNotice: (message: string) => void;
}) {
  const initialDraft = useRef(readStudioDraft(currentProjectId)).current;
  const initialModelSelection = useRef(studioModelSelectionFromDraft(initialDraft)).current;
  const initialMode = initialDraft.mode ?? "ref2va";
  const [mode, setMode] = useState<GenerationMode>(initialMode);
  const [prompt, setPrompt] = useState(initialDraft.prompt ?? "");
  const [firstFrame, setFirstFrame] = useState<ReferenceAsset | null>(() => hydrateAsset(initialDraft.firstFrame));
  const [lastFrame, setLastFrame] = useState<ReferenceAsset | null>(() => hydrateAsset(initialDraft.lastFrame));
  const [references, setReferences] = useState<ReferenceAsset[]>(() => relabelAssets(
    (initialDraft.references ?? []).map(hydrateAsset).filter((asset): asset is ReferenceAsset => Boolean(asset)),
  ));
  const [loraChoice, setLoraChoice] = useState<StudioLoraChoice>(initialDraft.loraChoice ?? defaultStudioLoraForMode(initialMode));
  const [loraNeedsConfirmation, setLoraNeedsConfirmation] = useState(false);
  const [turboLoraStrength, setTurboLoraStrength] = useState(initialDraft.turboLoraStrength ?? 0.75);
  const [resolution, setResolution] = useState<ResolutionValue>(
    initialDraft.resolution && RESOLUTIONS.some((item) => item.value === initialDraft.resolution)
      ? initialDraft.resolution as ResolutionValue
      : "544×960",
  );
  const [duration, setDuration] = useState(initialDraft.duration ?? 5);
  const [steps, setSteps] = useState(initialDraft.steps ?? 4);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [promptSkillOpen, setPromptSkillOpen] = useState(false);
  const [promptGuidance, setPromptGuidance] = useState("");
  const [isCompilingPrompt, setIsCompilingPrompt] = useState(false);
  const [promptSkills, setPromptSkills] = useState<PromptSkillCatalogItem[]>([]);
  const [promptSkillsError, setPromptSkillsError] = useState<string | null>(null);
  const [selectedPromptSkill, setSelectedPromptSkill] = useState(initialDraft.customSkillId ?? "h3-personal-video-director");
  const [analyzeImages, setAnalyzeImages] = useState(initialDraft.analyzeImages ?? false);
  const [modelPath, setModelPath] = useState(initialModelSelection.modelPath);
  const [videoVaePath, setVideoVaePath] = useState(initialModelSelection.videoVaePath);
  const [audioVaePath, setAudioVaePath] = useState(initialModelSelection.audioVaePath);
  const [selectedPromptImageIds, setSelectedPromptImageIds] = useState<string[] | null>(null);
  const [directorSettings, setDirectorSettings] = useState<DirectorSettings | null>(null);
  const [runningHubSettings, setRunningHubSettings] = useState<RunningHubSettings | null>(null);
  const [latestLibraryOutput, setLatestLibraryOutput] = useState<LibraryOutput | null>(null);
  const [latestOutputState, setLatestOutputState] = useState<"loading" | "ready" | "empty" | "error">("loading");
  const [latestOutputVersion, setLatestOutputVersion] = useState(0);
  const [modelCatalog, setModelCatalog] = useState<ModelCatalogResponse | null>(null);
  const [modelCatalogError, setModelCatalogError] = useState<string | null>(null);
  const [modelInventory, setModelInventory] = useState<ModelRecord[]>([]);
  const [modelLibraries, setModelLibraries] = useState<ModelLibrary[]>([]);
  const [modelInventoryLoaded, setModelInventoryLoaded] = useState(false);
  const [modelInventoryError, setModelInventoryError] = useState<string | null>(null);
  const [modelStateRefreshing, setModelStateRefreshing] = useState(false);
  const [modelStateVersion, setModelStateVersion] = useState(0);
  const [assetRecoveryState, setAssetRecoveryState] = useState<"loading" | "ready" | "error">("loading");
  const [assetRecoveryError, setAssetRecoveryError] = useState<string | null>(null);
  const [assetRecoveryVersion, setAssetRecoveryVersion] = useState(0);
  const [previewAsset, setPreviewAsset] = useState<ReferenceAsset | null>(null);
  const keyframeInput = useRef<HTMLInputElement>(null);
  const pictureReferenceInput = useRef<HTMLInputElement>(null);
  const mediaReferenceInput = useRef<HTMLInputElement>(null);
  const referenceInput = useRef<HTMLInputElement>(null);
  const keyframeTarget = useRef<"first" | "last" | "both">("first");
  const assetPatchTimers = useRef<Map<string, ReturnType<typeof window.setTimeout>>>(new Map());
  const pendingAssetPatches = useRef<Map<string, AssetPatch>>(new Map());
  const assetMetadata = useRef<Map<string, Record<string, unknown>>>(new Map());
  const activeImportOperations = useRef(0);
  const compilingPromptRef = useRef(false);
  const promptCompileEpoch = useRef(0);

  function beginImportOperation() {
    activeImportOperations.current += 1;
    setIsImporting(true);
  }

  function endImportOperation() {
    activeImportOperations.current = Math.max(0, activeImportOperations.current - 1);
    if (activeImportOperations.current === 0) setIsImporting(false);
  }

  function flushAssetPatch(id: string, keepalive = false) {
    const timer = assetPatchTimers.current.get(id);
    if (timer) window.clearTimeout(timer);
    assetPatchTimers.current.delete(id);
    const patch = pendingAssetPatches.current.get(id);
    if (!patch) return;
    pendingAssetPatches.current.delete(id);
    void h3Api.updateAsset(id, patch, keepalive).then((record) => {
      assetMetadata.current.set(id, record.metadata ?? {});
    }).catch(() => onNotice("参考素材信息同步失败"));
  }

  function queueAssetPatch(id: string, patch: AssetPatch, delay = 350) {
    const pending = pendingAssetPatches.current.get(id) ?? {};
    pendingAssetPatches.current.set(id, {
      ...pending,
      ...patch,
      metadata: patch.metadata
        ? { ...(pending.metadata ?? {}), ...patch.metadata }
        : pending.metadata,
    });
    const timer = assetPatchTimers.current.get(id);
    if (timer) window.clearTimeout(timer);
    assetPatchTimers.current.set(id, window.setTimeout(() => flushAssetPatch(id), delay));
  }

  function flushAllAssetPatches(keepalive = false) {
    for (const id of [...pendingAssetPatches.current.keys()]) flushAssetPatch(id, keepalive);
  }

  useEffect(() => {
    const handlePageHide = () => flushAllAssetPatches(true);
    window.addEventListener("pagehide", handlePageHide);
    return () => {
      window.removeEventListener("pagehide", handlePageHide);
      flushAllAssetPatches(true);
    };
  }, []);

  const frameCount = frameCountForDuration(duration);
  const selectedResolution = resolutionSize(resolution);
  const availableLoraOptions = studioLoraOptionsForMode(mode);
  const selectedLoraLabel = STUDIO_LORA_OPTIONS.find((item) => item.value === loraChoice)?.label ?? loraChoice;
  const selectedLoraSummaryLabel = selectedLoraLabel.replace(/ rank-(?:20|21)/, "");
  const durationLabel = Number.isInteger(duration) ? duration.toFixed(0) : duration.toFixed(1);
  const highVramCanvas = selectedResolution.pixels > VRAM_CAUTION_PIXELS;
  const referenceVideoCount = references.filter((asset) => asset.kind === "video").length;
  const referenceError = mode === "ref2va"
    ? referenceValidation(references) ?? (
      frameCount > 481 && (referenceVideoCount > 2 || references.length > 11)
        ? "超过 20 秒的多模态生成需要预留 1 个视频参考槽：最多使用 2 个视频、11 个参考素材"
        : null
    )
    : null;
  const activeMainMode = mode === "last_frame" ? "first_frame" : mode;
  const hasCustomModelSelection = Boolean(modelPath || videoVaePath || audioVaePath);
  const customModelSelectionLoading = hasCustomModelSelection && !modelInventoryLoaded;
  const mainModelSelectionValid = selectedModelIsValid(modelPath, modelInventory, modelLibraries, "modelPath", mode);
  const videoVaeSelectionValid = selectedModelIsValid(videoVaePath, modelInventory, modelLibraries, "videoVaePath", mode);
  const audioVaeSelectionValid = selectedModelIsValid(audioVaePath, modelInventory, modelLibraries, "audioVaePath", mode);
  const invalidModelSelectionLabels = modelInventoryLoaded ? [
    modelPath && !mainModelSelectionValid ? "主模型" : "",
    videoVaePath && !videoVaeSelectionValid ? "视频 VAE" : "",
    audioVaePath && !audioVaeSelectionValid ? "音频 VAE" : "",
  ].filter(Boolean) : [];
  const modelReadiness = useMemo(
    () => modelCatalog ? getStudioModelReadiness(mode, loraChoice, modelCatalog.artifacts, {
      modelPath: mainModelSelectionValid ? modelPath : "",
      videoVaePath: videoVaeSelectionValid ? videoVaePath : "",
      audioVaePath: audioVaeSelectionValid ? audioVaePath : "",
    }) : null,
    [audioVaePath, audioVaeSelectionValid, loraChoice, mainModelSelectionValid, mode, modelCatalog, modelPath, videoVaePath, videoVaeSelectionValid],
  );
  const assetsReadyForMode = mode === "t2v" || assetRecoveryState === "ready";
  const generationReady = ready
    && assetsReadyForMode
    && modelReadiness?.ready === true
    && !customModelSelectionLoading
    && !(hasCustomModelSelection && modelInventoryError)
    && invalidModelSelectionLabels.length === 0
    && !loraNeedsConfirmation
    && !referenceError;
  const promptCompileAssets = useMemo(() => promptCompileAssetsForMode(
    mode,
    firstFrame,
    lastFrame,
    references,
  ), [firstFrame, lastFrame, mode, references]);
  const promptImageCandidates = useMemo(
    () => promptCompileAssets.filter((asset) => asset.kind === "picture"),
    [promptCompileAssets],
  );
  const effectivePromptImageIds = useMemo(
    () => promptCompileImages(
      promptCompileAssets,
      mode === "ref2va" ? selectedPromptImageIds : null,
    ).map((asset) => asset.id),
    [mode, promptCompileAssets, selectedPromptImageIds],
  );
  const availablePromptSkills = useMemo(
    () => promptSkills.filter((skill) => !skill.allowed_modes?.length || skill.allowed_modes.includes(mode)),
    [mode, promptSkills],
  );
  const completedSignature = jobs
    .filter((job) => job.status === "completed" && job.request?.project_id === currentProjectId)
    .map((job) => `${job.id}:${job.updated_at ?? job.created_at ?? ""}`)
    .join("|");
  const latestPreviewJob = useMemo(() => jobs
    .filter((job) => job.status === "completed"
      && job.request?.project_id === currentProjectId
      && job.output?.generated_files?.some(isPreviewableVideoPath))
    .sort((left, right) => String(right.finished_at ?? right.updated_at ?? right.created_at ?? "")
      .localeCompare(String(left.finished_at ?? left.updated_at ?? left.created_at ?? "")))[0], [currentProjectId, jobs]);
  const latestLibraryForPreview = useMemo(() => {
    if (!latestLibraryOutput) return null;
    if (!latestPreviewJob || latestLibraryOutput.job_id === latestPreviewJob.id) return latestLibraryOutput;
    const libraryCompletedAt = timestamp(latestLibraryOutput.created_at);
    const jobCompletedAt = timestamp(latestPreviewJob.finished_at ?? latestPreviewJob.updated_at ?? latestPreviewJob.created_at);
    return libraryCompletedAt >= jobCompletedAt ? latestLibraryOutput : null;
  }, [latestLibraryOutput, latestPreviewJob]);

  useEffect(() => {
    if (!serviceReady) return;
    let disposed = false;
    setModelCatalogError(null);
    setModelInventoryError(null);
    setModelInventoryLoaded(false);
    setModelStateRefreshing(true);
    void Promise.allSettled([h3Api.modelCatalog(), h3Api.models(), h3Api.modelLibraries()]).then(([catalog, models, libraries]) => {
      if (disposed) return;
      if (catalog.status === "fulfilled") setModelCatalog(catalog.value);
      else {
        setModelCatalog(null);
        setModelCatalogError(catalog.reason instanceof Error ? catalog.reason.message : "模型目录读取失败");
      }
      if (models.status === "fulfilled") setModelInventory(models.value.items);
      if (libraries.status === "fulfilled") setModelLibraries(libraries.value.items);
      if (models.status === "rejected" || libraries.status === "rejected") {
        const reason = models.status === "rejected" ? models.reason : libraries.status === "rejected" ? libraries.reason : null;
        setModelInventoryError(reason instanceof Error ? reason.message : "自定义模型列表读取失败");
      }
      setModelInventoryLoaded(true);
      setModelStateRefreshing(false);
    });
    return () => { disposed = true; };
  }, [modelStateVersion, serviceReady]);

  useEffect(() => {
    if (studioLoraChoiceAllowedForMode(loraChoice, mode)) return;
    setLoraChoice(defaultStudioLoraForMode(mode));
    setLoraNeedsConfirmation(false);
  }, [loraChoice, mode]);

  const refreshModelState = useCallback(() => {
    if (!serviceReady || modelStateRefreshing) return;
    setModelStateVersion((value) => value + 1);
  }, [modelStateRefreshing, serviceReady]);

  useEffect(() => {
    if (!serviceReady) return;
    const handleFocus = () => refreshModelState();
    const handleVisibility = () => {
      if (document.visibilityState === "visible") refreshModelState();
    };
    window.addEventListener("focus", handleFocus);
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      window.removeEventListener("focus", handleFocus);
      document.removeEventListener("visibilitychange", handleVisibility);
    };
  }, [refreshModelState, serviceReady]);

  useEffect(() => {
    if (!promptSkillOpen || !serviceReady) return;
    let disposed = false;
    setPromptSkillsError(null);
    void Promise.all([h3Api.promptSkills(), h3Api.directorSettings(), h3Api.runningHubSettings()]).then(([catalog, director, runningHub]) => {
      if (disposed) return;
      setPromptSkills(catalog.items);
      setDirectorSettings(director);
      setRunningHubSettings(runningHub);
    }).catch((error) => {
      if (disposed) return;
      setPromptSkillsError(error instanceof Error ? error.message : "提示词 Skill 目录读取失败");
    });
    return () => { disposed = true; };
  }, [promptSkillOpen, serviceReady]);

  useEffect(() => {
    if (mode !== "ref2va") return;
    const candidateIds = new Set(promptImageCandidates.map((asset) => asset.id));
    setSelectedPromptImageIds((current) => current === null
      ? null
      : current.filter((id) => candidateIds.has(id)).slice(0, MAX_REMOTE_PROMPT_IMAGES));
  }, [mode, promptImageCandidates]);

  useEffect(() => {
    setSelectedPromptSkill((current) => current && !availablePromptSkills.some((skill) => skill.id === current) ? "" : current);
  }, [availablePromptSkills]);

  useEffect(() => {
    promptCompileEpoch.current += 1;
  }, [analyzeImages, effectivePromptImageIds, mode, promptGuidance, selectedPromptSkill]);

  useEffect(() => {
    if (!serviceReady || !currentProjectId) return;
    let disposed = false;
    setAssetRecoveryState("loading");
    setAssetRecoveryError(null);

    const restoreAsset = async (
      saved: ReferenceAsset | null | undefined,
      records: ProjectAssetRecord[],
      expectedKind?: AssetKind,
    ): Promise<ReferenceAsset | null> => {
      if (!saved) return null;
      const record = matchingAssetRecord(records, saved);
      if (record && (!expectedKind || record.kind === expectedKind)) return assetFromRecord(record, saved);
      if (!saved.path) return null;
      try {
        const kind = expectedKind ?? saved.kind ?? kindForPath(saved.path);
        if (!kind) return null;
        const imported = await h3Api.importLocalAsset(saved.path, { projectId: currentProjectId, kind });
        return assetFromImported(imported, kind, saved);
      } catch {
        return null;
      }
    };

    void (async () => {
      const records = arrayPayload(await h3Api.listProjectAssets(currentProjectId));
      if (disposed) return;
      assetMetadata.current = new Map(records.map((record) => [record.id, record.metadata ?? {}]));
      const usageRecords = records.filter((record) => studioAssetUsage(record) !== null);
      const backendFirst = usageRecords.find((record) => record.kind === "picture" && studioAssetUsage(record)?.first_frame);
      const backendLast = usageRecords.find((record) => record.kind === "picture" && studioAssetUsage(record)?.last_frame);
      const backendReferences = usageRecords
        .filter((record) => studioAssetUsage(record)?.reference_position !== null)
        .sort((left, right) => (studioAssetUsage(left)?.reference_position ?? 0) - (studioAssetUsage(right)?.reference_position ?? 0));
      const restoreFromBackend = usageRecords.length > 0;
      const [restoredFirst, restoredLast, restoredReferences] = restoreFromBackend
        ? [
            backendFirst ? assetFromRecord(backendFirst) : null,
            backendLast ? assetFromRecord(backendLast) : null,
            backendReferences.map((record) => assetFromRecord(record)),
          ]
        : await Promise.all([
            restoreAsset(initialDraft.firstFrame, records, "picture"),
            restoreAsset(initialDraft.lastFrame, records, "picture"),
            Promise.all((initialDraft.references ?? []).map((asset) => restoreAsset(asset, records))),
          ]);
      if (disposed) return;
      const validReferences = restoredReferences.filter((asset): asset is ReferenceAsset => Boolean(asset));
      setFirstFrame(restoredFirst);
      setLastFrame(restoredLast);
      setReferences(relabelAssets(validReferences));
      setAssetRecoveryState("ready");
      const expected = restoreFromBackend
        ? Number(Boolean(backendFirst)) + Number(Boolean(backendLast)) + backendReferences.length
        : Number(Boolean(initialDraft.firstFrame)) + Number(Boolean(initialDraft.lastFrame)) + (initialDraft.references?.length ?? 0);
      const restored = Number(Boolean(restoredFirst)) + Number(Boolean(restoredLast)) + validReferences.length;
      if (restored < expected) onNotice(`${expected - restored} 个历史素材已失效，请重新导入`);
    })().catch((error) => {
      if (disposed) return;
      setAssetRecoveryState("error");
      setAssetRecoveryError(error instanceof Error ? error.message : "项目素材恢复失败");
    });
    return () => { disposed = true; };
  }, [assetRecoveryVersion, currentProjectId, initialDraft, onNotice, serviceReady]);

  useEffect(() => {
    const draft: StudioDraft = {
      version: STUDIO_DRAFT_VERSION,
      mode,
      prompt,
      firstFrame,
      lastFrame,
      references,
      loraChoice,
      turboLoraStrength,
      resolution,
      duration,
      steps,
      customSkillId: selectedPromptSkill,
      analyzeImages,
      modelPath: modelPath || undefined,
      videoVaePath: videoVaePath || undefined,
      audioVaePath: audioVaePath || undefined,
    };
    const key = studioDraftKey(currentProjectId);
    localStorage.setItem(key, JSON.stringify(persistableStudioDraft(draft)));
    sessionStorage.removeItem(key);
  }, [analyzeImages, audioVaePath, currentProjectId, duration, firstFrame, lastFrame, loraChoice, mode, modelPath, prompt, references, resolution, selectedPromptSkill, steps, turboLoraStrength, videoVaePath]);

  useEffect(() => {
    if (!serviceReady || assetRecoveryState !== "ready") return;
    const referencePositions = new Map(references.map((asset, position) => [asset.id, position]));
    const selectedIds = new Set([
      ...[...assetMetadata.current.entries()]
        .filter(([, metadata]) => STUDIO_USAGE_METADATA_KEY in metadata)
        .map(([id]) => id),
      ...(firstFrame ? [firstFrame.id] : []),
      ...(lastFrame ? [lastFrame.id] : []),
      ...references.map((asset) => asset.id),
    ]);
    for (const id of selectedIds) {
      const metadata = assetMetadata.current.get(id) ?? {};
      const usage: StudioAssetUsage = {
        first_frame: firstFrame?.id === id,
        last_frame: lastFrame?.id === id,
        reference_position: referencePositions.get(id) ?? null,
      };
      const currentUsage = metadata[STUDIO_USAGE_METADATA_KEY];
      if (JSON.stringify(currentUsage) === JSON.stringify(usage)) continue;
      const nextMetadata = { ...metadata, [STUDIO_USAGE_METADATA_KEY]: usage };
      assetMetadata.current.set(id, nextMetadata);
      queueAssetPatch(id, { metadata: nextMetadata });
    }
  }, [assetRecoveryState, firstFrame, lastFrame, references, serviceReady]);

  useEffect(() => {
    if (!serviceReady || !currentProjectId) return;
    let disposed = false;
    setLatestOutputState("loading");
    void h3Api.listLibrary({ projectId: currentProjectId, sort: "created_desc", limit: 1 }).then((result) => {
      if (disposed) return;
      const latest = arrayPayload(result)[0] ?? null;
      setLatestLibraryOutput(latest);
      setLatestOutputState(latest ? "ready" : "empty");
    }).catch(() => {
      if (disposed) return;
      setLatestLibraryOutput(null);
      setLatestOutputState("error");
    });
    return () => { disposed = true; };
  }, [completedSignature, currentProjectId, latestOutputVersion, serviceReady]);

  useEffect(() => {
    if (!reusePreset || assetRecoveryState !== "ready") return;
    const request = reusePreset.request;
    if (request.mode) setMode(request.mode);
    if (request.prompt) setPrompt(request.prompt);
    const reusedLora = studioLoraChoiceForBackend(request.sampling_preset, request.turbo_lora_variant);
    const loraNeedsReview = Boolean((request.sampling_preset || request.turbo_lora_variant) && !reusedLora);
    setLoraNeedsConfirmation(loraNeedsReview);
    if (reusedLora) setLoraChoice(reusedLora);
    if (request.turbo_lora_strength != null) setTurboLoraStrength(clampStudioLoraStrength(request.turbo_lora_strength));
    if (request.steps != null) setSteps(clampStudioSteps(request.steps));
    if (request.width && request.height) {
      const next = `${request.width}×${request.height}` as ResolutionValue;
      if (RESOLUTIONS.some((item) => item.value === next)) setResolution(next);
    }
    if (request.frame_count) setDuration(durationForFrameCount(request.frame_count));
    if (request.model_path !== undefined) setModelPath(request.model_path);
    if (request.video_vae_path !== undefined) setVideoVaePath(request.video_vae_path);
    if (request.audio_vae_path !== undefined) setAudioVaePath(request.audio_vae_path);
    void h3Api.listProjectAssets(currentProjectId).then((payload) => {
      const records = arrayPayload(payload);
      const fromPath = (path: string, kind: AssetKind, name: string, id?: string, fallback?: Partial<ReferenceAsset>) => {
        const record = records.find((item) => item.id === id || normalizedPath(item.path) === normalizedPath(path));
        return record ? assetFromRecord(record, {
          id: id ?? record.id,
          kind,
          label: fallback?.label ?? labelFor(kind, 1),
          name,
          size: 0,
          path,
          role: fallback?.role ?? defaultRole(kind),
          useEmbeddedAudio: fallback?.useEmbeddedAudio ?? false,
          description: fallback?.description,
        }) : null;
      };
      if (request.first_frame) setFirstFrame(fromPath(request.first_frame, "picture", "首帧"));
      if (request.last_frame) setLastFrame(fromPath(request.last_frame, "picture", "尾帧"));
      if (request.references?.length) {
        setReferences(relabelAssets(request.references.map((asset) => fromPath(
          asset.path,
          asset.kind,
          asset.path.split(/[\\/]/).pop() ?? asset.path,
          asset.id,
          {
            label: asset.label,
            description: asset.description,
            role: defaultRole(asset.kind),
            useEmbeddedAudio: asset.use_embedded_audio,
          },
        )).filter((asset): asset is ReferenceAsset => Boolean(asset))));
      }
      onReuseConsumed?.();
      onNotice(loraNeedsReview
        ? "历史参数和项目素材已载入；旧任务未记录受支持的精确 LoRA，请确认当前选择"
        : "历史任务的模式、参数和项目素材已载入");
    }).catch((error) => {
      onReuseConsumed?.();
      onNotice(error instanceof Error ? `历史素材恢复失败：${error.message}` : "历史素材恢复失败");
    });
  }, [assetRecoveryState, currentProjectId, onNotice, onReuseConsumed, reusePreset]);

  const changeLora = (choice: StudioLoraChoice) => {
    setLoraChoice(choice);
    setLoraNeedsConfirmation(false);
  };
  const changeLoraStrength = (strength: number) => setTurboLoraStrength(clampStudioLoraStrength(strength));
  const changeSteps = (nextSteps: number) => setSteps(clampStudioSteps(nextSteps));

  const installKeyframe = (target: "first" | "last", asset: ReferenceAsset) => {
    const normalized = { ...asset, kind: "picture" as const, label: labelFor("picture", 1), role: "composition" as const, useEmbeddedAudio: false };
    if (target === "first") setFirstFrame(normalized);
    else setLastFrame(normalized);
    queueAssetPatch(normalized.id, { role: "composition", label: normalized.label });
  };

  const assetFromFile = async (file: File): Promise<ReferenceAsset> => {
    const kind = kindForFile(file);
    if (!kind) throw new Error(`不支持的素材格式：${file.name}`);
    if (!serviceReady) throw new Error("本地服务连接后才能导入素材");
    const imported = await h3Api.importAsset(file, { projectId: currentProjectId, kind });
    if (imported.id) assetMetadata.current.set(imported.id, imported.metadata ?? {});
    return assetFromImported(imported, kind);
  };

  const assetFromLocalPath = async (path: string, expectedKind?: AssetKind): Promise<ReferenceAsset> => {
    const kind = expectedKind ?? kindForPath(path);
    if (!kind) throw new Error(`不支持的素材格式：${path.split(/[\\/]/).pop() ?? path}`);
    if (!serviceReady) throw new Error("本地服务连接后才能导入素材");
    const imported = await h3Api.importLocalAsset(path, { projectId: currentProjectId, kind });
    if (imported.id) assetMetadata.current.set(imported.id, imported.metadata ?? {});
    return assetFromImported(imported, kind);
  };

  const importFiles = async (files: File[]): Promise<ReferenceAsset[]> => {
    const imported: ReferenceAsset[] = [];
    const failures: Error[] = [];
    beginImportOperation();
    try {
      for (const file of files) {
        try {
          imported.push(await assetFromFile(file));
        } catch (error) {
          failures.push(error instanceof Error ? error : new Error(`素材导入失败：${file.name}`));
        }
      }
      if (!imported.length && failures[0]) throw failures[0];
      if (failures.length) onNotice(`${imported.length} 个素材已导入，${failures.length} 个失败`);
      return imported;
    } finally {
      endImportOperation();
    }
  };

  const importLocalPaths = async (paths: string[], expectedKind?: AssetKind): Promise<ReferenceAsset[]> => {
    const imported: ReferenceAsset[] = [];
    const failures: Error[] = [];
    beginImportOperation();
    try {
      for (const path of paths) {
        try {
          imported.push(await assetFromLocalPath(path, expectedKind));
        } catch (error) {
          failures.push(error instanceof Error ? error : new Error(`素材导入失败：${path}`));
        }
      }
      if (!imported.length && failures[0]) throw failures[0];
      if (failures.length) onNotice(`${imported.length} 个素材已导入，${failures.length} 个失败`);
      return imported;
    } finally {
      endImportOperation();
    }
  };

  const addReferenceAssets = (assets: ReferenceAsset[]) => {
    setReferences((current) => {
      const available = Math.max(0, 12 - current.length);
      const accepted = assets.slice(0, available);
      const next = relabelAssets([...current, ...accepted]);
      void Promise.all(next.map((asset, position) => h3Api.updateAsset(asset.id, {
        position,
        label: asset.label,
        role: asset.role,
        description: asset.description,
        use_embedded_audio: asset.useEmbeddedAudio,
      }))).catch(() => onNotice("素材已加入，但项目资产信息同步失败"));
      return next;
    });
  };

  const handleKeyframeFiles = async (files: FileList | File[], target: "first" | "last" | "both") => {
    if (assetRecoveryState !== "ready") return onNotice("请等待项目素材恢复完成");
    const pictures = Array.from(files).filter((file) => kindForFile(file) === "picture");
    if (!pictures.length) return onNotice("请选择图片文件");
    try {
      const imported = await importFiles(pictures.slice(0, target === "both" ? 2 : 1));
      if (target === "both") {
        if (imported[0]) installKeyframe("first", imported[0]);
        if (imported[1]) installKeyframe("last", imported[1]);
      } else if (imported[0]) installKeyframe(target, imported[0]);
      onNotice(imported.length > 1 ? "首尾帧已批量导入" : "关键帧已导入");
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "图片导入失败");
    }
  };

  const handleReferenceFiles = async (files: FileList | File[]) => {
    if (assetRecoveryState !== "ready") return onNotice("请等待项目素材恢复完成");
    const supported = Array.from(files).filter((file) => kindForFile(file));
    if (!supported.length) return onNotice("请选择图片、视频或音频素材");
    const available = Math.max(0, 12 - references.length);
    if (!available) return onNotice("参考素材已达到 12 个上限");
    try {
      const imported = await importFiles(supported.slice(0, available));
      addReferenceAssets(imported);
      onNotice(`${imported.length} 个参考素材已导入`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "素材导入失败");
    }
  };

  const chooseKeyframe = async (target: "first" | "last" | "both") => {
    if (assetRecoveryState !== "ready") return onNotice("请等待项目素材恢复完成");
    keyframeTarget.current = target;
    if (!isTauri()) {
      if (keyframeInput.current) keyframeInput.current.multiple = target === "both";
      window.setTimeout(() => keyframeInput.current?.click());
      return;
    }
    try {
      const selection = await open({
        multiple: target === "both",
        directory: false,
        filters: [{ name: "图片", extensions: IMAGE_EXTENSIONS }],
      });
      if (!selection) return;
      const paths: string[] = typeof selection === "string" ? [selection] : selection;
      const assets = await importLocalPaths(paths.slice(0, target === "both" ? 2 : 1), "picture");
      if (target === "both") {
        if (assets[0]) installKeyframe("first", assets[0]);
        if (assets[1]) installKeyframe("last", assets[1]);
      } else if (assets[0]) installKeyframe(target, assets[0]);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "无法打开图片选择器");
    }
  };

  const chooseReferences = async (filter: "picture" | "media" | "all" = "all") => {
    if (assetRecoveryState !== "ready") return onNotice("请等待项目素材恢复完成");
    if (!isTauri()) {
      const input = filter === "picture" ? pictureReferenceInput : filter === "media" ? mediaReferenceInput : referenceInput;
      window.setTimeout(() => input.current?.click());
      return;
    }
    try {
      const extensions = filter === "picture" ? IMAGE_EXTENSIONS : filter === "media" ? [...VIDEO_EXTENSIONS, ...AUDIO_EXTENSIONS] : ALL_MEDIA_EXTENSIONS;
      const selection = await open({
        multiple: true,
        directory: false,
        filters: [{ name: filter === "picture" ? "图片" : filter === "media" ? "视频和音频" : "参考素材", extensions }],
      });
      if (!selection) return;
      const paths = Array.isArray(selection) ? selection : [selection];
      const available = Math.max(0, 12 - references.length);
      const assets = await importLocalPaths(paths.slice(0, available));
      addReferenceAssets(assets);
      onNotice(`${assets.length} 个参考素材已导入项目`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "无法打开素材选择器");
    }
  };

  const removeKeyframe = (target: "first" | "last") => {
    if (target === "first") setFirstFrame(null);
    else setLastFrame(null);
  };

  const updateReference = (id: string, patch: Partial<ReferenceAsset>) => {
    setReferences((current) => relabelAssets(current.map((asset) => asset.id === id ? { ...asset, ...patch } : asset)));
    queueAssetPatch(id, {
      role: patch.role,
      description: patch.description,
      use_embedded_audio: patch.useEmbeddedAudio,
    });
  };

  const removeReference = (id: string) => {
    setReferences((current) => relabelAssets(current.filter((asset) => asset.id !== id)));
  };

  const moveReference = (id: string, direction: -1 | 1) => {
    setReferences((current) => {
      const index = current.findIndex((asset) => asset.id === id);
      const target = index + direction;
      if (index < 0 || target < 0 || target >= current.length) return current;
      const next = [...current];
      [next[index], next[target]] = [next[target], next[index]];
      const relabeled = relabelAssets(next);
      void Promise.all(relabeled.map((asset, position) => h3Api.updateAsset(asset.id, { position, label: asset.label })))
        .catch(() => onNotice("参考素材顺序同步失败"));
      return relabeled;
    });
  };

  const reorderReference = (id: string, targetIndex: number) => {
    setReferences((current) => {
      const sourceIndex = current.findIndex((asset) => asset.id === id);
      const safeTarget = Math.max(0, Math.min(targetIndex, current.length - 1));
      if (sourceIndex < 0 || sourceIndex === safeTarget) return current;
      const next = [...current];
      const [moved] = next.splice(sourceIndex, 1);
      next.splice(safeTarget, 0, moved);
      const relabeled = relabelAssets(next);
      void Promise.all(relabeled.map((asset, position) => h3Api.updateAsset(asset.id, { position, label: asset.label })))
        .catch(() => onNotice("参考素材顺序同步失败"));
      return relabeled;
    });
  };

  useEffect(() => {
    const handlePaste = (event: ClipboardEvent) => {
      const pictures = Array.from(event.clipboardData?.files ?? []).filter((file) => kindForFile(file) === "picture");
      if (!pictures.length) return;
      event.preventDefault();
      if (mode === "ref2va") {
        void handleReferenceFiles(pictures);
      } else if (mode === "first_last_frame") {
        void handleKeyframeFiles(pictures, "both");
      } else if (mode === "last_frame") {
        void handleKeyframeFiles(pictures, "last");
      } else {
        if (mode === "t2v") setMode("first_frame");
        void handleKeyframeFiles(pictures, "first");
      }
    };
    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, [assetRecoveryState, mode, references.length, serviceReady]);

  const compilePromptFromGuidance = async () => {
    if (compilingPromptRef.current) return;
    if (!serviceReady) return onNotice("本地服务连接后才能使用提示词助手");
    if (assetRecoveryState !== "ready") return onNotice("请等待项目素材恢复完成");
    if (!promptGuidance.trim()) return onNotice("请先填写动作或叙事指引");
    if (analyzeImages && mode === "ref2va" && !promptCompileAssets.length) {
      return onNotice("请选择至少一张参考图片用于素材分析");
    }
    const requestEpoch = ++promptCompileEpoch.current;
    compilingPromptRef.current = true;
    setIsCompilingPrompt(true);
    try {
      const [director, runningHub] = await Promise.all([h3Api.directorSettings(), h3Api.runningHubSettings()]);
      if (director.enabled && (!director.base_url || !director.model || !director.has_api_key)) {
        throw new Error("The director API is enabled but its URL, model, or API key is incomplete.");
      }
      const useRemoteDirector = director.enabled;
      const shouldUploadImages = useRemoteDirector && analyzeImages && effectivePromptImageIds.length > 0;
      if (shouldUploadImages && (!runningHub.enabled || !runningHub.has_api_key)) {
        throw new Error("RunningHub 媒体桥尚未配置。请前往设置，启用媒体桥并安全保存 API 密钥后再分析图片。");
      }
      const baseGuidance = mode === "ref2va"
        ? buildRef2vaGuidancePrompt({
            guidance: promptGuidance,
            duration,
            width: selectedResolution.width,
            height: selectedResolution.height,
          })
        : promptGuidance.trim();
      const response = await h3Api.compilePrompt({
        mode,
        project_id: currentProjectId,
        prompt: appendMediaDescriptions(baseGuidance, mode === "ref2va" ? references : []),
        frame_count: frameCount,
        assets: promptCompileAssets,
        custom_skill_id: selectedPromptSkill || undefined,
        remote_image_asset_ids: shouldUploadImages
          ? effectivePromptImageIds
          : undefined,
        provider: useRemoteDirector ? { type: "openai_compatible" } : { type: "offline" },
        expand: useRemoteDirector,
        language: "zh-CN",
      });
      if (requestEpoch !== promptCompileEpoch.current) return;
      setPrompt(response.compiled_prompt);
      onNotice(useRemoteDirector
        ? `远程导演模型 ${director.model} 已生成提示词`
        : "离线提示词草稿已生成");
    } catch (error) {
      if (requestEpoch === promptCompileEpoch.current) {
        onNotice(error instanceof Error ? error.message : "提示词生成失败");
      }
    } finally {
      setIsCompilingPrompt(false);
      compilingPromptRef.current = false;
    }
  };

  const submitJob = async () => {
    if (!ready) return onNotice("模型引擎尚未就绪");
    if (!currentProjectId) return onNotice("项目尚未就绪");
    if (loraNeedsConfirmation) return onNotice("旧任务没有记录受支持的精确 LoRA，请在右侧重新选择一次");
    if (!modelCatalog) return onNotice(modelCatalogError ? `模型目录不可用：${modelCatalogError}` : "正在检查模式模型");
    if (customModelSelectionLoading) return onNotice("正在核对自定义模型选择");
    if (hasCustomModelSelection && modelInventoryError) return onNotice(`自定义模型列表不可用：${modelInventoryError}`);
    if (invalidModelSelectionLabels.length) {
      onNotice(`自定义模型选择已失效：${invalidModelSelectionLabels.join("、")}`);
      onOpenModels();
      return;
    }
    if (!modelReadiness?.ready) {
      onNotice(`当前模式缺少模型：${modelReadiness?.missing.join("、") || "未知依赖"}`);
      onOpenModels();
      return;
    }
    if (!assetsReadyForMode) return onNotice(assetRecoveryError ? `项目素材不可用：${assetRecoveryError}` : "正在恢复项目素材");
    if (!prompt.trim()) return onNotice("请先填写视频提示词");
    if (mode === "first_frame" && !firstFrame) return onNotice("图生视频需要一张首帧图片");
    if (mode === "last_frame" && !lastFrame) return onNotice("尾帧收束需要一张目标图片");
    if (mode === "first_last_frame" && (!firstFrame || !lastFrame)) return onNotice("首尾帧模式需要两张关键帧图片");
    if (mode === "ref2va" && !references.length) return onNotice("多模态模式至少需要一个参考素材");
    if (referenceError) return onNotice(referenceError);
    setIsSubmitting(true);
    try {
      const response = await h3Api.createJob(buildStudioGenerationRequest({
        mode,
        prompt,
        width: selectedResolution.width,
        height: selectedResolution.height,
        frameCount,
        steps,
        loraChoice,
        loraStrength: turboLoraStrength,
        duration,
        projectId: currentProjectId,
        firstFrame,
        lastFrame,
        references,
        modelPath,
        videoVaePath,
        audioVaePath,
      }));
      await refreshJobs();
      onNotice(`任务 ${response.id.slice(0, 8)} 已进入生成队列`);
    } catch (error) {
      onNotice(error instanceof Error ? error.message : "任务提交失败");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <main className="workspace-view studio-view">
      <div className="studio-body-grid">
        <header className="studio-context-header">
          <div className="studio-context-header__trail">
            <h1>制作台</h1>
            <span className="studio-context-header__divider" aria-hidden="true">/</span>
            <span className="studio-context-header__label">当前项目</span>
            <button className="studio-current-project" type="button" title={`管理项目：${currentProjectName}`} aria-label={`管理当前项目：${currentProjectName}`} onClick={onOpenProjects}>
              <FolderKanban size={16} />
              <strong>{currentProjectName}</strong>
              <ChevronRight size={15} />
            </button>
          </div>
        </header>

        <nav className="studio-mode-tabs" aria-label="视频生成模式">
          {MODE_OPTIONS.filter((item) => MAIN_MODES.some((modeId) => modeId === item.id)).map((item) => {
            const ModeIcon = MODE_ICONS[item.id as keyof typeof MODE_ICONS];
            const label = item.id === "first_frame" ? "图生视频" : item.id === "first_last_frame" ? "首尾帧视频" : item.id === "ref2va" ? "多模态" : "文生视频";
            return (
              <button key={item.id} type="button" data-mode={item.id} title={item.description} aria-pressed={activeMainMode === item.id} className={activeMainMode === item.id ? "is-active" : ""} onClick={() => setMode(item.id)}>
                <span className="studio-mode-tabs__icon"><ModeIcon size={17} /></span>
                <strong>{label}</strong>
              </button>
            );
          })}
        </nav>

        <div className="studio-stage">
        <div className="workbench-gates" aria-live="polite">
        {!modelCatalog ? (
          <section className={`workbench-gate ${modelCatalogError ? "is-error" : ""}`}>
            {modelCatalogError ? <CircleAlert size={17} /> : <LoaderCircle className="spin" size={17} />}
            <span><strong>{modelCatalogError ? "模型目录不可用" : "正在检查当前模式模型"}</strong><small>{modelCatalogError ?? "正在核对固定依赖与当前项目自定义选择"}</small></span>
            {modelCatalogError ? <div className="workbench-gate__actions"><button className="text-button" type="button" disabled={modelStateRefreshing} onClick={refreshModelState}>{modelStateRefreshing ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}重新检测</button><button className="text-button" type="button" onClick={onOpenModels}><Boxes size={15} />模型页</button></div> : null}
          </section>
        ) : customModelSelectionLoading ? (
          <section className="workbench-gate">
            <LoaderCircle className="spin" size={17} />
            <span><strong>正在核对自定义模型</strong><small>检查模型角色和已启用来源目录</small></span>
          </section>
        ) : hasCustomModelSelection && modelInventoryError ? (
          <section className="workbench-gate is-error">
            <CircleAlert size={17} />
            <span><strong>自定义模型列表不可用</strong><small>{modelInventoryError}</small></span>
            <button className="text-button" type="button" onClick={onOpenModels}><Boxes size={15} />打开模型页</button>
          </section>
        ) : invalidModelSelectionLabels.length ? (
          <section className="workbench-gate is-error">
            <CircleAlert size={17} />
            <span><strong>自定义模型选择已失效</strong><small>{invalidModelSelectionLabels.join(" · ")}</small></span>
            <button className="text-button" type="button" onClick={onOpenModels}><Boxes size={15} />重新选择</button>
          </section>
        ) : modelReadiness && !modelReadiness.ready ? (
          <section className="workbench-gate is-error">
            <CircleAlert size={17} />
            <span><strong>当前模式缺少模型依赖</strong><small>{modelReadiness.missing.join(" · ")}</small></span>
            <div className="workbench-gate__actions"><button className="text-button" type="button" disabled={modelStateRefreshing} onClick={refreshModelState}>{modelStateRefreshing ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}重新检测</button><button className="text-button" type="button" onClick={onOpenModels}><Boxes size={15} />模型页</button></div>
          </section>
        ) : null}
        {loraNeedsConfirmation ? (
          <section className="workbench-gate is-error">
            <CircleAlert size={17} />
            <span><strong>需要确认精确 LoRA</strong><small>旧任务没有记录可复用的受支持 LoRA，请在右侧重新选择</small></span>
          </section>
        ) : null}
        {mode !== "t2v" && assetRecoveryState !== "ready" ? (
          <section className={`workbench-gate ${assetRecoveryState === "error" ? "is-error" : ""}`}>
            {assetRecoveryState === "error" ? <CircleAlert size={17} /> : <LoaderCircle className="spin" size={17} />}
            <span><strong>{assetRecoveryState === "error" ? "项目素材恢复失败" : "正在恢复项目素材"}</strong><small>{assetRecoveryError ?? "从后端资产记录恢复预览与生成路径"}</small></span>
            {assetRecoveryState === "error" ? <button className="text-button" type="button" onClick={() => setAssetRecoveryVersion((value) => value + 1)}><RefreshCw size={15} />重试</button> : null}
          </section>
        ) : null}
        </div>

        <div className="creation-grid studio-workflow-grid">
        <section className="creation-pane">
          <div className="section-heading"><div><span>INPUT</span><h2>{modeLabel(mode)}</h2></div><small>{modeSummary(mode)}</small></div>

          {(mode === "first_frame" || mode === "last_frame") ? (
            <div className="image-drive-switch" role="group" aria-label="图生视频方向">
              <button type="button" aria-pressed={mode === "first_frame"} className={mode === "first_frame" ? "is-active" : ""} onClick={() => setMode("first_frame")}>首帧驱动</button>
              <button type="button" aria-pressed={mode === "last_frame"} className={mode === "last_frame" ? "is-active" : ""} onClick={() => setMode("last_frame")}>尾帧收束</button>
            </div>
          ) : null}

          {mode === "first_frame" ? <KeyframeInput title="首帧图片" asset={firstFrame} onPick={() => { void chooseKeyframe("first"); }} onDropFiles={(files) => { void handleKeyframeFiles(files, "first"); }} onRemove={() => removeKeyframe("first")} onPreview={setPreviewAsset} /> : null}
          {mode === "last_frame" ? <KeyframeInput title="尾帧图片" asset={lastFrame} onPick={() => { void chooseKeyframe("last"); }} onDropFiles={(files) => { void handleKeyframeFiles(files, "last"); }} onRemove={() => removeKeyframe("last")} onPreview={setPreviewAsset} /> : null}
          {mode === "first_last_frame" ? (
            <>
              <div className="keyframe-toolbar"><span>关键帧</span><button className="text-button" type="button" disabled={isImporting} onClick={() => { void chooseKeyframe("both"); }}><Upload size={15} />批量添加图片</button></div>
              <div className="keyframe-grid has-two">
                <KeyframeInput title="首帧" asset={firstFrame} onPick={() => { void chooseKeyframe("first"); }} onDropFiles={(files) => { void handleKeyframeFiles(files, "first"); }} onRemove={() => removeKeyframe("first")} onPreview={setPreviewAsset} />
                <KeyframeInput title="尾帧" asset={lastFrame} onPick={() => { void chooseKeyframe("last"); }} onDropFiles={(files) => { void handleKeyframeFiles(files, "last"); }} onRemove={() => removeKeyframe("last")} onPreview={setPreviewAsset} />
              </div>
            </>
          ) : null}
          {mode === "ref2va" ? (
            <ReferenceShelf
              assets={references}
              importing={isImporting}
              validationError={referenceError}
              onPickPictures={() => { void chooseReferences("picture"); }}
              onPickMedia={() => { void chooseReferences("media"); }}
              onPickAll={() => { void chooseReferences("all"); }}
              onDropFiles={(files) => { void handleReferenceFiles(files); }}
              onUpdate={updateReference}
              onRemove={removeReference}
              onMove={moveReference}
              onReorder={reorderReference}
              onPreview={setPreviewAsset}
            />
          ) : null}

          <div className="prompt-field prompt-field--raw">
            <div className="field-label"><label htmlFor="prompt">视频提示词</label><span>{prompt.length} 字</span></div>
            <div className="prompt-skill-controls">
              <button className={`text-button ${promptSkillOpen ? "is-active" : ""}`} type="button" title="生成提示词草稿" aria-expanded={promptSkillOpen} aria-controls="prompt-skill-input" onClick={() => setPromptSkillOpen((value) => !value)}>
                <WandSparkles size={15} />提示词助手
              </button>
              {promptSkillOpen ? (
                <div id="prompt-skill-input" className="prompt-skill-input">
                  <div className="prompt-skill-toolbar">
                    <label>Skill
                      <select aria-label="提示词 Skill" value={selectedPromptSkill} onChange={(event) => setSelectedPromptSkill(event.target.value)}>
                        <option value="">通用视频导演</option>
                        {availablePromptSkills.map((skill) => <option key={skill.id} value={skill.id}>{skill.title}{skill.category ? ` · ${skill.category}` : ""}</option>)}
                      </select>
                    </label>
                    <label className="prompt-analysis-toggle">
                      <input type="checkbox" checked={analyzeImages} disabled={!promptImageCandidates.length} onChange={(event) => setAnalyzeImages(event.target.checked)} />
                      <span>素材分析</span>
                    </label>
                    <span className="prompt-skill-provider" aria-live="polite">{directorSettings?.enabled ? `本次：远程导演 · ${directorSettings.model}` : "本次：离线提示词编译"}</span>
                  </div>
                  {promptSkillsError ? <p className="prompt-skill-error">{promptSkillsError}</p> : null}
                  {directorSettings?.enabled && analyzeImages && promptImageCandidates.length && (!runningHubSettings?.enabled || !runningHubSettings.has_api_key) ? <p className="prompt-skill-error">图片分析需要先在设置中配置 RunningHub 媒体桥。</p> : null}
                  {promptImageCandidates.length ? (
                    <div className="prompt-image-picker" aria-label="用于素材分析的图片">
                      <span>分析图片 {effectivePromptImageIds.length}/{MAX_REMOTE_PROMPT_IMAGES}</span>
                      <div>{promptImageCandidates.map((asset) => {
                        const locked = mode !== "ref2va";
                        const selected = effectivePromptImageIds.includes(asset.id);
                        const selectionFull = effectivePromptImageIds.length >= MAX_REMOTE_PROMPT_IMAGES;
                        return <label key={asset.id} title={asset.description || asset.label}>
                          <input
                            type="checkbox"
                            checked={selected}
                            disabled={locked || (!selected && selectionFull)}
                            onChange={(event) => setSelectedPromptImageIds((current) => {
                              const next = new Set(promptCompileImages(promptCompileAssets, current).map((candidate) => candidate.id));
                              if (event.target.checked && next.size < MAX_REMOTE_PROMPT_IMAGES) next.add(asset.id);
                              else next.delete(asset.id);
                              return [...next];
                            })}
                          />
                          <span>{asset.label}</span>
                        </label>;
                      })}</div>
                    </div>
                  ) : <p className="prompt-skill-note">当前模式没有可分析图片；音视频参考仅以描述参与编译。</p>}
                  <div className="prompt-skill-input__actions">
                    <input aria-label="动作或叙事指引" value={promptGuidance} placeholder="动作或叙事指引" onChange={(event) => setPromptGuidance(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.nativeEvent.isComposing) void compilePromptFromGuidance(); }} />
                    <button className="text-button" type="button" disabled={isCompilingPrompt || !serviceReady} onClick={() => { void compilePromptFromGuidance(); }}>{isCompilingPrompt ? <LoaderCircle className="spin" size={15} /> : <WandSparkles size={15} />}生成</button>
                  </div>
                </div>
              ) : null}
            </div>
            <textarea id="prompt" value={prompt} placeholder="描述主体、动作、镜头、环境、光线和声音" onChange={(event) => setPrompt(event.target.value)} />
          </div>
        </section>

        <aside className="parameter-pane">
          <div className="section-heading compact"><div><span>INSPECTOR</span><h2>生成参数</h2></div></div>
          <div className="parameter-pane__body">
          <ParameterGroup label="采样 LoRA" controlId="studio-lora-choice">
            <select value={loraChoice} id="studio-lora-choice" onChange={(event) => changeLora(event.target.value as StudioLoraChoice)}>
              {availableLoraOptions.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
            </select>
          </ParameterGroup>
          <RangeField label="LoRA 权重" value={turboLoraStrength} min={STUDIO_LORA_STRENGTH_MIN} max={STUDIO_LORA_STRENGTH_MAX} step={0.05} suffix="" onChange={changeLoraStrength} />
          <RangeField label="采样步数" value={steps} min={STUDIO_STEPS_MIN} max={STUDIO_STEPS_MAX} suffix="步" onChange={changeSteps} />
          <RangeField label="时长" value={duration} min={STUDIO_DURATION_MIN} max={STUDIO_DURATION_MAX} step={0.5} suffix="秒" onChange={setDuration} />
          <ParameterGroup label="画面尺寸" controlId="studio-resolution">
            <select value={resolution} id="studio-resolution" onChange={(event) => setResolution(event.target.value as ResolutionValue)}>
              {RESOLUTIONS.map((item) => <option key={item.value} value={item.value}>{resolutionControlLabel(item.value)}</option>)}
            </select>
            {highVramCanvas ? <p className="parameter-warning"><CircleAlert size={14} />超过 1344×768 安全线，可能显著增加卸载与 VAE 解码时间。</p> : null}
          </ParameterGroup>
          </div>
          <div className="parameter-pane__footer">
            <div className="output-summary">
              <p className="generation-summary">{durationLabel} 秒 · {selectedResolution.width}×{selectedResolution.height} · 24 FPS · {selectedLoraSummaryLabel}</p>
            </div>
            <button className="generate-button" type="button" disabled={isSubmitting || isImporting || !generationReady} onClick={() => { void submitJob(); }}>
              {isSubmitting || isImporting ? <LoaderCircle className="spin" size={18} /> : <Play size={18} fill="currentColor" />}
              {isImporting ? "正在导入素材" : !ready ? "等待模型引擎" : !modelCatalog || customModelSelectionLoading ? "检查模式模型" : hasCustomModelSelection && modelInventoryError ? "模型列表不可用" : invalidModelSelectionLabels.length ? "重新选择模型" : !modelReadiness?.ready ? "缺少模型" : loraNeedsConfirmation ? "确认精确 LoRA" : !assetsReadyForMode ? "恢复项目素材" : referenceError ? "调整参考素材" : "开始生成"}
            </button>
          </div>
        </aside>

        <aside className="output-pane" aria-label="生成结果与任务队列">
          <ResultPreview job={latestPreviewJob} libraryOutput={latestLibraryForPreview} compact />
          {!latestPreviewJob && !latestLibraryOutput ? (
            <section className="result-preview result-preview--state is-compact" aria-label="最新视频结果状态">
              <div className="section-heading compact"><div><span>OUTPUT</span><h2>生成结果</h2></div></div>
              <div className="result-preview__state">
                {latestOutputState === "loading" ? <LoaderCircle className="spin" size={20} /> : latestOutputState === "error" ? <CircleAlert size={20} /> : <Film size={20} />}
                <span>{latestOutputState === "loading" ? "正在恢复当前项目的最新结果" : latestOutputState === "error" ? "最新结果读取失败" : "生成完成后会在这里自动预览"}</span>
                {latestOutputState === "error" ? <button className="text-button" type="button" onClick={() => setLatestOutputVersion((value) => value + 1)}><RefreshCw size={15} />重试</button> : null}
              </div>
            </section>
          ) : null}
          <QueuePanel jobs={jobs} refreshJobs={refreshJobs} compact />
        </aside>
        </div>
        </div>
      </div>

      <input ref={keyframeInput} type="file" accept="image/*" multiple={keyframeTarget.current === "both"} hidden onChange={(event: ChangeEvent<HTMLInputElement>) => { if (event.target.files?.length) void handleKeyframeFiles(event.target.files, keyframeTarget.current); event.target.value = ""; }} />
      <input ref={pictureReferenceInput} type="file" accept="image/*" multiple hidden onChange={(event: ChangeEvent<HTMLInputElement>) => { if (event.target.files?.length) void handleReferenceFiles(event.target.files); event.target.value = ""; }} />
      <input ref={mediaReferenceInput} type="file" accept="video/*,audio/*" multiple hidden onChange={(event: ChangeEvent<HTMLInputElement>) => { if (event.target.files?.length) void handleReferenceFiles(event.target.files); event.target.value = ""; }} />
      <input ref={referenceInput} type="file" accept="image/*,video/*,audio/*" multiple hidden onChange={(event: ChangeEvent<HTMLInputElement>) => { if (event.target.files?.length) void handleReferenceFiles(event.target.files); event.target.value = ""; }} />
      {previewAsset ? <AssetPreviewDialog asset={previewAsset} onClose={() => setPreviewAsset(null)} /> : null}
    </main>
  );
}

function KeyframeInput({ title, asset, onPick, onDropFiles, onRemove, onPreview }: {
  title: string;
  asset: ReferenceAsset | null;
  onPick: () => void;
  onDropFiles: (files: FileList) => void;
  onRemove: () => void;
  onPreview: (asset: ReferenceAsset) => void;
}) {
  return (
    <section className="keyframe-slot" onDragOver={(event: DragEvent<HTMLElement>) => event.preventDefault()} onDrop={(event: DragEvent<HTMLElement>) => { event.preventDefault(); if (event.dataTransfer.files.length) onDropFiles(event.dataTransfer.files); }}>
      <div className="field-label"><strong>{title}</strong><span>PNG / JPG / WEBP</span></div>
      {asset ? (
        <div className="keyframe-preview">
          <ManagedAssetImage asset={asset} alt={title} onOpen={() => onPreview(asset)} />
          <div><span><strong>{asset.name}</strong><small>{asset.size ? formatBytes(asset.size) : "本地图片"}</small></span><IconButton label={`移除${title}`} onClick={onRemove}><X size={16} /></IconButton></div>
        </div>
      ) : (
        <button className="asset-dropzone" type="button" onClick={onPick}><ImagePlus size={24} /><strong>选择{title}</strong></button>
      )}
    </section>
  );
}

function ReferenceShelf({ assets, importing, validationError, onPickPictures, onPickMedia, onPickAll, onDropFiles, onUpdate, onRemove, onMove, onReorder, onPreview }: {
  assets: ReferenceAsset[];
  importing: boolean;
  validationError: string | null;
  onPickPictures: () => void;
  onPickMedia: () => void;
  onPickAll: () => void;
  onDropFiles: (files: FileList) => void;
  onUpdate: (id: string, patch: Partial<ReferenceAsset>) => void;
  onRemove: (id: string) => void;
  onMove: (id: string, direction: -1 | 1) => void;
  onReorder: (id: string, targetIndex: number) => void;
  onPreview: (asset: ReferenceAsset) => void;
}) {
  const [draggedId, setDraggedId] = useState<string | null>(null);
  const [dragTargetId, setDragTargetId] = useState<string | null>(null);
  const counts = {
    picture: assets.filter((asset) => asset.kind === "picture").length,
    video: assets.filter((asset) => asset.kind === "video").length,
    audio: assets.filter((asset) => asset.kind === "audio").length,
  };
  return (
    <section className="reference-shelf" onDragOver={(event: DragEvent<HTMLElement>) => event.preventDefault()} onDrop={(event: DragEvent<HTMLElement>) => { event.preventDefault(); if (event.dataTransfer.files.length) onDropFiles(event.dataTransfer.files); }}>
      <div className="reference-shelf__toolbar">
        <div><strong>参考素材</strong><span>{counts.picture}/9 图片 · {counts.video}/3 视频 · {counts.audio}/3 音频</span></div>
        <div>
          <button className="text-button" type="button" disabled={importing || assets.length >= 12} onClick={onPickPictures}><ImagePlus size={15} />添加图片</button>
          <button className="text-button" type="button" disabled={importing || assets.length >= 12} onClick={onPickMedia}><Video size={15} />音视频</button>
          <button className="text-button" type="button" disabled={importing || assets.length >= 12} onClick={onPickAll}>{importing ? <LoaderCircle className="spin" size={15} /> : <Upload size={15} />}批量导入</button>
        </div>
      </div>
      {validationError ? <p className="inline-alert"><CircleAlert size={14} />{validationError}</p> : null}
      {assets.length ? <div className="reference-list">{assets.map((asset, index) => {
        const displayLabel = displayAssetLabel(asset.label);
        return (
          <article
            className={`reference-item${draggedId === asset.id ? " is-dragging" : ""}${dragTargetId === asset.id && draggedId !== asset.id ? " is-drag-target" : ""}`}
            key={asset.id}
            onDragOver={(event) => {
              if (!draggedId) return;
              event.preventDefault();
              event.dataTransfer.dropEffect = "move";
              setDragTargetId(asset.id);
            }}
            onDrop={(event) => {
              if (!draggedId) return;
              event.preventDefault();
              event.stopPropagation();
              onReorder(draggedId, index);
              setDraggedId(null);
              setDragTargetId(null);
            }}
          >
            <span className="reference-item__preview">
              {asset.kind === "picture" ? <ManagedAssetImage asset={asset} alt={asset.name} onOpen={() => onPreview(asset)} /> : asset.kind === "video" ? <Video size={22} /> : <Music2 size={22} />}
            </span>
            <div className="reference-item__body">
              <div className="reference-item__identity">
                <div>
                  <strong>{displayLabel}</strong>
                  <select aria-label={`${displayLabel} 角色`} value={asset.role} onChange={(event) => onUpdate(asset.id, { role: event.target.value as AssetRole })}>{ASSET_ROLES.map((role) => <option key={role.id} value={role.id}>{role.label}</option>)}</select>
                </div>
                <small title={asset.name}>{asset.name}</small>
              </div>
              <div className="reference-item__description">
                <input aria-label={`${displayLabel} 参考内容`} value={asset.description ?? ""} placeholder="描述这项素材在画面中的用途" onChange={(event) => onUpdate(asset.id, { description: event.target.value })} />
                {asset.kind === "video" ? <label className="check-row"><input type="checkbox" checked={asset.useEmbeddedAudio} onChange={(event) => onUpdate(asset.id, { useEmbeddedAudio: event.target.checked })} />使用视频内嵌音频</label> : null}
              </div>
            </div>
            <div className="reference-item__actions">
              <button
                className="reference-item__drag"
                type="button"
                draggable
                title={`拖动调整 ${displayLabel} 顺序`}
                aria-label={`拖动调整 ${displayLabel} 顺序`}
                onDragStart={(event) => {
                  event.dataTransfer.effectAllowed = "move";
                  event.dataTransfer.setData("text/plain", asset.id);
                  setDraggedId(asset.id);
                  setDragTargetId(asset.id);
                }}
                onDragEnd={() => {
                  setDraggedId(null);
                  setDragTargetId(null);
                }}
              ><GripVertical size={16} /></button>
              <IconButton label={`${displayLabel} 上移`} disabled={index === 0} onClick={() => onMove(asset.id, -1)}><ArrowUp size={14} /></IconButton>
              <IconButton label={`${displayLabel} 下移`} disabled={index === assets.length - 1} onClick={() => onMove(asset.id, 1)}><ArrowDown size={14} /></IconButton>
              <IconButton label={`移除 ${displayLabel}`} tone="danger" onClick={() => onRemove(asset.id)}><X size={14} /></IconButton>
            </div>
          </article>
        );
      })}</div> : <button className="reference-empty empty-state" type="button" onClick={onPickAll}><Layers3 size={26} /><span>添加图片、视频或音频参考</span></button>}
    </section>
  );
}

function ManagedAssetImage({ asset, alt, onOpen }: { asset: ReferenceAsset; alt: string; onOpen?: () => void }) {
  const [loading, setLoading] = useState(Boolean(asset.url));
  const [failed, setFailed] = useState(false);
  const [retryVersion, setRetryVersion] = useState(0);
  useEffect(() => {
    setLoading(Boolean(asset.url));
    setFailed(false);
    setRetryVersion(0);
  }, [asset.id, asset.url]);
  if (!asset.url) return <ImageIcon size={22} />;
  if (failed) {
    return <button className="asset-media-retry" type="button" title="重新加载素材预览" aria-label={`重新加载图片：${alt}`} onClick={() => { setLoading(true); setFailed(false); setRetryVersion((value) => value + 1); }}><RefreshCw size={16} /></button>;
  }
  return (
    <button className={`asset-media-preview${loading ? " is-loading" : ""}`} type="button" title={`查看大图：${alt}`} aria-label={`查看大图：${alt}`} disabled={loading} onClick={onOpen}>
      {loading ? <span className="asset-media-loading" role="status"><LoaderCircle className="spin" size={17} /><span className="sr-only">正在加载图片预览</span></span> : null}
      <img
        key={retryVersion}
        className={loading ? "is-loading" : ""}
        src={retriedMediaUrl(asset.url, retryVersion)}
        alt={alt}
        onLoad={() => setLoading(false)}
        onError={() => { setLoading(false); setFailed(true); }}
      />
    </button>
  );
}

function AssetPreviewDialog({ asset, onClose }: { asset: ReferenceAsset; onClose: () => void }) {
  const dialogRef = useRef<HTMLElement>(null);
  const [loading, setLoading] = useState(Boolean(asset.url));
  const [failed, setFailed] = useState(!asset.url);
  const [retryVersion, setRetryVersion] = useState(0);

  useEffect(() => {
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    dialogRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      document.body.style.overflow = previousOverflow;
      previousFocus?.focus();
    };
  }, [onClose]);

  useEffect(() => {
    setLoading(Boolean(asset.url));
    setFailed(!asset.url);
    setRetryVersion(0);
  }, [asset.id, asset.url]);

  const retry = () => {
    setLoading(true);
    setFailed(false);
    setRetryVersion((value) => value + 1);
  };

  return (
    <div className="modal-backdrop asset-preview-backdrop" role="presentation" onMouseDown={onClose}>
      <section ref={dialogRef} className="preview-modal asset-preview-modal" role="dialog" aria-modal="true" aria-labelledby="asset-preview-title" tabIndex={-1} onMouseDown={(event) => event.stopPropagation()}>
        <header>
          <div><small>参考图片预览</small><strong id="asset-preview-title" title={asset.name}>{asset.name}</strong></div>
          <IconButton label="关闭图片预览" onClick={onClose}><X size={16} /></IconButton>
        </header>
        <div className="asset-preview-modal__media">
          {failed ? (
            <div className="empty-state" role="alert"><CircleAlert size={28} /><span>图片加载失败</span><button className="text-button" type="button" onClick={retry}><RefreshCw size={14} />重试预览</button></div>
          ) : (
            <>
              {loading ? <span className="asset-media-loading asset-media-loading--large" role="status"><LoaderCircle className="spin" size={24} /><span>正在加载原图</span></span> : null}
              <img key={`${asset.id}:${retryVersion}`} className={loading ? "is-loading" : ""} src={retriedMediaUrl(asset.url ?? "", retryVersion)} alt={asset.name} onLoad={() => setLoading(false)} onError={() => { setLoading(false); setFailed(true); }} />
            </>
          )}
        </div>
        <footer><span>按 Esc 或点击背景关闭</span><span>{asset.width && asset.height ? `${asset.width} × ${asset.height} · ` : ""}{asset.size ? formatBytes(asset.size) : "本地图片"}</span></footer>
      </section>
    </div>
  );
}

function ParameterGroup({ label, controlId, children }: { label: string; controlId: string; children: ReactNode }) {
  return <div className="parameter-group"><label htmlFor={controlId}>{label}</label>{children}</div>;
}

const rangeStepPrecision = (step: number) => {
  const [, decimals = ""] = step.toString().split(".");
  return decimals.length;
};

const normalizeRangeValue = (value: number, min: number, max: number, step: number) => {
  const clamped = Math.min(max, Math.max(min, value));
  const snapped = min + Math.round((clamped - min) / step) * step;
  return Number(Math.min(max, Math.max(min, snapped)).toFixed(rangeStepPrecision(step)));
};

const formatRangeValue = (value: number, step: number) => value.toFixed(rangeStepPrecision(step));

function RangeField({ label, value, min, max, step = 1, suffix, onChange }: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  suffix: string;
  onChange: (value: number) => void;
}) {
  const numberInputId = useId();
  const rangeInputId = useId();
  const [draftValue, setDraftValue] = useState(() => formatRangeValue(value, step));
  const cancelCommit = useRef(false);
  const progress = min === max ? 100 : ((value - min) / (max - min)) * 100;

  useEffect(() => {
    setDraftValue(formatRangeValue(value, step));
  }, [step, value]);

  const restoreValue = () => setDraftValue(formatRangeValue(value, step));
  const commitValue = () => {
    const parsed = Number(draftValue);
    if (!draftValue.trim() || !Number.isFinite(parsed)) {
      restoreValue();
      return;
    }
    const normalized = normalizeRangeValue(parsed, min, max, step);
    setDraftValue(formatRangeValue(normalized, step));
    if (normalized !== value) onChange(normalized);
  };

  return (
    <div className="parameter-group range-field">
      <div className="range-field__heading">
        <label htmlFor={numberInputId}>{label}</label>
        <span className="range-field__value">
          <input
            id={numberInputId}
            type="number"
            min={min}
            max={max}
            step={step}
            value={draftValue}
            onFocus={() => { cancelCommit.current = false; }}
            onChange={(event) => setDraftValue(event.target.value)}
            onBlur={() => {
              if (cancelCommit.current) {
                cancelCommit.current = false;
                restoreValue();
                return;
              }
              commitValue();
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                event.currentTarget.blur();
              } else if (event.key === "Escape") {
                event.preventDefault();
                cancelCommit.current = true;
                restoreValue();
                event.currentTarget.blur();
              }
            }}
          />
          {suffix ? <span>{suffix}</span> : null}
        </span>
      </div>
      <input id={rangeInputId} aria-label={label} type="range" min={min} max={max} step={step} value={value} style={{ "--range-progress": `${progress}%` } as React.CSSProperties} onChange={(event) => onChange(Number(event.target.value))} />
    </div>
  );
}
