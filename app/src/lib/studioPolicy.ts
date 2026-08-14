import type {
  AccelerationMode,
  AttentionMode,
  DeliveryPreset,
  GenerationMode,
  PerformanceProfile,
  ReferenceAsset,
  SamplingPreset,
  TurboLoraVariant,
} from "../types";

export const STUDIO_DRAFT_VERSION = 5;
export const PARITY_TEST_SEED = 123456789;
export const STUDIO_LORA_STRENGTH_MIN = 0.5;
export const STUDIO_LORA_STRENGTH_MAX = 0.95;
export const STUDIO_DURATION_MIN = 4;
export const STUDIO_DURATION_MAX = 60;
export const STUDIO_STEPS_MIN = 4;
export const STUDIO_STEPS_MAX = 30;

export type StudioLoraChoice = "ckpt500" | "ckpt850_ema" | "lightx2v_rank21" | "lightx2v_ref_rank20";

export type StudioModelSelection = {
  modelPath: string;
  videoVaePath: string;
  audioVaePath: string;
};

export const STUDIO_LORA_OPTIONS: ReadonlyArray<{
  value: StudioLoraChoice;
  label: string;
  modes?: readonly GenerationMode[];
}> = [
  { value: "lightx2v_ref_rank20", label: "LightX2V Ref rank-20", modes: ["ref2va"] },
  { value: "lightx2v_rank21", label: "LightX2V FL rank-21" },
  { value: "ckpt850_ema", label: "EMA ckpt850" },
  { value: "ckpt500", label: "ckpt500" },
];

export const studioLoraOptionsForMode = (mode: GenerationMode) => (
  STUDIO_LORA_OPTIONS.filter((item) => !item.modes || item.modes.includes(mode))
);

export const defaultStudioLoraForMode = (mode: GenerationMode): StudioLoraChoice => (
  mode === "ref2va" ? "lightx2v_ref_rank20" : "lightx2v_rank21"
);

export const studioLoraChoiceAllowedForMode = (choice: StudioLoraChoice, mode: GenerationMode): boolean => (
  studioLoraOptionsForMode(mode).some((item) => item.value === choice)
);

export type StudioDraft = {
  version: typeof STUDIO_DRAFT_VERSION;
  mode: GenerationMode;
  prompt: string;
  firstFrame: ReferenceAsset | null;
  lastFrame: ReferenceAsset | null;
  references: ReferenceAsset[];
  loraChoice: StudioLoraChoice;
  turboLoraStrength: number;
  resolution: string;
  duration: number;
  steps: number;
  customSkillId: string;
  analyzeImages: boolean;
  modelPath?: string;
  videoVaePath?: string;
  audioVaePath?: string;
};

export const studioDraftKey = (projectId: string) => `h3-studio-draft:${projectId}`;

export function readStudioDraft(projectId: string): Partial<StudioDraft> {
  if (!projectId) return {};
  try {
    const key = studioDraftKey(projectId);
    const value = localStorage.getItem(key) ?? sessionStorage.getItem(key) ?? "{}";
    return sanitizeStudioDraft(JSON.parse(value));
  } catch {
    return {};
  }
}

export function studioModelSelectionFromDraft(draft: Partial<StudioDraft>): StudioModelSelection {
  return {
    modelPath: draft.modelPath?.trim() ?? "",
    videoVaePath: draft.videoVaePath?.trim() ?? "",
    audioVaePath: draft.audioVaePath?.trim() ?? "",
  };
}

export function persistStudioModelSelection(projectId: string, selection: StudioModelSelection): void {
  if (!projectId) return;
  const key = studioDraftKey(projectId);
  let raw: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(localStorage.getItem(key) ?? sessionStorage.getItem(key) ?? "{}");
    if (isRecord(parsed) && parsed.version === STUDIO_DRAFT_VERSION) raw = parsed;
    else raw = { ...readStudioDraft(projectId) };
  } catch {
    raw = {};
  }
  const next: Record<string, unknown> = { ...raw, version: STUDIO_DRAFT_VERSION };
  for (const field of ["modelPath", "videoVaePath", "audioVaePath"] as const) {
    const value = selection[field].trim();
    if (value) next[field] = value;
    else delete next[field];
  }
  localStorage.setItem(key, JSON.stringify(next));
  sessionStorage.removeItem(key);
}

export type StudioExecutionPolicy = {
  performance_profile: PerformanceProfile;
  attention_mode: AttentionMode;
  acceleration_mode: AccelerationMode;
  delivery_preset: DeliveryPreset;
  seed: number;
};

export type StudioLoraBackend = {
  sampling_preset: SamplingPreset;
  turbo_lora_variant: Exclude<TurboLoraVariant, "auto">;
};

const LORA_CHOICES = new Set<StudioLoraChoice>(["ckpt500", "ckpt850_ema", "lightx2v_rank21", "lightx2v_ref_rank20"]);
const GENERATION_MODES = new Set<GenerationMode>(["t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"]);
const ASSET_KINDS = new Set(["picture", "video", "audio"]);

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const finiteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

const withoutPreviewUrl = (asset: ReferenceAsset): ReferenceAsset => {
  const { url: _url, ...persisted } = asset;
  return persisted;
};

const withoutTransientLocation = (asset: ReferenceAsset): ReferenceAsset => {
  const { url: _url, path: _path, ...persisted } = asset;
  return persisted;
};

export const clampStudioLoraStrength = (value: number): number => {
  if (!Number.isFinite(value)) return 0.75;
  return Math.max(STUDIO_LORA_STRENGTH_MIN, Math.min(STUDIO_LORA_STRENGTH_MAX, value));
};

export const clampStudioSteps = (value: number): number => {
  if (!Number.isFinite(value)) return STUDIO_STEPS_MIN;
  return Math.max(STUDIO_STEPS_MIN, Math.min(STUDIO_STEPS_MAX, Math.round(value)));
};

const referenceAsset = (value: unknown): ReferenceAsset | null => {
  if (!isRecord(value) || typeof value.kind !== "string" || !ASSET_KINDS.has(value.kind)) return null;
  if (typeof value.id !== "string" || typeof value.name !== "string") return null;
  return withoutPreviewUrl(value as unknown as ReferenceAsset);
};

const pictureReference = (value: unknown): ReferenceAsset | null => {
  const asset = referenceAsset(value);
  return asset?.kind === "picture" ? asset : null;
};

export function persistableStudioDraft(draft: StudioDraft): StudioDraft {
  return {
    ...draft,
    firstFrame: draft.firstFrame ? withoutTransientLocation(draft.firstFrame) : null,
    lastFrame: draft.lastFrame ? withoutTransientLocation(draft.lastFrame) : null,
    references: draft.references.map(withoutTransientLocation),
  };
}

export function studioLoraChoiceForBackend(
  _samplingPreset: SamplingPreset | undefined,
  variant: TurboLoraVariant | undefined,
): StudioLoraChoice | null {
  if (variant && LORA_CHOICES.has(variant as StudioLoraChoice)) return variant as StudioLoraChoice;
  return null;
}

export function sanitizeStudioDraft(value: unknown): Partial<StudioDraft> {
  if (!isRecord(value)) return {};

  const draft: Partial<StudioDraft> = {};
  if (typeof value.prompt === "string") draft.prompt = value.prompt;

  const mode = typeof value.mode === "string" && GENERATION_MODES.has(value.mode as GenerationMode)
    ? value.mode as GenerationMode
    : undefined;
  const legacyImage = pictureReference(value.referenceImage);
  const firstFrame = pictureReference(value.firstFrame ?? value.first_frame);
  const lastFrame = pictureReference(value.lastFrame ?? value.last_frame);
  const references = Array.isArray(value.references)
    ? value.references.map(referenceAsset).filter((asset): asset is ReferenceAsset => Boolean(asset))
    : [];

  if (mode) draft.mode = mode;
  else if (legacyImage) draft.mode = "ref2va";
  if (value.firstFrame === null || value.first_frame === null) draft.firstFrame = null;
  else if (firstFrame) draft.firstFrame = firstFrame;
  if (value.lastFrame === null || value.last_frame === null) draft.lastFrame = null;
  else if (lastFrame) draft.lastFrame = lastFrame;
  if (references.length) draft.references = references;
  else if (legacyImage) draft.references = [legacyImage];
  else if (Array.isArray(value.references)) draft.references = [];

  // Preserve authoring input across upgrades, but reset stale generation knobs.
  if (value.version !== STUDIO_DRAFT_VERSION) return draft;

  const directLora = typeof value.loraChoice === "string" && LORA_CHOICES.has(value.loraChoice as StudioLoraChoice)
    ? value.loraChoice as StudioLoraChoice
    : null;
  const legacyLora = studioLoraChoiceForBackend(
    typeof value.samplingPreset === "string" ? value.samplingPreset as SamplingPreset : undefined,
    typeof value.turboLoraVariant === "string" ? value.turboLoraVariant as TurboLoraVariant : undefined,
  );
  if (directLora || legacyLora) draft.loraChoice = directLora ?? legacyLora ?? undefined;

  if (finiteNumber(value.turboLoraStrength)) draft.turboLoraStrength = clampStudioLoraStrength(value.turboLoraStrength);
  if (typeof value.resolution === "string") draft.resolution = value.resolution;
  if (
    finiteNumber(value.duration)
    && value.duration >= STUDIO_DURATION_MIN
    && value.duration <= STUDIO_DURATION_MAX
  ) draft.duration = value.duration;
  if (finiteNumber(value.steps)) draft.steps = clampStudioSteps(value.steps);
  if (typeof value.customSkillId === "string" && value.customSkillId.trim()) draft.customSkillId = value.customSkillId;
  if (typeof value.analyzeImages === "boolean") draft.analyzeImages = value.analyzeImages;
  if (typeof value.modelPath === "string" && value.modelPath.trim()) draft.modelPath = value.modelPath.trim();
  if (typeof value.videoVaePath === "string" && value.videoVaePath.trim()) draft.videoVaePath = value.videoVaePath.trim();
  if (typeof value.audioVaePath === "string" && value.audioVaePath.trim()) draft.audioVaePath = value.audioVaePath.trim();
  return draft;
}

export function studioLoraBackend(choice: StudioLoraChoice): StudioLoraBackend {
  return {
    sampling_preset: choice === "ckpt500" ? "turbo_quality" : "turbo_fast",
    turbo_lora_variant: choice,
  };
}

export function studioExecutionPolicy(mode: GenerationMode = "ref2va"): StudioExecutionPolicy {
  return {
    performance_profile: "balanced",
    attention_mode: "auto",
    acceleration_mode: mode === "ref2va" ? "comfyui_compat" : "native",
    delivery_preset: "auto",
    seed: PARITY_TEST_SEED,
  };
}
