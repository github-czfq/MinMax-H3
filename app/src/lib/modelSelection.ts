import type { GenerationMode, ModelLibrary, ModelRecord } from "../types";
import type { StudioModelSelection } from "./studioPolicy";

export type StudioModelSlot = keyof StudioModelSelection;

export const MODEL_ISSUE_STATES = new Set([
  "error",
  "hash_mismatch",
  "invalid",
  "invalid_safetensors",
  "size_mismatch",
  "tensor_mismatch",
  "unreadable",
]);

const SELECTABLE_MODEL_STATES = new Set(["candidate", "verified", "size_match"]);
const W4A8_MODEL_MARKERS = ["w4a8_mixed", "w4a8"];
const EXPERIMENTAL_MODEL_MARKERS = [...W4A8_MODEL_MARKERS, "video_vae_int8_convrot"];

export const normalizedModelPath = (value: string | null | undefined): string =>
  value?.replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase() ?? "";

export const pathWithinModelRoot = (value: string, root: string): boolean =>
  Boolean(root) && (value === root || value.startsWith(`${root}/`));

export const modelNeedsAttention = (model: ModelRecord): boolean => {
  const state = String(model.compatibility ?? model.status ?? "").toLowerCase();
  return model.valid === false || Boolean(model.error) || MODEL_ISSUE_STATES.has(state);
};

const modelSearchText = (
  model: Pick<ModelRecord, "name" | "path"> | string | null | undefined,
): string => typeof model === "string"
  ? model.toLowerCase()
  : `${model?.name ?? ""} ${model?.path ?? ""}`.toLowerCase();

export const modelIsW4A8Format = (
  model: Pick<ModelRecord, "name" | "path" | "metadata"> | string | null | undefined,
): boolean => {
  if (W4A8_MODEL_MARKERS.some((marker) => modelSearchText(model).includes(marker))) return true;
  if (!model || typeof model === "string") return false;
  const quantization = model.metadata?.quantization;
  if (!quantization || typeof quantization !== "object") return false;
  const formats = (quantization as { formats?: unknown }).formats;
  return Array.isArray(formats) && formats.some((format) => String(format).toLowerCase() === "asym_w4a8_int8");
};

export const modelIsExperimentalCandidate = (
  model: Pick<ModelRecord, "name" | "path"> | string | null | undefined,
): boolean => {
  const normalized = modelSearchText(model);
  return EXPERIMENTAL_MODEL_MARKERS.some((marker) => normalized.includes(marker));
};

export const modelIsSelectableCandidate = (model: ModelRecord): boolean => {
  const state = String(model.compatibility ?? model.status ?? "").toLowerCase();
  return Boolean(model.path?.trim())
    && !modelIsW4A8Format(model)
    && !modelNeedsAttention(model)
    && SELECTABLE_MODEL_STATES.has(state);
};

export const modelMatchesStudioSlot = (
  model: ModelRecord,
  slot: StudioModelSlot,
  mode: GenerationMode,
): boolean => {
  const role = String(model.role ?? "").toLowerCase();
  const family = String(model.family ?? "").toLowerCase();
  if (slot === "modelPath") {
    return role === "dit" && family === (mode === "ref2va" ? "ref2va" : "fl2va");
  }
  if (slot === "videoVaePath") return role === "vae_video";
  return role === "vae_audio";
};

export const modelIsInEnabledLibrary = (model: ModelRecord, libraries: ModelLibrary[]): boolean => {
  const modelPath = normalizedModelPath(model.path);
  return Boolean(modelPath) && libraries.some((library) => (
    library.enabled
    && library.exists
    && pathWithinModelRoot(modelPath, normalizedModelPath(library.path))
  ));
};

export const selectableModelsForSlot = (
  models: ModelRecord[],
  libraries: ModelLibrary[],
  slot: StudioModelSlot,
  mode: GenerationMode,
): ModelRecord[] => models
  .filter((model) => (
    modelIsSelectableCandidate(model)
    && modelMatchesStudioSlot(model, slot, mode)
    && modelIsInEnabledLibrary(model, libraries)
  ))
  .sort((left, right) => String(left.name ?? left.path).localeCompare(String(right.name ?? right.path), "zh-CN"));

export const selectedModelIsValid = (
  value: string,
  models: ModelRecord[],
  libraries: ModelLibrary[],
  slot: StudioModelSlot,
  mode: GenerationMode,
): boolean => {
  if (!value.trim()) return true;
  const selectedPath = normalizedModelPath(value);
  return selectableModelsForSlot(models, libraries, slot, mode)
    .some((model) => normalizedModelPath(model.path) === selectedPath);
};

export const modelCanBeCustomized = (model: ModelRecord, libraries: ModelLibrary[]): boolean => (
  modelIsSelectableCandidate(model)
  && ["dit", "vae_video", "vae_audio"].includes(String(model.role ?? "").toLowerCase())
  && modelIsInEnabledLibrary(model, libraries)
);
