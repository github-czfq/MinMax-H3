import type { GenerationMode, ModelCatalogArtifact } from "../types";
import type { StudioLoraChoice } from "./studioPolicy";

export const STUDIO_COMMON_MODEL_KEYS = [
  "video_vae",
  "audio_vae",
  "qwen_nvfp4",
  "qwen_config",
  "qwen_tokenizer",
  "qwen_tokenizer_config",
  "qwen_preprocessor_config",
  "qwen_vocab",
] as const;

export const STUDIO_MODE_MODEL_POLICY = {
  t2v: {
    accelerationMode: "native",
    modelVariant: "pruned_int8",
    ditKey: "fl2va_pruned_int8",
  },
  first_frame: {
    accelerationMode: "native",
    modelVariant: "pruned_int8",
    ditKey: "fl2va_pruned_int8",
  },
  last_frame: {
    accelerationMode: "native",
    modelVariant: "pruned_int8",
    ditKey: "fl2va_pruned_int8",
  },
  first_last_frame: {
    accelerationMode: "native",
    modelVariant: "pruned_int8",
    ditKey: "fl2va_pruned_int8",
  },
  ref2va: {
    accelerationMode: "comfyui_compat",
    modelVariant: "full_int8",
    ditKey: "ref2va_full_int8",
  },
} as const satisfies Record<GenerationMode, {
  accelerationMode: "native" | "comfyui_compat";
  modelVariant: "pruned_int8" | "full_int8";
  ditKey: "fl2va_pruned_int8" | "ref2va_full_int8";
}>;

export const STUDIO_LORA_MODEL_KEYS = {
  lightx2v_ref_rank20: "turbo_lightx2v_ref_rank20",
  lightx2v_rank21: "turbo_lightx2v_rank21",
  ckpt850_ema: "turbo_ema_ckpt850",
  ckpt500: "turbo_ckpt500",
} as const satisfies Record<StudioLoraChoice, string>;

export const READY_MODEL_INSTALLATION_STATUSES = ["verified", "size_match"] as const;

export type StudioModelAvailability = string | Pick<ModelCatalogArtifact, "id" | "installation">;

export type StudioModelReadiness = {
  required: string[];
  missing: string[];
  ready: boolean;
};

export type StudioModelOverrides = {
  modelPath?: string;
  videoVaePath?: string;
  audioVaePath?: string;
};

const readyInstallationStatuses = new Set<string>(READY_MODEL_INSTALLATION_STATUSES);

function readyArtifactIds(artifacts: Iterable<StudioModelAvailability>): Set<string> {
  const ready = new Set<string>();
  for (const artifact of artifacts) {
    if (typeof artifact === "string") {
      ready.add(artifact);
    } else if (readyInstallationStatuses.has(artifact.installation?.status ?? "")) {
      ready.add(artifact.id);
    }
  }
  return ready;
}

export function getStudioModelReadiness(
  mode: GenerationMode,
  loraChoice: StudioLoraChoice,
  availableArtifacts: Iterable<StudioModelAvailability>,
  overrides: StudioModelOverrides = {},
): StudioModelReadiness {
  const modePolicy = STUDIO_MODE_MODEL_POLICY[mode];
  const loraKey = STUDIO_LORA_MODEL_KEYS[loraChoice];
  if (!modePolicy) throw new Error(`Unsupported Studio generation mode: ${String(mode)}`);
  if (!loraKey) throw new Error(`Unsupported Studio LoRA choice: ${String(loraChoice)}`);

  const required = [
    ...(overrides.modelPath?.trim() ? [] : [modePolicy.ditKey]),
    ...STUDIO_COMMON_MODEL_KEYS.filter((key) => (
      (key !== "video_vae" || !overrides.videoVaePath?.trim())
      && (key !== "audio_vae" || !overrides.audioVaePath?.trim())
    )),
    loraKey,
  ];
  const readyArtifacts = readyArtifactIds(availableArtifacts);
  const missing = required.filter((key) => !readyArtifacts.has(key));
  return { required, missing, ready: missing.length === 0 };
}
