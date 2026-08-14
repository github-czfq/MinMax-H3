import type { GenerationMode, GenerationRequest, ReferenceAsset } from "../types";
import {
  clampStudioLoraStrength,
  clampStudioSteps,
  studioExecutionPolicy,
  studioLoraBackend,
  type StudioLoraChoice,
} from "./studioPolicy";

export type StudioRequestInput = {
  mode: GenerationMode;
  prompt: string;
  width: number;
  height: number;
  frameCount: number;
  steps: number;
  loraChoice: StudioLoraChoice;
  loraStrength: number;
  duration: number;
  projectId: string;
  firstFrame: ReferenceAsset | null;
  lastFrame: ReferenceAsset | null;
  references: ReferenceAsset[];
  modelPath?: string;
  videoVaePath?: string;
  audioVaePath?: string;
};

const requiredAssetPath = (asset: ReferenceAsset | null, label: string): string => {
  const path = asset?.path?.trim();
  if (!path) throw new Error(`${label}尚未完成项目资产恢复`);
  return path;
};

const referencePayload = (asset: ReferenceAsset) => ({
  id: asset.id,
  kind: asset.kind,
  path: requiredAssetPath(asset, asset.label),
  label: asset.label,
  role: asset.role,
  description: asset.description,
  use_embedded_audio: asset.useEmbeddedAudio,
});

export function buildStudioGenerationRequest(input: StudioRequestInput): GenerationRequest {
  const execution = studioExecutionPolicy(input.mode);
  const lora = studioLoraBackend(input.loraChoice);
  const modelPath = input.modelPath?.trim();
  const videoVaePath = input.videoVaePath?.trim();
  const audioVaePath = input.audioVaePath?.trim();
  let media: Pick<GenerationRequest, "first_frame" | "last_frame" | "references">;

  switch (input.mode) {
    case "t2v":
      media = { references: [] };
      break;
    case "first_frame":
      media = { first_frame: requiredAssetPath(input.firstFrame, "首帧"), references: [] };
      break;
    case "last_frame":
      media = { last_frame: requiredAssetPath(input.lastFrame, "尾帧"), references: [] };
      break;
    case "first_last_frame":
      media = {
        first_frame: requiredAssetPath(input.firstFrame, "首帧"),
        last_frame: requiredAssetPath(input.lastFrame, "尾帧"),
        references: [],
      };
      break;
    case "ref2va":
      media = { references: input.references.map(referencePayload) };
      break;
    default: {
      const unsupported: never = input.mode;
      throw new Error(`不支持的视频生成模式：${String(unsupported)}`);
    }
  }

  return {
    mode: input.mode,
    prompt: input.prompt.trim(),
    negative_prompt: "",
    width: input.width,
    height: input.height,
    frame_count: input.frameCount,
    fps: 24,
    steps: clampStudioSteps(input.steps),
    sampling_preset: lora.sampling_preset,
    turbo_lora_variant: lora.turbo_lora_variant,
    turbo_lora_strength: clampStudioLoraStrength(input.loraStrength),
    seed: execution.seed,
    ...media,
    performance_profile: execution.performance_profile,
    attention_mode: execution.attention_mode,
    acceleration_mode: execution.acceleration_mode,
    ...(modelPath ? { model_path: modelPath } : {}),
    ...(videoVaePath ? { video_vae_path: videoVaePath } : {}),
    ...(audioVaePath ? { audio_vae_path: audioVaePath } : {}),
    delivery_preset: execution.delivery_preset,
    batch_count: 1,
    project_id: input.projectId,
    metadata: {
      ui_version: "1.1.0",
      workflow: input.mode,
      requested_duration_seconds: input.duration,
      seed_locked: true,
      parity_test_seed: execution.seed,
      attention_mode: execution.attention_mode,
      acceleration_mode: execution.acceleration_mode,
      internal_resolution: `${input.width}x${input.height}`,
      delivery_resolution: `${input.width}x${input.height}`,
    },
  };
}
