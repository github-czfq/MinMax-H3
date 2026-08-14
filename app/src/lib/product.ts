import productConfig from "../product-config.json";
import type {
  AssetKind,
  AssetRole,
  GenerationMode,
  ReferenceAsset,
  SpeakerCue,
  WorkspaceSection,
} from "../types";

export const OFFICIAL_PROMPT_COMMIT = productConfig.officialCommit;

export const NAVIGATION = productConfig.navigation as Array<{ id: WorkspaceSection; label: string }>;
export const MODE_OPTIONS = productConfig.modes as Array<{
  id: GenerationMode;
  label: string;
  shortLabel: string;
  description: string;
}>;
export const ASSET_ROLES = productConfig.assetRoles as Array<{ id: AssetRole; label: string }>;
export const STYLE_SKILLS = productConfig.styleSkills as Array<{ id: string; label: string }>;

export const RESOLUTIONS = [
  { value: "864×480", label: "864 × 480", note: "480p 横屏" },
  { value: "480×864", label: "480 × 864", note: "480p 竖屏" },
  { value: "960×544", label: "960 × 544", note: "LightX2V 加速横屏" },
  { value: "544×960", label: "544 × 960", note: "LightX2V 加速竖屏" },
  { value: "1024×576", label: "1024 × 576", note: "快速高清横屏" },
  { value: "576×1024", label: "576 × 1024", note: "快速高清竖屏" },
  { value: "1280×704", label: "1280 × 704", note: "720p 横屏" },
  { value: "704×1280", label: "704 × 1280", note: "720p 竖屏" },
  { value: "1344×768", label: "1344 × 768", note: "高清安全线" },
  { value: "768×1344", label: "768 × 1344", note: "高清竖屏安全线" },
  { value: "1920×1088", label: "1920 × 1088", note: "2.0MP 上限" },
  { value: "1088×1920", label: "1088 × 1920", note: "2.0MP 竖屏上限" },
  { value: "768×768", label: "768 × 768", note: "方形" },
] as const;

export type ResolutionValue = (typeof RESOLUTIONS)[number]["value"];

export const modeLabel = (mode: GenerationMode) => MODE_OPTIONS.find((item) => item.id === mode)?.label ?? mode;

export const resolutionSize = (value: string) => {
  const [width, height] = value.split("×").map(Number);
  return { width, height, pixels: width * height };
};

export const frameCountForDuration = (seconds: number) => {
  const target = Math.max(5, Math.round(seconds * 24));
  const aligned = 5 + 17 * Math.ceil((target - 5) / 17);
  return Math.min(1450, Math.max(107, aligned));
};

export const durationForFrameCount = (frames: number | undefined) => {
  if (!frames) return 5;
  return Math.max(4, Math.min(60, Number((frames / 24).toFixed(2))));
};

export const kindForFile = (file: Pick<File, "type" | "name">): AssetKind | null => {
  if (file.type.startsWith("image/")) return "picture";
  if (file.type.startsWith("video/")) return "video";
  if (file.type.startsWith("audio/")) return "audio";
  const extension = file.name.split(".").pop()?.toLowerCase();
  if (["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "avif"].includes(extension ?? "")) return "picture";
  if (["mp4", "mov", "mkv", "webm", "avi", "m4v"].includes(extension ?? "")) return "video";
  if (["wav", "mp3", "flac", "m4a", "aac", "ogg"].includes(extension ?? "")) return "audio";
  return null;
};

export const kindForPath = (path: string): AssetKind | null => kindForFile({ type: "", name: path });

export const isPreviewableVideoPath = (path: string) => {
  const extension = path.split(/[?#]/, 1)[0].split(".").pop()?.toLowerCase();
  return ["mp4", "webm", "mov", "mkv", "m4v"].includes(extension ?? "");
};

export const labelFor = (kind: AssetKind, index: number) => {
  const prefix = kind === "picture" ? "Picture" : kind === "video" ? "Video" : "Audio";
  return `<${prefix} ${index}>`;
};

export const relabelAssets = (assets: ReferenceAsset[]) => {
  const counts: Record<AssetKind, number> = { picture: 0, video: 0, audio: 0 };
  return assets.map((asset) => {
    counts[asset.kind] += 1;
    return { ...asset, label: labelFor(asset.kind, counts[asset.kind]) };
  });
};

export const referenceValidation = (assets: ReferenceAsset[]) => {
  const counts = {
    picture: assets.filter((item) => item.kind === "picture").length,
    video: assets.filter((item) => item.kind === "video").length,
    audio: assets.filter((item) => item.kind === "audio").length,
  };
  if (assets.length > 12) return "参考素材总数不能超过 12 个";
  if (counts.picture > 9) return "图片参考最多 9 张";
  if (counts.video > 3) return "视频参考最多 3 个";
  if (counts.audio > 3) return "音频参考最多 3 个";
  if (counts.audio > 0 && counts.picture + counts.video === 0) return "音频不能作为唯一参考，请再加入图片或视频";
  const embeddedAudio = assets.filter((item) => item.kind === "video" && item.useEmbeddedAudio).length;
  if (embeddedAudio && counts.audio) return "视频内嵌音频不能与独立音频参考同时使用";
  const effectiveAudio = embeddedAudio || counts.audio;
  if (effectiveAudio > counts.picture + counts.video) return "音频参考数量不能超过图片和视频参考总数";
  return null;
};

const formatCue = (cue: SpeakerCue) => {
  const speaker = cue.kind === "narration" ? "旁白" : `${cue.voice || "自然声音"} (${cue.speaker || "S1"})`;
  const cutoff = cue.cutoff ? " <cutoff>" : "";
  return `At ${cue.startSeconds.toFixed(2)} seconds, ${speaker} says: <d>[${cue.language || "Chinese"}] ${cue.text.trim()}</d>${cutoff}`;
};

export const buildDirectorPreview = (
  mode: GenerationMode,
  sourcePrompt: string,
  keyframes: { first?: ReferenceAsset | null; last?: ReferenceAsset | null },
  assets: ReferenceAsset[],
  cues: SpeakerCue[],
) => {
  const description = sourcePrompt.trim() || "Describe the visible subject, coherent action, camera movement, lighting, and temporal continuity.";
  const dialogue = cues.filter((cue) => cue.text.trim()).map(formatCue).join(" ");
  if (mode === "ref2va") {
    const definitions = assets.length
      ? assets.map((asset) => `${asset.label}: ${asset.description?.trim() || ASSET_ROLES.find((role) => role.id === asset.role)?.label || "reference material"}.`).join(" ")
      : "N/A";
    const references = assets.map((asset) => asset.label).join(", ") || "N/A";
    return [
      `subject_definitions: ${definitions}`,
      `summary: Generate a coherent target video using ${references}.`,
      `retention_analysis: Preserve the identity, appearance, spatial relationships, motion logic, and audible traits explicitly assigned to each reference.`,
      `detailed_description: [Shot 1] ${description}${dialogue ? ` ${dialogue}` : ""}`,
      "overall_soundscape: Natural synchronized ambience, physical sounds, clean dialogue, and no clipping.",
      "non_diegetic_music: N/A",
    ].join("\n\n");
  }

  const alignment = mode === "first_frame" && keyframes.first
    ? `For the target video, at 0.00 seconds into the target video, ${keyframes.first.label} (from [Shot 1]) is fully referenced.\n\n`
    : mode === "last_frame" && keyframes.last
      ? `The final target frame fully aligns with ${keyframes.last.label}.\n\n`
      : mode === "first_last_frame" && keyframes.first && keyframes.last
        ? `The target starts from ${keyframes.first.label} and settles precisely into ${keyframes.last.label} at the end.\n\n`
        : "";
  return `${alignment}integrated_multimodal_description: [Shot 1] ${description}${dialogue ? ` ${dialogue}` : ""}\n\noverall_soundscape: Natural synchronized ambience, physical sounds, clean dialogue, and no clipping.\n\nnon_diegetic_music: N/A`;
};
