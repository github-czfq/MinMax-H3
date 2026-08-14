import type { AssetKind, AssetRole, GenerationMode, ReferenceAsset } from "../types";

export type PromptCompileAsset = {
  id: string;
  kind: AssetKind;
  label: string;
  role?: AssetRole;
  description?: string;
};

const asCompileAsset = (asset: ReferenceAsset): PromptCompileAsset => ({
  id: asset.id,
  kind: asset.kind,
  label: asset.label,
  role: asset.role,
  description: asset.description,
});

const asPictureCompileAsset = (asset: ReferenceAsset, index: number): PromptCompileAsset => ({
  ...asCompileAsset(asset),
  kind: "picture",
  label: `<Picture ${index}>`,
});

export const MAX_REMOTE_PROMPT_IMAGES = 4;

export function promptCompileAssetsForMode(
  mode: GenerationMode,
  firstFrame: ReferenceAsset | null,
  lastFrame: ReferenceAsset | null,
  references: ReferenceAsset[],
): PromptCompileAsset[] {
  switch (mode) {
    case "t2v":
      return [];
    case "first_frame":
      return firstFrame ? [asPictureCompileAsset(firstFrame, 1)] : [];
    case "last_frame":
      return lastFrame ? [asPictureCompileAsset(lastFrame, 1)] : [];
    case "first_last_frame": {
      const assets: PromptCompileAsset[] = [];
      if (firstFrame) assets.push(asPictureCompileAsset(firstFrame, 1));
      if (lastFrame) assets.push(asPictureCompileAsset(lastFrame, 2));
      return assets;
    }
    case "ref2va":
      return references.map(asCompileAsset);
  }
}

export function promptCompileImages(
  assets: PromptCompileAsset[],
  selectedImageIds: string[] | null,
): PromptCompileAsset[] {
  const candidates = assets.filter((asset) => asset.kind === "picture");
  const selected = new Set(selectedImageIds ?? candidates.map((asset) => asset.id));
  return candidates.filter((asset) => selected.has(asset.id)).slice(0, MAX_REMOTE_PROMPT_IMAGES);
}

export function appendMediaDescriptions(guidance: string, references: ReferenceAsset[]): string {
  const descriptions = references
    .filter((asset) => asset.kind === "audio" || asset.kind === "video")
    .map((asset) => asset.description?.trim() || `${asset.label}（${asset.kind === "audio" ? "音频" : "视频"}参考）`)
    .filter(Boolean);
  if (!descriptions.length) return guidance.trim();
  return `${guidance.trim()}\n\n音视频参考描述：\n${descriptions.map((description) => `- ${description}`).join("\n")}`;
}
