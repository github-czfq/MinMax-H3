import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const preview = readFileSync(new URL("../src/components/common.tsx", import.meta.url), "utf8");
const workspace = readFileSync(new URL("../src/components/WorkspaceViews.tsx", import.meta.url), "utf8");
const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const api = readFileSync(new URL("../src/lib/api.ts", import.meta.url), "utf8");

test("result preview restores the first decodable frame after refresh", () => {
  const resultPreview = preview.slice(preview.indexOf("export function ResultPreview"), preview.indexOf("export function QueuePanel"));
  assert.match(resultPreview, /<video[^>]*preload="metadata"/);
  assert.match(resultPreview, /#t=0\.001/);
});

test("library cards load real media only while active or visible", () => {
  const card = workspace.slice(workspace.indexOf("function LibraryCardPreview"), workspace.indexOf("function DeleteOutputDialog"));
  assert.match(card, /library-card__placeholder/);
  assert.match(card, /thumbnailFailed/);
  assert.match(card, /onError=\{\(\) => setThumbnailFailed\(true\)\}/);
  assert.match(card, /new IntersectionObserver/);
  assert.match(card, /setIsVisible\(entry\.isIntersecting\)/);
  assert.match(card, /const needsVideoFallback = thumbnailFailed \|\| !thumbnailUrl/);
  assert.match(card, /const shouldLoadVideo = active \|\| \(isVisible && needsVideoFallback\)/);
  assert.doesNotMatch(card, /active \|\| thumbnailFailed \|\| !thumbnailUrl/);
  assert.match(card, /onMouseEnter=\{\(\) => \{ setMediaFailed\(false\); setActive\(true\); \}\}/);
  assert.match(card, /onMouseLeave=\{\(\) => setActive\(false\)\}/);
  assert.match(card, /<video[^>]*autoPlay=\{active\}[^>]*muted loop playsInline preload="metadata"/);
  assert.match(card, /onError=\{\(\) => setMediaFailed\(true\)\}/);
  assert.match(card, /视频预览加载失败/);
  assert.match(card, /预览待加载/);
  assert.match(card, /h3Api\.libraryOutputThumbnailUrl\(item\.id\)/);
  assert.match(card, /h3Api\.libraryOutputMediaUrl\(item\.id\)/);
});

test("library modal exposes a retryable media failure state", () => {
  const library = workspace.slice(workspace.indexOf("export function LibraryView"), workspace.indexOf("function LibraryCardPreview"));
  assert.match(library, /onError=\{\(\) => setPreviewFailed\(true\)\}/);
  assert.match(library, /视频加载失败/);
  assert.match(library, /onClick=\{retryPreview\}/);
  assert.match(library, /key=\{`\$\{selected\.id\}:\$\{previewAttempt\}`\}/);
});

test("library comparison videos opt out of preload", () => {
  const compare = workspace.slice(workspace.indexOf("compare-grid"), workspace.indexOf('className="library-grid"'));
  assert.match(compare, /<video[^>]*preload="none"/);
  assert.doesNotMatch(compare, /preload="(?:auto|metadata)"/);
});

test("project assets restore through authenticated media URLs and managed imports", () => {
  assert.match(api, /tokenizedUrl\(`\/v1\/assets\/\$\{encodeURIComponent\(assetId\)\}\/media`\)/);
  assert.match(api, /"\/v1\/assets\/import-local"/);
  assert.match(api, /`\/v1\/projects\/\$\{encodeURIComponent\(projectId\)\}\/assets`/);

  assert.match(studio, /url: h3Api\.assetMediaUrl\((?:imported|record)\.id\)/);
  assert.match(studio, /h3Api\.importAsset\(file, \{ projectId: currentProjectId, kind \}\)/);
  assert.match(studio, /h3Api\.importLocalAsset\(path, \{ projectId: currentProjectId, kind \}\)/);
  assert.match(studio, /h3Api\.listProjectAssets\(currentProjectId\)/);
  assert.doesNotMatch(studio, /URL\.createObjectURL|blob:|convertFileSrc/);
});

test("studio image assets expose loading, retry, and full-size preview states", () => {
  const managedImage = studio.slice(studio.indexOf("function ManagedAssetImage"), studio.indexOf("function AssetPreviewDialog"));
  const previewDialog = studio.slice(studio.indexOf("function AssetPreviewDialog"), studio.indexOf("function ParameterGroup"));

  assert.match(managedImage, /const \[loading, setLoading\] = useState/);
  assert.match(managedImage, /onLoad=\{\(\) => setLoading\(false\)\}/);
  assert.match(managedImage, /onError=\{\(\) => \{ setLoading\(false\); setFailed\(true\); \}\}/);
  assert.match(managedImage, /role="status"/);
  assert.match(managedImage, /aria-label=\{`查看大图：\$\{alt\}`\}/);
  assert.match(managedImage, /setRetryVersion\(\(value\) => value \+ 1\)/);

  assert.match(studio, /const \[previewAsset, setPreviewAsset\] = useState<ReferenceAsset \| null>\(null\)/);
  assert.match(studio, /onPreview=\{setPreviewAsset\}/);
  assert.match(previewDialog, /role="dialog" aria-modal="true"/);
  assert.match(previewDialog, /event\.key === "Escape"/);
  assert.match(previewDialog, /onMouseDown=\{onClose\}/);
  assert.match(previewDialog, /previousFocus\?\.focus\(\)/);
  assert.match(previewDialog, /关闭图片预览/);
  assert.match(previewDialog, /图片加载失败/);
});

test("library media never falls back to a raw Windows output path", () => {
  assert.match(workspace, /const videoUrl = \(item: LibraryOutput\) => h3Api\.libraryOutputMediaUrl\(item\.id\)/);
  assert.doesNotMatch(workspace, /return index >= 0 \? h3Api\.mediaUrl/);
  assert.doesNotMatch(workspace, /: item\.path \?\? ""/);
});
