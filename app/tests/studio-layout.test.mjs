import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const app = readFileSync(new URL("../src/App.tsx", import.meta.url), "utf8");
const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const styles = readFileSync(new URL("../src/styles.css", import.meta.url), "utf8");

test("wide Studio keeps the creative surface dominant with bounded side columns", () => {
  assert.match(styles, /\.studio-stage\s*\{\s*container:\s*studio-stage \/ inline-size/);
  assert.match(styles, /@container studio-stage \(min-width: 1400px\)[\s\S]*?grid-template-columns:\s*minmax\(0, 1fr\) clamp\(300px, 20cqi, 320px\) clamp\(360px, 25cqi, 400px\)/);
});

test("Studio enlarges its readable controls and keeps one clear primary action", () => {
  assert.match(styles, /\.studio-view\s*\{\s*font-size:\s*14px/);
  assert.match(styles, /\.studio-view input:not[\s\S]*?min-height:\s*38px;[\s\S]*?font-size:\s*14px/);
  assert.match(styles, /\.studio-view \.generate-button\s*\{[\s\S]*?min-height:\s*48px;[\s\S]*?font-size:\s*16px/);
  assert.match(studio, /className="generation-summary"[\s\S]*?24 FPS[\s\S]*?selectedLoraSummaryLabel/);
  assert.match(studio, /selectedLoraLabel\.replace\(\/ rank-\(\?:20\|21\)\//);
});

test("multimodal reference rows preserve canonical labels while presenting scan-friendly labels", () => {
  assert.match(studio, /const displayAssetLabel = \(label: string\)/);
  assert.match(studio, /padStart\(2, "0"\)/);
  assert.match(studio, /className="reference-item__identity"/);
  assert.match(studio, /className="reference-item__description"/);
  assert.match(studio, /className="reference-item__actions"[\s\S]*?reference-item__drag[\s\S]*?上移[\s\S]*?下移[\s\S]*?移除/);
  assert.match(styles, /\.studio-view \.reference-item\s*\{[\s\S]*?border:\s*1px solid transparent/);
  assert.match(styles, /@media \(hover: hover\) and \(pointer: fine\)[\s\S]*?pointer-events:\s*none;[\s\S]*?opacity:\s*0/);
});

test("only Studio opts into compact hardware monitoring", () => {
  assert.match(app, /<HardwareStrip[^>]*compact=\{section === "studio"\}/);
});

test("Studio presents the four workflows as compact top tabs", () => {
  assert.match(studio, /className="studio-context-header"/);
  assert.match(studio, /<nav className="studio-mode-tabs"/);
  assert.match(studio, /data-mode=\{item\.id\}/);
  assert.doesNotMatch(studio, /studio-mode-rail|String\(index \+ 1\)\.padStart/);
  assert.match(styles, /\.studio-mode-tabs\s*\{[\s\S]*?grid-auto-flow:\s*column/);
  assert.match(styles, /\.studio-mode-tabs button\s*\{[\s\S]*?height:\s*47px/);
  assert.match(styles, /\.studio-mode-tabs button::after\s*\{[\s\S]*?height:\s*2px/);
  assert.match(styles, /height:\s*clamp\(620px, calc\(100dvh - 260px\), 1440px\)/);
});

test("Studio uses a compact context header for the current project", () => {
  assert.doesNotMatch(studio, /PageHeading eyebrow="CREATE"/);
  assert.match(studio, /<h1>制作台<\/h1>/);
  assert.match(studio, /className="studio-current-project"[\s\S]*?currentProjectName[\s\S]*?onOpenProjects/);
  assert.match(app, /const \[currentProjectName, setCurrentProjectName\] = useState\(""\)/);
  assert.match(app, /section !== "studio"[\s\S]*?className="primary-nav__project"/);
  assert.match(app, /className="primary-nav__project"[^>]*onClick=\{openProjects\}/);
});
