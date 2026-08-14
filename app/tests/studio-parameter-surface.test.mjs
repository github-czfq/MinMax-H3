import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const studio = readFileSync(new URL("../src/components/StudioView.tsx", import.meta.url), "utf8");
const policy = readFileSync(new URL("../src/lib/studioPolicy.ts", import.meta.url), "utf8");
const config = JSON.parse(readFileSync(new URL("../src/product-config.json", import.meta.url), "utf8"));

test("Studio presents four primary workflows plus the last-frame image submode", () => {
  assert.deepEqual(config.modes.map((item) => item.id), [
    "t2v", "first_frame", "last_frame", "first_last_frame", "ref2va",
  ]);
  assert.match(studio, /const MAIN_MODES = \["t2v", "first_frame", "first_last_frame", "ref2va"\] as const/);
  assert.match(studio, /const activeMainMode = mode === "last_frame" \? "first_frame" : mode/);
  assert.match(studio, /aria-label="图生视频方向"/);
  assert.match(studio, /onClick=\{\(\) => setMode\("first_frame"\)\}>首帧驱动/);
  assert.match(studio, /onClick=\{\(\) => setMode\("last_frame"\)\}>尾帧收束/);
  assert.match(studio, /mode === "first_last_frame"[\s\S]*<KeyframeInput title="首帧"[\s\S]*<KeyframeInput title="尾帧"/);
  assert.match(studio, /mode === "ref2va"[\s\S]*<ReferenceShelf/);
});

test("mode controls leave the shared Inspector state and layout untouched", () => {
  const modeSwitch = studio.slice(studio.indexOf('<nav className="studio-mode-tabs"'), studio.indexOf('<div className="workbench-gates"'));
  const imageSwitch = studio.slice(studio.indexOf('<div className="image-drive-switch"'), studio.indexOf('{mode === "first_frame" ?'));
  const inspectorStart = studio.indexOf('<aside className="parameter-pane">');
  const inspector = studio.slice(inspectorStart, studio.indexOf("</aside>", inspectorStart) + "</aside>".length);

  for (const setter of ["setLoraChoice", "setTurboLoraStrength", "setSteps", "setDuration", "setResolution"]) {
    assert.doesNotMatch(modeSwitch, new RegExp(setter));
    assert.doesNotMatch(imageSwitch, new RegExp(setter));
  }
  assert.equal((studio.match(/<aside className="parameter-pane">/g) ?? []).length, 1);
  assert.doesNotMatch(inspector, /mode ===|setMode\(/);
  for (const label of ["采样 LoRA", "LoRA 权重", "采样步数", "时长", "画面尺寸"]) {
    assert.equal(inspector.includes(`label="${label}"`), true, label);
  }
  for (const binding of [/select value=\{loraChoice\}/, /value=\{turboLoraStrength\}/, /value=\{steps\}/, /value=\{duration\}/, /select value=\{resolution\}/]) {
    assert.match(inspector, binding);
  }
});

test("new drafts retain the parity defaults and Inspector controls update independently", () => {
  assert.match(studio, /initialDraft\.mode \?\? "ref2va"/);
  assert.match(studio, /initialDraft\.loraChoice \?\? defaultStudioLoraForMode\(initialMode\)/);
  assert.match(studio, /initialDraft\.turboLoraStrength \?\? 0\.75/);
  assert.match(studio, /: "544×960"/);
  assert.match(studio, /initialDraft\.steps \?\? 4/);
  assert.match(studio, /initialDraft\.duration \?\? 5/);

  const handlers = studio.slice(studio.indexOf("const changeLora ="), studio.indexOf("const installKeyframe ="));
  assert.match(handlers, /changeLora = \(choice[^=]+=> \{[\s\S]*setLoraChoice\(choice\)/);
  assert.match(handlers, /setLoraNeedsConfirmation\(false\)/);
  assert.match(handlers, /changeLoraStrength = \(strength[^=]+=> setTurboLoraStrength\(clampStudioLoraStrength\(strength\)\)/);
  assert.match(handlers, /changeSteps = \(nextSteps[^=]+=> setSteps\(clampStudioSteps\(nextSteps\)\)/);
});

test("Inspector exposes the expanded 30-step and 60-second limits", () => {
  assert.match(policy, /STUDIO_STEPS_MAX = 30/);
  assert.match(policy, /STUDIO_DURATION_MAX = 60/);
  assert.match(studio, /label="采样步数"[\s\S]*?max=\{STUDIO_STEPS_MAX\}/);
  assert.match(studio, /label="时长"[\s\S]*?max=\{STUDIO_DURATION_MAX\}/);
});

test("Inspector numeric values remain editable alongside their sliders", () => {
  const rangeField = studio.slice(studio.indexOf("function RangeField"));
  const precisionBody = studio.match(/const rangeStepPrecision = \(step: number\) => \{([\s\S]*?)\n\};/)?.[1];
  const normalizationBody = studio.match(/const normalizeRangeValue = \(value: number, min: number, max: number, step: number\) => \{([\s\S]*?)\n\};/)?.[1];

  assert.match(rangeField, /type="number"[\s\S]*value=\{draftValue\}/);
  assert.match(rangeField, /onChange=\{\(event\) => setDraftValue\(event\.target\.value\)\}/);
  assert.match(rangeField, /if \(!draftValue\.trim\(\) \|\| !Number\.isFinite\(parsed\)\)/);
  assert.match(rangeField, /normalizeRangeValue\(parsed, min, max, step\)/);
  assert.match(rangeField, /event\.key === "Enter"[\s\S]*event\.currentTarget\.blur\(\)/);
  assert.match(rangeField, /event\.key === "Escape"[\s\S]*cancelCommit\.current = true[\s\S]*restoreValue\(\)/);
  assert.match(rangeField, /type="range"[\s\S]*onChange=\{\(event\) => onChange\(Number\(event\.target\.value\)\)\}/);
  assert.match(studio, /Math\.round\(\(clamped - min\) \/ step\) \* step/);

  assert.ok(precisionBody);
  assert.ok(normalizationBody);
  const rangeStepPrecision = Function("step", precisionBody);
  const normalizeRangeValue = Function("value", "min", "max", "step", "rangeStepPrecision", normalizationBody);
  assert.equal(normalizeRangeValue(0.82, 0.5, 0.95, 0.05, rangeStepPrecision), 0.8);
  assert.equal(normalizeRangeValue(3, 4, 30, 1, rangeStepPrecision), 4);
  assert.equal(normalizeRangeValue(99, 4, 30, 1, rangeStepPrecision), 30);
  assert.equal(normalizeRangeValue(10.26, 4, 60, 0.5, rangeStepPrecision), 10.5);
  assert.match(studio, /value\.toFixed\(rangeStepPrecision\(step\)\)/);
});

test("long multimodal generation reserves a continuation reference slot", () => {
  assert.match(studio, /frameCount > 481 && \(referenceVideoCount > 2 \|\| references\.length > 11\)/);
  assert.match(studio, /最多使用 2 个视频、11 个参考素材/);
  assert.match(studio, /modelReadiness\?\.ready === true/);
  assert.match(studio, /invalidModelSelectionLabels\.length === 0/);
  assert.match(studio, /&& !loraNeedsConfirmation[\s\S]*?&& !referenceError/);
  assert.match(studio, /referenceError \? "调整参考素材" : "开始生成"/);
});

test("clipboard pictures and batch selectors route through managed asset imports", () => {
  const paste = studio.slice(studio.indexOf("const handlePaste ="), studio.indexOf("const compilePromptFromGuidance ="));
  assert.match(paste, /event\.clipboardData\?\.files/);
  assert.match(paste, /kindForFile\(file\) === "picture"/);
  assert.match(paste, /mode === "ref2va"[\s\S]*handleReferenceFiles\(pictures\)/);
  assert.match(paste, /mode === "first_last_frame"[\s\S]*handleKeyframeFiles\(pictures, "both"\)/);
  assert.match(paste, /mode === "last_frame"[\s\S]*handleKeyframeFiles\(pictures, "last"\)/);
  assert.match(paste, /mode === "t2v"\) setMode\("first_frame"\)/);
  assert.match(paste, /window\.addEventListener\("paste", handlePaste\)/);
  assert.match(paste, /window\.removeEventListener\("paste", handlePaste\)/);

  assert.match(studio, /multiple: target === "both"/);
  assert.match(studio, /multiple: true/);
  assert.match(studio, /ref=\{pictureReferenceInput\}[^>]*multiple/);
  assert.match(studio, /ref=\{mediaReferenceInput\}[^>]*multiple/);
  assert.match(studio, /ref=\{referenceInput\}[^>]*multiple/);
  assert.match(studio, /const activeImportOperations = useRef\(0\)/);
  assert.match(studio, /if \(!imported\.length && failures\[0\]\) throw failures\[0\]/);
  assert.match(studio, /个素材已导入，\$\{failures\.length\} 个失败/);
});

test("readiness blocks submission while preserving refresh and Models workspace actions", () => {
  const submitStart = studio.indexOf("const submitJob =");
  const submit = studio.slice(submitStart, studio.indexOf("\n  return (", submitStart));
  const guard = submit.match(/if \(!modelReadiness\?\.ready\) \{[\s\S]*?\n\s*\}/)?.[0] ?? "";
  assert.match(studio, /getStudioModelReadiness\(mode, loraChoice, modelCatalog\.artifacts, \{/);
  assert.match(studio, /if \(invalidModelSelectionLabels\.length\)[\s\S]*?onOpenModels\(\)/);
  assert.match(guard, /modelReadiness\?\.missing\.join/);
  assert.match(guard, /onOpenModels\(\);/);
  assert.match(guard, /return;/);
  assert.ok(submit.indexOf("onOpenModels();") < submit.indexOf("h3Api.createJob("));
  assert.match(studio, /disabled=\{isSubmitting \|\| isImporting \|\| !generationReady\}/);
  assert.match(studio, /onClick=\{refreshModelState\}[\s\S]*重新检测/);
  assert.match(studio, /onClick=\{onOpenModels\}[\s\S]*模型页/);
  assert.doesNotMatch(studio, /安装模型<\/button>/);
  assert.match(studio, /if \(loraNeedsConfirmation\) return onNotice/);
  assert.match(studio, /需要确认精确 LoRA/);
});

test("prompt assistance stays explicit and never rewrites the prompt during submit", () => {
  assert.match(studio, /buildRef2vaGuidancePrompt/);
  assert.match(studio, /promptCompileImages/);
  assert.match(studio, /appendMediaDescriptions/);
  assert.match(studio, /h3Api\.promptSkills\(\)/);
  assert.match(studio, /h3Api\.runningHubSettings\(\)/);
  assert.match(studio, /h3Api\.compilePrompt/);
  assert.match(studio, /const \[director, runningHub\] = await Promise\.all\(\[h3Api\.directorSettings\(\), h3Api\.runningHubSettings\(\)\]\)/);
  assert.match(studio, /if \(director\.enabled && \(!director\.base_url \|\| !director\.model \|\| !director\.has_api_key\)\)/);
  assert.match(studio, /custom_skill_id: selectedPromptSkill \|\| undefined/);
  assert.match(studio, /project_id: currentProjectId/);
  assert.match(studio, /remote_image_asset_ids: shouldUploadImages/);
  assert.match(studio, /RunningHub 媒体桥尚未配置/);
  assert.match(studio, /provider: useRemoteDirector \? \{ type: "openai_compatible" \} : \{ type: "offline" \}/);
  assert.match(studio, /expand: useRemoteDirector/);
  assert.match(studio, /const availablePromptSkills = useMemo/);
  assert.match(studio, /skill\.allowed_modes\?\.length \|\| skill\.allowed_modes\.includes\(mode\)/);
  assert.match(studio, /compilingPromptRef\.current/);
  assert.match(studio, /requestEpoch !== promptCompileEpoch\.current/);
  assert.match(studio, /setPrompt\(response\.compiled_prompt\)/);
  assert.match(studio, /initialDraft\.customSkillId \?\? "h3-personal-video-director"/);
  assert.match(studio, /initialDraft\.analyzeImages \?\? false/);

  const submitStart = studio.indexOf("const submitJob =");
  const submit = studio.slice(submitStart, studio.indexOf("\n  return (", submitStart));
  assert.doesNotMatch(submit, /compilePrompt|buildRef2vaGuidancePrompt|setPrompt/);
});
