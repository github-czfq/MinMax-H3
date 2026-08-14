import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (context.parentURL?.endsWith(".ts") && specifier.startsWith(".") && !specifier.endsWith(".ts")) {
      try {
        return nextResolve(specifier, context);
      } catch (error) {
        if (error?.code !== "ERR_MODULE_NOT_FOUND") throw error;
        return nextResolve(`${specifier}.ts`, context);
      }
    }
    return nextResolve(specifier, context);
  },
});

const {
  modelCanBeCustomized,
  modelIsExperimentalCandidate,
  modelIsW4A8Format,
  selectableModelsForSlot,
  selectedModelIsValid,
} = await import("../src/lib/modelSelection.ts");
const {
  persistStudioModelSelection,
  readStudioDraft,
  studioModelSelectionFromDraft,
} = await import("../src/lib/studioPolicy.ts");

const library = {
  id: "models-e",
  path: "E:/modle",
  name: "modle",
  layout: "auto",
  enabled: true,
  read_only: false,
  priority: 100,
  source: "user",
  exists: true,
  status: "ready",
  model_count: 3,
  can_update: true,
  can_remove: true,
  can_scaffold: true,
};

const candidate = (name, role, family, compatibility = "candidate") => ({
  name,
  path: `E:/modle/${name}`,
  role,
  family,
  compatibility,
  size_bytes: 1024,
});

test("structural candidates are selectable by role and current Studio mode", () => {
  const fl2va = candidate("MiniMax-H3-FL2VA_custom.safetensors", "dit", "fl2va");
  const ref2va = candidate("MiniMax-H3-Ref2VA_custom.safetensors", "dit", "ref2va");
  const videoVae = candidate("custom-video-vae.safetensors", "vae_video", "h3_video_vae");
  const audioVae = candidate("custom-audio-vae.safetensors", "vae_audio", "h3_audio_vae");
  const models = [fl2va, ref2va, videoVae, audioVae];

  assert.deepEqual(selectableModelsForSlot(models, [library], "modelPath", "t2v"), [fl2va]);
  assert.deepEqual(selectableModelsForSlot(models, [library], "modelPath", "ref2va"), [ref2va]);
  assert.deepEqual(selectableModelsForSlot(models, [library], "videoVaePath", "ref2va"), [videoVae]);
  assert.deepEqual(selectableModelsForSlot(models, [library], "audioVaePath", "ref2va"), [audioVae]);
  assert.equal(modelCanBeCustomized(ref2va, [library]), true);
});

test("invalid files, unknown families, and disabled libraries cannot be selected", () => {
  const invalid = { ...candidate("bad.safetensors", "dit", "ref2va", "invalid"), error: "bad header" };
  const unknown = candidate("unknown.safetensors", "dit", "unknown");
  const valid = candidate("ref2va.safetensors", "dit", "ref2va");
  const disabledLibrary = { ...library, enabled: false };

  assert.deepEqual(selectableModelsForSlot([invalid, unknown], [library], "modelPath", "ref2va"), []);
  assert.equal(selectedModelIsValid(valid.path, [valid], [disabledLibrary], "modelPath", "ref2va"), false);
  assert.equal(selectedModelIsValid("", [valid], [disabledLibrary], "modelPath", "ref2va"), true);
});

test("Kijai W4A8 stays discoverable but cannot be selected, while supported ConvRot remains selectable", () => {
  const w4a8 = {
    ...candidate("MiniMax-H3-Ref2VA_w4a8_mixed.safetensors", "dit", "ref2va", "unsupported"),
    metadata: { quantization: { formats: ["asym_w4a8_int8"], runtime_supported: false } },
  };
  const mislabeledW4a8 = candidate("MiniMax-H3-FL2VA-W4A8.safetensors", "dit", "fl2va");
  const convRot = candidate("MiniMax-H3-video_vae_int8_convrot.safetensors", "vae_video", "h3_video_vae");
  const stable = candidate("MiniMax-H3-Ref2VA_int8.safetensors", "dit", "ref2va");

  assert.equal(modelIsW4A8Format(w4a8), true);
  assert.equal(modelIsW4A8Format(mislabeledW4a8), true);
  assert.equal(modelIsExperimentalCandidate(w4a8), true);
  assert.equal(modelIsExperimentalCandidate(mislabeledW4a8), true);
  assert.equal(modelIsExperimentalCandidate(convRot), true);
  assert.equal(modelIsExperimentalCandidate(stable), false);
  assert.deepEqual(selectableModelsForSlot([w4a8], [library], "modelPath", "ref2va"), []);
  assert.deepEqual(selectableModelsForSlot([mislabeledW4a8], [library], "modelPath", "t2v"), []);
  assert.deepEqual(selectableModelsForSlot([convRot], [library], "videoVaePath", "ref2va"), [convRot]);
  assert.equal(selectedModelIsValid(w4a8.path, [w4a8], [library], "modelPath", "ref2va"), false);
});

test("custom model selection persists per project and automatic mode removes overrides", () => {
  const createStorage = () => {
    const values = new Map();
    return {
      getItem: (key) => values.get(key) ?? null,
      setItem: (key, value) => values.set(key, String(value)),
      removeItem: (key) => values.delete(key),
      clear: () => values.clear(),
    };
  };
  globalThis.localStorage = createStorage();
  globalThis.sessionStorage = createStorage();

  persistStudioModelSelection("project-a", {
    modelPath: "E:/modle/ref2va.safetensors",
    videoVaePath: "E:/modle/video.safetensors",
    audioVaePath: "E:/modle/audio.safetensors",
  });
  assert.deepEqual(studioModelSelectionFromDraft(readStudioDraft("project-a")), {
    modelPath: "E:/modle/ref2va.safetensors",
    videoVaePath: "E:/modle/video.safetensors",
    audioVaePath: "E:/modle/audio.safetensors",
  });
  assert.deepEqual(studioModelSelectionFromDraft(readStudioDraft("project-b")), {
    modelPath: "",
    videoVaePath: "",
    audioVaePath: "",
  });

  persistStudioModelSelection("project-a", { modelPath: "", videoVaePath: "", audioVaePath: "" });
  assert.deepEqual(studioModelSelectionFromDraft(readStudioDraft("project-a")), {
    modelPath: "",
    videoVaePath: "",
    audioVaePath: "",
  });
});
