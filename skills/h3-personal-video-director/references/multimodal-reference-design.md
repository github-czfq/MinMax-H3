# Multimodal Reference Design

Use this reference when more than one asset contributes to the result, or when any video or audio reference is present.

## Runtime Limits

- Use at most 12 total reference files.
- Use at most 9 images, 3 videos, and 3 audio clips.
- Keep the number of visual references at least as large as the number of audio references.
- Do not use audio as the only Ref2VA reference.

Prefer fewer well-assigned references over filling every slot.

## Asset Role Vocabulary

Give each asset one primary role. Add secondary roles only when they do not conflict.

### Image roles

- `identity`: face, body, hairstyle, animal, object, or product identity.
- `wardrobe`: clothing, makeup, accessories, or material finish.
- `composition`: subject placement, camera height, framing, or negative space.
- `environment`: location, architecture, weather, or spatial layout.
- `lighting`: direction, contrast, color temperature, reflections, or time of day.
- `style`: rendering language, texture, lens character, or art treatment.
- `keyframe`: a concrete target frame inside the timeline.
- `storyboard`: shot order, staging, or coverage plan rather than pixel identity.

### Video roles

- `source_edit`: preserve and modify the supplied video.
- `continuation`: continue from its final state.
- `motion`: copy or reference body, object, camera, or effect motion.
- `camera`: reference lens movement, blocking, or coverage.
- `rhythm`: reference cut timing or action cadence.
- `performance`: reference acting, gesture, or choreography.
- `environment_motion`: reference traffic, crowds, water, smoke, cloth, or weather behavior.

### Audio roles

- `full_copy`: reuse the complete signal as the target audio.
- `partial_copy`: reuse a selected range or layer.
- `voice`: reference timbre, pace, accent, emotion, or delivery.
- `dialogue_content`: preserve audible words without necessarily copying the signal.
- `lyrics`: preserve sung words and phrasing.
- `beat`: reference tempo, rhythm, section changes, or accent points.
- `music_style`: reference instrumentation, production, or energy without copying.
- `sound_texture`: reference ambience, machinery, crowd, vehicle, Foley, or effect character.

## Preservation Levels

Assign one priority before prompt writing:

- `must_keep`: factual or identity-critical; do not change without permission.
- `strong`: preserve unless it prevents the requested action.
- `guide`: follow the main characteristics while adapting to the shot.
- `inspiration`: borrow a broad tendency only.

Use the retention marker that matches this priority and the asset's assigned role. Do not promise full preservation for several mutually incompatible references.

## Conflict Resolution

Resolve conflicts in this order:

1. User-stated facts, exact dialogue, legal copy, and explicit boundary frames.
2. `must_keep` identity, product, logo, wardrobe, and location references.
3. Current-shot continuity from the previous generated shot.
4. Composition and action feasibility.
5. Lighting, style, camera, motion, rhythm, and inspiration references.

When two `must_keep` assets conflict, stop and ask one concise question. Never blend different people, product versions, uniforms, or logos into an invented hybrid.

## Reference Map

Build this map before the prompt for production-pack output:

| Asset | Kind | Primary role | Priority | Appears in | Preserve | May change |
| --- | --- | --- | --- | --- | --- | --- |
| Picture 1 | image | identity | must_keep | Shot 1-3 | face, hair, body proportion | expression, pose |
| Picture 2 | image | wardrobe | strong | Shot 1-3 | color, cut, accessories | cloth motion |
| Video 1 | video | camera | guide | Shot 2 | path, speed class | setting, subject |
| Audio 1 | audio | voice | strong | Shot 1-3 | timbre, pace | exact signal |

Do not include this table in prompt-only output.

## Identity And Product Lock

At the first clear appearance, restate only the traits required to recognize the subject:

- face shape and stable distinguishing features;
- hairstyle and visible accessories;
- wardrobe version and dominant materials;
- body or product proportions;
- logo, label, interface, or packaging facts when supplied;
- current position and orientation in the space.

Avoid an exhaustive biometric inventory. Repetition should stabilize identity, not consume the timeline.

For products, separate **factual geometry** from **cinematic treatment**. Preserve geometry, controls, label placement, color, and materials; allow camera, lighting, environment, particles, and pacing to change.

## Audio Binding

Decide whether the target copies an audio signal or only references it.

- Use `fully_copy` only when the entire supplied local clip becomes the entire target soundtrack.
- Use `partially_copy` when a time range or selected layers are reused, or when new audio is added over the copied source.
- Use `reference` for voice timbre, pace, rhythm, lyrics, music style, or sound texture without signal reuse.
- Keep written dialogue or lyrics authoritative when they conflict with the reference audio, unless the user explicitly asks to reuse the source words.
- Use `[unclear]` for unintelligible words. Never guess missing lyrics or dialogue.

Bind a speaking or singing visible subject to a stable speaker ID. A music track containing vocals does not create a visible speaker unless someone in the target performs those vocals.

## Video Editing And Continuation

For editing, explicitly divide the source into:

- `preserve`: timing, action, framing, subject, audio, or selected source regions;
- `replace`: environment, wardrobe, product, style, effects, dialogue, or audio layers;
- `add`: new subject, prop, title-safe space, reaction, or sound;
- `remove`: unwanted object, speech, logo, background, or source layer.

For continuation, state the source video's final observable state: subject pose, gaze, prop state, camera motion, location, lighting, and active audio. Make the new first shot begin from that state before introducing a change.

## Multimodal QA

Check that:

- reference order matches the actual connection order;
- each file has one stable primary role;
- no label is defined but unused;
- no asset is described as copied when it is only referenced;
- identity and product facts outrank mood and style;
- audio has a visual counterpart when required by the runtime;
- the planned action can preserve all `must_keep` traits;
- the prompt names what can change as clearly as what must remain fixed.
