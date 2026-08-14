# H3 Mode Routing

Use this reference to select the generation mode and preserve the official prompt structure. Choose one mode per generation request.

## Decision Table

| Mode | Use when | Do not use when |
| --- | --- | --- |
| `t2v` / T2VA | Text is sufficient to define the whole audiovisual clip | Any supplied image must be an exact boundary frame or identity reference |
| `first_frame` / I2VA | One image is the actual opening frame at 0.00 seconds | The image only supplies identity, style, costume, or product appearance |
| `last_frame` / L2VA | One image is the actual final frame | The image should appear throughout or only inspire the scene |
| `first_last_frame` / FL2VA | Two images are the actual opening and ending frames | The images are separate character/style references rather than endpoints |
| `ref2va` / full reference | Images, video, or audio define identity, product, scene, style, motion, voice, editing, continuation, or audio reuse | A single boundary image is the only reference relationship |

If an image is both an identity reference and an opening frame, use the boundary-frame mode and explicitly preserve identity. If several references have different jobs, use `ref2va` and define each job.

## Base-Mode Output Contract

T2VA, I2VA, FL2VA, and L2VA use these fields in this order:

```text
[alignment instruction when required]

integrated_multimodal_description: ...

overall_soundscape: ...

non_diegetic_music: ...
```

### T2VA

Omit an alignment instruction. Establish style and opening composition at `[Shot 1]`, then describe the visible and audible timeline.

Recommended arc: **opening fact -> dominant action -> turn or reveal -> readable final beat**.

### I2VA / first frame

Begin with:

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

Treat `<Picture 1>` as the literal opening state. Preserve identity, clothing, colors, composition, important objects, and spatial relationships before developing motion.

Recommended arc: **first-frame anchor -> action onset -> continuous development -> result or reaction**.

### FL2VA / first and last frame

Begin with:

```text
How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.
```

Replace `Shot N` and `S.SS` with the actual final shot and effective ending time formatted to exactly two decimal places. Prefer one continuous shot. Describe observable intermediate changes in body position, object state, composition, lighting, and camera position instead of naming a vague transformation.

Recommended arc: **opening state -> intermediate changes -> progressively narrowing differences -> exact ending state**.

### L2VA / last frame

Begin with:

```text
How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.
```

The image belongs to the final shot, not automatically to Shot 1. Infer a plausible earlier state and describe how subjects, props, camera, light, and scene state converge toward it.

Recommended arc: **plausible prior state -> causal transition -> gradual convergence -> exact final-frame landing**.

## Full-Reference Output Contract

Use all six sections in this exact order:

```text
subject_definitions:
...

summary:
...

retention_analysis:
...

detailed_description:
...

overall_soundscape:
...

non_diegetic_music:
...
```

### Reference labels

- `<Subject N>`: reusable visible identity, object, product, environment, costume, pose, style, motion, or effect.
- `<Picture N>`: a concrete keyframe, storyboard, edited frame, or composition anchor. Do not create one merely because an image supplied a subject's appearance.
- `<Video N>`: a source video being edited or continued, or a whole-video camera, cut, rhythm, or timing reference.
- `<Audio N>`: an audio signal being copied or referenced for voice, lyrics, music, rhythm, sound texture, or continuity.

Number subjects, pictures, videos, and audio independently in connection order. Keep every label's meaning stable across all sections.

### Summary relationship prefix

Begin `summary` with one or more non-repeating types joined by ` + ` and enclosed in square brackets, for example `[reference generation + audio reference]`:

- `keyframe completion`
- `reference generation`
- `video editing`
- `video continuation`
- `audio reuse`
- `audio reference`

Do not classify a file as editing, continuation, or audio reuse merely because it is present.

### Retention markers

Use exactly one line per label defined in `subject_definitions`.

Visible reference markers:

- `fully_preserved`
- `partially_preserved`
- `attribute_transfer`
- `weak_reference`

Audio markers:

- `fully_copy`
- `partially_copy`
- `reference`
- `weak_reference`

Judge retention against the assigned role, not against every pixel or sound in the source.

## Timeline Rules

- Write `[Shot 1]` without a timestamp.
- Start later cuts as `[Shot N] At MM:SS.mmm, ...`.
- Keep cut times strictly increasing and inside the requested duration.
- Use a cut only for new subject, space, state, viewpoint, or time information.
- Prefer camera movement for a smaller framing change.
- Describe movement type plus meaningful speed or amplitude; avoid stacked camera terms.
- Give every shot a visible composition, subject position, environment, lighting, action or state change, camera behavior, and synchronized sound.
- Reduce shot count before compressing actions into an implausible timeline.

## Speech And Sound

- Assign `(S1)`, `(S2)`, and later IDs in order of actual vocal events. Reuse each speaker ID.
- Put exact dialogue or lyrics inside `<d>[Language] ...</d>`.
- Keep identity, delivery, emotion, and physical action outside the `<d>` tag.
- Mark voice-over as off-screen and keep visible lips closed unless lip-sync is requested.
- Use `<scenetrans>` when speech continues over a cut and `<cutoff>` when the video ends mid-utterance.
- Put shot-specific dialogue, singing, music made inside the scene, and sound effects in the timeline body.
- Use `overall_soundscape` for ambience, physical sounds, and non-verbal human sounds across the clip.
- Use `non_diegetic_music` only for audience-only score. Write `N/A` when absent.

## Mode-Safety Check

Reject or clarify a plan when:

- A supposed first frame is used only as a loose style reference.
- A supposed last frame cannot be reached through a causal visible path.
- Two boundary images depict incompatible identities or spaces without an explicit transformation.
- Ref2VA labels change meaning between sections.
- Audio is claimed as copied when only timbre, rhythm, or mood should be referenced.
- Dialogue length cannot fit the requested duration at a natural delivery pace.
