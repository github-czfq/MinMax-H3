# Quality And Iteration

Use this reference to review a generated video, diagnose a mismatch, or prepare the next attempt.

## Review Evidence First

Describe observable evidence before recommending changes. Separate defects into:

- identity and subject fidelity;
- anatomy and physical motion;
- composition and camera behavior;
- temporal continuity;
- product, text, logo, or factual accuracy;
- lighting, material, and style;
- dialogue, lip sync, ambience, music, and audio artifacts;
- delivery issues such as black frames, frozen frames, clipping, aspect ratio, or unreadable safe areas.

Do not diagnose model internals from appearance alone.

## Minimum-Change Retry

Change the smallest number of variables that can plausibly fix the defect:

1. Correct reference role or preservation level.
2. Simplify the action or timeline.
3. Clarify the opening and closing state.
4. Reduce camera motion or shot count.
5. Remove conflicting style language.
6. Change mode only when the current asset relationship is wrong.
7. Change generation parameters only when the defect is clearly parameter-related.

Never recommend a random seed change as the only fix for a structural prompt or reference problem.

## Common Defects

| Symptom | Likely prompt or reference cause | Smallest useful change |
| --- | --- | --- |
| Face drifts | identity source mixed with style or weakly preserved | assign one identity source and mark its visible traits as must keep |
| Product shape changes | product treated as inspiration | lock geometry, label, color, quantity, and orientation |
| Extra limbs or warped hands | too many simultaneous actions or occlusions | reduce hand tasks and keep hands visible in one readable action |
| Camera wanders | multiple competing camera verbs | choose one camera path and one stopping point |
| Scene jumps | too many beats for duration | remove cuts and write one continuous physical transition |
| Wrong ending | target state is abstract | describe exact pose, object position, gaze, framing, and light at the end |
| Lip sync weak | dialogue not exact or multiple active speakers | preserve exact audio/text and isolate the active speaker |
| Music fights dialogue | sound roles are conflated | reduce music, protect speech range, and define diegetic versus non-diegetic sound |
| Fake text or claims | model asked to invent copy | supply exact copy or remove visible text requirement |

## Retry Report

For a review pass, return:

1. `Observed`: concise evidence with timestamps where useful.
2. `Priority`: the one defect that most harms the objective.
3. `Cause hypothesis`: prompt, reference, continuity, sound, or delivery cause stated with uncertainty.
4. `Next change`: the smallest concrete prompt or binding revision.
5. `Keep unchanged`: elements that already work.
6. `Acceptance check`: what must be visibly or audibly true in the next render.

## Acceptance Gates

- Identity, product, wardrobe, logos, and exact facts remain stable.
- The dominant action is physically readable and finishes inside the duration.
- Camera motion has a purpose and a stable endpoint.
- Dialogue and music are intelligible without clipping or contradictory sources.
- The final frame supports the intended edit, call to action, or next-shot handoff.
- The retry changes are traceable and do not introduce unrelated creative drift.

