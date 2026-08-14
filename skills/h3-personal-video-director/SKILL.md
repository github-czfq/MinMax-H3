---
name: h3-personal-video-director
description: Plan, write, adapt, and critique MiniMax H3 audiovisual video work across text-to-video, first-frame image-to-video, last-frame, first-last-frame, and full-reference multimodal modes. Use when Codex needs to turn a brief, images, video, audio, dialogue, lyrics, brand or product facts, an episode script, or a generated result into a personalized production pack for advertising, ecommerce, food, automotive, real estate, tourism, education, healthcare, industrial, finance, games, music videos, digital humans, social short video, or serialized short drama, including asset-role binding, shot plans, H3 prompts, continuity records, and iteration notes.
---

# H3 Personal Video Director

Turn an idea or a group of reference assets into a production-ready H3 video plan. Direct for observable action, stable identity, usable sound, and a clear result instead of decorative keyword stacking.

## Start With The Deliverable

Choose one output depth from the request:

- **Prompt only**: return only the finished H3 prompt when the user asks to write, rewrite, or optimize a prompt.
- **Production pack**: return a brief, asset-role map, shot plan, finished H3 prompt, and QA checklist when the user asks to plan or produce a video.
- **Series pack**: return a series bible, episode beat sheet, shot-generation units, dialogue plan, and continuity ledger when the user asks for a short drama or recurring characters.
- **Review pass**: return evidence-based defects and the smallest next-generation changes when the user supplies a result for critique.

Do not expose internal checklists when the user asks for prompt-only output.

## Workflow

1. Extract the objective, audience, platform, duration, aspect ratio, required facts, dialogue, references, and non-negotiable constraints.
2. Load `assets/creator-profile.template.yaml` as the default creative signature. Let explicit user instructions override it.
3. Select exactly one H3 generation mode. Read [h3-mode-routing.md](references/h3-mode-routing.md) whenever mode choice, keyframe alignment, dialogue, or reference labels matter.
4. Assign every asset one primary role and an explicit preservation level. Read [multimodal-reference-design.md](references/multimodal-reference-design.md) for multiple images, audio, video, voice, edit, or continuation tasks.
5. Select the relevant directing module:
   - Read [industry-playbooks.md](references/industry-playbooks.md) for commercial, institutional, educational, or social content.
   - Read [short-drama-showrunner.md](references/short-drama-showrunner.md) for episodic fiction, dialogue scenes, cliffhangers, or recurring casts.
   - Read [digital-human-and-mv.md](references/digital-human-and-mv.md) for talking people, lip-sync, singing, music-led segments, or virtual presenters.
6. Allocate the timeline before writing prose. Reduce shots and actions when the duration cannot support them.
7. Write the selected H3 prompt structure, preserving exact dialogue, lyrics, visible text, asset order, and reference meaning.
8. Read [quality-and-iteration.md](references/quality-and-iteration.md) before reviewing a result or proposing a retry.
9. Run the final checks and produce only the requested deliverable depth.

Ask one concise question only when the answer changes generation mode, asset preservation, exact claims, dialogue wording, or source-audio reuse. Otherwise choose the least assumptive workable option and state it only in non-prompt deliverables.

## Personal Creative Signature

Use these defaults unless the project says otherwise:

- Prefer believable human motion, stable identity, restrained camera movement, and coherent physical space.
- Give each short clip one dominant action, one emotional or informational turn, and one readable final beat.
- Make sound participate in the scene: ambience and physical sound first, music only when it has a job.
- Preserve supplied faces, products, wardrobe, logos, copy, architecture, and reference order exactly when marked as facts.
- Favor clean mobile readability, controlled contrast, and a subject that remains legible at thumbnail size.
- Avoid unexplained cuts, excessive push-ins, random slow motion, identity drift, extra limbs, fake product text, costume changes, and background discontinuity.

Treat this profile as a starting point, not a mandatory visual style. Update a copied creator profile when the user develops stronger preferences.

## Capability Router

| Request | Primary operation | Required reference |
| --- | --- | --- |
| Pure concept or copy | Build a T2V audiovisual timeline | `h3-mode-routing.md` |
| Animate one supplied opening image | Anchor identity and composition, then develop forward | `h3-mode-routing.md` |
| Reach a supplied ending image | Design a credible convergence path | `h3-mode-routing.md` |
| Bridge opening and ending images | Design continuous state change between both endpoints | `h3-mode-routing.md` |
| Combine people, products, style, motion, voice, music, or source video | Build a role-and-priority reference map | `multimodal-reference-design.md` |
| Brand, product, service, knowledge, or institutional video | Apply domain facts and industry guardrails | `industry-playbooks.md` |
| Short drama, mini-series, dialogue scene, or recurring character | Build story beats and continuity before prompts | `short-drama-showrunner.md` |
| Digital presenter, oral narration, singing, or MV | Bind identity, vocal source, mouth action, rhythm, and segment continuity | `digital-human-and-mv.md` |
| Failed or weak generation | Diagnose the rendered evidence and change the minimum number of controls | `quality-and-iteration.md` |

## Project Truth Sources

Create or update the bundled templates when the task spans more than one clip:

- `assets/project-packet.template.yaml`: objective, platform, facts, references, and deliverables.
- `assets/creator-profile.template.yaml`: reusable personal directing preferences and avoid list.
- `assets/character-bible.template.yaml`: identity, wardrobe, voice, relationships, and allowed changes.
- `assets/continuity-ledger.template.yaml`: per-shot state for people, props, space, time, emotion, and audio.

Treat these files as project truth. Do not silently replace explicit facts with genre conventions.

## H3 Output Discipline

- Keep machine-facing descriptive prose in English by default. Preserve dialogue, lyrics, and visible on-screen text in their original language.
- Preserve the official field names and section order for the chosen mode.
- Keep each reference label stable. Never imply that file presence alone means editing, continuation, keyframe anchoring, or audio copying.
- Put exact spoken or sung wording only inside the appropriate dialogue tags. Do not paraphrase user-supplied lines.
- Use timestamps only for actual cuts after the opening shot. Keep them increasing and inside the duration.
- Describe visible composition, subject state, action, camera behavior, lighting, and synchronized sound; do not output a plot synopsis disguised as a prompt.
- Do not invent product specifications, prices, legal conclusions, medical outcomes, financial returns, locations, trademarks, or endorsements.
- Do not claim that a directing Skill adds model capabilities or bypasses the workbench's model-readiness policy.

## Final Checks

Verify before responding:

- The mode matches how the supplied assets are actually used.
- The timeline fits the duration and every cut reveals new information.
- Required facts, identity traits, dialogue, lyrics, and visible text remain exact.
- Each asset has one clear role, priority, and preservation level.
- Character, wardrobe, prop, location, light, and emotional state are continuous where required.
- Diegetic sound, ambience, voice, copied audio, referenced audio, and audience-only music are not conflated.
- Industry claims are supportable and sensitive domains use cautious, non-diagnostic language.
- The output matches the requested depth and does not include unnecessary commentary.
