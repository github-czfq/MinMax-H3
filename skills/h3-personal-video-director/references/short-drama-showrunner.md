# Short Drama Showrunner

Use this reference for serialized fiction, dialogue scenes, cliffhangers, recurring characters, or any request that spans more than one generated clip.

## Build Order

1. Lock the premise, audience promise, episode duration, platform, and prohibited content.
2. Create the character bible before writing shots. Separate immutable traits from slowly changing state.
3. Write beats before dialogue: hook, pressure, choice, reversal, consequence, cliffhanger.
4. Split the episode into generation units that fit the available H3 duration. Give each unit one dominant action and one emotional turn.
5. Record the outgoing state of every unit in the continuity ledger before writing the next prompt.
6. Generate dialogue only after blocking and duration are credible.

## Story Unit Contract

Each unit must define:

- `unit_id`: stable episode and shot identifier.
- `story_job`: the single new fact, decision, reveal, or reversal.
- `opening_state`: character positions, props, wardrobe, injuries, time, light, and emotion inherited from the previous unit.
- `action`: one observable action chain that fits the duration.
- `dialogue`: exact speaker text, pauses, interruptions, and required reaction shots.
- `closing_state`: the precise pose, gaze, prop position, emotion, and sound state handed to the next unit.
- `generation_mode`: T2V, first frame, last frame, first-last frame, or Ref2VA.
- `reference_bindings`: identity, wardrobe, location, voice, and motion sources with preservation levels.

Do not put an entire episode into one short generation. Split at an irreversible action, reveal, entrance, exit, or line delivery.

## Character Continuity

Classify state as:

- **Immutable**: identity, facial structure, age range, body type, habitual voice, core relationships.
- **Slow state**: hairstyle, wardrobe version, makeup, injury, carried object, trust level, known information.
- **Shot state**: pose, gaze, hand occupancy, screen direction, emotional intensity, camera side, local lighting.

Before each generation, inject only the immutable traits that are visible or audible plus the previous closing state and the current target state. Repeating an entire biography in every prompt creates noise.

## Beat Patterns

Choose one pattern per short unit:

- **Discovery**: notice -> verify -> react -> conceal or reveal.
- **Confrontation**: demand -> deflect -> evidence -> status reversal.
- **Temptation**: offer -> resistance -> private cost -> choice.
- **Rescue**: danger -> failed attempt -> decisive action -> new complication.
- **Romantic tension**: proximity -> misread signal -> involuntary reaction -> interruption.
- **Comic reversal**: confident setup -> contradictory evidence -> held reaction -> punch line.
- **Cliffhanger**: apparent resolution -> new visual fact or voice -> reaction -> cut before explanation.

Avoid a cliffhanger that depends only on vague music or a character saying "What?" without a concrete new fact.

## Dialogue Timing

- Keep spoken text short enough for natural delivery. Budget roughly 2.5 to 4 Chinese characters per second or 2 to 3 English words per second, then leave reaction time.
- Preserve user-supplied dialogue verbatim.
- Assign every line to a visible or clearly off-screen speaker.
- Describe mouth action only for the active speaker. Give listeners observable reactions instead of generic emotion labels.
- Use source audio as authoritative when exact performance, pacing, or lip sync must be preserved.

## Shot Design

- Maintain screen direction and camera side unless the crossing is motivated and visible.
- Use first-frame mode when identity and opening blocking matter most.
- Use first-last-frame mode for entrances, exits, object transfers, reveals, or precise continuity handoffs.
- Use Ref2VA when identity, voice, performance rhythm, or source motion must be combined.
- Use T2V for inserts, establishing shots, abstract transitions, or scenes without locked identity.

## Series QA

Check before handing off:

- No character knows information they have not learned.
- Wardrobe, injuries, props, time of day, weather, and location access match the ledger.
- Every episode changes a relationship, objective, risk, or known fact.
- The first visible beat is understandable without exposition.
- The final beat contains a concrete unresolved consequence.
- Every generation unit can stand alone while handing a precise state to the next unit.

