# Game-side verification (optional user procedure)

`Status: guidance only · Public layer does not perform live writes or in-game acceptance`

The public v0.1.0 toolkit stops at plaintext payloads, IR/registry outputs,
`PVFS` previews, JSON reports, localization patches, and shop JSON. It does
**not** write a live game installation, save data, or an encrypted overlay, and
the project does not claim in-game verification for public output.

## Evidence levels

Use [evidence and claims](../contributing/evidence-and-claims.md) to label
results:

1. **In-game verification** — observed in a running game with a user-deployed
   change.
2. **Offline readback** — decode/re-read generated files with independent
   parsers before entering a game.
3. **Read-only parsing** — inspect original/source files without writing.
4. **Hypothesis** — unverified inference or planned behaviour.

Public tests/readback belong to levels 2–3. Never describe them as level 1.

## If a user chooses to deploy elsewhere

Deployment, encrypted-volume authoring, RT05 editing, save handling, and game
process checks are outside this repository. A user who independently has such
tooling should:

- Work on copies/temporary directories and keep original game files read-only.
- Verify that the game is not running before replacing files; keep known-good
  rollback checkpoints and backups of shop/save data.
- Treat deployment as a separate experiment with its own evidence record; do
  not imply the public toolkit generated or validated it.

## Suggested in-game observation checklist (for private user experiments)

Record commit/tool versions and the exact deployed files first. Then separate
observations by feature rather than reporting a single pass/fail:

- showroom/thumbnail, menu text and four-language strings;
- exterior/race model appearance, LOD/state switches, wheels, shadows;
- cockpit interior, steering, gauges, driver camera/sightline;
- engine/exhaust/start audio, gear/RPM cues;
- dealer colors/variants, brand registration, shop entry and shop rollback;
- lights/brake/night states, active aero/special effects (per condition).

Report what was actually observed, the build/date, and any unverified states.
Do not extrapolate from one car/profile to another or from a static state to an
animation curve. The public [known issues](../known-issues.md) page records
historical evidence limits from the predecessor project and is not a promise of
in-game success.
