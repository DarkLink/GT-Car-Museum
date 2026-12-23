# GT6 reference (experimental source)

`Status: experimental frontend and IR support · Not verified in-game · End-to-end target integration is incomplete`

Gran Turismo 6 is the first additional source generation after the GT5
reference. The public tree contains a GT6 frontend, an IR v1 exporter, shared
GT7 target branches for GT6 source forms, and synthetic unit tests. It is
**experimental**: the standard batch/compile orchestration remains GT5-centred,
parity with GT5 is not complete, and no in-game verification is claimed. Treat
the base operation boundary from the [GT5 reference](gt5.md): archive access
delegates to user-supplied external GTToolsSharp and a user key directory; no
keys, tools, or assets are bundled.

## Current scope

| Area | Status |
| --- | --- |
| Frontend modules (`modkit/frontends/gt6/`) | Present: read-only archive wrapper, SQLite SpecDB, RT04 text, MDL3/body_s decode, texture extraction, IR v1 exporter |
| Source inputs | User-supplied extracted vehicle directories, an already-decrypted SQLite SpecDB, extracted RT04 files, and optionally a PDIPFS directory accessed through external GTToolsSharp |
| GT6 → IR v1 | Present for extracted vehicle directories; includes physics normalization, raw GT6 tables, source inventory, geometry, textures, audio, and thumbnails |
| Shared GT7 target branches | Present for GT6 source forms (stock rows, lamps, glass/lens/decals, split cockpit, meter, wheel/tire/steering, active wing/suspension) |
| Shared public batch/compile orchestration | Not unified: the normal batch/compile path is still GT5-centred and does not yet load GT6 IR generically |
| Tests | Synthetic unit tests only (`modkit/tests/test_unit_gt6.py`); no game data in CI |
| In-game verification | None claimed; local offline diagnostics are separate evidence |

## Format notes

The following are implemented/verified at the public parser level; unknown or
unresolved fields remain explicit rather than inferred.

- **Archives and DB**: the PDIPFS reader launches external GTToolsSharp with
  `[gt6] key_dir` as its working directory for `listfiles`/`unpack`. The SpecDB
  reader opens a user-supplied, already-decrypted SQLite database read-only
  (`GENERIC_CAR`, `DEFAULT_PARTS`, `ENGINE`, `CHASSIS`, `SUSPENSION`, `GEAR`,
  `DRIVETRAIN`, `BRAKE`, `LSD`, `MUFFLER`, `TURBINEKIT`, `STEER`, tire, and
  variation tables). Public Python code performs no archive decryption.
- **MDL3 and body streams**: GT6 bodies use MDL3 headers with raw-deflate
  `body_s` packs (one or more named packs), PMSH quantized positions, FVF
  attribute streams, and SPU-style `p_fmt` triangle streams. Decoders cover
  several stream variants (ring-cache index formats, variable-bitwidth and
  `79f80000` streams), authored DEC3N normals (FVF normal attribute, with a
  median-dot guard and explicit smooth-fallback counters), canonical
  `LEVEL_0` sibling LOD matching, VM-derived LOD/interior/caliper roles, and
  texture extraction by explicit texture ID with inline fallback. Half-sheet
  window-frame UVs are scaled once and reused for alpha cutouts; decal
  materials export `source_decal`, share one half-sheet UV scale with alpha
  cutout/bias, and carbon overlays are biased to avoid coplanar depth fighting.
  Race exterior canopy glass that encloses the cockpit eye is deferred so it
  cannot render as a translucent film from inside the cockpit.
- **Wheels, interiors, meters**: inline PMSH models occur for wheels and
  interiors; interiors may be split (`interior` + `interior_s`); meter payloads
  use STRB timelines/frames including frame-label tables and multiple quads.
- **SpecDB normalization**: units and schemas differ from GT5 (for example drag
  coefficient stored in thousandths, 24-point torque curves, downforce
  scaling, automatic gear presets, active wing/suspension fields, and stock
  tire/steering tables, and all four packed VARIATION color words including
  `ColorChip1..3` and high-byte flags). Original table rows are preserved
  under `gt6_raw` while normalized fields are exposed for the target layer.
  Enum fields are passed through by target-engine field boundary rather than a
  hard-coded native-value whitelist; out-of-range values fail explicitly.
  Special tire compounds fail closed to a native cross-generation `TIRE` row
  (`gt5p_f1_07` -> `RACING_03_SOFT`) with a recorded reason; synthetic TIRE
  rows are not emitted because GT7's native TIRELIST/TIRE_MAX surface does not
  register new class rows.
- **RT04 text**: descriptions come from user-supplied extracted RT04 files.

## Parity and limitations

GT6 forms are not assumed to behave like GT5 forms merely because a field or
name looks similar. The integration must follow
[source-generation parity](../guides/source-generation-parity.md): record
`Reuse` / `Explicit difference` / `Unresolved` / `Not applicable` for every
affected GT5 mechanism, use the shared target gates and final readback, and
report unknown materials, names, or fields instead of defaulting them. Use
`modkit verify-preview <out-dir>` for pack-independent readback of an
assembled preview.

Known limits of the current public state:

- The IR exporter writes GT6-specific metadata and does not yet satisfy every
  registry/allocation field required by the shared `load_vehicle()` path.
- The standard batch/six-car orchestration does not load GT6 vehicles; local
  experimental builds used separate entry points, which is the main reason
  GT5-solved invariants were not automatically enforced.
- Several parity areas remain open or need regression tests: GT6 car/paint
  body multi-color factory rows (source reflection ramps/LUTs are not yet
  archived, so color chips are registered at table level but do not recolor
  the body), per-material wheel rim atlases, wheel-carrier motion/animation,
  HQ controlled tail/reverse lamp paths, cockpit alpha/depth semantics,
  source-derived audio bank allocation proof, and complete public
  batch/compile orchestration for GT6 IR.
- No GT6 vehicle, tier, or regional variant is claimed to be fully verified.
  Offline readback and read-only parsing are not in-game evidence.

See [adding a source game](../guides/adding-a-source-game.md),
[testing and parity](../guides/testing-and-parity.md), and
[known issues](../known-issues.md).
