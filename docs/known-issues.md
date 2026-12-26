# Known issues and evidence matrix

`Status: v0.1.0 · Applies to: public source tree and predecessor evidence`

The v0.1.0 verification used synthetic tests, offline readback of existing
local plaintext outputs, read-only parsing, and local parity checks. It did
not re-run a full original-game import or full rebuild, and it was **not**
verified in-game; no live RyGT or save writes were performed. Historical
observations below come from different predecessor snapshots and must not be
read as a claim that every feature passed on a single final build.

## Public layer limitations

- **GT4 target pilot (experimental).** The [frontend](reference/gt4.md)
  exports inspection bundles, static MDL4 snapshots, and an experimental
  four-wheel or single-front target IR (`gt4-target-1`) with wheel rigs, CAR5
  info, ENGN audio loops and translated target rows. The 1886 Daimler Motor
  Carriage (paired front) and Benz Patent Motor Wagen (single front) exercise
  fixed-wheel whole-inch diameters above 1000 mm, a single-front slot layout,
  category-100 fallback, low-gear fallback and shared source audio. Offline
  stabilization deduplicates textured wheel slots (8/6 live slots, chrome
  template slots retired), filters body unclipped pure-black alpha masks and
  duplicate multi-pass packets, keeps tucked native `m0023` tire-shape links
  for swappable <=25-inch GT4 cars, and binds fixed-wheel/oversized GT4 cars
  (`NoChangeWheel=1` or rim >25 inches) to an invisible zero-mesh `m0023`-derived
  tire model with wheel-swap lock (`+0x54=0`), safe native-like profile and
  crown convexity admission checks (explicit outer diameter and physics radius
  remain unchanged). Single-front target tread maps to `20 mm` with a
  `+0.010 m` visual offset on `corner 0` and an explicit front camber-gain
  override (`SUSPENSION +0x60 = 0.01`, ~`1 deg/m`), passive fixed suspensions use the
  native kart-type kinematics preset (caster 2.71875°), native-median rebound
  limits, source springs, literal `0/0` anti-roll bars and a 15% unsprung mass
  cap for lightweight corners (<100 kg; 35% otherwise). GT4 audio preserves the
  template track gains and encodes the idle-derived startup at its natural
  playback rate. Source body lamps/brake lighting, cockpit interior/meter,
  full palette texture selection, garage simulation-based PP and race entry,
  low-RPM audio routing, single-front and oversized-wheel in-game behavior,
  and some tire/gear/4WD field mappings remain unresolved. Target IR is admitted through
  the shared `load_vehicle`/registry/`compile_gt7`/merge/admission path
  (`modkit gt4`, `modkit merge-previews`, `registry build --gt4-ir-root`), while
  the legacy `batch` object cache remains GT5-centred. Inspection bundles still
  set `admissible=false`; the pilot is not part of the verified v0.1.0 baseline
  and has not been verified in-game by the public test suite.
- **Role-based multi-donor body rebuild (V16, experimental).** V13/V14 reused
  non-legacy donor templates without their material dependencies and regressed
  against the V12 legacy 787B baseline (livery-projection factory shader
  producing camouflage, cabin meshes emitted into `GTBE_BODY` with unsupported
  `map1R3` FVF packing and a dark borrowed material, non-paint buckets borrowing
  the atlas paint, and dark trim/livery combined0 selection). V15 temporarily
  restored all legacy 787B body payloads. V16 adds explicit per-donor
  `material_roles` (paint-like `map1map2`/`map1` atlas shader, solid PBR
  template, glass/lens template, `GTBE_MENU_INTERIOR` cabin slots), private
  role-material allocation with validated t4 columns, t4 factory colour rows
  written through the solid PBR template, cabin model-membership routing and
  fail-closed compile guards (`donor_profiles.select_body_donor` /
  `BODY_REBUILD_AUDITED`). The nine GT4/GT5 experimental cars are rebuilt on
  matched body donors: `street_universal` for DOME-ZERO, Elise and Isuzu, and
  for the Daimler/Benz bodies (using `open_vintage` only for CAR5 cameras/lamp
  metadata); `race_general` for Furai, the 908s and Ford. GT6 FXX/X2014 keep
  legacy 787B bodies with matched CAR5/lamp metadata. Factory colour rows,
  body triangle domains and GT4 geometry/light multisets are checked offline
  against V12; GT5 race cabin buckets without a donor menu interior model are
  deferred (not emitted into `GTBE_BODY`). Non-legacy trim/glass/lens/weave
  shaders are donor-native role templates rather than legacy 787B shaders, so
  in-game appearance and the shifted stock lamp channel mapping still need
  visual verification. The remaining archetypes (`open_vintage` without a
  paint-like combined0, `open_roadster`, `open_kart`, `open_formula`) have not
  been audited for body rebuild and stay on the legacy template. Runtime-v3
  profile data is local workspace output; it is not committed to the public
  repository. V17 fixes the V16 in-game regressions: every non-paint role now
  carries its own template FVF (multi-stream stream-5 lens/glass templates are
  resolved to a single-stream declaration with the same attribute sequence;
  a compile-time role FVF contract rejects mismatches), GT4 auxiliary
  shadow/occlusion proxies follow the compiled body silhouette instead of an
  enclosing ellipsoid (which appeared as grey blobs on the 1886 carriages), and
  race `basicTail` bodies keep a static atlas-albedo tail-ring draw while
  restoring reverse flares on native channel-0 flare slots. Still awaiting
  in-game verification. V18 fixes the V17 follow-up regressions: single-stream
  body meshes clear stale secondary-stream descriptor words (FWRKR integer
  division by zero when loading a donor whose retired mesh still referenced a
  rewritten glass FVF), GT5 HQ cabins use the donor's native interior
  shader/FVF with the atlas sampler and cockpit lighting transfer instead of the
  exterior paint shader (which showed as a grey canopy blocking the seats), and
  GT5 occlusion/race SS proxies reuse scaled source shadow hulls instead of
  enclosing ellipsoids.
- **Updates after V18**. GT5 shadow hulls are bounded and occlusion stays
  below the cabin floor. The GT4 high open bench path retargets the demo
  sweep and optional end boxes. It checks wheel shadow bounds in both
  tiers and separates the non-legacy HQ caster from the small occlusion
  proxies. Compatible GT5 native donors can preserve paired reverse
  emitters through factory-row cleanup. This requires direct RGB bindings
  and a compatible draw. Mask-only and other layouts remain unresolved.
  The garage UI mapping, moving shadows and light response under gear
  changes still need in-game checks.
- **Plaintext outputs and public PVFS**: public `PVFS` is a new plaintext
  container; it is not the retail encrypted VFS and cannot be mounted in-game.
  The public tree cannot produce a game-loadable encrypted overlay or edit
  RT05/saves. The GT5 import path is separate: it delegates archive
  listing/unpacking to user-supplied external GTToolsSharp (see
  [GT5 reference](reference/gt5.md)).
- **GT5 import is not plaintext-only**: the retained GT5 import path calls a
  user-supplied external `GTToolsSharp` (.NET 10) with a user-provided key
  directory (`key.json`) for `listfiles`/`unpack` on user-owned PDIPFS/GT.VOL
  archives. No keys or tools are bundled; this path is intended for personal
  research on user-owned inputs, and users are responsible for confirming
  their authorization and compliance. Public Python code implements no key
  location/extraction or decryption routines.
- **GT6 support is experimental**: GT6 frontend, IR export, and shared target
  branches are present, but the shared batch/compile path is still GT5-centred,
  parity with GT5 is incomplete, and no in-game verification is claimed. See
  the [GT6 reference](reference/gt6.md) and
  [source-generation parity](guides/source-generation-parity.md).
- **No bundled inputs/tools**: game assets, keys, reference packs, GTToolsSharp,
  vgmstream, fonts, and generated outputs are user-supplied and excluded. The
  public GT5 reader configures `[gt5] key_dir` and launches the external
  GTToolsSharp with that directory as its working directory; public Python code
  does not parse or bundle keys.
- **Reference pack required for text/reference flows**: long-form vehicle
  descriptions, dialogue, histories, brand fields, dealer-slot tables, and
  test expectations live in a local non-public pack. Without a pack, related
  commands fail explicitly and pack integration tests skip. Six vehicle
  names/labels (listed in the matrix below) and a small number of documented
  historical identifiers, geometry-route names, and fixed values remain in
  public documentation/source (see [PROVENANCE](../PROVENANCE.md) and the
  hygiene allowlist).
- **Narrative-text removal**: some predecessor text was AI-written from search
  information and moved to the local pack; it is not guaranteed verbatim game
  text. Public pages/docs are intended to contain no long-form vehicle
  narrative, but short names, labels, identifiers, and reference values remain
  as noted above; manual content review remains a release gate.
- **Historical reference branches**: body map/template conditions and
  material/geometry quirks (including vehicle/brand identifiers such as
  `furai_concept_08__gt5`, `dome_zero_78__gt5`, and 787B/Countach references)
  remain frozen for v0.1 byte parity and are marked as known exceptions; v0.2
  plans pack-driven parameterization.
- **Empirical budget**: the 14.5 MB race-body budget is a project safeguard, not
  an engine hard limit (native reference bodies can exceed it).
- **Windows-first**: integration tooling/readers assume Windows paths/APIs;
  only synthetic tests are portable-friendly.
- **External tool variance**: GTToolsSharp .NET/packaging and vgmstream builds
  may vary; local 5.3.5 drop was incomplete, while a complete 5.3.1 DLL ran
  with .NET roll-forward.
- **Outputs and third-party content**: generated IR/payload/PVFS/shop/text
  outputs can contain third-party or game-derived content. Running this
  software does not by itself place its output under the GPL; an output that
  constitutes a work based on the program may be covered by the GPL. This
  project grants no rights to third-party game content. Do not redistribute
  third-party material without authorization or another applicable legal
  basis. Do not submit game-derived files to this repository.
- **`public-vfs` self-disclosure**: same-implementer black-box comparison, no
  independent two-team clean-room process, and no legal certification or
  written legal sign-off is claimed; legal review status is recorded outside
  this repository.

## Historical six-car feature matrix

The names and pack labels in this table are retained historical known-issue
identifiers; they are not bundled reference data and do not imply affiliation
or endorsement. See README and THIRD_PARTY_NOTICES for notices.

| Vehicle (pack label) | Tier / cockpit | Steering / meter | Colors | Audio | Shop/brand | Evidence / known gaps |
| --- | --- | --- | --- | --- | --- | --- |
| Mazda Furai Concept '08 (`furai_concept_08`) | Standard; template cockpit (no independent interior/meter) | Template/omitted | 12 | GT5 engine/exhaust/start audio | Mazda GT7 maker; dealer slots; DOME shares batch flow | Geometry/materials/audio verified offline in predecessor parity runs; 787B template fallbacks; not all in-game visual states re-tested; six-car final snapshot evidence is historical |
| DOME-ZERO Concept '78 (`dome_zero_78`) | Standard; template cockpit | Template/omitted | 1 | GT5 audio | Independent DOME manufacturer + logos | Geometry/materials/audio verified offline; template cockpit; DOME pop-up/active-aero/effect states not exhaustively re-tested |
| Peugeot 908 HDi FAP Oreca (`_908_hdi_fap_oreca_10`) | Premium; independent cockpit/steering/meter | Independent | 1 | GT5 audio | Peugeot | Payload/geometry/audio offline parity; some visual/lighting states not re-tested |
| Peugeot 908 HDi FAP Peugeot Sport (`_908_hdi_fap_peugeot_sport_10`) | Premium; independent cockpit/steering/meter | Independent | 1 | GT5 audio | Peugeot | Same as above |
| Lotus Elise 111R (`elise_111r_04`) | Premium; independent cockpit/steering/meter | Independent | 12 | GT5 audio | Independent Lotus brand | **Known defect (SixSignals):** track headlight body, taillights, and brake lights did not light; SixOptics track headlight also failed; other visual states not exhaustively re-tested |
| Ford GT LM Spec II (`ford_gt_06_t`) | Premium; independent cockpit/steering/meter | Independent | 1 | GT5 audio | Ford | Payload/geometry/audio offline parity; not all in-game visual states re-tested |

Notes:

- Color counts/tier/cockpit ownership shown below are reference facts from the
  local pack and manifest; this table is a documented public exception, not a
  universal guarantee for every GT5 regional variant.
- Historical snapshots: SixSignals (latest predecessor freeze) had the Elise
  lighting issue above; SixOptics track-headlamp failure was observed in an
  intermediate variant; SixNight crashed and was archived only. These are not
  silently "fixed" by the migration.
- Not exhaustively re-tested in predecessor snapshots: shadow fidelity, brake
  disc position inside wheels, garage top view, photo-mode shadows, DOME pop-up
  continuous animation, active aero, special effects, paint retention after
  restart, wheel motion states, and per-feature in-game verification for each
  vehicle.
- Offline verification for the public layer covers deterministic payloads, IR,
  registry, shop JSON, localization patches, and plaintext PVFS previews on
  existing local inputs; these are public-layer readback results, not in-game
  verification. Local-only companion checks, if any, are not public evidence
  and are recorded outside this repository.

## Race lighting after v0.1.0

**Offline readback only.** Earlier builds could select a projector cover as
the bulb, leave the near tail draw empty, or light a night mesh only at full
beam. Rebuild the race bodies before testing. For supported fixed lights the
converter reads the GT5 material parameters and emission curves. It checks
the GT7 material drivers and follows the body draw program at both distances
in the assembled plaintext preview.

GT7 supplies the brightness curves. Review `lamp_unresolved` in the race
body's `source_routes` for projector fallbacks, position lights, flash
effects and materials with masks or multiple controls. Offline checks cannot
establish visible brightness or road illumination.

For an in-game check, observe the front and rear from near and far. Compare
lights off, position lights, dipped beam and full beam. Apply and release the
brakes in daylight and at night. Record the running lights, center stop lamp,
headlamp faces and projected light separately.

## Reporting

Report reproducible public issues with synthetic inputs/commands and redacted
environment details. Do not attach game files, keys, saves, extracted text, or
screenshots. Security-sensitive reports follow [SECURITY](../SECURITY.md).
