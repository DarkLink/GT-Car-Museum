# Source-generation parity

`Status: development policy · Applies to: adding or extending a vehicle source generation`

GT5 is the reference source implementation for the GT7 target. GT6 is the
first additional source generation. GT4 provides experimental source
inspection and a `gt4-target-1` target-import pilot wired into the shared
admission and merge gates. A new
generation has genuinely different containers, model streams, databases, and
naming. Those differences are expected. The failure this page prevents is
losing an invariant that GT5 already established because the equivalent GT6
situation was never considered.

The GT6 work exposed four recurring causes:

1. **Parallel path bypassing shared gates.** Prebuilt or direct payloads were
   delivered around the final model checks, admission checks, and readback used
   by the standard GT5 path.
2. **Target logic forked outside the shared pipeline.** Per-vehicle scripts
   reimplemented wheel origins, materials, cockpit assembly, and row handling.
   Fixes made there did not propagate; adding the next vehicle recreated the
   same defects.
3. **Silent fall-through in shared classifiers.** Helpers keyed on GT5 path
   tokens, field names, or table defaults. When a GT6 form did not match, it
   was routed to an ordinary body/paint/dark-trim bucket or a default tire,
   steering row, or zero-filled row instead of failing or being reported.
4. **Verification stopped at per-fix unit tests.** Parser and happy-path tests
   passed without assembled-output invariants, per-vehicle cross-table checks,
   or a parity matrix. Status documentation also still described GT6 as absent.

Treat format differences as design work. Treat an unconsidered GT5 invariant
as a defect in the integration, regardless of whether the new source parser
itself is correct.

## Parity outcomes

For every GT5 mechanism that is affected by a new source, record exactly one
outcome. There is no implicit fifth outcome called "defaulted and moved on".

| Outcome | Meaning | Required evidence |
| --- | --- | --- |
| **Reuse** | The shared target code already implements the invariant; the new source only supplies equivalent inputs. | A test using the new source form, plus a negative test. |
| **Explicit difference** | The source genuinely differs; the target invariant still has an equivalent rule. | Source evidence, the new rule, and a test for the invariant. |
| **Unresolved** | The source form is not supported yet. | An explicit error or an `unresolved`/deferred record; an entry in known gaps. |
| **Not applicable** | The mechanism provably does not exist for this source or level. | Source evidence; do not infer it from a missing field. |

A missing field, unmatched name token, or unknown table value must never be
treated as "use the normal default" unless the default itself is documented
source behaviour and the fallback is counted or otherwise visible.

## Rules

1. **One target pipeline.** New sources go through the shared target
   orchestration and the same post-compile, admission, and readback checks as
   the reference source. A prebuilt (`preview_files`) or direct expansion path
   must run the same gates; it is not a way to skip them. If a shared gate
   cannot accept the new source yet, extend the gate in the same change.
2. **Reuse before fork.** Keep source parsing in `modkit/frontends/<gen>/` and
   target assembly/validation in shared `modkit/targets/gt7/` helpers. Do not
   copy a per-vehicle target script and change its IDs; that forks GT5 fixes.
   If a shared helper assumes GT5 layout, parameterize it and keep one code path.
3. **No silent defaults.** Classifiers that route by material/shader/mesh name
   or optional fields must either resolve the new form, raise, or record an
   unresolved outcome with a count. Test both a recognized and an unrecognized
   form. A `failed_entries == 0` counter over a subset is not completeness.
4. **Cover the family, not one sample.** Check every source quality tier and
   geometry level (for example showroom vs race, body vs wheel vs interior vs
   meter), every variant class (standard vs special or optional part), and
   both positive and negative cases. For a new source, include at least one
   standard road car, one multi-colour/multi-variation car, and one
   special/race car, with dealer/palette paths enabled where applicable.
   Fixing one vehicle or one level is not evidence that the class is handled.
5. **Every write has a readback.** New or copied rows, links, models, textures,
   and metadata must be verified from the final assembled artifact, not only
   from the source manifest or the writer's in-memory state. Anything handled
   during generation and again during assembly/merge must be verified in both
   phases and in the final package.
6. **Copy tables by explicit column map.** Never infer string columns or
   relationships from a sample of rows. Use each table's known string offsets
   and foreign-key columns, verify every row, and re-read the final table after
   any clone/merge. A value that happens to parse as a string is still a number.
7. **Account for all decoded input.** Every source mesh, material, texture,
   timeline, table entry, audio bank, and palette row that matters should be
   converted, archived as inactive, deferred, or unresolved with a reason.
   Report expected/decoded/unresolved counts per category and expose an
   explicit export/admissibility status; a partial export must not look like a
   complete IR bundle. Do not let an exception handler silently drop an entry.
8. **Tests are layered.** A parser test alone is not parity. See the required
   layers below. A source-generation change is not complete until the new form
   passes the shared target invariants and the cross-table readback.
9. **Status documentation is evidence.** Do not leave a source described as
   unimplemented after code merges, or as complete without in-game evidence.
   Update the reference page, roadmap, and known gaps with the evidence level
   from [evidence and claims](../contributing/evidence-and-claims.md).
10. **Land fixes in the shared tree.** A repair that exists only in a local
    scratch or diagnostic script, or only as a manifest description, is
    unresolved rather than fixed. Land the fix in shared code with a
    same-commit regression test and the evidence/status update.
11. **Export source semantics, then consume them.** The source frontend should
    export per-mesh/material roles and routing inputs (for example draw-group
    role, LOD group and selected level, motion class, UV/sampler scale,
    alpha/blend/emission policy, display role/bone/slot, light channel and
    curve, material bucket). Target-side name-prefix, path-token, or bounding
    box heuristics may be a fallback, never the sole classifier; missing or
    unknown semantic metadata raises or is recorded unresolved.

## Donor-template material parity

A donor body template is a complete material/shader/pipeline bundle, not a
set of interchangeable slot numbers. Material layout IDs (`dws[2]`), FVF
indices, GPU shader programs, uniform payload layouts and streamed texture
dependencies are all file-local. Before rebuilding a vehicle body on a
non-legacy donor, verify every material role against the legacy 787B baseline
and record an explicit outcome:

| Role | Reference (legacy 787B V12) | Failure if borrowed/assumed |
| --- | --- | --- |
| Atlas paint | simple `combined0` shader, texture IDs `(-1,-1,tid)`, neutral paint-like uniform `(≈1.0, 0.3–0.55, 0)` | dark trim/livery shader renders the whole body near-black or patterned |
| Factory/solid paint | clean untextured PBR layout with per-variation color rows | donor livery-projection shader samples missing livery/pattern atlases (camo/mosaic) |
| Trim / chrome / accent / light | per-bucket untextured PBR materials with palette colors | atlas UVs sample arbitrary/stale texture coordinates |
| Glass / lens | native clearcoat glass and transparent lens shader layouts | windows become opaque metallic grey or lose transparency |
| Weave | repeat-sampled carbon material + dedicated texture slot | carbon tint/roughness/shader semantics differ |
| Cabin/interior | separator model in `GTBE_MENU_INTERIOR` with its own material and FVF (`map1map2`, etc.) | moving it into `GTBE_BODY` or packing `map1R3`/`R1+OSH_NEXT+SSH_Y` as zeros creates an opaque interior layer |

Rules:

- Select body templates only through an audited list
  (`donor_profiles.select_body_donor`). Donor matching for CAR5 cameras, boxes,
  lamp metadata and lights (`select_donor`) does not imply its body materials
  are safe to reuse.
- Never infer a material layout by numeric ID or by "first material with
  `map1map2`"; inspect the uniform payload, texture dependencies and model
  membership. Reject livery/LUT/pattern-dependent paint shaders.
- Non-paint buckets must not silently borrow the diffuse-atlas paint material.
- Before switching a body to a new donor, compare the final live draws, FVF
  attributes, material uniforms, textures and model membership against the
  V12 legacy template and add admission checks for every role.
- If any role is unverified, keep the vehicle body on `legacy_787b` and use the
  matched donor only for `CAR5 info` / lamp metadata.

Additional rules:

- Each material role owns its vertex declaration. Never copy the paint atlas
  FVF onto solid/glass/lens buckets (a `map1map2` declaration fed to a
  compressed solid/lens shader corrupts GPU vertices into large shards). Use
  the role template's FVF; if it declares secondary stream-5 attributes, map it
  to a single-stream declaration with the identical attribute sequence and
  pack all attributes into one buffer. Record the role FVF contract in compile
  stats and verify it against the final mesh entries.
- Verify each auxiliary program separately. The position-only HQ shadow
  caster can cover the opaque source silhouette. Screen-space and occlusion
  geometry on an open frame must stay inside its solid core. Read the draws
  back through the model program in each tier.
- Emissive-only tail materials need a static albedo consumer. Keep a separate
  atlas-albedo tail draw on the body alongside the `basicTail` emissive layer,
  and reserve reverse flares by their named VM binding. A channel number
  alone cannot identify a lamp. Verify the visible material driver, draw,
  flare indices and projected spots separately after factory-row cleanup.

Additional V18 rules:

- Single-stream inline draws must zero stale donor secondary-stream metadata:
  the p3 descriptor's stream-count word (`p3+0x0c`) and secondary-stream pointer
  (`p3+0x38`) plus mesh `ptr2`. FWRKR initializes every mesh (even retired ones)
  and divides by the FVF second-stream count when that pointer survives; clearing
  a rewritten FVF's count to zero without clearing the pointer crashes.
- HQ cabins must use a donor native interior shader/FVF (`map1` + OSH_NEXT/R1/SSH_Y)
  with the atlas sampler and cockpit lighting transfer; reusing the exterior
  paint shader on the 62k-triangle cabin renders an opaque grey canopy over the
  seats from the garage top view.
- The V18 shared hull approach was superseded. Clamp source shadow hulls to
  the compiled bounds. Keep GT5 occlusion below the cabin floor and check
  the final extent of each program. Generic source hulls can exceed the roof.
- Check pass flags, FVF offsets, texture colour space, sampler bindings and
  private variation columns for each live role. For a shared steering bone,
  verify pose and index across both body tiers and the separate cockpit.

Current scope (V21). `street_universal` and `race_general` have
audited material roles and are listed in `donor_profiles.BODY_REBUILD_AUDITED`;
they provide the atlas paint (`map1map2`/`map1`), solid PBR, glass/lens,
weave-repeat and HQ `GTBE_MENU_INTERIOR` cabin routes. GT4 1886 bodies use
`street_universal` material roles while `open_vintage` supplies only CAR5
cameras/boxes. `open_vintage`, `open_roadster`, `open_kart` and `open_formula`
are not body-ready yet (no paint-like combined0 or incomplete roles) and stay
on `legacy_787b` until audited. Donor-native glass/lens/weave and trim shaders
are role templates, not copies of the legacy 787B shaders; keep the V12/V15
colour/factory/light reference checks in verification.

## Support levels

A source generation may be partially implemented, but its declared status must
match what actually works. Use distinct capability levels in design/release
notes:

| Level | Meaning |
| --- | --- |
| Frontend | Source parsing/archive reading is present and synthetically tested |
| IR export | The frontend emits an admissible IR bundle with coverage/admissibility state |
| Target helpers | Shared target code handles the source's forms |
| Public compile | A documented public command loads the IR and compiles all required payloads |
| Verification | Public readback plus cross-table checks pass for a representative corpus |

Only a generation at **Verification** should be marked `supported-source`.
Until then use `experimental-source` (as GT6 currently is) and keep status
documentation honest. A CI contract test should exercise the full path for
every `supported-source`: export → `load_vehicle` → compile → verify → final
readback.

## Parity matrix

Fill or update the relevant rows for every source-generation change. Keep the
mechanism references in the public tree so the next agent can find the shared
implementation instead of forking it.

| Area | GT5 reference mechanism | Typical GT6 form / difference | Required invariant and check |
| --- | --- | --- | --- |
| Preflight | `python -m modkit.targets.gt7.vehicle_plan --pack PACK IR [IR ...]` | Read-only recommendations for GT4, GT5 and GT6. Structured layout, two-axle downforce and driver centre are hints. GT6 still requires a verified prebuilt body. | Compare info and body choices independently against a verified run. Check tier-specific material and auxiliary requirements, source signals, unsupported layouts and hashes. Run compilation and admission before accepting a candidate. |
| Reverse light | `lamp_controls.reverse_emission_slots`, `reverse_lights`, `signal_lights`, `source_lights.verify` | GT5 direct scalar input and paired body surfaces on compatible donors. GT6 and mask-only forms remain unresolved. | Trace `back` through three emission components. Check the untextured flare pair or the textured pass, plus two HQ spots or one race spot. For a dedicated textured emitter, check the R1 weights, exclude the same indexed faces from the base pass and retain the independent cover. A donor capability alone cannot create a reverse light. |
| Front optics | `gt5.signal_surfaces.reflector`, `mdl4_geometry` | A GT5 ray-traced lamp interior may combine inner-environment, normal and sphere-color samplers without a diffuse map. GT4 and GT6 require their own evidence. | Preserve the transparent cover and any controlled beam. Route passive reflectors separately from trim. The metallic approximation lacks the source optical shader. Check transparency and draw counts on both tiers. |
| Turn signals | `gt5.signal_surfaces`, `signal_lights` | Experimental GT5 dedicated paired surfaces only. Mixed stop/indicator sheets, one-sided sources, GT4 and GT6 require separate evidence. | Check front and rear pairs independently, left/right selectors, native pulse curves, turn and hazard inputs, the linear sampler and one draw per state. Test flash timing and direction in-game. |
| Rear lamps | `gt5.car5_lamps`, `light_projection`, `source_lights` | GT5 and GT6 share big-endian CAR5 rear anchors. GT4 keeps the CAR4 lamp groups. Projection and dynamic surface support are separate. | Separate centre stop lamps from bilateral records. Read back active positions and bindings after packing, then exercise the named brake switch and controlled tail where present. |
| Retired stream storage | `mdl4_storage`, `stock_states`, `install_factory_rows` | Multi-donor bodies sharing space between material tables and new switches. The original template keeps its existing layout. | Reserve complete records, including zero fields, independently of writer order. Verify material variants and both named brake choices after final assembly. |
| Garage framing and seating | `car5_cameras`, `bench_clearance`, `admission` | GT4 high open benches use source hip, steering target and actual seat geometry. Both GT7 camera tables retain enabled mounts that are absent from GT4. | Read both tables. Check framing boxes, demo poses, aim, clearance behind the driver and forward sightlines against indexed HQ and race faces. For upright controls on audited multi-donor bodies, compare the steering bone in both tiers with the CAR5 pivot and axis. Include the column in the frame. Verify UI view selection and animated driver clearance in-game. |
| Sparse shadow passes | `static_models`, `mdl4_compiler.verify_aux_passes`, `gt4_vehicle.verify_wheel_shadows` | GT4 high open bodies lack authored GT5 hulls. Non-legacy HQ uses opaque triangles. | Verify the caster digest independently of small occlusion volumes. Match wheel shadow positions, indices, sphere and box per active corner in both tiers. Leave the absent front corner empty. |
| Pipeline and final gates | `single_vehicle.compile_models`, `batch.compile_one`, `six_car.verify` | Prebuilt body/wheel/info and direct expansion paths | Every source runs the same draw-width/range, finite-position, range/bbox/LOD, external-resource, budget, and final PVFS readback checks |
| IR and identity | `vehicle_input.load_vehicle`, manifest hashes, source inventory, registry allocation | SQLite-derived physics under `gt6_raw`, split-interior metadata, source-named audio files | Identity, hash, inventory, required-file, registry, and export-completeness checks hold; a partial export is non-admissible; extension fields are explicit |
| Geometry and LOD | `mdl4_compiler.compile_body_mdl4`, `patch_lod_and_bbox`, GT5 shape-table decode | Compressed `body_s` packs, alternate LOD levels, split interior, proxy/occluder meshes, authored DEC3N normals | Final live draw ranges, authored/smoothed normals, and bounds match decoded geometry; LOD matching uses canonical per-segment `LEVEL_0` sibling prefixes; metadata patching is on by default |
| Materials and textures | `Mdl3ModelSet._parse_materials_summary(all_shapes=True)`, sampler-to-TID binding, `retire_unused_car_images`, decal/alpha handling | Full shape table, indexed texture directory, inline or streamed images, canopy/lens/HUD/decal alpha, window-frame half-sheet bleed, mixed multi-segment decals | Material IDs and diffuse bindings survive the GLB/IR round trip; every active reference resolves; half-sheet bleed and exported decal semantics share one UV scale with alpha cutouts; coplanar decal/carbon layers are biased; unresolved images are reported |
| Audio | `targets/gt7/_catalog/engine_audio.py`, source audio hashes in IR | Source-named audio files, vacated sound-bank selection | Engine/exhaust/start audio has source-derived identity, hash ledger, and bank proof; no first-vacant or aliased fallback |
| Wheels, brakes, transforms | `brake_surfaces.wheel_origins`/`fixed_origin`, `wheel_surfaces.bind`, `chassis_offsets` | Per-axle dimensions, local wheel transforms, calipers/arches stored in body geometry, periodic disc UVs, wheel reflection ramps | FL is at negative world X and its local inward axis is positive; per-axle radius is used; spinning wheel vs wheel-carrier vs body-fixed is explicit and unresolved motion is recorded; disc repeats and neutral maps are read back |
| Cockpit, driver, cameras | `cockpit.build`, `compile_car5_info`, `surface_routes.cabin_surface`, window stencils | Split interior packs, new interior/steering tokens, HUD overlays, dual fixed/rotating displays, source eye and camera data | Fixed exterior duplicates do not remain visible inside the cabin; source driver eye/cameras are imported; alpha, cutout, and stencil behaviour is preserved |
| Meter and STRB | `meter.convert`, `analog_meter` | Frame-label tables, multiple quads, mask layers, alpha masks, fixed and rotating display slots | Every timeline, frame/label, mask, and slot is preserved and counted; source tint and alpha semantics are retained |
| Lamps | `source_lights.classify`/`verify`, `frontends/gt5/lamp_controls` | Curve kinds, different material/name forms, showroom vs race controls, per-channel beam pairs, covers, brake/tail states, position/reverse/mask channels | Record unsupported channels and masks by tier. Preserve independent beam pairs where supported. Check HQ and race emissions separately from projected light and report any missing draw or control. |
| Physics and DMSB rows | GT5 SpecDB → normalized physics → `stock_import` rows → `_apply_*`, `DmsbEditor` | SQLite schema and units, 24-point torque, automatic gear presets, special tires, steering curves, active wing/suspension enums, new raw fields | Enums pass through by engine boundary rather than native-value whitelist (byte fields 0..255, suspension table 0..11) and unsupported values are reported; special tires fail closed to an evidence-backed native `TIRE` row when target TIRELIST/TIRE_MAX registration is unavailable; no all-zero row when the source has values |
| Assembly and merge | `batch.valid_result`, `six_car.verify`, package readback | Extra rows and tables added during generation and again during merge | Explicit per-table column maps; row IDs/labels unique; all link directions resolved after merge; final bytes/readback checked |
| Tests and docs | `test_source_lights`, `test_premium_surfaces`, `test_unit_gt6` | Tests added per fixed symptom | Parity layers below; matrix and status docs updated with evidence level |

### GT4 parity matrix

The [GT4 reference](../reference/gt4.md) describes the offline US retail
sample. These outcomes apply only to the indicated scope. The reserved
generation prefix does not allocate a target vehicle or a VFS slot.

| Area | Outcome | Evidence and remaining boundary |
| --- | --- | --- |
| Pipeline and final gates | Reuse | `vehicle_input.load_vehicle(gen="gt4")` accepts only `gt4-target-1` with registry allocation and verified hashes; `gt4-inspection-1` stays non-admissible. `Gt4TargetExpansion` feeds `compile_gt7.build_preview`; `preview_merge` uses shared table-link checks and both paths end at `admission.verify_preview` (verifying body/cockpit bind poses, finite camera arrays, retired wheel buffers, and side-brake row ownership). Multi-donor GT4 target export consumes the same body and info decision as `vehicle_plan`. The legacy `batch` cache remains GT5-centred. |
| IR and identity | Explicit difference | Source inspection remains separate; the target IR adds precompiled models, audio aliases and target variation words. `registry build --gt4-ir-root` allocates `gt4:` UIDs/labels (prefix `94`); every file hash, brand slug and audio source is checked. |
| Geometry and LOD | Explicit difference | The archive retains branches and both attribute banks. A single static branch and first LOD per tier feed the shared body compiler. Runtime selection is unresolved. |
| Vertex layouts | Reuse | `test_integration_gt4` exercises the shared GLB accessor, short draws and FVF packer on real bound layouts. Synthetic tests reject invalid indices. |
| Factory colors | Reuse | `gt4.paint` reads matched, single-set Pat0 texture banks from the archived menu model. Each tier must independently match source pixels. `texture_variants` keeps the atlas layout, reserves private BC7 slots and writes the shared factory switch. Verify VarOrder and dealer color words, row names and fallbacks, draw, sampler and image digests. A missing decoder or legacy-only pack leaves a recorded static result. Material constants, the native default selection and multi-set patches remain unresolved. |
| Materials and textures | Explicit difference | Embedded local images use shared atlas, BC7 and retirement code. Zero-alpha card coverage is an approximation. `Assembly.emit()` applies body-only filtering for unclipped pure-black alpha masks (`unclipped_black_alpha_mask`) and duplicate coplanar multi-pass packets (`duplicate_multipass`, >=90% 1 mm quantized centroid overlap). Swappable <=25-inch GT4 cars keep tucked native `m0023` tire-shape links; fixed-wheel/oversized GT4 cars (`NoChangeWheel=1` or rim >25 in) lock wheel swaps (`+0x54=0`) and bind to an invisible zero-mesh `m0023`-derived tire model with a safe belt-and-suspenders `TIRE_MATERIAL` profile guarded by convexity checks. External textures, modulation and blending remain unresolved. |
| Audio | Explicit difference | ENGN engine/exhaust loops and an idle-derived startup are hash-verified by `_verify_gt4_audio` and compiled into a private GTES2 bank by `engine_audio`; template `TRCK` gains are preserved and the GT4 startup uses its natural playback rate; cars with identical sound numbers share one bank under explicit owner checks. Low-RPM graph mapping and native 0x21 WAVD framing remain unresolved; in-game bank behavior remains unverified. |
| Wheels, brakes, transforms | Explicit difference | The wheel compiler retains 8 textured slots for four wheels or 6 for a single front wheel. It preserves right-hand winding and retires unused template buffers. Source geometry stays grounded. A 10 mm offset compensates the front-left mount on a 20 mm virtual track. Fixed-wheel/oversized GT4 rims (>25 in or `NoChangeWheel=1`) use a 25-inch target rim, explicit outer diameter, zero bead offset, wheel-swap lock (`+0x54=0`) and an invisible `m0023`-derived tire model (depth compare NEVER, write masks cleared) with a safe native-like profile. Admission checks both tiers, render state, profiles, convexity bounds and installed tire-set/material links. Shadow pass visibility, two front contacts, steering and brake response require runtime checks. |
| Cockpit, driver, cameras | Unresolved | Raw CAR4 mounts remain archived. Empty optional views with a zero pose and positive infinity become inactive CAR5 rows. Both camera arrays require finite values. A missing display has no meter resource. Driver placement and visibility require evidence. |
| Meter and STRB | Unresolved | No verified vehicle timeline, masks or display-slot mapping. |
| Lamps and effects | Unresolved | Source counts, offsets and callback branches are retained. Active channels, curves, flare and particle mapping are unverified. |
| Physics and DMSB rows | Reuse / Explicit difference | Shared stock builders record category 100 and narrow-tire fallbacks. Fixed type-0 one- and two-speed gearboxes with unassigned selectors preserve type and ratios. Passive fixed wheels with fixed ride height, zero stroke camber, stabilizers and rebound limits use the native kart type-0 kinematics preset (caster 2.71875°), the source bumpstop pairs, source springs, literal `0/0` anti-roll bars and median native rebound limits (120 mm). Single-front cars also write `SUSPENSION +0x60 = 0.01` to avoid automatic front camber-gain divergence on the `20 mm` front track proxy. Unsprung mass is capped at 15% of simulated corner mass for lightweight corners (<100 kg) and 35% otherwise. Admission checks installed chassis, tank, gear, suspension, kinematic, camber-gain and wheel rows. The registry controls target identity. Garage simulation-based PP and handling remain unverified. |
| Assembly and merge | Reuse | Shared row compiler, CAR5/model payload plumbing, `preview_merge` table/link remapping and final `admission.verify_preview` readback cover standalone and merged previews (including side-brake ownership repair). In-game behavior remains unverified. |
| Tests and docs | Reuse | Synthetic fixtures cover target registration, loader/registry allocation, merge helpers and admission; opt-in real-source tests follow the public split. |

## Silent-default audit

Before claiming a source form is supported, inspect every classifier and
default that can route it. Public examples to review whenever this area changes:

- `modkit/targets/gt7/_surfaces/surface_routes.py: cabin_surface` (token set)
- `modkit/targets/gt7/_models/mdl4_geometry.py: _window_surface`,
  `_classify_gt5_material`, `load_glb_buckets`
- `modkit/targets/gt7/_lighting/source_lights.py: classify`
- `modkit/targets/gt7/_catalog/stock_import.py: vehicle_type`, `catalog_row`,
  `chassis_base`, `suspension_row`, `source_controls`, `stock_lists`,
  `engine_lists`, `active_wing_row`
- `modkit/targets/gt7/_assembly/vehicle_input.py: load_vehicle`
- `modkit/frontends/gt6/export_ir.py` extraction and `write_glb` material naming

For each, add synthetic tests for:

1. a GT5 form that still takes the existing path (no regression);
2. a GT6 form that must take the intended path;
3. an unknown or incomplete form that must raise or be recorded unresolved.

If testing an unknown form currently falls through to a normal default, either
fix it or record it as an unresolved parity gap; do not add a test that
enshrines the silent fallback.

## Test layers

| Layer | What it proves | Examples |
| --- | --- | --- |
| Parser/unit | The new format decodes deterministically | Synthetic `MDL3` / `body_s` / `SQLite` / `STRB` fixtures in `test_unit_gt6.py` |
| Shared-helper contract | Existing target helpers accept the new form and reject/flag unknown forms | `cabin_surface`, `_window_surface`, `source_lights.classify`, stock row builders |
| Assembled-output readback | Final MDL4/CAR5/DMSB/PVFS artifacts satisfy target invariants | Live draw widths/ranges/bounds, material bindings, external references, lamp rows |
| Per-vehicle cross-table check | Every link resolves in the assembled tables | Car code ↔ parts ↔ categories ↔ engine/gear/chassis/suspension/wheel/color/aero rows |
| End-to-end integration | The full local flow reproduces deterministic artifacts | Opt-in integration tests that skip with a reason when local inputs are absent |

A defect class found during review must get a regression test at the layer that
would have caught it, not only at the parser layer. When a shared classifier is
changed, rerun the positive and negative tests for all source generations. Do
not write a test that asserts a dropped or lossy fallback as success; assert
the explicit unresolved record or failure instead.

## Checklists

### Adding a source generation

- [ ] Generation entry, capability/status level, and target allocation rules are
      explicit; do not claim `supported-source` before the contract passes.
- [ ] Frontend emits the same IR contract, semantic roles, coverage state, and
      provenance fields; required sets are explicit per generation.
- [ ] Parity matrix rows are filled with `Reuse` / `Explicit difference` /
      `Unresolved` / `Not applicable` and evidence.
- [ ] Shared target helpers are extended or parameterized; no forked target
      pipeline and no direct path without the shared gates.
- [ ] Representative corpus covered: standard road car, multi-colour/variation
      car, special/race car; all quality tiers and geometry levels; audio and
      palette paths included where applicable.
- [ ] Synthetic unit tests, shared-helper positive/negative tests, assembled
      readback, and cross-table checks are present; a partial export is tested
      and rejected.
- [ ] Known gaps and status docs record the evidence level and limits.
- [ ] Public/private boundary and hygiene checks pass.

### Adding a vehicle, tier, or variant to an existing source

- [ ] Run the pipeline through the shared path, not a copied per-vehicle script.
- [ ] Check both source quality tiers and every geometry level that exists
      (body, wheel, interior, meter, audio, thumbnail).
- [ ] Check standard and special/optional parts, including stock tires,
      steering, suspension, active wing, turbo, and brake/lamp states.
- [ ] Read back the final model/table artifacts and assert cross-table links.
- [ ] Add or extend tests for any form the new vehicle introduces.

### Changing a shared classifier or stock-row helper

- [ ] List every source token/field form it currently matches.
- [ ] Add a positive test for the new form and a negative test for a near miss.
- [ ] Confirm unknown forms raise or are recorded unresolved.
- [ ] Update the parity matrix row and any affected status doc.

### Before handoff or pull request

- [ ] `python scripts/check_repo_hygiene.py --all`
- [ ] `python -m modkit test unit`
- [ ] `python -m compileall -q modkit scripts`
- [ ] Local integration/readback run, or an explicit skip reason.
- [ ] Parity matrix and evidence level updated for the change.
- [ ] No claim of in-game verification without level-1 evidence.

## Anti-patterns

- Adding another name token until the current vehicle's symptom disappears.
- Copying the previous vehicle's build script and editing labels/model codes.
- Testing only the new happy path, or only the unparsed source layer.
- Checking a manifest flag instead of reading back the final artifact.
- Treating an exception-safe loop or `failed_entries == 0` over a subset as
  proof that every entry was handled.
- Fixing a symptom in a local merge script while the normal generation path
  still omits the table or link.
- Leaving status documentation claiming a source is absent after it merges.

## Related

- [Adding a source game](adding-a-source-game.md)
- [Testing and parity](testing-and-parity.md)
- [Developing](developing.md)
- [Evidence and claims](../contributing/evidence-and-claims.md)
- [GT6 reference](../reference/gt6.md)
- [GT4 reference](../reference/gt4.md)
- [Known issues](../known-issues.md)
