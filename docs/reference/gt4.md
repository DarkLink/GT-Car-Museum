# GT4 reference (experimental source)

**Experimental source · US retail v1.01 · GT4_US2560 · offline evidence**

The GT4 frontend archives vehicle resources, exports source geometry for
inspection, and has an experimental target-import exporter for four-wheel and
single-front cars. It leaves GT7 allocations untouched. The reserved model
prefix is `94`.
GT7 admission rejects the `gt4-inspection-1` partial bundles even when the
caller omits the source generation. See [source-generation parity](../guides/source-generation-parity.md).

## Reproduce an export

Use your own authorized copy, an external workspace and trusted user-supplied
tools. The commands below use PowerShell. Replace the placeholders with local
values. The volume directory and each output vehicle directory must be new.
An existing extracted tree and matching SQLite export can be used directly.

```powershell
python -m modkit.frontends.gt4.disc --iso "<disc.iso>" --out "<volumes>"
GT4FS extract -r "<volumes>/GT4.VOL" -o "<extracted>"
GT4FS extract -r "<volumes>/GT4L1.VOL" -o "<layer1>"
GTSpecDB.Sqlite export -i "<extracted>/specdb/GT4_US2560" -o "<database.sqlite>"

python -m modkit ir export --gen gt4 --source-root "<extracted>" `
  --specdb "<database.sqlite>" --model-tool "<GTPS2ModelTool.exe>" `
  --ir-root "<inspection-root>" --cars "<GENERIC_CAR label>"
```

The disc reader checks the two ISO9660 directories independently and copies
only their named volume extents. On the tested disc the vehicle tree lives
on the first layer. The second contains movies. Keep the layers separate.
**Never point the inspection root at a production IR root.**

Use `SELECT RowId, Label, Year FROM GENERIC_CAR ORDER BY Year, RowId` on the
SQLite export to find source labels. Supply multiple labels after `--cars`
to process a group. Omit `--model-tool` for geometry and metadata only.
The model tool runs on temporary copies. It supplies decoded PNGs and a
separate command report. Its OBJ mesh selection does not drive geometry.

## What to inspect

| Output | Evidence and limits |
| --- | --- |
| `manifest.json` | `gt4-inspection-1`, source identity, file hashes, measured coverage, conversion issues and `admissible=false` |
| `source/`, `source_inventory.json` | Copied SQLite snapshot, source tables, CARS links, CAR4, patches, external wheel and tire candidates, audio candidates, images and absent paths. Files are hashed before and after copying. |
| `physics.json` | Selected measurements and gear ratios plus the original stock rows. Track and width use RACINGMODIFY. Wheel layout and a zero front track are retained. Torque points keep their raw values. |
| `variations.json`, `localization.json` | Same-ID variant rows keep source order and VarOrder. Missing name rows stay null. Default palette selection is unresolved. |
| `geometry/<tier>/<role>.glb` | Source shape table with indexed primitives for each VIF packet, native model and LOD views, and an all-shapes scene. Coordinates are local to the source draw. |
| `geometry/materials.json` | Material and texture tables, per-model render programs, branch targets, shape hints, unresolved counts and offsets into the archived CAR4 |
| `textures/`, `media/` | Optional per-color and per-slot Tex1 PNGs and separate source UI images |

Start with `geometry/menu/body.glb`. The `menu`, `lod` and optional `open`
directories keep separate model sets. The wheel, tire and driver sets remain
separate from the body. A scene can contain mutually exclusive parts, local
transforms and multiple passes. Its shape count includes inactive shapes.
Treat GLB materials as inspection aids. Only unambiguous local slots can bind
color-bank zero images. A texture present in the archive does not establish
its active palette, sampler, alpha or light state.

## Compile a static model

Supply a fresh output directory, a textured inspection bundle and a local
runtime pack bound to the configured GT7 version. Use a separate output
directory for each vehicle. The runtime pack can also come from the local
configuration.

```powershell
python -m modkit single "<inspection-root>/<label>" --static-source gt4 `
  --runtime-pack "<runtime.zip>" --out "<static-root>/<label>"
```

Each available tier produces `assembled.glb` and `static.mdl4`. The GLB
keeps named parts in a common coordinate system. The MDL4 contains one
textured, fixed-pose body including the wheels, plus auxiliary geometry.
`menu` uses the shared HQ layout. `lod` and `open` are independent
snapshots using the race layout. The `open` tier can share visible geometry
with `lod`. The GLB and MDL4 names are for inspection. They do not provide
an admissible vehicle, an articulated wheel file or a VFS manifest.

The pose uses model zero, first branches, first vertex bank and color bank
zero. Matrix operations follow the [PS2 command reference](https://github.com/Nenkai/GT-File-Specifications-Documentation/blob/master/Formats/Shared/ModelSetupCommands.bt).
Wheel callbacks place axle-local draws including paired front rims and
single-front layouts. Per-axle measurements, unresolved VM instructions,
selected branches and omitted passes are recorded in `report.json`.
The static interpretation of short rim diameter codes as whole inches on
fixed-wheel models is provisional. The shared tire section maps between
the rim and tread radii. Vehicle physics and the archived rows stay unchanged.

Only locally textured triangles enter the diffuse pass. The original shape
table is retained separately. Static quad cutouts omit fully transparent
texels where the recorded state permits it, including an explicit count for
unknown initial state. This approximation can increase triangle counts.
Source modulation, exact blending, external reflections and wheel face
textures, light states and runtime motion are unresolved. Missing or zero
normals use the existing smooth-normal rule in the target mesh.

The loose-model checks cover geometry retirement, indices, finite attributes,
texture bindings, the ground mask and race budget reporting. Disk readback
compares the visible draw against the assembly, including UVs and packed
normals, and decodes the relocated BC7 atlas. The normal registry, admission
and final vehicle checks still reject partial bundles.

## Inspect separate resources

```powershell
python -m modkit single "<inspection-root>/<label>" --static-source gt4 --split-parts `
  --runtime-pack "<runtime.zip>" --plaintext-archive "<input.pvfs>" --out "<parts-root>/<label>"
```

Each tier writes body, rim and tire GLBs in assembly space. Only the body
and rims become separate MDL4 files. Rim positions are relative to the outer
tire edge with inward-positive X. Shared front callbacks require disconnected
halves. A single front produces active draws only on the front-left and rear
textured slot groups, with the front-right corner and untextured chrome
template slots retired via `_retire_wheel_buffers()`. This tests geometry only.
Race blur uses the neutral pose.
CAR5 readback covers full menu bounds, axle Z and front diameter. Remaining
template fields, including camera and driver data, are unverified.

The optional plaintext input supplies table layouts for four single-row
numeric probes. They contain no allocated IDs or links. Unwritten columns
are undefined. The engine sample interpretation uses 100 RPM and 0.01 kgf·m
units for unscaled curves and remains provisional. Width candidates and
diameter range checks flag unsupported tire sizes without changing them.
No generated probe can be admitted or deployed.

## Target import pilot

`python -m modkit gt4 export` (equivalently
`python -m modkit.frontends.gt4.vehicle`) builds a separate `gt4-target-1`
directory from an inspection bundle, the extracted GT4 tree, and an SQLite
export. Supply `--bundle` (or `--bundle` root), `--source-root`, `--specdb`,
`--cars`, `--ir-root`, a runtime pack, `GTPS2ModelTool` for the source brand
logo, and a local `--brand-json` for display metadata. The exporter accepts
four-wheel `WheelLayout=0` cars (including paired-front geometry such as the
Daimler Motor Carriage) and single-front `WheelLayout=2` cars with zero front
tread (such as the Benz Patent Motor Wagen). Other topologies remain rejected.

The target pilot currently translates:

- `menu` body/tire/rim source geometry to `hq/body` and `hq/wheel`, and `lod`
  geometry to `race/body` and `race/wheel`, using the shared GT7 loose-model
  compiler and textured articulated wheel slots only: 8 live slots for
  four-wheel cars (`HQ (1,27)/(7,28)/(13,29)/(18,30)`,
  `Race (8,3)/(16,11)/(24,20)/(32,28)`) and 6 live slots for single-front cars
  (corners 0/2/3). Untextured chrome template slots (`HQ 0/6/12/17`,
  `Race 9/17/25/33`) and unused corner slots are retired via
  `_retire_wheel_buffers()`. Right-side wheel winding (corners 1 and 3) is
  preserved, template proxy ellipsoids are removed, and bodies and shadow
  planes are grounded without `+rideHeight` double lift. `Assembly.emit()`
  applies body-only filtering for unclipped pure-black alpha masks
  (`unclipped_black_alpha_mask`) and duplicate coplanar multi-pass packets
  (`duplicate_multipass`, >=90% 1 mm quantized centroid overlap). The wheel
  atlas merges the source rim and tire textures per corner. A single-front
  source car shifts `corner 0` local X by `+0.010 m` to compensate for the
  front-left mount on a `20 mm` physics track. GT7 still simulates two
  front contacts and may draw two procedural tires when steering.
- Fixed-wheel GT4 cars store whole-inch rim codes below 50. The two 1886
  carriages use 34/45 inch (883.6/1173.0 mm overall) and 26/41 inch
  (740.4/1121.4 mm). Their float dimensions are preserved even when the rear
  diameter exceeds the 1000 mm native GT7 range. For rims over 25 inches,
  `NormalWHEEL` uses a 25-inch target rim and the original section width.
  Flags at `+0x34/+0x38` select explicit outer diameters at `+0x3c/+0x40`.
  GT4 wheel meshes include rubber. Both tire shape links must resolve to a
  zero-mesh tire model within the native tire pool limit; `tire_shape=0` or
  oversized custom tire assets leave the wheel-ready flag unset and hide every
  wheel. Fixed-wheel or oversized (>25-inch) GT4 cars (`NoChangeWheel=1` or
  rim > 25 inches) use a clamped 25-inch target rim with `beadOffset=0`, lock
  stock wheels in GT Auto (`NormalWHEEL +0x54=0`), and bind `TIRE_SET 940` /
  `TIRE_MATERIAL 9400` to an invisible zero-mesh tire 4LDM derived from native
  `m0023` (depth compare set to NEVER with depth/RGB/alpha writes cleared while
  depth test stays enabled). Their `TIRE_MATERIAL` profile keeps donor family
  `+0x04=27` and a safe native-like envelope `(18.0, -0.92, 0.92, 0.80, 0.85,
  0.56, 0.0, 0.722, 0.277)` as a shadow/depth belt-and-suspenders guard;
  near-zero `f20`/`f28` values are rejected because they blow up the crown
  Bezier control point into multi-meter cylinders. Ordinary swappable GT4
  wheels (`NoChangeWheel=0`, <=25 inches) keep `+0x54=0x101` and the tucked
  native `m0023` lip calculation. Admission checks both model tiers, axle
  sizes, tire-swap locks, invisible render state, profile convexity bounds and
  all six material links per tire set. GT5/GT6 keep their stock tire shapes.
- CAR5 `info` bounds, axle Z, tire diameter, steering pose and the 25 GT4
  camera mounts. Mounts 0–24 map to the same indices; slot 2 reuses the chase
  mount, and slots 26–29/33 are derived for cockpit/rear/mirror views because
  GT4 has no separate interior. The cockpit detail block provides the same
  26-float pose and 23-float control prefix consumed by the GT7 CAR5 template.
- GT4 ENGN `sound/engine/<id>` and `sound/normal0/<id>` layers as engine and
  exhaust loops. GT4 has no independent startup file; the startup one-shot is
  derived from the source idle layer, encoded at its natural playback rate
  (`source_rate * pitch / 4096`) and recorded as `gt4_engine_idle_excerpt`.
  Compilation preserves the template's authored per-track `TRCK` gains (not
  role-based attenuation), so exterior/induction layers keep their authored
  levels. When multiple source cars share one sound number (the Daimler and
  Benz carriages both use 57404), one private bank is compiled once and reused
  via explicit `share_private_bank` / `shared_bank_owner` fields. The native
  0x21 first-set `WAVD` framing and the low-RPM graph range (carriages idle
  near 100 rpm while row slots start at 1500 rpm) remain unresolved and require
  in-game validation.
- Factory body textures for single-set `Pat0` patches with an unambiguous
  first bank. Target export uses the archived decoder identified by
  `model_tool_sha256`, orders variations by `VarOrder`, and associates LOD
  textures by identical image dimensions and RGBA pixels. Both tiers retain
  the original atlas coordinates. The target checks the named material rows,
  fallback rows, sampler and inline BC7 bytes against the dealer order.
  A legacy-only pack or missing decoder leaves a static snapshot and records
  the limitation. Separate material constants, changes in opacity and the
  default selected by the game still need evidence.
- Source variation color words as little-endian RGB swatches, source names,
  thumbnail and a decoded `piece/tuner_logo/<maker>.img` brand logo. The
  thumbnail prefers a visible `car_pict/0.png` and falls back to
  `car_mini/0.png` when the large source image has blank alpha (as on the two
  1886 carriages); `thumbnail_source` records the chosen file. The public
  adapter reuses an existing GT7 manufacturer (for example Mercedes-Benz)
  automatically instead of creating a duplicate brand; a brand not present in
  GT7 is created from `brand.json` plus the decoded source logo when explicit
  `asiabrand` metadata is supplied. The source has no long-form GT4
  description, so the pilot uses a derived one-line description and explicitly
  labels the car `[GT4]`.

Shared target branches accept `gt4_raw`: source FR/FF/4WD/MR/RR layouts,
GT4 open differential types 102/110 as GT7 category 10000 type 0, existing
fixed/adjustable 104/109 mappings, source suspension/brake/steering curves,
native tire mapping (`gt4_cm` → `COMFORT_02_MEDIUM`, `gt4_st` →
`COMFORT_01_HARD`, and equivalent family mappings), and source-driven
wheels/engine/chassis/gearbox rows. GT4 categories 0/1/2 map to GT7
road/race/tuned classes; category 100 (special/classic/novelty, including the
1886 carriages) maps to road class with an explicit `vehicle_category`
fallback audit. Source gate codes remain archived. Fixed type-0 gearboxes
with one or two forward ratios and all selector fields zero preserve
type 0 with an unassigned gate. An explicit selector on that source form
requires further mapping. Matching only the ratio count could select
type 4 and change the fuel readout path. Both gauge behavior and the
in-game gear indicator still require a road test. Other gearboxes retain
the shared pattern selection rules. Narrow veteran-car
tires with no native width candidate use `section_mm / 25.4` inches and record
`wheel_width_fallbacks`.

Target performance calibration is still an offline estimate. Source
`physics.json` retains `tread_front_mm = 0` for single-front cars, while
`effective_tread_front_mm()` writes `20.0 mm` into `CHASSIS +0x0E0` and
`MODEL_INFO +0x90`, and `suspension_row()` supplies an explicit front camber
gain override (`SUSPENSION +0x60 = 0.01`, ~`1 deg/m`, checked by admission via
`gt4_single_front_camber_gain`) so automatic camber-gain estimation does not
diverge inversely with the narrow virtual front track. The unsprung mass estimate is capped at 15% of simulated
corner mass for lightweight corners (<100 kg, such as the 265–290 kg 1886
carriages) and 35% for heavier cars. Fixed-wheel cars with passive suspension,
fixed ride height, no stroke camber, zero stabilizers and paired zero
`limr` use the native kart type-0 kinematics preset (zero roll geometry with
non-zero caster `2.71875°` at `CHASSIS +0x1AC`) rather than an all-zero block.
They preserve both source `brmargin` and `brtouch` pairs, source `1.5 kgf/mm`
springs, and literal `0/0` anti-roll bars (`gt4_arb_zero_preserved`). Paired
zero rebound limits map to the native median (`120 mm`) experimentally. The
fitted shop PP is clamped to
the estimator's training floor (`256.24` for both carriages), while GT7's
garage and race regulation use a separate simulation-based PP. That dynamic
calculation remains unverified and may be rejected or aborted for these
out-of-envelope vehicles; race entry, stability of the four-contact
approximation and the trike's rollover behavior remain experimental.

The public GT4 target pipeline is now wired through the shared loader,
registry, compiler hooks and admission:

```powershell
# 1. Export target IR (above); 2. allocate logical IDs (optional --gt4-ir-root)
python -m modkit registry build --out "<registry-dir>" --gt4-ir-root "<target-ir-root>"
# 3. Build a standalone preview through compile_gt7.build_preview
python -m modkit gt4 build --ir "<target-ir-root>" --out "<solo-preview>" `
  --registry "<registry-dir>/id_allocations.json" `
  --reference-pack "<pack>" --plaintext-archive "<plaintext.pvfs>" `
  --runtime-pack "<runtime.pvfs/zip>" --previous-manifest "<baseline>/deploy_manifest.json"
# 4. Merge named imported cars into an existing preview (optional)
python -m modkit merge-previews --base "<base-preview>" --solo "<solo-preview>" `
  --labels "<label>__gt4" --out "<merged-preview>"
python -m modkit verify-preview "<merged-preview>"
```

`vehicle_input.load_vehicle(..., gen="gt4")` accepts only `gt4-target-1` IR
with matching registry allocation and hash-verified files; `gt4-inspection-1`
bundles remain non-admissible. `Gt4TargetExpansion` drives the shared
`compile_gt7` row compiler, model/audio payload plumbing, localization and PVFS
assembly; the public merge clones the same per-table links (including
side-brake rows), repairs any manifest car whose side-brake slot points to
another label, and gates the result through `admission.verify_preview` /
`verify_car_links`. The pilot remains **experimental** and has not been
verified in-game in the public tree.

Unresolved for the pilot: body lamp channels and brake-light switching remain
static, there is no source cockpit interior or meter, shop PP is an offline
estimate clamped to the training floor and GT7's simulation-based garage/race
PP is unverified for out-of-envelope and trike vehicles, single-front
suspension/rollover behavior and fixed-wheel diameters above 1000 mm remain
experimental, category-100 and short gearbox handling are unproven in-game,
source gear codes and 4WD `type4WD` values are not fully mapped, and the
procedural audio graph's low-RPM mapping/0x21 WAVD framing is unresolved. The
legacy `batch` object-cache command remains GT5-centred; the public GT4 target
flow uses `gt4 build` + `merge-previews` with the shared compile/admission
gates.

## Evidence and tests

The offline sample covers a multi-color road vehicle, open models, a race
vehicle and two single-front-wheel layouts. The frontend follows typed
`TableN:RowId` references and checks stock parts against each CARS directory.
It decodes float and differential packed VIF streams, checks shape totals,
and follows static render branches without executing the model VM. Secondary
vertex banks and authored zero normals use custom GLB attributes.

```powershell
python -m modkit test unit
$env:GTCM_GT4_BUNDLES = "<inspection-root>"
$env:GTCM_GT4_STATIC = "<static-root>"
$env:GTCM_GT4_PARTS = "<parts-root>"
python -m unittest -v modkit.tests.test_integration_gt4
```

The local tests compare exported primitives with archived source packets and
check embedded images. With the configured, version-bound GT7 runtime pack
they also round-trip positions, UVs and packed normals through the shared
vertex writer for compatible body and wheel packets. This test excludes
packets lacking a usable normal or UV stream and reports their count.
The static-model test independently rebuilds the assembly, verifies hashes
and reads the actual MDL4 files. Split-resource tests also check CAR5,
wheel slots and optional numeric probes. Full vehicle links, final PVFS
readback and in-game behaviour remain unverified. The [roadmap](../roadmap.md)
tracks further work.

## Format and tool references

- [GT4 directory and database conventions](https://nenkai.github.io/gt-modding-hub/ps2/models/)
- [CAR4 and MDLS templates](https://github.com/Nenkai/GT-File-Specifications-Documentation/tree/master/Formats/PS2/GT4),
  [PS2 shapes](https://github.com/Nenkai/GT-File-Specifications-Documentation/blob/master/Formats/PS2/PS2ModelCommon.bt)
  and [render commands](https://github.com/Nenkai/GT-File-Specifications-Documentation/blob/master/Formats/Shared/ModelSetupCommands.bt)
- Tested external releases were [GT4FS 3.4.0](https://github.com/Razer2015/GT4FS/releases/tag/3.4.0),
  [GTSpecDB.Sqlite 2.0.2](https://github.com/Nenkai/GTSpecDB/releases/tag/2.0.2)
  and [GTPS2ModelTool 1.1.1](https://github.com/Nenkai/GTPS2ModelTool/releases/tag/1.1.1).
  No tools, game assets or external templates are distributed here.
