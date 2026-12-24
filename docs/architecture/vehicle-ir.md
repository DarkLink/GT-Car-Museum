# Vehicle IR v1.0

`Status: v0.1.0 · Applies to: source_gen=gt5 IR bundles (experimental GT6 and GT4 deviations noted)`

The Vehicle IR is the source-to-target contract. v0.1.0 keeps the existing
v1.0 layout byte-compatible while adding a documented path for future v1.1/v2
extensions.

**Experimental GT6 bundles.** `modkit ir export --gen gt6` writes
`<ir_root>/gt6/<label>/` with the same manifest/hash pattern, SQLite-derived
physics under `gt6_raw`, flat `car__*` source files, and split-interior
metadata. It does not yet satisfy every registry/allocation field required by
the shared `load_vehicle()` path, and GT5-only fields such as
`exterior_textured.glb` or wheel state scenes may be absent. Treat GT6 IR as
experimental until the parity work in
[source-generation parity](../guides/source-generation-parity.md) is complete;
see the [GT6 reference](../reference/gt6.md).

**Experimental GT4 bundles.** GT4 uses two distinct bundle formats:
`gt4-inspection-1` (`modkit ir export --gen gt4`) is a non-admissible source
inspection archive (`admissible=false`), while `gt4-target-1`
(`modkit gt4 export`) is an experimental target IR containing `gt4_raw`
physics, precompiled models/audio, and `brand.json`. Only `gt4-target-1`
with matching registry allocation and verified file hashes is admitted by
`vehicle_input.load_vehicle(..., gen="gt4")`. See the
[GT4 reference](../reference/gt4.md).

## Directory layout

```text
<ir_root>/<gen>/<orig_label>/
├── manifest.json          # identity, provenance, summary, file_sha256
├── physics.json           # GT5 units/enums, raw table hex
├── localization.json      # source names + target names + provenance headers
├── variations.json        # paint/source variation records
├── car_info.json          # parsed CAR5 BE metadata (or {"missing": true})
├── source_inventory.json  # archived source inputs and statuses
├── geometry/
│   ├── exterior_hq.glb
│   ├── exterior_textured.glb
│   ├── interior.glb
│   ├── wheel_hq.glb
│   ├── materials.json
│   ├── textures/*.png
│   └── states/{car,wheel}/…/*.glb   # source switch/LOD inspection scenes
├── media/
│   ├── thumbnail_source.png
│   └── thumbnail_gt7_1200x776.png
├── source/                # archived GT5 source resources
├── audio/                 # engine.esgx, exhaust.esgx, start.sgd (when available)
└── manifest.json
```

`<ir_root>` is configured by `ir.roots` (first entry is the default export
location). A registry allocation is required: `registry.id_allocations.json`
maps `gt5:<label>` to target car ID, target label, model code, maker and
variant metadata.

## manifest.json fields

| Field | Meaning |
| --- | --- |
| `ir_version` | `"1.0"` |
| `museum_uid` | `"<source_gen>:<orig_label>"` (e.g. `gt5:sample_car`) |
| `source_gen`, `source_build` | Source generation and build title ID |
| `orig_car_id`, `orig_label`, `orig_model_code` | Source identity |
| `source_inventory` | Relative path to `source_inventory.json` |
| `target_car_id`, `target_car_label`, `target_model_code` | Registry allocation |
| `variant_category`, `quality_tier`, `gt7_overlap_status` | Registry classification |
| `maker` | `gt5_maker_id`, `maker_code`, `maker_in_gt7`, optional manufacturer IR package |
| `gt5_asset_sources` | Asset key → `{vfs_path, archive}` |
| `geometry_summary` | Per-geometry stats, including `glb_file` |
| `state_scenes` | State/LOD scene metadata |
| `media_summary` | Thumbnail metadata |
| `file_sha256` | Relative file path → SHA-256 for every artifact except `manifest.json` |

Target labels use `target_car_label = "<orig_label>__gt5"` when ≤34
characters; longer labels are truncated with a 4-hex SHA-1 suffix. Logical
registry ID/model code and VFS empty-slot model code are separate concepts.

## Path fields and relocation

Two fields embed absolute source paths in v1.0:

- `manifest.json`: `geometry_summary.*.glb_file`
- `geometry/materials.json`: `parts.*.glb_file` (covered by
  `manifest.file_sha256["geometry/materials.json"]`)

`load_vehicle()` verifies file **content** hashes, not whether `glb_file` is
openable. `modkit workspace adopt` therefore leaves paths unchanged by default.
With `--rebase-paths`, it rewrites only the whitelisted fields above (plus
copied `report.json`/`batch.json` paths) and updates
`file_sha256["geometry/materials.json"]` when materials paths change. v0.2
intends to write relative paths with a new IR schema version.

## Source inventory

`source_inventory.json` records each archived input with `status` (`archived`
or unresolved), `bytes`, `sha256`, archive path, and optional asset metadata.
`source/` payloads are hashed in `manifest.file_sha256` and must match the
inventory. Missing/unresolved resources remain explicit; they are not guessed
or replaced.

## Localization and provenance

`localization.json` contains:

- `source_gen`, `generation_tag` (loaded from the local reference pack);
- `source_names` from SpecDB;
- `gt7_target_names` (`en`, `zh_tw`, `ja`), each with name/short name carrying
  the generation tag;
- `provenance_header` (`en`, `zh_tw`, `ja`), formatted from pack-provided
  templates with source build title ID and original car ID.

The public source contains only formatting/loading logic; the tag and
templates live in the user-supplied local pack.

## v1.1 / v2 direction (planned, not required by v0.1.0)

- Explicit capability/state/scene descriptors, SI units, provenance per asset,
  audio fallback and default-variant metadata.
- Relative paths for geometry and materials, schema-versioned writers/migrators.
- Split source-neutral core and target overlay sections for multi-source /
  multi-target support (`sources → IR → targets`; GT4/GT6 sources and GT7
  target initially).

v0.1.0 remains compatible with v1.0 bundles and does not rewrite existing IR
fields beyond the explicit adopt/re-export paths described above.
