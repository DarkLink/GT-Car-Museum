# Architecture overview

`Status: v0.1.0 · Applies to: public source tree`

## Layered flow

```text
GT5 source archives (user-supplied copies; external GTToolsSharp + key_dir)
        │  modkit.frontends.gt5
        ▼
Vehicle IR v1.0 (user workspace, plaintext JSON + GLB/PNG/audio)
        │  modkit.registry (stable logical IDs)
        ▼
GT7 public layer:
  modkit.targets.gt7 + modkit.formats.gt7
  ├─ payload compilation (MDL4, CAR5, thumbnails, audio)
  ├─ DMSB/GPB table edits (in memory → payload)
  ├─ structured localization_patch.json
  ├─ shop_catalog_1710.json
  └─ plaintext PVFS preview archive
        │
        ▼
User-controlled local outputs (never committed)
```

The target engine layer is intentionally limited to the GT7 public plaintext
path in v0.1.0. GT4 provides experimental source inspection, static MDL4
snapshots, and a `gt4-target-1` target-import pilot wired through the shared
loader, registry, `compile_gt7` expansion, preview merge, and admission path
(offline readback only; the legacy `batch` cache remains GT5-centred; see
[GT4 reference](../reference/gt4.md)).
GT6 frontend modules, IR export, and
shared target branches are present as experimental work, but the shared batch/
compile orchestration is still GT5-centred. Non-GT7 targets are planned only.
See [GT6 reference](../reference/gt6.md) and
[source-generation parity](../guides/source-generation-parity.md).

## Repository modules

| Area | Modules | Responsibility |
| --- | --- | --- |
| Configuration | `modkit/config.py`, `workspace.py`, `paths.py` | Layered config, workspace layout, safe output resolution, plaintext input helpers |
| Formats | `modkit/formats/gt7/{vfs,vfs_writer,dmsb,mdl4,txs3,dmsb_writer,bc7,catalog}.py` | Plaintext PVFS container, DMSB/GPB, MDL4, TXS3, BC7/swizzle helpers, minimal catalog extraction |
| GT5 frontend | `modkit/frontends/gt5/*` | PDIPFS/GT.VOL read helpers (external GTToolsSharp), SpecDB, MDL3, CAR5 BE, TXS3, paint, variations, IR export |
| GT4 frontend (experimental) | `modkit/frontends/gt4/*` | ISO volume copies, extracted tree inventory, SQLite links, CAR4/MDLS/VIF, static assemblies, inspection (`export_ir.py`) and `gt4-target-1` target IR export (`vehicle.py`) |
| GT6 frontend (experimental) | `modkit/frontends/gt6/*` | PDIPFS wrapper (external GTToolsSharp), read-only SQLite SpecDB, RT04 text, MDL3/body_s streams, texture extraction, IR export |
| Registry | `modkit/registry/build_registry.py` | Cross-generation allocation ledger and SQLite/JSON summaries |
| GT7 target | [GT7 target map](../../modkit/targets/gt7/README.md) | Model/texture/audio compilation, thumbnails, DMSB edits, batch/volume assembly, single/six-car flows, GT4 expansion/wheel compilation (`gt4_expansion.py`, `_assembly/gt4_vehicle.py`), preview merge (`preview_merge.py`), admission and verification (`admission.py`, `verify_preview.py`), audits |
| Packs | `modkit/packs.py` | Generic validation/loading of user-supplied local reference packs |
| Operations | `modkit/overlay.py`, `parity.py`, `doctor.py`, `packs.py`, `generations.py` | Read-only overlay checks, normalization/compare, environment diagnosis, metadata |
| CLI/tests | `modkit/cli.py`, `modkit/testing.py`, `modkit/tests/*` | `modkit` subcommands and unit/integration split |
| Guard | `scripts/check_repo_hygiene.py`, `hygiene_allowlist.toml` | Index/HEAD/history hygiene scan |

## Public, non-public pack, and private companion

| Boundary | Location | Public tree may use it? |
| --- | --- | --- |
| Public source/docs/tests | repository tracked files | Yes |
| Local workspace state | `<workspace>/data`, `screenshots`, `logs`, `baselines`, `local-docs` | Only through configured paths; never committed |
| Reference pack | `<workspace>/packs/<id>/` (user-supplied, local-only) | Loaded only through `modkit.packs`; public tree ships an empty/synthetic example |
| Private companion | `<workspace>/private/` (local-only, untracked) | **No** — public code must not import, probe, or read it |

The public tree deliberately contains no in-repository code for key extraction,
encryption/decryption, encrypted GT7 index/volume reads or writes, RT05 key
editing, or live deployment. GT5 archive listing/unpacking is delegated to
user-supplied external GTToolsSharp, launched with `[gt5] key_dir` as cwd; this
path is not plaintext-only and is intended for personal research and
interoperability with copies users are authorized to use. `public-vfs` is an
independent plaintext PVFS container (`gt.pvfs` + sibling `.raw` volumes); it
is not compatible with the retail game's encrypted containers or in-game
mounting.

## Implemented versus planned

**Implemented in v0.1.0**

- GT5 archive/cache helpers (with user-supplied external tools), SpecDB and IR
  export, registry build, minimal GT7 catalog extraction, loose single-model
  compilation, batch compilation, plaintext PVFS preview assembly, six-car
  packaging flow, shop/localization patch output, metadata/parity helpers,
  read-only overlay status/rehearse, workspace adopt profiles, diagnostics.
- Deterministic payload algorithms frozen to v0.1 baselines; historical
  per-vehicle reference branches are documented exceptions.

**Experimental post-v0.1.0 work**

- GT4 inspection export, static GT7 MDL4 compilation, and the experimental
  `gt4-target-1` target-import pilot wired through the shared loader, registry,
  `compile_gt7` expansion, preview merge, and `admission.verify_preview` gates
  (offline readback and synthetic tests only; in-game verification unconfirmed).
- GT6 frontend/IR export and GT6 branches in shared target helpers
  (`modkit/frontends/gt6/`, stock rows, lamps, glass/decal routing, split
  cockpit, meter, active wing/suspension, steering/tires). Synthetic tests
  only; end-to-end public batch integration and parity closure remain open.

**Planned or out of scope**

- IR v1.1/v2, Frontend/TargetAdapter contracts, generation tables, registry
  ledger-first workflows, pack-driven parameterization of remaining per-vehicle
  branches, deterministic improvements (relative IR paths, fixed zip
  timestamps, deterministic run IDs), GT6 pipeline unification and GT4
  target integration, non-GT7 targets.
- Real game overlay deployment, encrypted container I/O, RT05 writing: never
  public features.

## Key invariants

1. **Source-faithful**: algorithms and deterministic payload bytes are frozen
   for v0.1; no vehicle-specific guessing or beautification is added.
2. **Public output is plaintext**: public batch/six outputs are PVFS archives,
   payloads, JSON reports, localization patches, and shop JSON. Encrypted
   container/RT05 parity is private evidence only.
3. **No live writes**: public CLI never writes a live RyGT installation or
   save data.
4. **Explicit missing inputs**: pack-dependent commands raise clear errors;
   integration tests skip with reasons.

See [Vehicle IR](vehicle-ir.md), [configuration](../getting-started/configuration.md),
and [asset and legal policy](../contributing/asset-and-legal-policy.md).
