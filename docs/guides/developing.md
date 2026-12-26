# Developing

`Status: v0.1.0 · Applies to: contributors`

## Code map

- `modkit/config.py` — dataclass config, env/TOML precedence, path resolution,
  compat output guard.
- `modkit/workspace.py` — workspace layout, adopt profiles/rebasing, CLI
  `workspace info|adopt`.
- `modkit/formats/gt7/` — plaintext PVFS (`vfs.py`, `vfs_writer.py`), DMSB/GPB
  (`dmsb.py`, `dmsb_writer.py`), MDL4 (`mdl4.py`), TXS3 (`txs3.py`), BC7 and
  swizzle helpers (`bc7.py`), minimal catalog extractor (`catalog.py`).
- `modkit/frontends/gt4/` — experimental GT4 ISO volume copies, extracted
  inventory, SQLite SpecDB, CAR4/MDLS/VIF, static assembly, inspection
  (`export_ir.py`), and `gt4-target-1` target IR export (`vehicle.py`).
- `modkit/frontends/gt5/` — SpecDB, PDIPFS/GT.VOL reader (external tool calls),
  MDL3, CAR5 BE, TXS3, factory paint, variations, source inventory, IR export.
- `modkit/frontends/gt6/` — experimental GT6 PDIPFS wrapper, read-only SQLite
  SpecDB, RT04 text, MDL3/body_s streams, texture extraction, IR export.
- `modkit/registry/build_registry.py` — allocation ledger and SQLite/JSON.
- [GT7 target map](../../modkit/targets/gt7/README.md) — compile core (`compile_gt7.py`), batch/volume,
  single/six-car flows, GT4 expansion and wheel compilation
  (`gt4_expansion.py`, `_assembly/gt4_vehicle.py`), preview merge (`preview_merge.py`),
  generation-neutral admission and readback (`admission.py`,
  `verify_preview.py`), models/materials/audio/thumbnails/logos, audits.
- `modkit/packs.py`, `overlay.py`, `parity.py`, `doctor.py`, `generations.py`.
- `modkit/cli.py`, `testing.py` — dispatcher and test filtering.
- `scripts/` — hygiene guard/allowlist/install hook, baseline capture,
  overlay-release extraction, parity wrapper.

## Public/private rules for code

1. Public code must not import, probe, or read `<workspace>/private/`.
2. No in-repository key extraction, encryption/decryption, encrypted
   index/volume I/O, RT05 edit, save edit, or live deployment code. GT5
   PDIPFS/GT.VOL reads are delegated to user-supplied external GTToolsSharp
   (`[tools] gttools` + `[gt5] key_dir`); do not move key parsing or archive
   decryption into public Python code, and document the boundary accurately.
3. New vehicle-specific narrative text (descriptions, dialogue, history pages)
   and dedicated reference-data tables belong in local packs; public modules
   keep generic loading logic. Documented v0.1 exceptions are limited to the
   six vehicle names/pack labels and historical feature matrix in
   `docs/known-issues.md` (and its Chinese mirror), allowlisted historical
   vehicle/brand identifiers, body-map/template/geometry branches, and fixed
   constants in source, plus guard/test negative samples; see
   [PROVENANCE](../../PROVENANCE.md) and `scripts/hygiene_allowlist.toml`. Do
   not expand them without review or claim that all vehicle names/reference
   data are absent.
4. No bare local imports or `sys.path` injection; use `modkit.*` imports and
   package-relative imports. Lazy imports are preferred for heavy modules and
   external state.
5. No hard-coded drives, user names, batch/run IDs, or local checkpoints.

## Coding conventions

- Python 3.12, four-space indentation, LF, UTF-8, SPDX header on new files:
  `# SPDX-License-Identifier: GPL-2.0-only` and copyright line.
- Keep import-time side effects out of library modules; resolve configuration
  paths inside functions via `get_config()` or explicit parameters.
- Keep deterministic algorithms/order/bytes unchanged for v0.1 unless a new
  baseline and parity record are made. Do not silently tune behaviour.
- Raise explicit `ConfigError`/`ValueError`/`FileNotFoundError` messages with
  input remediation; avoid tracebacks for expected missing inputs.

## Source-generation work

Read [source-generation parity](source-generation-parity.md) before adding or
extending GT6/GT4 support or changing a shared material/lamp/stock-row helper.
Keep source parsing in `modkit/frontends/<gen>/` and reuse shared target logic;
do not build a parallel target path or per-vehicle compile script. Extend
shared gates rather than bypassing `preview_files`/direct flows, add positive
and negative tests for new name/field forms, and verify assembled output plus
cross-table links from the final artifact. Update the parity matrix and status
docs in the same change.

## Testing

```powershell
python -m modkit test unit          # synthetic; CI
python -m modkit test integration   # local; explicit skips
python -m compileall -q modkit scripts
python scripts/check_repo_hygiene.py --all
```

Tests under `modkit/tests/` are split by module/class attribute
`INTEGRATION = True`; see `modkit/testing.py`. Unit tests must not read game
files, tools, network, or a pack. Add synthetic fixtures for new logic and
integration/opt-in tests for stateful flows.

## Git and hygiene workflow

```powershell
git status --short
python scripts/check_repo_hygiene.py --all
git add -- <reviewed-files>     # never `git add -A`
git commit                      # hook runs index guard
python scripts/check_repo_hygiene.py --history
```

The guard scans index/HEAD/history, paths/extensions, binary magic, long hex,
local paths, secrets, forbidden legacy identifiers, and vehicle narrative text
(source/config). Allowlist additions require reason/reviewer/date in
`scripts/hygiene_allowlist.toml`.

## Documentation contributions

Keep docs inside the public boundary: no local paths, usernames, dump hashes,
batch IDs, six-car narrative text, keys, or anti-circumvention details. Use
placeholders and link related pages. English is primary; Chinese mirrors record
their English counterpart where applicable.

## Debugging tips

- Prefer `modkit config show` / `modkit doctor --json` to inspect effective
  paths before running heavy commands.
- Run commands with `--out`/`--build-dir` under a fresh scratch directory to
  isolate caching effects.
- For metadata comparisons use `modkit parity normalize|run --kind ...`; do not
  normalize content hashes when writing parity tests.
- On Windows, keep workspace paths short/ASCII and avoid writing under
  read-only legacy data directories.
