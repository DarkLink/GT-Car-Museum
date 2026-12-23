# Testing and parity

`Status: v0.1.0 · Applies to: local verification`

## Test layers

| Layer | Command | Requirements | Policy |
| --- | --- | --- | --- |
| Unit | `python -m modkit test unit` | none (no game data/tools/network/pack) | CI mandatory; all tests must pass |
| Integration | `python -m modkit test integration` | local workspace, pack, plaintext/GT5 inputs as configured | explicit skips with reasons; 0 failures |
| All | `python -m modkit test all` | both layers | developer convenience |

Checks that require local tooling outside this repository are not public
evidence and never run in public CI.

Test modules live under `modkit/tests/`. Modules/classes marked
`INTEGRATION = True` are excluded from `unit`; `modkit/testing.py` provides the
filter. Unit tests include the public-vfs candidate's synthetic tests; no
six-car narrative text or reference tables are compiled into the public test
tree. `modkit/tests/test_hygiene.py` contains allowlisted negative sample tokens
only.

## Cross-generation parity tests

A new or extended source generation needs more than parser tests. Follow
[source-generation parity](source-generation-parity.md) and add the layers that
apply:

- **Parser/unit**: synthetic fixtures for each new container, stream, table, or
  timeline form (for example `test_unit_gt6.py`).
- **Shared-helper contract**: positive tests for the new source form and
  negative tests for near-miss names or incomplete fields. An unrecognized form
  must raise or be recorded unresolved, not silently take a default path.
- **Assembled-output readback**: parse the final MDL4/CAR5/DMSB/PVFS artifact
  and assert draw widths/ranges, finite positions, bounds/LOD metadata, no
  unresolved external references, material bindings, and lamp/metadata rows.
- **Per-vehicle cross-table check**: verify every link in both directions
  (car code, parts/categories, engine/gear/chassis/suspension/wheel/color,
  active wing/turbo, customization, performance). `admission.verify_car_links`
  is the shared implementation; `modkit verify-preview <out-dir>` runs it,
  along with PVFS hash, slot, geometry, and lamp readback, on any preview.
- **Regression per defect class**: add the test at the layer that would have
  caught the original failure, not only where the symptom appeared.

Shared helpers that classify by material/mesh name or copy table rows must also
have a test proving unrecognized input is not hidden. Local integration and
in-game checks remain separate evidence levels; never present a synthetic test
or offline readback as in-game verification.

## Synthetic fixture hygiene

- Public tests use synthetic paths/hashes only; no local drive paths, real
  dump hashes, or game payloads.
- The repo hygiene guard self-tests check PII, forbidden directories/extensions,
  binary magic, secrets/identifiers, allowlist metadata, unborn HEAD, and
  history blobs. `test_unit_imports.py` audits imports and boundary strings.
- `test_unit_workspace_adopt.py` uses a tiny synthetic source tree to verify
  adopt hashing, rebase-whitelist behavior, idempotence, and verify-only.
- `test_unit_extract_overlay_releases.py` uses synthetic PowerShell release
  tables with generated hashes.

## Baseline workflow (local only)

1. Capture a baseline manifest before migration/code changes (source hashes,
   environment/tool versions, inputs, IR tree, registry, overlay/checkpoint
   hashes, test inventory, ACL/BLOCKED status, read-only snapshot). Local
   scripts/outputs stay in `<workspace>/baselines/`.
2. Re-run reference builds in an isolated scratch output directory without
   writing legacy data. Record public artifact hashes in the local parity
   record; any checks using tooling outside this repository stay outside Git and
   are not cited as public evidence.
3. After changes, rerun the same commands against a frozen commit and compare:
   - **Byte equality (public)**: deterministic payload bytes and SHA-256
     (models, textures, audio, thumbnails, logo payloads, IR payloads, shop
     JSON, localization patch, PVFS payload/readback structure) — byte-identical,
     never normalized.
   - **Metadata equality**: after declared normalization, semantic equality with
     every difference explained.
   - **Environment assumptions**: versions/fonts/CPU/clock assumptions recorded;
     differences that change bytes must be explained/reproduced.
4. Record final commit hash, commands, results, skipped/BLOCKED items, and
   sign-off in the local parity record. Do not rewrite history afterward.

## Normalization rules (metadata only)

- `deploy_manifest`: ignore overlay paths, `batch_run`, and public-PVFS-only
  fields; keep content hashes, slots, model codes, rebuilt models, brand/maker
  identity.
- `batch`: ignore `compiler`, `base_run`, `batch_run`, `run_id`, timestamps,
  `cars[].key`, absolute/random `cars[].path`, old container `volume.sha256`;
  compare selections, statuses, model codes, audio, slots, verified counts,
  gaps, deferred counts.
- `report`: ignore `key`; normalize `source_manifest` to `<ir>`; compare
  per-file hashes/sizes/stats, physics gaps, deferred issues, runtime pack hash.
- IR: normalize `manifest.geometry_summary.*.glb_file` and
  `geometry/materials.json` `parts.*.glb_file`; the materials file hash is
  path-dependent — cross-check normalized materials content and record both
  hashes. All other files/hashes must be identical.
- Zip: compare entry names/order/content hashes and `layout.json`; zip
  timestamps/whole-archive hash are environment noise unless the original
  archive was reused byte-for-byte.
- SQLite: compare logical rows/tables in sorted order, not page layout.
- JSON: compare parsed canonical JSON; numbers semantically; arrays ordered;
  text/newline semantics remain non-normalized for L1 fields.
- Public PVFS previews are verified by public payload/node-order/slot/readback
  checks; they are not compared by encrypted-container byte equality.

Never normalize: payload bytes, pack/localization strings, `file_sha256` values
except the documented materials explanation, `inserted_vfs_slots`, model/audio
codes, stats, physics gaps, deferred issues, or shop entries/order.

## BLOCKED and skip handling

Record ACL/permission-blocked files or tests explicitly (for example unreadable
old run preview directories). Do not treat an unreadable item as passed, and do
not silently drop it from the log. Integration tests should skip with a concrete
reason when optional inputs are absent; expected failures should not be
suppressed.

## Determinism checks

Run the same command twice to two fresh scratch outputs (or stage twice from
the same verified inputs) and compare artifact hashes and normalized metadata.
Cache keys/run IDs are allowed to differ; content bytes must not. Public
`public-vfs` tests and `test_determinism`-style double runs cover both
synthetic and local flows.

## Public parity record

Public documentation and release notes cite only public-layer evidence
(synthetic tests, plaintext readback, public parity). Do not include local
workspace paths, batch/run IDs, private-companion statistics, or internal
milestone labels; see [parity verification template](../release/parity-verification.md).
