# Adding a source game

`Status: living guide · Applies to: GT5 (reference), GT6 and GT4 (experimental)`

The project direction is **source game → IR → target adapter**. GT7 is the only
target; GT5 is the reference source implementation; GT6 frontend, IR export,
and shared target branches are present as an experimental second source.
GT4 provides experimental source inspection, static MDL4 snapshots, and a
`gt4-target-1` target-import pilot wired through the shared compile, merge, and
admission pipeline. Read
[source-generation parity](source-generation-parity.md) before changing or
extending a source.

## Generation metadata

`modkit/generations.py` records generation names, model-code prefixes, and
status. GT5 (`95`) is the supported reference source, GT7 (`97`) is the target,
GT6 (`96`) is registered as an `experimental-source` (frontend/IR work exists;
end-to-end integration is incomplete), and GT4 (`94`) is an experimental source. Do
not reuse a prefix from another generation when allocating target model codes.
Only promote a generation to `supported-source` once the public contract in
[source-generation parity](source-generation-parity.md) passes end to end.

## Frontend and parity contract

A source frontend should:

1. Read user-provided source archives through configured paths/tools (using
   user-supplied external tools where documented), never bundled assets or
   keys; do not describe a key-based external tool path as plaintext-only.
2. Archive locatable source resources losslessly before conversion; record
   archived/converted/integrated/unresolved status and missing evidence.
3. Emit IR bundles compatible with the target adapter (v1.0 initially, later
   schema-versioned v1.1/v2) with provenance, build identity, and per-file
   hashes.
4. Keep format parsing/serialization in shared/reusable modules where possible;
   avoid target-engine coupling in source readers.
5. Provide synthetic fixtures for parsers and opt-in integration tests for real
   inputs; block/skip explicitly on unresolved evidence.
6. Complete the parity matrix in
   [source-generation parity](source-generation-parity.md): for every GT5
   mechanism, record `Reuse`, `Explicit difference`, `Unresolved`, or
   `Not applicable` with evidence.
7. Enter the shared target pipeline, including its post-compile, admission,
   readback, and cross-table checks. Do not add a source-specific target path
   that bypasses those gates.

## GT6 notes (experimental)

The public tree now contains a GT6 frontend under `modkit/frontends/gt6/`
(extracted source directories, read-only SQLite SpecDB, RT04 text, MDL3/body_s
decode, texture extraction, and IR v1 export) plus GT6 branches in shared GT7
target helpers. The PDIPFS reader mirrors the GT5 boundary and delegates to a
user-supplied external GTToolsSharp with a user key directory.

GT6 is **experimental**, not a second verified end-to-end batch pipeline. The
standard public batch/compile orchestration remains GT5-centred, and GT6 work
has exposed parity gaps that are tracked using the new guide. Treat a GT6
change as incomplete until it passes the shared target invariants, has final
artifact readback and cross-table tests, and updates the matrix and status
docs. See the [GT6 reference](../reference/gt6.md) for the current scope.

## GT4 notes (experimental)

The [GT4 frontend](../reference/gt4.md) consumes extracted volume files and a
matching read-only SQLite export. Inspection bundles can yield standalone
static MDL4 snapshots; the experimental `gt4-target-1` IR now enters the shared
`load_vehicle` / registry allocation / `compile_gt7` expansion / merge /
`admission.verify_preview` path (`modkit gt4`, `modkit merge-previews`).
Active-state lamps, cockpit/palette texture fidelity, in-game validation and
the legacy GT5-centred `batch` cache remain open.

## Target adapter contract (planned)

Target adapters should consume IR through stable interfaces rather than
reaching into source-specific modules. v0.1.0 keeps legacy GT5/GT7 couplings as
documented exceptions; v0.2 introduces explicit contracts and import-boundary
tests to decouple target modules from GT5 frontend helpers.

## Checklist for a new source

- [ ] Generation table entry and target allocation rules
- [ ] Source archive reader + tests (external tools and key-directory boundary
      documented; tools and keys user-supplied)
- [ ] Lossless source inventory and provenance
- [ ] IR writer + schema validation/migration policy
- [ ] Parity matrix filled with evidence for every GT5 mechanism
- [ ] Shared target helpers reused or parameterized; shared final gates run
- [ ] Synthetic unit fixtures, shared-helper positive/negative tests,
      assembled-output readback, and cross-table tests
- [ ] Known-issues/evidence matrix with evidence level and date
- [ ] Public/private boundary review (no assets/text/keys in public tree)
- [ ] Docs: supported versions, format reference, limitations, roadmap update
