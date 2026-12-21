# Adding a source game

`Status: planning guide · GT4/GT6 not implemented in v0.1.0`

The project direction is **source game → IR → target adapter**; multiple targets
are not implemented in v0.1.0. This page describes the intended contract for
adding another source generation, using GT6 as the first planned example and
GT4 as a research placeholder.

## Generation metadata

`modkit/generations.py` records generation names, model-code prefixes, and
status. GT5 (`95`) is the supported source in v0.1.0; GT7 (`97`) is the
implemented target; GT4 (`94`) and GT6 (`96`) are planned sources. Do not
reuse a prefix from another generation when allocating target model codes.

## Frontend contract (planned)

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

## GT6 notes (planned, v0.3)

The local GT6 prototype has research scripts/tools and exported car samples
(including SpecDB tables, MDL3 variants, and patch workflows). Migration is
planned as a separate, sanitized frontend (`frontends/gt6` + shared PS3 modules):
first close a single-car offline loop, then extend quality tiers/variants and
language tables. Prototype files containing keys or local paths must be
sanitized/archived locally and never copied wholesale into the public tree.

## GT4 notes (planned research)

Only an ISO is available; no verified export pipeline exists. v0.1.0 provides
only a status/placeholder reference page. Do not document unverified format
details as facts.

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
- [ ] Synthetic unit fixtures and explicit integration skips
- [ ] Known-issues/evidence matrix with evidence level and date
- [ ] Public/private boundary review (no assets/text/keys in public tree)
- [ ] Docs: supported versions, format reference, limitations, roadmap update
