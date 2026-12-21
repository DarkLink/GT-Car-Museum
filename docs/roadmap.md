# Roadmap

`Status: v0.1.0 planning view · Not a commitment to dates`

## v0.1.0 — public plaintext equivalence

- Clean-history public repository: GPL-2.0-only source, plaintext GT5→GT7
  pipeline, `public-vfs` PVFS layer, pack-driven text/reference loading,
  configuration/CLI, synthetic/integration tests, hygiene guard, docs.
- Verified offline against frozen predecessor baselines: deterministic payloads,
  IR, registry, shop JSON, localization patch, PVFS structure/readback; private
  companion container/RT05 re-golden checks recorded locally only.
- Explicitly out of scope in public tree: encrypted container/RT05 I/O, live
  deployment, game assets, six-car narrative text, dedicated reference-data
  tables, reference packs, GT4/GT6 frontends, and non-GT7 targets. Documented
  exceptions: six-car labels/evidence matrix in `docs/known-issues.md` and
  allowlisted historical source branches; GT5 archive access uses external
  GTToolsSharp.

## v0.2 — architecture and deterministic improvements

- IR v1.1/v2: capabilities, state scenes, SI units, provenance per asset,
  relative paths, schema validation/migration, audio fallback/default variants.
- Frontend/TargetAdapter contracts, generation table enforcement, import-boundary
  tests, decoupling of target modules from GT5 frontend helpers.
- Pack-driven parameterization of remaining historical per-vehicle branches
  (body/template/material/logo/compile specifics) with new baselines.
- Registry ledger-first workflow, explicit generation arguments, documented
  model-code/VFS slot allocation rules.
- Deterministic improvements with versioned baselines: relative IR paths, fixed
  zip timestamps, deterministic run IDs/cache layout, exact `compiler_hash`
  inputs, JSON/newline canonicalization, reproducible font/transcode options.
- Broader reference-pack schema and documentation; optional public plaintext
  deployment evaluation only if legal review approves.

## v0.3 — GT6 source prototype

- Sanitize/backup local GT6 research (remove keys/local paths).
- Implement `frontends/gt6` + shared PS3 modules under contracts; start with a
  single-car offline loop, then quality tiers/textures/audio/languages and
  database coverage.
- Add synthetic fixtures and local integration evidence; no keys/tools/assets
  in public tree.

## Research — GT4 and future targets

- GT4: placeholder only until ISO/volume sample evidence is verified; no format
  claims before validation.
- Other games as **sources** → IR → GT7 target: source scope currently limited
  to GT generations; target scope currently limited to GT7. Additional targets
  require a TargetAdapter design and evidence.

## Cross-cutting

- Content/legal review remains mandatory before public releases.
- Public/private boundary, DCO, evidence levels, and no-live-write policy remain
  in force across versions.
- Chinese mirrors expand gradually; release notes document scope/limits.
