# Roadmap

`Status: v0.1.0 planning view · Not a commitment to dates`

## v0.1.0 — public plaintext equivalence

- Clean-history public repository: GPL-2.0-only source, plaintext GT5→GT7
  pipeline, `public-vfs` PVFS layer, pack-driven text/reference loading,
  configuration/CLI, synthetic/integration tests, hygiene guard, docs.
- Verified offline against frozen predecessor baselines: deterministic payloads,
  IR, registry, shop JSON, localization patch, PVFS structure/readback; private
  companion container/RT05 re-golden checks recorded locally only.
- The v0.1.0 release excluded encrypted container/RT05 I/O, live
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
- Source-generation parity matrix and shared final-gate contract (see
  [source-generation parity](guides/source-generation-parity.md)); no source-
  specific target path may bypass readback and cross-table checks.
- Pack-driven parameterization of remaining historical per-vehicle branches
  (body/template/material/logo/compile specifics) with new baselines.
- Registry ledger-first workflow, explicit generation arguments, documented
  model-code/VFS slot allocation rules.
- Deterministic improvements with versioned baselines: relative IR paths, fixed
  zip timestamps, deterministic run IDs/cache layout, exact `compiler_hash`
  inputs, JSON/newline canonicalization, reproducible font/transcode options.
- Broader reference-pack schema and documentation; optional public plaintext
  deployment evaluation only if legal review approves.

## v0.3 — GT6 source prototype (in progress)

- `frontends/gt6`, IR v1 export, and shared GT7 target branches for GT6 source
  forms are present as experimental work; no keys/tools/assets in public tree.
- Remaining: unify GT6 with the shared batch/compile orchestration and final
  gates, close parity-matrix rows, add assembled-output and cross-table
  regression tests, and record evidence/limits against the parity guide.
- Start from a single-car offline loop, then extend quality tiers, textures,
  audio/languages, database coverage, and local integration evidence.

## Research — GT4 and future targets

- [GT4 import](reference/gt4.md) covers source inventory, static poses,
  loose MDL4 readback and an experimental four-wheel/single-front target pilot
  (wheel rigs, CAR5 info, ENGN audio and translated rows), including the 1886
  Daimler and Benz carriages. Target IR now passes the shared loader, registry
  allocation, `compile_gt7` expansion, preview merge and admission gates.
  Offline stabilization covers textured-only wheel slots (8/6 live slots), body
  alpha-mask and duplicate multi-pass filtering, tucked native `m0023` links
  for swappable <=25-inch cars, an invisible `m0023`-derived tire model with
  wheel-swap lock and crown convexity guardrails for fixed-wheel/oversized GT4
  rims (explicit outer diameter unchanged), single-front physics (`20 mm`
  effective tread with `+0.010 m` visual offset, native kart-type kinematics
  preset with caster `2.71875°`, median rebound limits, source springs, literal
  `0/0` anti-roll bars and a 15% lightweight unsprung cap), and preserved
  template audio gains with a
  natural-rate startup. Next work includes source body lamps/brake states,
  cockpit/meter and palette texture selection, remaining tire/gear/4WD and
  low-RPM audio mappings, in-game validation of garage/race simulation PP and
  single-front/oversized-wheel behavior, and extending the legacy `batch`
  object cache to GT4 target IR.
- Other games as **sources** → IR → GT7 target: source scope currently limited
  to GT generations; target scope currently limited to GT7. Additional targets
  require a TargetAdapter design and evidence.

## Cross-cutting

- Content/legal review remains mandatory before public releases.
- Public/private boundary, DCO, evidence levels, and no-live-write policy remain
  in force across versions.
- Chinese mirrors expand gradually; release notes document scope/limits.
