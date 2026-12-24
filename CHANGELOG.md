# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog; the project uses semantic versioning for its own source.

## [Unreleased]

### Added

- Experimental GT6 frontend (`modkit/frontends/gt6/`), IR v1 export
  (`modkit ir export --gen gt6`), `body_s`/tessellation/variable-bitwidth/DEC3N
  decoders, split-interior metadata, STRB frame-label meters, active
  wing/suspension helpers, steering/stock tire rows, and glass/decal/lamp
  handling (synthetic tests only; not verified in-game).
- Generation-neutral preview admission (`admission.verify_preview`,
  `modkit verify-preview`) covering PVFS hashes, inserted slots, geometry,
  body/cockpit bind poses, finite camera arrays, retired wheel buffers, and
  cross-table/side-brake link ownership.
- Experimental GT4 frontend (`modkit/frontends/gt4/`), static MDL4 compilation,
  `gt4-target-1` target IR exporter, and shared target pipeline wiring
  (`registry build --gt4-ir-root`, `modkit gt4 build|export`,
  `modkit merge-previews`).
- Cross-generation parity policy and matrix
  (`docs/guides/source-generation-parity.md`) and expanded synthetic unit test
  suite (235 tests).

### Changed

- Consolidated GT4 articulated wheel compilation to textured live slots only
  (8 slots for four-wheel cars, 6 for single-front cars) by retiring untextured
  chrome template slots and unused corners via `_retire_wheel_buffers()`, fixed
  right-side wheel winding, removed template proxy ellipsoids, and grounded
  shadow planes without `+rideHeight` double lift.
- Added body-only filtering in `modkit/frontends/gt4/assembly.py` for unclipped
  pure-black alpha masks and duplicate coplanar multi-pass packets.
- Clamped `NormalWHEEL` >25.5" `uint8` diameter bytes to `250` (`25.0"`) with
  `flag=1` preserving the full float diameter, and set `tire_shape=(0, 0)` for
  GT4 complete wheel meshes (leaving GT5/GT6 at `(24, 24)`).
- Stabilized GT4 single-front target physics with `effective_tread_front_mm()`
  (`120.0 mm` target tread while preserving source `0`), matching `+0.060 m`
  local X shift on `corner 0`, zero ARB for passive fixed suspension, a `15%`
  unsprung mass cap for lightweight single-front cars, and aligned front
  bumpstops.

## [0.1.0] - 2026-12-21

### Added

- Clean-history public repository skeleton: GPL-2.0-only license, governance
  documents, repository hygiene guard, allowlist, pre-commit hook, CI, and
  configuration templates.
- GT5-to-GT7 vehicle conversion pipeline migrated from the local predecessor
  snapshot; public target/VFS output is plaintext `PVFS`, legacy encrypted
  VFS/RT05/deployment helpers are excluded, and the retained GT5 import path
  uses user-supplied external GTToolsSharp + a user key directory for personal
  research.
- Independent plaintext `PVFS` format layer and its synthetic test suite.
- Pack-driven loading for vehicle-specific text/reference data. Public tests
  use only synthetic fixtures; local integration requires a user-supplied
  non-public pack and plaintext inputs.
- Hash-verified local `workspace adopt` profiles with whitelisted path rebasing,
  read-only overlay release-table extraction, and temporary-copy overlay
  rehearsal.
- Public documentation set (English MVP plus four Chinese mirrors), configuration
  and troubleshooting guides, known-issue evidence matrix, release/parity
  templates, sanitized public release notes
  (`docs/release/release-notes-v0.1.0.md`), and pinned CI actions.

### Changed

- Replaced hard-coded local paths and bare imports with explicit configuration
  and package imports.
- Clarified the GT5 import boundary: the GT5 path is retained for personal
  research export and relies on user-supplied external GTToolsSharp and a
  user-provided key directory; the public VFS/target layer remains plaintext
  `PVFS`. Public docs avoid "plaintext-only" claims for the whole workflow.
- Replaced overbroad GPL/output wording with accurate GPL-2.0-only and
  third-party-content wording across README, governance, and docs.
- Tightened release governance: pre-public dedicated secret scan, local-only
  parity evidence, security/rights-complaint reporting, and no automatic push.
- Corrected third-party license, copyright, and link notices for NumPy,
  Pillow, pyzstd, crcmod, texture2ddecoder, and the Python 3.12 transitive
  dependencies `backports.zstd` and `typing_extensions`; clarified external-tool
  notices (GTToolsSharp, vgmstream, .NET runtime, and interoperability
  references).
- Public batch preview output uses the plaintext `PVFS` container; the public
  tree does not generate encrypted game overlays.
- Split synthetic unit tests from local integration tests; integration tests
  skip with explicit reasons when their workspace is not configured.
- Updated pinned GitHub Actions (`actions/checkout` v7.0.1,
  `actions/setup-python` v7.1.0) for SHA-256 repository support, replaced the
  gitleaks action step with a pinned, checksum-verified gitleaks 8.30.1 CLI
  download on Windows, and allowed the history guard to ignore full object IDs
  that resolve in the repository (for example SHA-256 merge-commit messages)
  while still rejecting unrelated long hex tokens. Also made the workspace-adopt
  unit test compare resolved temporary paths so it passes on Windows runners
  with short temp names.

### Removed

- Game assets, dedicated local reference data, six-car long-form narrative
  text/reference tables, personal paths, legacy encrypted-container/key-location
  implementations, and live deployment from the public tree. Documented
  identifier/historical-branch exceptions and the six names/labels in
  `docs/known-issues.md` remain for v0.1 parity; the external-tool GT5 import
  path is retained for personal research.
