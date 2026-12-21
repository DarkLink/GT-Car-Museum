# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog; the project uses semantic versioning for its own source.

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
