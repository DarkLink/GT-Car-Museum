# Documentation

This tree documents the **public layer** of `gt-car-museum` (v0.1.0 development
line). It intentionally describes only what the public source tree can do.
"Plaintext" describes the public formats, outputs, and GT7/PVFS paths; GT5
archive access delegates listing/unpacking to user-supplied external
GTToolsSharp (see [GT5 reference](reference/gt5.md)). Encrypted game volumes,
RT05 editing, and live deployment belong to local companion tooling outside
this repository and are not public features.

All documentation links are relative to this repository. Commands use
placeholders such as `<workspace>`, `<pack-dir>`, and `<pvfs>`; never commit a
filled-in local configuration.

## Reading paths

| You want to… | Start here |
| --- | --- |
| Understand the scope and legal boundary | [README](../README.md), [asset and legal policy](contributing/asset-and-legal-policy.md), [license FAQ](contributing/license-faq.md) |
| Install and configure | [installation](getting-started/installation.md), [supported versions](getting-started/supported-versions.md), [configuration](getting-started/configuration.md), [quickstart](getting-started/quickstart.md) |
| Understand the architecture | [overview](architecture/overview.md), [Vehicle IR](architecture/vehicle-ir.md) |
| Run the pipeline | [importing and batch](guides/importing-and-batch.md), [developing](guides/developing.md), [runbook](operations/runbook.md) |
| Add or extend a source generation | [adding a source game](guides/adding-a-source-game.md), [source-generation parity](guides/source-generation-parity.md) |
| Understand formats | [GT7](reference/gt7.md), [GT5](reference/gt5.md), [GT6](reference/gt6.md), [GT4](reference/gt4.md) |
| Verify behaviour | [testing and parity](guides/testing-and-parity.md), [game-side verification](guides/game-side-verification.md), [evidence and claims](contributing/evidence-and-claims.md), [parity verification template](release/parity-verification.md) |
| Operate safely | [deploy and rollback](operations/deploy-and-rollback.md), [troubleshooting](operations/troubleshooting.md) |
| See limits and plans | [known issues](known-issues.md), [roadmap](roadmap.md), [glossary](glossary.md) |
| Prepare a release | [release checklist](release/release-checklist.md), [release notes](release/release-notes-v0.1.0.md) |
| Design history | [design notes](design-notes/README.md) |

## Page status

| Page | Applies to | Notes |
| --- | --- | --- |
| architecture/* | v0.1.0 | Public plaintext architecture; future contracts marked planned |
| getting-started/* | v0.1.0 | Windows/Python 3.12.10 baseline; offline-friendly |
| guides/* | v0.1.0 + experimental GT6/GT4 | Synthetic tests vs local integration; opt-in skips; source-generation parity contract |
| reference/* | v0.1.0 format baseline | High-level public format facts; no key/circumvention details |
| operations/* | v0.1.0 | Public layer is read-only/temporary-copy oriented |
| contributing/* | v0.1.0 | Asset, provenance, evidence, and licensing policy |
| known-issues.md | v0.1.0 | Six-car feature matrix from historical/local evidence; not an in-game guarantee |
| release/* | v0.1.0 | Generic checklists/templates and sanitized release notes; local hashes stay outside Git |

## Language mirrors

The first four Chinese mirrors are maintained alongside their English sources:

- [README.zh-CN.md](../README.zh-CN.md)
- [安装与快速开始](zh-CN/getting-started/installation.md) ↔ [installation](getting-started/installation.md) + [quickstart](getting-started/quickstart.md)
- [资产与法律政策](zh-CN/contributing/asset-and-legal-policy.md) ↔ [asset and legal policy](contributing/asset-and-legal-policy.md)
- [已知问题](zh-CN/known-issues.md) ↔ [known issues](known-issues.md)
- [发布说明](release/release-notes-v0.1.0.md)（English only for v0.1.0）

Other pages are English-first for v0.1.0; translations are planned for later
releases and should record the English revision they mirror.

## Documentation conventions

- Header fields such as `Status`, `Applies to`, and `Translation of` identify
  evidence scope.
- Evidence levels follow [evidence and claims](contributing/evidence-and-claims.md):
  in-game verification, offline readback, read-only parsing, and hypothesis.
- Offline readback or source parsing is never described as in-game success.
- Placeholders use angle brackets; no local drives, usernames, batch IDs, or
  dump fingerprints belong in public documentation.
