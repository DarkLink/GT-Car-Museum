# Contributing

Thanks for considering a contribution. This project is a source-only,
GPL-2.0-only GT5-to-GT7 vehicle conversion toolkit; its public VFS/target layer
is plaintext `PVFS`, while the retained GT5 import path delegates to
user-supplied external GTToolsSharp and a user key directory for personal
research. Please read this file and [AGENTS.md](AGENTS.md) before opening a
change.

## Ground rules

1. **No game assets or keys.** Never commit game files, extracted payloads,
   textures, models, audio, screenshots, database dumps, key files, save data,
   or generated overlays. Only text source, documentation, tests, and reviewed
   synthetic fixtures belong here.
2. **No new circumvention or encrypted-container code.** Do not add code that
   locates keys in executables, implements decryption/re-encryption, rewrites
   encrypted indexes, edits RT05 databases, edits saves, or deploys to a live
   game install. The public VFS layer is plaintext `PVFS` only. The existing
   GT5 import helpers delegate archive listing/unpacking to a user-supplied
   external GTToolsSharp and user key directory for personal research on
   user-owned or authorized copies; do not broaden that external-tool boundary
   or add bundled keys/tools, and do not describe the whole chain as
   plaintext-only.
3. **No vehicle-specific story text or reference data dumps in the public
   tree.** New local reference data belongs in a non-public workspace pack. Code
   must work without a pack for synthetic tests and must fail or skip clearly
   when a needed pack is absent. Documented v0.1 exceptions (six vehicle
   names/pack labels and the historical feature matrix in `docs/known-issues.md`
   and its Chinese mirror; allowlisted historical vehicle/brand identifiers and
   geometry/template branches; guard/test negative samples) are recorded in
   `PROVENANCE.md` and `scripts/hygiene_allowlist.toml` and must not grow
   without review.
4. **Preserve source-faithful behaviour.** Do not tune, beautify, or special-case
   a vehicle unless it is an explicitly documented historical reference branch
   frozen by the baseline. Do not rewrite deterministic bytes to make a test
   pass without recording the change and its evidence.
5. **Evidence honesty.** Separate in-game checks, offline readback, read-only
   parsing, and hypotheses. Never describe an offline check as in-game
   verification or an unverified claim as fact. Never describe the GT5
   external-tool import as plaintext-only or claim legal approval, a
   personal-research exemption, or official compatibility.
6. **Cross-generation parity.** GT5 is the reference source. Source-generation
   or shared-classifier changes must follow
   [source-generation parity](docs/guides/source-generation-parity.md): route
   through shared target gates, fail or report unknown source forms instead of
   defaulting them, verify final assembled output and cross-table links, and
   update the parity matrix/status docs in the same change.

## Development setup

Use Python 3.12.10 on Windows for the supported path:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts\install_hook.py
```

Install the pre-commit hook (or run the guard manually). Keep `config.local.toml`
and all workspace data outside Git; `config.example.toml` contains placeholders
only.

## Checks before a pull request

```powershell
python scripts/check_repo_hygiene.py --all
python -m modkit test unit
python -m compileall modkit scripts
```

`python -m modkit test integration` requires a local workspace (packs and/or
plaintext fixtures) and skips with explicit reasons when they are absent.

Pull requests run the guard and gitleaks in CI after push. Before any release
or first public push, run a local/private dedicated secret scan as described in
the release checklist; CI does not close the pre-publication gap.

## Commit sign-off (DCO 1.1)

Contributions are accepted under the Developer Certificate of Origin 1.1 on an
inbound=outbound basis. Every commit must include:

```text
Signed-off-by: Your Name <your-email@example.com>
```

By signing off you certify that you have the right to submit the contribution
under the project's license. See https://developercertificate.org/ for the full
DCO text. Use your real contribution identity; do not copy another person's
sign-off.

## Licensing

The project is **GPL-2.0-only**. New source files must start with:

```python
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
```

By contributing, you agree your contribution is licensed under GPL-2.0-only.
Generated outputs may contain third-party or game-derived content. Running
this software does not by itself place its output under the GPL; an output that
constitutes a work based on the program may be covered by the GPL. This project
grants no rights to third-party game content. Do not redistribute third-party
material without authorization or another applicable legal basis. Do not
submit game-derived files or generated outputs to this repository.

## Pull request scope

Keep changes focused. For behaviour changes, explain inputs, expected bytes,
commands run, and whether a workspace pack or user-supplied plaintext input was
required. Add or update synthetic unit tests whenever possible; a behaviour fix
needs a regression test at the layer where the defect was observable, not only
a helper test. Never attach dumps, keys, logs containing local paths, or
proprietary text to issues or PRs.
