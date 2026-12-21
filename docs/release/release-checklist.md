# Release checklist

`Status: v0.1.0 template · Local hashes/results stay outside Git`

This is a sanitized, reusable checklist. Do not paste local paths, batch IDs,
dump hashes, keys, or private companion results into the public repository.

## Provenance, legal, licensing

- [ ] `public-vfs` candidate pre-license hashes and 19 tests re-checked;
      GPL-2.0-only headers/copyright added; provenance self-disclosure recorded.
- [ ] No old encrypted VFS/RT05/deployment/key-location *implementation* in
      public tree, history, or intended remote refs; the retained GT5 import
      path is documented as delegating to user-supplied GTToolsSharp + user key
      directory and is not described as plaintext-only.
- [ ] LICENSE is full GPL-2.0-only with `Copyright (C) 2026 DarkLink
      (https://github.com/DarkLink/)`; LICENSES/THIRD_PARTY_NOTICES/PROVENANCE
      current for all direct and transitive installed dependencies (including
      any backports.zstd / typing_extensions installed by pyzstd), with accurate
      upstream attributions; new source files have SPDX headers.
- [ ] Legal review record for the final scope — including the retained GT5
      external-tool import path, README/docs/notices, release notes, and
      trademark/complaint readiness — is recorded with reviewer, date, scope,
      conditions, and any accepted residual risks. Maintainer-reported counsel
      feedback without written sign-off must be labeled as such and not recorded
      as approval.
- [ ] Content/provenance review signed: long-form six-car narrative text and
      dedicated reference tables are not in public tree; six vehicle names/labels
      in known-issues and documented historical identifier/route exceptions are
      reviewed and recorded; packs/private outside Git; AI-written text note
      recorded.
- [ ] CONTRIBUTING DCO 1.1 and license FAQ current; no `docs/RYGT_*` or keys/tools
      in public tree.

## Assets, privacy, repository hygiene

- [ ] No personal paths/usernames/emails beyond approved public identity;
      guard `--all` and `--history` clean.
- [ ] Dedicated secret scan (gitleaks or TruffleHog) clean on the final commits
      and every ref/tag intended for publication; run locally/privately before
      the first public push and record tool version/command/result outside Git.
      CI gitleaks runs only after push and does not close this gap. If hosted by
      an organization account, confirm gitleaks-action licensing/secret
      requirements or run the gitleaks binary directly.
- [ ] No binaries/media/game formats/game-derived CSV or JSON data/IR/logs/
      `*.pvfs`/`*.raw` in tracked files (the synthetic `examples/packs/example`
      JSON is reviewed separately); `git ls-files` reviewed; allowlist entries
      dated/reviewed.
- [ ] Public history is clean and follows the maintainer-approved commit plan;
      if candidate corrections change the original ≤3-commit budget, record the
      decision without rewriting/removing prior local audit tags. No legacy repo
      history/tags/remotes; `local-plan/`, `workspace/`, `packs/`, `private/`
      never committed.
- [ ] Old repo/game dirs/packs/private remain local/offline; backups encrypted
      or redacted when shared; local-docs boundary notes current.

## Verification and docs

- [ ] Clean clone at the final candidate commit: dependency install (or
      documented offline path), doctor clear missing-input guidance, unit tests
      (including public-vfs 19), compileall, guard `--all`/`--history`, sdist
      audit (if releasing sdist), and relative-link check; results recorded for
      that full hash.
- [ ] Public docs MVP + Chinese mirrors present; relative links checked;
      commands/config placeholders valid; no overclaims (evidence levels clear);
      GT5 boundary and personal-research framing explicit.
- [ ] Local parity log (kept outside Git) references the final commit and
      records public results plus any clearly separated local-only private
      column, normalization rules, BLOCKED/skip dispositions, and sign-off;
      never publish filled local logs.
- [ ] Public verification recorded for the final commit: synthetic tests,
      clean-clone/integration/readback checks, deterministic double-run
      comparisons, and old-data read-only (zero-write) proof; no live
      RyGT/save writes. Local-only companion parity checks, if performed, stay
      outside Git and are not cited as public evidence.
- [ ] Known issues/matrix and supported versions updated.

## Release actions

- [ ] Final candidate commit frozen and full hash recorded; any prior local
      candidate audit tags preserved unchanged; new candidate verification
      recorded against its own full commit.
- [ ] `docs/release/release-notes-v0.1.0.md` describes public-layer scope/limits
      (including that GT5 import is not plaintext-only and retains external-tool/
      key dependencies), external tools/inputs, known defects, and the accurate
      GPL/output and third-party-content wording; no private companion statistics
      or internal milestone IDs.
- [ ] Rights-complaint contact and private channel designated; security,
      copyright, and trademark reports distinguished; response procedure
      (preserve notice/version/path evidence, pause affected distribution, follow
      platform timelines, no counter-notice or private evidence without
      authorization) recorded locally. Contingency identifies how a challenged
      component (e.g. the GT5 import path) can be paused/withdrawn separately.
- [ ] No automatic push. Maintainer explicitly approves any remote creation,
      candidate/tag push, or public `v0.1.0` source-only release after checks; no
      remote currently exists. If a private remote clone check is used, push only
      approved refs; old repository remains local/read-only.
