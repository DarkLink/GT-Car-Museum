# 0001 — License, provenance, and public/private boundary

- Status: accepted (2026-12-21)
- Applies to: v0.1.0 public source tree

## Context

The predecessor project contained an encrypted VFS/RT05/deployment layer
closely adapted from third-party code for which no explicit license was found,
personal paths, local reference data, game-derived narrative texts, and local
state. The public repository must start with clean history and include only
public-layer material cleared through the release gate (see
[asset and legal policy](../contributing/asset-and-legal-policy.md)).

## Decisions

1. **License**: GPL-2.0-only; copyright/maintainer identity
   `DarkLink (https://github.com/DarkLink/)`; source-only distribution name
   `gt-car-museum`, import package `modkit`; DCO 1.1 + inbound=outbound.
2. **Plaintext public VFS**: adopt the reviewed `public-vfs` candidate
   (`vfs.py`, `vfs_writer.py`, `test_vfs.py`) as the independent plaintext PVFS
   implementation. Record its pre-license hashes and self-disclosed limitation
   (same-implementer black-box comparison, no independent clean-room/legal
   certification) in PROVENANCE. Exclude all old encrypted VFS/RT05/deployment
   code permanently from public history/remotes.
3. **Public/private split**: the public tree contains plaintext formats,
   conversion logic, generic pack loader, read-only overlay status/rehearse,
   and config/tests/docs. GT5 archive access is delegated to user-supplied
   external GTToolsSharp, launched with `[gt5] key_dir` as cwd; public Python
   code contains no key parsing or archive-decryption implementation. The tree
   does not contain game assets, keys, encrypted container I/O, RT05 editing,
   live deployment, or private companion code.
4. **Reference data/text**: vehicle-specific narrative text (descriptions,
   dialogue, history pages), brand facts, dealer-slot tables, and baseline
   values move to user-supplied local packs; the public tree otherwise keeps
   only schema/empty example and generic logic. Documented v0.1 exceptions
   remain: six vehicle names/pack labels and the historical feature matrix in
   `docs/known-issues.md` (and Chinese mirror), and allowlisted historical
   vehicle/brand identifiers, body-map/template/geometry branches, and fixed
   constants in source (see `PROVENANCE.md` and
   `scripts/hygiene_allowlist.toml`). Some predecessor text was AI-written from
   web-search information and is not represented as verbatim game text.
5. **Outputs**: generated content may contain third-party or game-derived data.
   Running this software does not by itself place its output under the GPL; an
   output that constitutes a work based on the program may be covered by the
   GPL. This project grants no rights to third-party game content; do not
   redistribute third-party material without authorization or another
   applicable legal basis. Do not submit game-derived files to this repository.
6. **Legal review**: maintainers record the legal review outcome, conditions,
   and release decision for anti-circumvention, license, and trademark
   questions; public docs/README must state scope accurately and distinguish
   maintainer-reported feedback from written sign-off.

## Consequences

- Public tests use synthetic fixtures; pack/private integration tests are local
  and explicit.
- Public parity evidence covers L1/L2 public artifacts; private encrypted
  artifacts are local-only companion evidence in a separate column.
- A few historical compatibility branches remain frozen/allowlisted in v0.1;
  v0.2 parameterizes them into packs and re-baselines.
- If legal review rejects `public-vfs` or any public scope, release is delayed
  or narrowed; old encrypted code is never restored as a fallback.
