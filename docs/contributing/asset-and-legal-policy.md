# Asset and legal policy

`Status: v0.1.0 · Applies to: all public contributions and releases`

This page is a project policy, not legal advice. Maintainers record the legal
review outcome, conditions, and release decision for the public scope before a
public release.

## Public repository scope

This repository contains **only source code, tests, documentation, synthetic
examples, and configuration templates** for the public layer. "Plaintext"
describes the public formats, outputs, and GT7/public `PVFS` paths; GT5 archive
import delegates listing/unpacking to user-supplied external GTToolsSharp as
described below. The project is unofficial and not affiliated with or endorsed
by Sony Interactive Entertainment, Polyphony Digital, RyGT, GT5-Recomp,
ps3recomp, GTToolsSharp, or any vehicle manufacturer.

### Never commit

- Game assets or extracted data: models, textures, audio, thumbnails, logos,
  databases, IR bundles, runtime packs, overlays, checkpoints, `PVFS`/`.raw`
  archives, CSVs, dumps, screenshots, saves.
- Keys/secrets: `key.json`, keysets, encryption keys, `.env`, credentials,
  private certificates, tokens.
- Six-car/vehicle-specific narrative text or dedicated reference-data tables
  (dealer dialogue, history pages, descriptions, brand coordinates/facts,
  dealer-slot tables, test expectations tied to those texts), except the
  documented v0.1 exceptions listed under "Provenance and claims". These
  belong in a user-supplied local reference pack outside Git.
- Reference packs, private companions, workspace data, `local-plan/`, tool
  binaries, fonts, local logs, or generated outputs.
- In-repository key-location, encryption/decryption, encrypted game index/volume
  read/write, RT05 editing, save-editing, anti-circumvention, or live deployment
  code. GT5 archive access remains delegated to the external GTToolsSharp
  boundary described below and must not be reimplemented in public Python code.

### Allowed public files

Reviewed text source (`.py`), documentation (`.md`), TOML/YAML/TXT config and
workflow files, synthetic example pack JSON under `examples/packs/example/`,
governance files, and explicitly allowlisted constants. New file types require
review and an allowlist entry with reason/reviewer/date.

## Public/private boundary

- Public code never imports, probes, or reads `<workspace>/private/`.
- Public VFS support is the independent plaintext `PVFS` container from the
  `public-vfs` candidate; it is not compatible with retail encrypted containers
  or in-game mounting.
- GT5 archive access is delegated to user-supplied external GTToolsSharp. The
  public GT5 reader launches GTToolsSharp with `[gt5] key_dir` as its working
  directory so the external tool can use the user's `key.json`; public Python
  code does not parse, copy, or bundle keys and implements no archive
  decryption. This path is intended for personal research and interoperability
  with GT5 copies you own or are authorized to use and does not grant or imply
  authorization for any particular use, tool, or key.
- Encrypted-container/RT05/deployment tooling, if used locally, is a separate
  local companion outside this repository and is not a public feature.
- Public outputs are plaintext payloads, `PVFS` previews, JSON reports,
  localization patches, and shop JSON. The public tree cannot directly produce a
  game-loadable encrypted overlay.

## Provenance and claims

- Record the origin of files and facts in [PROVENANCE](../../PROVENANCE.md).
  Do not describe adapted code as independently developed; the predecessor
  project's earlier "self-developed" claim for its encrypted VFS layer is
  explicitly corrected there.
- Do not claim that all vehicle-specific names or reference data have been
  removed from the public tree. Documented exceptions remain: the six vehicle
  names/pack labels and historical feature matrix in `docs/known-issues.md`
  (and its Chinese mirror); allowlisted historical vehicle/brand identifiers,
  body-map/template/geometry branches, and fixed reference constants in source
  (see `PROVENANCE.md` and `scripts/hygiene_allowlist.toml`); and guard/test
  negative samples. State the narrower claim: narrative text, dedicated
  reference-data tables, and local reference packs were moved out.
- The `public-vfs` candidate's self-disclosure (interface facts/black-box
  comparison by the same implementer, without an independent two-team
  clean-room process or legal certification) is part of the provenance record.
- Some predecessor narrative text was AI-written from web-search information,
  not verified verbatim source-game text. It was moved to local packs and must
  not be presented as original game text.
- Use the evidence levels in [evidence and claims](evidence-and-claims.md).
  Offline readback/read-only parsing is not in-game verification.

## Licenses and outputs

- Code is **GPL-2.0-only**; new source files require SPDX + copyright headers.
- Contributions use DCO 1.1 sign-off, inbound=outbound (see
  [CONTRIBUTING](../../CONTRIBUTING.md)).
- Generated IR/payloads/overlays/texts may contain third-party or
  game-derived content. Running this software does not by itself place its
  output under the GPL; an output that constitutes a work based on the program
  may be covered by the GPL. This project grants no rights to third-party game
  content. Do not redistribute third-party material without authorization or
  another applicable legal basis. Do not submit game-derived files to this
  repository. Users are responsible for their own inputs, tools, keys, and
  compliance.
- Third-party tools (GTToolsSharp/.NET, vgmstream, system fonts) are
  user-supplied and not bundled. The public GT5 reader launches GTToolsSharp
  with `[gt5] key_dir` as its working directory; users are responsible for
  confirming they are authorized to use the tool and their key material.

## Legal review and release gate

Before a public release, maintainers record the legal review outcome and
conditions (including any accepted residual risks) for the public scope,
`public-vfs` provenance/constants, documentation/README wording, trademarks,
and release notes. If the review or release decision changes scope or wording,
update the tree and re-run scans/parity checks before release. Do not imply
that publishing is legal advice or that a disclaimer eliminates
anti-circumvention/trademark/licensing risks.
