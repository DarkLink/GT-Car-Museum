# gt-car-museum v0.1.0 release notes

`Status: v0.1.0 release notes · Applies to: public source tree`

## Summary

`gt-car-museum` v0.1.0 is a source-only, GPL-2.0-only GT5-to-GT7 vehicle
conversion toolkit. The public tree contains format readers/writers, IR and
registry tooling, model/texture/audio helpers, an independent plaintext `PVFS`
archive format, generic reference-pack loading, configuration and CLI,
synthetic tests, repository hygiene checks, and documentation.

## Scope and limitations

- **GT7 target/VFS side is plaintext**: `PVFS` is a new plaintext container
  (`gt.pvfs` + sibling `.raw` volumes), not the retail game's encrypted VFS and
  not mountable in game. Users prepare plaintext GT7 inputs outside this
  project.
- **Retained GT5 import path (not plaintext-only)**: `modkit ir export --gen gt5`
  and GT5 archive helpers require user-owned GT5 inputs and user-supplied
  external `GTToolsSharp` (.NET 10) plus a user-provided key directory
  containing `key.json`. The public code delegates archive listing/unpacking
  (`listfiles`/`unpack`) on PDIPFS/GT.VOL to that external tool. No keys, tools,
  binaries, or extraction instructions are included. This path is intended for
  personal research and interoperability on user-owned or authorized inputs;
  this description states intended use and does not modify or add terms to the
  GPL-2.0-only license for the source. It is not a legal clearance or a claim
  that personal research is authorized in every jurisdiction; users are
  responsible for confirming that their inputs, tools, and use comply with
  applicable law and game terms.
- **No bundled assets, keys, or live writes**: the public tree contains no game
  assets, keys, reference packs, fonts, external tools, or generated outputs.
  Public Python code contains no built-in key-location/extraction,
  encryption/decryption, encrypted GT7 index/volume writing, RT05 editing, save
  editing, or live game deployment. Legacy encrypted VFS/RT05/deployment
  implementations are excluded.
- **Reference data and names**: long-form vehicle narrative text and dedicated
  reference tables were moved to a user-supplied local reference pack; public
  tests use synthetic fixtures. Six vehicle names/labels, documented historical
  identifiers and geometry-route names, and a few fixed values remain in public
  documentation/source for v0.1 parity (see [PROVENANCE](../../PROVENANCE.md),
  [known issues](../known-issues.md), and the hygiene allowlist). The project is
  unofficial and unaffiliated with publishers, developers, or vehicle
  manufacturers; names are used only as references.
- **Environment**: verified on Windows 11 x64 with Python 3.12.10; Windows 10
  x64 shares the code paths but was not separately re-verified. GT5-PC
  (GT5-Recomp; GT5 Asia `BCAS20108`; Master Mod 2.0.1) and GT7 v1.71 `CUSA24769`
  plaintext inputs are the documented baselines; other versions and platforms
  are untested. External GTToolsSharp/.NET 10, vgmstream, and system fonts are
  user-supplied.
- **Outputs and GPL**: running this software does not by itself place its output
  under the GPL. An output that constitutes a work based on the program may be
  covered by the GPL. This project grants no rights to third-party game content.
  Do not redistribute third-party material without authorization or another
  applicable legal basis. Do not submit game-derived files to this repository.

## Verification summary (public layer only)

The v0.1.0 verification is offline/read-only. It does not claim in-game
verification, a fresh original-game import, a full rebuild, or any live
game/save write.

- **Synthetic tests**: 115 unit tests pass, including 19 tests for the plaintext
  `PVFS` format. These require no game data, network, tools, or reference pack.
- **Local public-layer checks**: 16 integration tests passed in the configured
  local environment with user-supplied inputs; optional tests skip with explicit
  reasons when inputs/packs are absent. Offline readback covered 97 output
  resources (existing local plaintext outputs, not a fresh import from original
  game media), including generated payloads, plaintext `PVFS` previews, shop
  JSON, catalog/localization outputs, and public registry/IR outputs.
- **Clean-clone setup**: a clean clone installed offline, `doctor` reported no
  hard errors, the documented `runtime build`, `catalog build`, and `single`
  commands were exercised with user-supplied inputs, and the sdist audit passed.
- **Not performed**: no original-game import, full rebuild, in-game acceptance
  test, or live game installation/save write was performed for release
  verification.

## Known issues

See [known issues](../known-issues.md) for public-layer limitations and the
historical six-car evidence matrix. Historical observations come from
predecessor snapshots, not one final build; known lighting and template-cockpit
limitations remain, and visual states were not exhaustively re-tested. Offline
readback is not in-game verification.

## License, notices, and reporting

GPL-2.0-only; Copyright (C) 2026 DarkLink (https://github.com/DarkLink/). See
[LICENSE](../../LICENSE), [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md),
[LICENSES/README](../../LICENSES/README.md), and
[PROVENANCE](../../PROVENANCE.md) for license and provenance details, including
the `public-vfs` self-disclosure. These release notes are not legal advice or a
legal sign-off. Report security or rights-holder concerns through
[SECURITY](../../SECURITY.md).
