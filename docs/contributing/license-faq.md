# License FAQ

`Status: v0.1.0 · Not legal advice`

## What license applies to this repository?

**GPL-2.0-only**, with copyright `Copyright (C) 2026 DarkLink
(https://github.com/DarkLink/)`. The full text is in
[LICENSE](../../LICENSE). "Only" means version 2, not "or later".

## How does GPL apply to generated outputs (IR, models, textures, PVFS, overlays, text)?

Running this software does not by itself place its output under the GPL. An
output that constitutes a work based on the program may be covered by the GPL.
This project grants no rights to third-party game content. Do not redistribute
third-party material without authorization or another applicable legal basis.
Do not submit game-derived files to this repository. You are responsible for
the rights to your inputs, tools, and outputs.

## Can I use the code for a commercial project?

GPL-2.0-only does not prohibit commercial use; it governs copying,
modification, and distribution of the source and derivative works. Running this
software does not by itself place its output under the GPL; an output that
constitutes a work based on the program may be covered by the GPL. This project
grants no rights to third-party game content. Do not redistribute third-party
material without authorization or another applicable legal basis. Review the
GPL obligations and any third-party rights with counsel for your distribution
model. No warranty is provided.

## How do contributions work?

Contributions are accepted under DCO 1.1 with an inbound=outbound license
(GPL-2.0-only): sign off each commit with `Signed-off-by:`. There is no CLA in
v0.1.0; a CLA/CTA would only be introduced if relicensing were needed. See
[CONTRIBUTING](../../CONTRIBUTING.md).

## Are external tools included?

No. GTToolsSharp/.NET, vgmstream, system fonts, `key.json`, game inputs, and
reference packs are user-supplied. Upstream licenses are noted in
[THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md); no third-party binaries or
assets are redistributed here.

## What about RyGT, GT5-Recomp, GTToolsSharp, and other references?

They are interoperation/reference projects, not bundled dependencies. No source
code from RyGT, GT5-Recomp/ps3recomp, PDTools/GTSpecDB, or GTToolsSharp is
copied into this repository. The old predecessor encrypted VFS layer was
adapted from third-party code for which no explicit license was found and is
intentionally excluded; the
public VFS layer is the separately documented plaintext `public-vfs` candidate.
See [PROVENANCE](../../PROVENANCE.md).

## Why is `public-vfs` under GPL-2.0-only if the candidate had no license?

The reviewed candidate is released with the repository under GPL-2.0-only with
the standard copyright/SPDX headers. Its origin, self-disclosed limitations,
and the legal review requirement are recorded in PROVENANCE.

## What about game assets, keys, and anti-circumvention?

This repository contains no game assets or keys and implements no key
extraction, encryption/decryption, encrypted volume/index writing, RT05
editing, or live deployment. The public GT7/PVFS path uses plaintext `PVFS`
inputs; GT5 import is a separate external-tool boundary that invokes
user-supplied `GTToolsSharp` with `[gt5] key_dir` as its working directory so
the tool can read the user's `key.json` (see [GT5 reference](../reference/gt5.md)).
Legal review and release decisions are recorded by the maintainers; do not ask
maintainers for keys, game data, or bypass methods.

## Is this affiliated with or endorsed by the game publishers?

No. Gran Turismo is a trademark of Sony Interactive Entertainment Inc.;
Polyphony Digital is a trademark of its owner; vehicle/manufacturer names
belong to their owners. This is an unofficial interoperability/research
project.

## Third-party package licenses?

Direct public runtime packages are numpy (BSD-3-Clause; the 2.5.5 metadata
also lists `0BSD`, `MIT`, `Zlib`, and `CC0-1.0` component terms), Pillow
(MIT-CMU), pyzstd (BSD-3-Clause), crcmod (MIT), and texture2ddecoder (MIT;
embedded codec credits also include public-domain and Zlib components). On
Python 3.12, pyzstd also installs the transitive runtime packages
`backports.zstd` (PSF-2.0; bundled zstd under BSD-3-Clause) and
`typing_extensions` (PSF-2.0). See [LICENSES/README](../../LICENSES/README.md)
and [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES.md) for links/notices;
consult installed package metadata for authoritative texts.
