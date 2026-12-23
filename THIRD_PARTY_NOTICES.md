# Third-party notices

This repository contains no third-party executable binaries, game assets, or
extracted game data. The notices below cover Python dependencies, external
tools, and interoperability references. For Python packages, license
identifiers and copyright lines are quoted from the installed package metadata
and license files for the versions verified in the v0.1.0 baseline. Minimum
version ranges in `requirements.txt` and `pyproject.toml` may resolve to newer
versions; installed package metadata, license files, and the upstream projects
remain authoritative.

## GT4 interoperability

The experimental frontend uses external [GT4FS](https://github.com/Razer2015/GT4FS)
and [GTSpecDB.Sqlite](https://github.com/Nenkai/GTSpecDB) outputs. It can
invoke a user-supplied [GTPS2ModelTool](https://github.com/Nenkai/GTPS2ModelTool)
for texture extraction. [Nenkai's format templates](https://github.com/Nenkai/GT-File-Specifications-Documentation)
and [Modding Hub](https://nenkai.github.io/gt-modding-hub/ps2/models/) informed
the independent Python readers. No third-party tools or templates are bundled.
See the [GT4 reference](docs/reference/gt4.md) for versions and scope.

## Runtime Python dependencies

Direct dependencies declared in `pyproject.toml` / `requirements.txt`:

| Package | Version verified | License (as declared) | Copyright / notice | Upstream reference |
| --- | --- | --- | --- | --- |
| NumPy | 2.5.5 | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` (`License-Expression`) | Copyright (c) 2005-2025, NumPy Developers. All rights reserved. | https://numpy.org/doc/stable/license.html |
| Pillow | 13.0.0 | MIT-CMU (`License-Expression`) | PIL: Copyright © 1997-2011 by Secret Labs AB; Copyright © 1995-2011 by Fredrik Lundh and contributors. Pillow: Copyright © 2010 by Jeffrey 'Alex' Clark and contributors. | https://python-pillow.org/ · https://pypi.org/project/pillow/ |
| pyzstd | 0.20.1 | BSD-3-Clause (`License-Expression`) | Copyright (c) 2020-present, Ma Lin and contributors. All rights reserved. | https://pypi.org/project/pyzstd/0.20.1/ · https://github.com/Rogdham/pyzstd |
| crcmod | 1.7 | MIT | Copyright (c) 2010 Raymond L. Buvel; Copyright (c) 2010 Craig McQueen. | https://pypi.org/project/crcmod/1.7/ |
| texture2ddecoder | 1.0.6 | MIT (package `LICENSE`) | Copyright (c) 2020 K0lb3. | https://pypi.org/project/texture2ddecoder/ · https://github.com/K0lb3/texture2ddecoder |

### Transitive runtime dependencies (Python 3.12)

The supported Python baseline is 3.12. `pyzstd` 0.20.1 declares the following
dependencies in its metadata; they are installed automatically and are not
listed directly in this project's `requirements.txt`.

| Package | Version verified | Required by | License (as declared) | Copyright / notice | Upstream reference |
| --- | --- | --- | --- | --- | --- |
| backports.zstd | 1.9.0 | pyzstd (`backports-zstd>=1.0.0; python_version < '3.14'`) | PSF-2.0 (`License-Expression`); bundled zstd under BSD-3-Clause | `LICENSE.txt`: Python Software Foundation License Version 2 (PSF notice: Copyright (c) 2001 Python Software Foundation; All Rights Reserved). `LICENSE_zstd.txt`: Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved. | https://github.com/rogdham/backports.zstd · https://pypi.org/project/backports.zstd/ |
| typing_extensions | 4.16.0 | pyzstd (`typing-extensions>=4.13.2; python_version < '3.13'`) | PSF-2.0 (`License-Expression`) | `LICENSE`: Python Software Foundation License Version 2 (PSF notice: Copyright (c) 2001, ..., 2023 Python Software Foundation; All Rights Reserved). Metadata authors: Guido van Rossum, Jukka Lehtosalo, Łukasz Langa, Michael Lee. | https://github.com/python/typing_extensions · https://pypi.org/project/typing-extensions/ |

### Component and scope notes

- **NumPy 2.5.5** metadata lists 17 `License-File` entries: the main
  BSD-3-Clause `LICENSE.txt` plus 16 component license files. The component
  files add other terms (for example Apache-2.0/BSD-3-Clause dual licensing for
  Highway and NCSA/BSD-3-Clause for the random module, alongside MIT, Zlib,
  0BSD, and CC0-1.0 components). `LICENSE.txt` also records bundled OpenBLAS
  (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI), and GCC runtime library
  (`GPL-3.0-or-later WITH GCC-exception-3.1`) notices for the binary
  distribution. Consult the installed files for the exact component scope.
- **Pillow 13.0.0** is declared as MIT-CMU. Its `LICENSE` carries separate PIL
  and Pillow copyright notices and also includes terms for third-party
  libraries bundled in the wheel (Brotli, FreeType, HarfBuzz, Little CMS,
  libavif, libjpeg-turbo, libpng, libwebp, OpenJPEG, libtiff, XZ, and zlib-ng).
  The wheel SBOM lists additional components, some marked optional. This
  repository does not redistribute the wheel.
- **pyzstd 0.20.1** is the Python package by Ma Lin and contributors
  (author-email: Ma Lin, Rogdham; maintainer: Rogdham). Its installed wheel
  contains Python modules and relies on `backports.zstd` on Python < 3.14
  (standard-library `compression.zstd` on 3.14+). The BSD-3-Clause attribution
  above is for the pyzstd package itself; zstd library attribution is under
  `backports.zstd`.
- **texture2ddecoder 1.0.6** metadata also credits embedded codec components
  derived from Perfare/AssetStudio (ATC, BCn; MIT), Ishotihadus/mikunyan (ASTC,
  ETC, PVRTC; MIT), Maratyszcza/FP16 (f16; MIT), BinomialLLC/crunch (Crunch;
  public domain), and Unity-Technologies/crunch (Crunch/Unity; Zlib).
- **backports.zstd** ships a compiled extension that includes BSD-3-Clause zstd
  code (`LICENSE_zstd.txt`); the Python backport is PSF-2.0 (`LICENSE.txt`).
  **typing_extensions**: its `LICENSE` is the PSF License Version 2.

These packages are installed by users from their normal distribution channels
and are not vendored here. See [LICENSES/README.md](LICENSES/README.md) for a
compact reference table. Refer to the installed package metadata and upstream
repositories for the authoritative license texts.

## External tools (not distributed)

Upstream license details below were checked for the v0.1.0 review (2026-12-21)
against upstream project pages and/or the copies used in the verified baseline.
They do not establish that every version, bundled DLL, plugin, or third-party
component in a user's copy carries the same license. Review the license files
shipped with any copy you obtain. No tool binaries or game data are
redistributed here. If this project later distributes an installer, container,
or wheels bundling third-party components, re-audit the actual distributed
contents.

- **GTToolsSharp** — external .NET tool invoked as a user-supplied subprocess
  (`listfiles`/`unpack`) on user-supplied GT5 PDIPFS/GT.VOL inputs. Upstream
  project: [Nenkai/GTToolsSharp](https://github.com/Nenkai/GTToolsSharp) (MIT,
  Copyright (c) 2020 Nenkai, per the upstream LICENSE). No binaries or source
  are included here. User-obtained drops may omit the upstream LICENSE and may
  bundle other libraries under their own licenses.
- **vgmstream-cli** — external user-supplied audio decoder invoked as a
  subprocess. Upstream [vgmstream](https://github.com/vgmstream/vgmstream) uses
  ISC-style terms in its [COPYING](https://github.com/vgmstream/vgmstream/blob/master/COPYING)
  (Copyright (c) 2008-2025 Adam Gashlin, Fastelbja, Ronny Elfert, bnnm,
  Christopher Snowhill, NicknineTheEagle, bxaimc, Thealexbarney, CyberBotX,
  EdnessP, et al., with portion notices). Windows packages may bundle FFmpeg
  and other libraries under other licenses. No binaries are included here.
- **.NET 10 runtime** — required to run the user-supplied GTToolsSharp build used
  in the verified baseline (baseline runtime: .NET 10.0.15); installed by the
  user and not distributed here. The .NET 10.0.15 runtime verified in the
  baseline ships Microsoft's "Microsoft .NET Library" license terms
  (`LICENSE.txt`) and a `ThirdPartyNotices.txt`; consult the files shipped with
  your runtime for the terms that apply.

## Interoperability references (no code copied)

- **RyGT** ([RyGT-Team/RyGT](https://github.com/RyGT-Team/RyGT), GPL-2.0-only) —
  directory layout, overlay paths, shop catalog JSON shape, and save backup
  conventions are interoperability targets. This project is GPL-2.0-only and
  contains no RyGT source code or bundled assets. RyGT distributions may bundle
  other components under different licenses, and related offline patches are
  separate third-party projects. RyGT and related offline patches are not
  endorsed by or affiliated with this project.
- **GT5-Recomp** ([MormonFTP-hub/gt5-recomp](https://github.com/MormonFTP-hub/gt5-recomp),
  MIT, Copyright (c) 2026 MormonFTP-hub) and **ps3recomp**
  ([sp00nznet/ps3recomp](https://github.com/sp00nznet/ps3recomp), MIT, Copyright
  (c) 2026 Ned Heller / sp00nznet) — installed GT5-PC data-layout reference
  only. No source code is copied. GT5-PC distributions may bundle other
  components under separate licenses; review the license files shipped with
  your copy.
- **PDTools / GTSpecDB** ([Nenkai/PDTools](https://github.com/Nenkai/PDTools),
  [Nenkai/GTSpecDB](https://github.com/Nenkai/GTSpecDB), MIT) and the public GT7
  community format research — referenced for format facts and naming
  conventions; user-supplied GTToolsSharp drops may include PDTools libraries.
  No code is copied.
- **flatz/gt7tool** ([flatz/gt7tool](https://github.com/flatz/gt7tool)) — the old
  pipeline contained code closely adapted from this project; no explicit
  license was found in its upstream repository. None of that code is present in
  this repository or its history. The public VFS layer is the independently
  specified plaintext PVFS candidate documented in `PROVENANCE.md`.

## Game names and trademarks

Gran Turismo is a trademark of Sony Interactive Entertainment Inc. Polyphony
Digital is a trademark of its respective owner. All vehicle and manufacturer
names are the property of their respective owners. This project is unofficial
and is not affiliated with, sponsored by, or endorsed by any game publisher,
developer, or vehicle manufacturer.
