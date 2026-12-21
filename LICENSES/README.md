# Third-party license texts

This project as a whole is distributed under **GPL-2.0-only**; the complete
license text is in the repository-root [LICENSE](../LICENSE).

This directory records the license notices of third-party components that the
public source code talks to or depends on at build/run time. No third-party
binaries, game assets, or externally downloaded tools are redistributed here.
The versions and license expressions below reflect the packages installed for
the v0.1.0 baseline; minimum version ranges in `requirements.txt` and
`pyproject.toml` may resolve to newer versions, and installed package metadata
and license files are authoritative.

| Component | Relationship | License | License text / notice |
| --- | --- | --- | --- |
| NumPy (2.5.5) | runtime dependency | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` (declared); BSD-3-Clause main license plus bundled component terms | [numpy.org license](https://numpy.org/doc/stable/license.html) · see `THIRD_PARTY_NOTICES.md` for component scope |
| Pillow (13.0.0) | runtime dependency | MIT-CMU (declared); wheel `LICENSE` also lists bundled third-party components | [python-pillow.org](https://python-pillow.org/) · [PyPI](https://pypi.org/project/pillow/) |
| pyzstd (0.20.1) | runtime dependency | BSD-3-Clause | [PyPI pyzstd 0.20.1](https://pypi.org/project/pyzstd/0.20.1/) · [source](https://github.com/Rogdham/pyzstd) |
| crcmod (1.7) | runtime dependency | MIT | [PyPI crcmod 1.7](https://pypi.org/project/crcmod/1.7/) |
| texture2ddecoder (1.0.6) | runtime dependency | MIT; embedded codec credits also include public-domain and Zlib components | [PyPI](https://pypi.org/project/texture2ddecoder/) · [upstream LICENSE](https://raw.githubusercontent.com/K0lb3/texture2ddecoder/master/LICENSE) |
| backports.zstd (1.9.0) | transitive runtime dependency of pyzstd on Python < 3.14 | PSF-2.0; bundled zstd under BSD-3-Clause | [source](https://github.com/rogdham/backports.zstd) · [PyPI](https://pypi.org/project/backports.zstd/) |
| typing_extensions (4.16.0) | transitive runtime dependency of pyzstd on Python < 3.13 | PSF-2.0 | [source](https://github.com/python/typing_extensions) · [PyPI](https://pypi.org/project/typing-extensions/) |
| GTToolsSharp | external user-supplied tool, invoked as a subprocess (`listfiles`/`unpack`) | MIT (upstream Nenkai/GTToolsSharp, Copyright (c) 2020 Nenkai); user drops may omit the upstream LICENSE and bundle other libraries | [Nenkai/GTToolsSharp](https://github.com/Nenkai/GTToolsSharp) · see `THIRD_PARTY_NOTICES.md` |
| vgmstream-cli | external user-supplied audio decoder, invoked as a subprocess | ISC-style; Windows packages bundle components under other licenses | [vgmstream COPYING](https://github.com/vgmstream/vgmstream/blob/master/COPYING) · see `THIRD_PARTY_NOTICES.md` |
| .NET 10 runtime | external runtime required by user-supplied GTToolsSharp; not distributed | Microsoft .NET Library terms shipped with the installed runtime (`LICENSE.txt`) plus `ThirdPartyNotices.txt` | see `THIRD_PARTY_NOTICES.md` |
| RyGT | runtime/interoperability target, no source copied | GPL-2.0-only | [RyGT-Team/RyGT](https://github.com/RyGT-Team/RyGT) |
| GT5-Recomp / ps3recomp | data-layout interoperability reference, no source copied | MIT (GT5-Recomp Copyright (c) 2026 MormonFTP-hub; ps3recomp Copyright (c) 2026 Ned Heller / sp00nznet) | [gt5-recomp](https://github.com/MormonFTP-hub/gt5-recomp) · [ps3recomp](https://github.com/sp00nznet/ps3recomp) |
| PDTools / GTSpecDB | interoperability/format reference, no source copied | MIT | [Nenkai/PDTools](https://github.com/Nenkai/PDTools) · [Nenkai/GTSpecDB](https://github.com/Nenkai/GTSpecDB) |
| flatz/gt7tool | historical reference; no code in this repository | no explicit license found on upstream page | [flatz/gt7tool](https://github.com/flatz/gt7tool) |

Python wheels installed from PyPI may bundle compiled third-party libraries
(for example, OpenBLAS in NumPy and FreeType, libjpeg-turbo, or zlib-ng in
Pillow); those components are part of the installed wheels, not this
repository, and are described in the installed package metadata and license
files.

Full license texts are not copied into this repository for dependencies that
are not redistributed. Refer to the upstream projects and the Python package
metadata for authoritative texts. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
for the full notices and provenance.
