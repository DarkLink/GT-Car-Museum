# GT Car Museum

`gt-car-museum` is a source-only, GPL-2.0-only toolkit for working with
Gran Turismo 5 vehicle data from user-supplied copies you are authorized to
use, converting it into a plaintext intermediate representation (IR), and
compiling target payloads. Experimental GT6 frontend, IR, and shared target
helpers are also present (see [docs/reference/gt6.md](docs/reference/gt6.md));
end-to-end GT6 integration and in-game verification are not claimed. This
repository contains the **public layer**:
format readers/writers, the content pipeline, a plaintext `PVFS` archive format,
configuration, generic reference pack loading, tests, and documentation.
"Plaintext" describes the public formats, outputs, and GT7/public-`PVFS` paths;
GT5 archive import is a separate external-tool boundary described below.

The experimental [GT4 frontend](docs/reference/gt4.md) exports source
archives, static assemblies and an experimental four-wheel/single-front
target-import pilot (wheels, CAR5 info, ENGN audio and translated rows),
including the 1886 Daimler and Benz carriages. Target IR enters the shared
loader, registry, `compile_gt7` expansion, preview merge and admission path;
in-game verification is not yet part of the baseline.

> Status: v0.1.0 public-layer migration. License: GPL-2.0-only. Copyright
> (C) 2026 DarkLink (https://github.com/DarkLink/).

## Public boundary and legal notice

This project is unofficial and is **not affiliated with, sponsored by, or
endorsed by** Sony Interactive Entertainment, Polyphony Digital, RyGT,
GT5-Recomp, ps3recomp, GTToolsSharp, or any vehicle manufacturer. Gran Turismo
is a trademark of Sony Interactive Entertainment Inc.

**Included in this repository**

- GT5 source helpers that delegate PDIPFS/GT.VOL listing and unpacking to
  user-supplied external tools, GT7 plaintext format parsers/writers, the
  independent plaintext `PVFS` container, model / texture / thumbnail / audio
  conversion, IR export, registry tooling, a command-line interface, and
  synthetic tests.
- Generic pack schema/example and documentation. The public tree is not intended
  to carry vehicle-specific narrative text (descriptions, dialogue, history
  pages) or dedicated reference-data tables (dealer-slot tables, baseline
  values, test expectations). Documented exceptions are listed below.

**Not included and not supported by the public tree**

- No game assets, keys, in-repository key-location code, encryption/decryption
  implementation, encrypted GT7 index/volume writing, RT05 key editing, save
  editing, or live game deployment. GT5 archive listing/unpacking is delegated
  to the user-supplied external `GTToolsSharp` process (launched with
  `[gt5] key_dir` as its working directory); public Python code does not parse
  keys or implement archive decryption.
- No `local-plan/`, `workspace/`, `packs/`, `private/`, old repository history,
  screenshots, game dumps, tools, `key.json`, or generated outputs.
- Public `PVFS` archives are a new plaintext container. They are **not** the
  retail game's encrypted VFS and cannot be mounted by the game. The public
  tree cannot directly produce a game-loadable encrypted overlay.
- **GT5 import is not a plaintext-only path.** The public GT5 frontend
  (`modkit/frontends/gt5/vol_reader.py`) reads your configured GT5 PDIPFS
  directory and read-only `GT.VOL`, and delegates archive listing/unpacking to
  the user-supplied external `GTToolsSharp` process. The reader launches
  `GTToolsSharp` with its working directory set to your configured
  `[gt5] key_dir`, where the external tool expects your `key.json`; public
  Python code does not parse, copy, or bundle keys or implement archive
  decryption. You must supply the tool, .NET runtime, keys, and GT5 inputs
  yourself.
- **Intended use.** GT5 import is provided for personal research and
  compatibility with copies you own or are authorized to use. Nothing in this
  repository grants rights to game data, keys, or third-party tools, and
  nothing here represents that any particular use, tool, or key is permitted
  in your circumstances; you are responsible for confirming compliance with the
  rules that apply to you. Other external tools (`vgmstream`, system fonts) and
  local non-public reference packs are also user-supplied.
- Outputs can contain third-party/game-derived content. Running this software
  does not by itself place its output under the GPL; an output that constitutes
  a work based on the program may be covered by the GPL. This project grants no
  rights to third-party game content. Do not redistribute third-party material
  without authorization or another applicable legal basis. Do not submit
  game-derived files to this repository.

**Known exceptions (not covered by the exclusions above)**

- [docs/known-issues.md](docs/known-issues.md) and its Chinese mirror retain six
  vehicle names/pack labels, brand names, and a historical feature matrix
  (tier/cockpit, color counts, known defects) as documented evidence.
- Public source retains a small number of historical vehicle/brand identifiers,
  body-map/template/geometry branches, and fixed reference constants needed for
  v0.1 byte parity; see [PROVENANCE.md](PROVENANCE.md) and
  `scripts/hygiene_allowlist.toml`.

See [PROVENANCE.md](PROVENANCE.md) for provenance, the `public-vfs` candidate's
self-disclosed limitations, and the v0.1 historical exceptions, and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party references.
The statements above describe the technical boundary only; they are not a
legal opinion or a representation that any use, tool, or key is authorized.
Legal review is a release gate; this file is not legal advice.

## Supported environment (verified baseline)

- Windows 10/11 x64, Python 3.12.10.
- Public Python packages: `numpy 2.5.5`, `Pillow 13.0.0`, `pyzstd 0.20.1`,
  `texture2ddecoder 1.0.6`, `crcmod 1.7` (minimum ranges are in
  `requirements.txt`). On Python 3.12, `pyzstd` also installs the transitive
  runtime packages `backports.zstd` (`1.9.0` in the verified baseline) and
  `typing_extensions` (`4.16.0`); see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- GT5 side: user-supplied external `GTToolsSharp` + .NET 10, a configured
  `[gt5] key_dir` containing `key.json` (used as GTToolsSharp's working
  directory), GT5-PC (GT5-Recomp) layout with `PDIPFS_before_mod`/
  `mod_installed.txt`, and a read-only `GT.VOL`. See the boundary notice above.
- GT7 side: a **user-prepared plaintext `PVFS` archive** configured as
  `gt7.plaintext_archive`; original GT7 file hashes are used only for
  runtime-pack binding. GT7 v1.71 `CUSA24769` is the format/version baseline.
- Audio: external `vgmstream-cli`. Thumbnail rendering: system
  `arialbd.ttf` (not distributed).
- Windows is the supported integration platform. Other platforms may run
  synthetic unit tests but are untested for the pipeline. `pycryptodome` is
  not required by the public tree or its dependencies.

See [docs/getting-started/supported-versions.md](docs/getting-started/supported-versions.md)
for the full matrix and update/mismatch policy.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m modkit doctor
.\.venv\Scripts\python.exe -m modkit test unit
.\.venv\Scripts\python.exe scripts\check_repo_hygiene.py --all
```

Copy `config.example.toml` to `config.local.toml` (git-ignored) and fill in local
placeholders, or use `python -m modkit config init`. Environment variables use
the `GTCM_` prefix; precedence is CLI > environment > TOML > derived defaults.

## First steps

The public layer never fetches game data or keys; it uses only configured local
inputs. GT5 import additionally launches user-supplied external GTToolsSharp
with `[gt5] key_dir` as its working directory (see the boundary notice above).
A local workflow is:

```powershell
# Inspect the configured environment and missing inputs.
python -m modkit doctor

# Build a runtime layout archive from a user-prepared plaintext PVFS input.
python -m modkit runtime build --out <workspace>/data/runtime-v1.zip

# Extract the minimal catalog and build the registry from local GT5 state.
python -m modkit catalog build --out <workspace>/data/cars/catalog.json
python -m modkit registry build --out <workspace>/data/modkit/registry

# Export GT5 IR for personal research (GT5 inputs, external GTToolsSharp + key_dir, cache, local pack).
python -m modkit ir export --gen gt5 --cars <label> --ir-root <workspace>/data/modkit/ir --reference-pack <pack-dir>

# Compile one vehicle to loose payloads, or a batch to a plaintext PVFS preview.
python -m modkit single <ir-dir> --runtime-pack <runtime-zip> --out <out-dir>
python -m modkit batch --cars <label>@1 --runtime-pack <runtime-zip> --reference-pack <pack-dir> --plaintext-archive <pvfs> --pack --audio --out <out-dir>
```

`<pack-dir>` is a user-supplied, non-public reference pack; the public
repository ships only an empty/synthetic example. Without a pack, pack-driven
commands fail with an explicit message and pack-dependent integration tests
skip. See [docs/getting-started/quickstart.md](docs/getting-started/quickstart.md).

## Tests and checks

```powershell
python -m modkit test unit         # synthetic only; no game data/network/pack
python -m modkit test integration  # local opt-in; explicit skips when inputs/pack absent
python -m compileall -q modkit scripts
python scripts/check_repo_hygiene.py --all
python scripts/check_repo_hygiene.py --history
```

The repository guard scans Git index/HEAD/history for forbidden paths,
binaries, local paths, secrets, old encrypted VFS/RT05 identifiers, long hex
constants, and vehicle narrative text; allowlist entries carry reason, reviewer,
and date.

## Documentation

Start at [docs/README.md](docs/README.md). Key entry points:

- [Architecture overview](docs/architecture/overview.md) and [Vehicle IR](docs/architecture/vehicle-ir.md)
- [Installation](docs/getting-started/installation.md), [Configuration](docs/getting-started/configuration.md), [Supported versions](docs/getting-started/supported-versions.md), [Quickstart](docs/getting-started/quickstart.md)
- [Importing and batch](docs/guides/importing-and-batch.md), [Developing](docs/guides/developing.md), [Testing and parity](docs/guides/testing-and-parity.md), [Source-generation parity](docs/guides/source-generation-parity.md), [Adding a source game](docs/guides/adding-a-source-game.md)
- [GT7 reference](docs/reference/gt7.md), [GT5 reference](docs/reference/gt5.md), [GT6 reference](docs/reference/gt6.md), [GT4 reference](docs/reference/gt4.md)
- [Runbook](docs/operations/runbook.md), [Deploy and rollback](docs/operations/deploy-and-rollback.md), [Troubleshooting](docs/operations/troubleshooting.md)
- [Asset and legal policy](docs/contributing/asset-and-legal-policy.md), [Evidence and claims](docs/contributing/evidence-and-claims.md), [License FAQ](docs/contributing/license-faq.md)
- [Known issues](docs/known-issues.md), [Roadmap](docs/roadmap.md), [Glossary](docs/glossary.md)

中文入口：[README.zh-CN.md](README.zh-CN.md) · [安装/快速开始](docs/zh-CN/getting-started/installation.md) · [资产与法律政策](docs/zh-CN/contributing/asset-and-legal-policy.md) · [已知问题](docs/zh-CN/known-issues.md)。

## Contributing, security, and license

- Contributions: [CONTRIBUTING.md](CONTRIBUTING.md) (GPL-2.0-only, DCO 1.1,
  inbound=outbound). Never commit game assets, keys, saves, reference packs,
  private companions, or generated outputs.
- AI-assisted maintenance: see [AGENTS.md](AGENTS.md) and
  [PROVENANCE.md](PROVENANCE.md).
- Security reports: [SECURITY.md](SECURITY.md) (private reporting; do not post
  keys, dumps, or saves).
- License: [LICENSE](LICENSE) (GPL-2.0-only). Third-party notices:
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
