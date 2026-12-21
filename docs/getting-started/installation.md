# Installation and first-use setup

`Status: v0.1.0 · Applies to: Windows 10/11 x64, Python 3.12.10`

## 1. Install the Python package

```powershell
git clone <your-fork-or-checkout> gt-car-museum
cd gt-car-museum
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m modkit doctor
```

`requirements-dev.txt` includes the runtime requirements plus optional ruff.
The package installs the import package `modkit` and the `modkit` console
script. No wheel or sdist containing game data is published; source checkout
is the supported distribution.

For editable installs without `pip` in a pre-created venv (for example
uv-created environments), use `uv pip install -e .` or install the runtime
requirements from `requirements.txt`.

## 2. Install the pre-commit guard

```powershell
.\.venv\Scripts\python.exe scripts\install_hook.py
.\.venv\Scripts\python.exe scripts\check_repo_hygiene.py --all
```

The hook sets `core.hooksPath=.githooks`. Never bypass it with `git add -A`;
stage reviewed files explicitly.

## 3. Prepare local inputs (not part of this repository)

You must supply your own inputs that you are authorized to use. This project
does not provide game assets, keys, dumps, or external tools. GT5 import
additionally uses a user-supplied external GTToolsSharp and a user-configured
key directory; see the boundary note below.

| Input | Required for | How to point to it |
| --- | --- | --- |
| Python environment | all commands | `.venv` / virtualenv |
| Local workspace | generated state, packs, logs | `[workspace] root` (default `<repo>/workspace`) |
| Plaintext GT7 `PVFS` archive + sibling `.raw` volumes | runtime build, catalog build, batch/single/six target inputs | `[gt7] plaintext_archive` / `--plaintext-archive` |
| Original GT7 index/executable hashes | runtime-pack binding only | `[gt7] index`, `[gt7] eboot` (hashed, never decrypted) |
| GT5 PDIPFS directory + read-only `GT.VOL` | GT5 import/registry/IR | `[gt5] pdipfs_dir`, `[gt5] vol_path` |
| `key.json` directory + external GTToolsSharp/.NET 10 | GT5 archive list/unpack when not cached; GTToolsSharp runs with `[gt5] key_dir` as cwd | `[gt5] key_dir`, `[tools] gttools` |
| GT5 cache | reuse/avoid repeated GTToolsSharp work | `[gt5] cache_dir` |
| `vgmstream-cli` | GT5 startup/audio conversion | `[tools] vgmstream` |
| `arialbd.ttf` | thumbnail rendering | system font (no config key; fallback default font if absent) |
| Local reference pack | pack-driven text/reference data and six-car outputs | `[packs] dir` / `--reference-pack` |
| RyGT plaintext shop JSON + `.bak` | shop catalog output | `[rygt] root` or `[rygt] shop_catalog` |
| Runtime layout archive | compilation | `[runtime] pack` or `--runtime-pack` |

`GTToolsSharp` must be able to run under .NET 10. A complete drop or a DLL
invoked with `dotnet` and `DOTNET_ROLL_FORWARD=Major` is accepted when
`[tools] gttools` points to the `.dll` path. The public GT5 reader launches
`GTToolsSharp` with `[gt5] key_dir` as its working directory, so point `key_dir`
at a dedicated writable key/scratch directory (the tool may create `log.txt`
there and reads the user's `key.json` from that directory). This GT5 import path
is not plaintext-only: public Python code does not parse, copy, or bundle keys
or implement archive decryption; the external tool performs archive listing and
unpacking. It is intended for personal research and interoperability with GT5
copies you own or are authorized to use; you are responsible for confirming
that your inputs, tools, and keys are permitted in your circumstances. Legal
review of the public scope remains a release gate.

## 4. Initialize configuration

```powershell
python -m modkit config init
# edit config.local.toml (git-ignored)
python -m modkit config show
python -m modkit doctor
```

`config.local.toml` is ignored by Git. `config.example.toml` contains only
placeholders. See [configuration](configuration.md) for every key and
environment variable.

## 5. Install troubleshooting / doctor error catalogue

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `ModuleNotFoundError: modkit` | package not installed / wrong interpreter | activate venv or `pip install -e .` |
| `gt7.plaintext_archive is not configured` | missing plaintext input config | set `[gt7] plaintext_archive` or pass `--plaintext-archive` |
| `plaintext archive not found` | path wrong/missing | verify path and sibling `.raw` volumes |
| `Only PVFS v1 plaintext indexes are supported` | pointed at encrypted/retail index | prepare a plaintext PVFS archive externally |
| `Runtime layout does not match the installed game` | index/executable hash mismatch or stale runtime pack | rebuild runtime pack against current plaintext/original hashes |
| `reference pack not found` / `pack member missing` | `[packs]` path or hashes invalid | set `--reference-pack` or `[packs] dir`; re-extract pack |
| `tools.gttools is not configured` / `GTToolsSharp not found` | external tool missing | install working GTToolsSharp + .NET 10 and set `[tools] gttools` |
| GTToolsSharp exit code / missing runtimeconfig | incomplete drop | use a complete drop; test `.dll` with roll-forward |
| `tools.vgmstream is not configured` / `vgmstream-cli not found` | external decoder missing | install vgmstream-cli and set `[tools] vgmstream` |
| `gt5.pdipfs_dir is not configured` / marker missing | GT5 layout not configured | configure GT5-PC path with `PDIPFS_before_mod`/`mod_installed.txt` |
| `key.json not found` | configured `[gt5] key_dir` lacks `key.json` (checked by `doctor`; external GTToolsSharp needs it) | set `[gt5] key_dir`; never commit keys |
| `Font missing` / thumbnail fallback | no `arialbd.ttf` | install system Arial Bold; fallback may not match baseline bytes |
| `WinError 5` / `PermissionError` | ACL, locked file, or read-only source | copy to a writable workspace; do not write old data |
| `Path ... inside the read-only compat data root` | output/state path under compat source `data` | pass `--out`/`--build-dir` or redirect config paths to workspace |
| `overlay release table not found` | no local `overlay-releases.json` | run `scripts/extract_overlay_releases.py` with your own script/checkpoints |
| `doctor` reports GT5/GT7 inputs missing | expected in a clean clone | configure user inputs; synthetic unit tests need none |
| `pycryptodome` requested by old examples | old private scripts, not public layer | public requirements omit it; private companion is outside this repo |
| pip/network unavailable | offline machine | use a pre-populated venv/uv cache or install dependencies from local wheels |
| long path / non-ASCII path errors | Windows path limits | use a short ASCII workspace path |
| Defender/AV blocks temp files | scanning many generated payloads | allow the workspace directory if policy permits |
| PowerShell execution policy blocks hook/scripts | unsigned local scripts | run Python directly or set policy for the session |

## 6. Verify the install

```powershell
python -m modkit test unit
python -m compileall -q modkit scripts
python scripts/check_repo_hygiene.py --all
python -m modkit test integration   # requires local inputs/pack; skips explicitly
```

See [quickstart](quickstart.md) for the end-to-end local flow and
[known-issues](../known-issues.md) for scope limitations.
