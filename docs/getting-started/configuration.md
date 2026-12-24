# Configuration

`Status: v0.1.0 · Applies to: public source tree`

Configuration is layered:

```text
CLI options > GTCM_* environment variables > config.local.toml (or --config / GTCM_CONFIG)
            > defaults derived from workspace.root
```

`config.example.toml` is a placeholder-only template. `config.local.toml` is
git-ignored; never commit it. Relative paths in configuration resolve against
the repository root (workspace-derived defaults resolve against
`workspace.root`). Paths are resolved at call time, not import time.

## Sections and keys

| TOML key | Environment | Default | Meaning |
| --- | --- | --- | --- |
| `workspace.root` | `GTCM_WORKSPACE` | `<repo>/workspace` | Local workspace root (ignored) |
| `workspace.data` | `GTCM_DATA` | `<root>/data` | Data root (read-only in compat mode) |
| `workspace.diagnostics` | `GTCM_DIAGNOSTICS` | `<data>/modkit/build/gt7/diagnostics` | Runtime/diagnostic inputs |
| `workspace.screenshots` | `GTCM_SCREENSHOTS` | `<root>/screenshots` | Local screenshots |
| `workspace.logs` | `GTCM_LOGS` | `<root>/logs` | Local logs |
| `workspace.baselines` | `GTCM_BASELINES` | `<root>/baselines` | Local baselines/parity log |
| `workspace.local_docs` | `GTCM_LOCAL_DOCS` | `<root>/local-docs` | Local private docs |
| `workspace.compat` | `GTCM_COMPAT` | `false` | Source data read-only mode |
| `packs.dir` | `GTCM_PACKS_DIR` | `<root>/packs` | Reference pack root (local-only) |
| `packs.default_pack` | `GTCM_DEFAULT_PACK` | `six_signals` | Default pack id |
| `gt5.pdipfs_dir` | `GTCM_GT5_PDIPFS` | none | GT5 PDIPFS directory |
| `gt5.vol_path` | `GTCM_GT5_VOL` | none | GT5 `GT.VOL` path |
| `gt5.key_dir` | `GTCM_GT5_KEY_DIR` | none | Directory containing user `key.json`; external GTToolsSharp runs with this as cwd |
| `gt5.cache_dir` | `GTCM_GT5_CACHE` | compat: `<root>/data/modkit/cache/gt5`; else `<data>/modkit/cache/gt5` | GT5 cache/index files |
| `gt6.pdipfs_dir` | `GTCM_GT6_PDIPFS` | none | Extracted GT6 PDIPFS directory (experimental) |
| `gt6.specdb_path` | `GTCM_GT6_SPECDB` | none | User-supplied decrypted GT6 SpecDB SQLite file (experimental) |
| `gt6.rtext_dir` | `GTCM_GT6_RTEXT_DIR` | none | Extracted plaintext GT6 RT04 directory (experimental) |
| `gt6.key_dir` | `GTCM_GT6_KEY_DIR` | none | Directory containing user `key.json` for external GTToolsSharp (experimental) |
| `gt6.cache_dir` | `GTCM_GT6_CACHE` | compat: `<root>/data/modkit/cache/gt6`; else `<data>/modkit/cache/gt6` | GT6 cache directory (experimental) |
| `gt7.plaintext_archive` | `GTCM_GT7_PLAINTEXT` | none | User-prepared plaintext `PVFS` input (`.pvfs` + `.raw`) |
| `gt7.game_dir` | `GTCM_GT7_GAME` | none | Read-only game directory for metadata/binding |
| `gt7.eboot` | `GTCM_GT7_EBOOT` | `<game_dir>/eboot.bin` | Executable path used only for hashing/binding |
| `gt7.index` | `GTCM_GT7_IDX` | `<game_dir>/contents/gt.idx` | Original index path used only for hashing/binding |
| `rygt.root` | `GTCM_RYGT_ROOT` | none | Installed runtime root (read-only) |
| `rygt.shop_catalog` | `GTCM_RYGT_SHOP` | `<rygt.root>/data/CUSA24769/gt7offline/shop_catalog_1710.json` | Plaintext shop JSON |
| `rygt.savedata_dir` | `GTCM_RYGT_SAVEDATA` | derived | Save directory; public layer never writes it |
| `tools.gttools` | `GTCM_GTTOOLS` | none | User-supplied external `GTToolsSharp.exe` or `GTToolsSharp.dll` |
| `tools.vgmstream` | `GTCM_VGMSTREAM` | none | `vgmstream-cli` path |
| `overlay.releases` | `GTCM_OVERLAY_RELEASES` | `<root>/overlay-releases.json` | Local release table |
| `overlay.allow_live_writes` | `GTCM_ALLOW_LIVE_WRITES` | `false` | Public layer requires false; live writes unsupported |
| `paths.catalog` | `GTCM_CATALOG` | `<data>/cars/catalog.json` | GT7 baseline catalog |
| `runtime.pack` | `GTCM_RUNTIME_PACK` | `<diagnostics>/runtime-v1.zip` | Runtime layout archive |
| `registry.dir` | `GTCM_REGISTRY_DIR` | `<data>/modkit/registry` | Registry input/output directory |
| `ir.roots` | `GTCM_IR_ROOTS` (`os.pathsep`) | `<data>/modkit/ir`, `<data>/modkit/build/gt7/batch/ir`, `<data>/modkit/build/gt7/batch/ir-turbo` | IR search roots |
| `build.dir` | `GTCM_BUILD_DIR` | `<data>/modkit/build/gt7` | Build state/output root |
| `build.published_manifest` | `GTCM_PUBLISHED_MANIFEST` | `<build.dir>/deploy_manifest.json` | Published manifest used for stable slots/sounds |
| `checkpoints.dir` | `GTCM_CHECKPOINTS_DIR` | `<data>/modkit/checkpoints/gt7` | Checkpoint root |
| `test.target_root` | `GTCM_TEST_TARGET_ROOT` | `<diagnostics>/wheel-motion` | Private integration overlay root |
| `test.target_manifest` | `GTCM_TEST_MANIFEST` | `<target_root>/deploy_manifest.json` | Private integration manifest |
| `test.six_run` | `GTCM_TEST_SIX_RUN` | active manifest `batch_run`/none | Six-car integration run |
| `test.six_checkpoint` | `GTCM_TEST_SIX_CHECKPOINT` | `<checkpoints.dir>/wheel-motion` | Six-car baseline checkpoint |

## State inputs vs outputs

State inputs include published manifests, checkpoints, IR roots, packs,
runtime packs, plaintext archives, catalog, and GT5 caches. Outputs are chosen
with CLI options (`--out`, `--out-dir`, `--build-dir`, `--published-manifest`,
`--reference-pack`, `--plaintext-archive`, etc.) or configuration. Public
commands never write a live RyGT installation or save data.

## Compat mode (read-only legacy data)

```toml
[workspace]
root = "<workspace>"
data  = "<legacy-data-dir>"
compat = true
[gt5]
cache_dir = "<workspace>/data/modkit/cache/gt5"
[build]
dir = "<workspace>/scratch/compat-build"   # outputs outside source data
```

In compat mode:

- Source data is read-only; `doctor` rejects output paths under the source data
  root (`build.dir`, `gt5.cache_dir`, `packs.dir`).
- An unset `gt5.cache_dir` is redirected to `<workspace>/data/modkit/cache/gt5`.
- Any command that would write must redirect `--out`/`--build-dir` outside the
  source root; `registry build`/`ir export` check output roots.
- Checkpoints, checkpoints' manifests, and diagnostic images under source data
  remain read-only inputs.

## Environment variables

All environment variables use the `GTCM_` prefix and follow the names in the
table. Boolean values accept `1/true/yes/on` and `0/false/no/off`.
`GTCM_IR_ROOTS` is a path-separator list. `GTCM_CONFIG` selects a config file
when `--config` is absent.

## No private companion plug-in point

There is no configuration key, environment variable, or loader for a private
companion. The public tree must never import or probe
`<workspace>/private/` or load key/decryption plugins. GT5 archive access via
the user-supplied external GTToolsSharp subprocess (`[tools] gttools` +
`[gt5] key_dir`) is the only configured external key-directory boundary; it is
not a private companion plug-in point. External deployment or
encrypted-container tooling does not belong in public configuration or docs.
