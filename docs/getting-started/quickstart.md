# Quickstart

`Status: v0.1.0 · Applies to: Windows/Python 3.12.10 · Requires user-supplied inputs`

This walkthrough goes from a clean checkout to the first loose `single`
compilation using user-prepared plaintext inputs. It never fetches game data,
keys, or tools. Steps requiring a local reference pack or external tools are
marked; commands fail or skip explicitly when those inputs are absent.

## 0. Check the environment

```powershell
python -m modkit --version
python -m modkit config show
python -m modkit doctor
python -m modkit test unit
```

`doctor` reports each missing input as `info`/`warn` with an actionable message.
Synthetic unit tests need no game files, tools, network, or pack.

## 1. Prepare plaintext inputs

You need a user-prepared plaintext `PVFS` archive (`.pvfs` + sibling `.raw`
volumes) containing the GT7 baseline data required by the target command. The
archive must be produced outside this project from inputs you are authorized to
use; the public tree contains no GT7 decryption code and never decrypts GT7
containers itself. At minimum a full workflow expects the GPB data node,
runtime template car/thumbnail/audio nodes, and any template assets needed by
your compile mode.

Also configure the original GT7 `index`/`eboot` paths for hash-only binding to
the runtime pack (they are never decrypted by the public GT7 path). A local RyGT
installation (or a plaintext `shop_catalog_1710.json` and `.bak` copy) provides
the shop base JSON for compile/six flows. GT5 import is not a plaintext-only
path: it needs GT5 PDIPFS/GT.VOL plus user-supplied external GTToolsSharp/.NET 10
and a configured `[gt5] key_dir` containing your `key.json`. The public reader
launches GTToolsSharp with `key_dir` as its working directory; the repository
bundles neither the tool nor keys and implements no in-repo key parsing or
archive decryption. GT5 import is intended for personal research and
interoperability with copies you own or are authorized to use; you are
responsible for confirming you have the rights or permissions needed for your
inputs, tools, and keys.

## 2. Build a runtime layout archive

```powershell
python -m modkit runtime build --out <workspace>/data/runtime-v1.zip --plaintext-archive <pvfs>
```

The runtime archive contains stripped template payloads and `layout.json`
binding the original index/executable hashes. It is version-bound and contains
game-derived material. Do not redistribute it without authorization or another
applicable legal basis, and do not submit it to this repository. If you already
have a matching runtime archive, reuse it via `[runtime] pack` and skip
rebuilding.

## 3. Extract the catalog and build the registry

```powershell
python -m modkit catalog build --out <workspace>/data/cars/catalog.json --plaintext-archive <pvfs>
python -m modkit registry build --out <workspace>/data/modkit/registry --catalog <workspace>/data/cars/catalog.json
```

`catalog build` extracts the minimal fields `id`, `label`, `modelCode`,
`brandSlug`, `year` from plaintext GPB tables. `registry build` additionally
needs GT5 archive access (external GTToolsSharp + cache) and `[gt5]` paths; it
writes `id_allocations.json`, `registry_summary.json`, and `vehicles.sqlite`.
Pack-driven flagship summaries are included when `--reference-pack` (or the
default pack) is supplied.

## 4. Export GT5 IR (requires GT5 state and a local pack)

```powershell
python -m modkit ir export --gen gt5 --cars <label> --ir-root <workspace>/data/modkit/ir --reference-pack <pack-dir>
```

This requires local GT5 inputs/cache, a working external GTToolsSharp (launched
with `[gt5] key_dir` as its working directory), and a non-public pack supplying
generation tag/provenance templates and display names. Output includes verified
IR files plus `source_inventory.json`. The public tree is not intended to carry
vehicle narrative text or dedicated reference-data tables; the six-car
labels/evidence matrix in [known issues](../known-issues.md) and allowlisted
historical identifier/geometry branches are documented exceptions (see
[PROVENANCE](../../PROVENANCE.md)).

## 5. Compile the first single vehicle

```powershell
# With a runtime archive:
python -m modkit single <workspace>/data/modkit/ir/gt5/<label> --color 1 --runtime-pack <workspace>/data/runtime-v1.zip --out <workspace>/scratch/single

# Or read templates from a plaintext PVFS archive:
python -m modkit single <ir-dir> --color 1 --plaintext-archive <pvfs> --out <workspace>/scratch/single
```

The output contains loose model payloads (`hq/body`, `race/body`, `hq/wheel`,
`race/wheel`), `report.json`, and `physics_gaps`/deferred scene diagnostics.
The public layer does not write a game overlay or save data.

## 6. Optional: batch preview with audio

```powershell
python -m modkit batch --cars <label>@1 --runtime-pack <workspace>/data/runtime-v1.zip `
  --reference-pack <pack-dir> --plaintext-archive <pvfs> --pack --audio --out <workspace>/scratch/batch
```

Batch requires registry allocations, matching IR bundles, a runtime archive,
and (for brand preview/pack text) a local reference pack. `--pack` writes a
**plaintext PVFS preview** (`preview/gt.pvfs` + `.raw` volumes), not an
encrypted game container. `--audio` needs `[tools] vgmstream` and GT5 audio
assets in the IR. Inspect the created `batch.json`; cache/run keys contain
compiler/runtime identities and are not stable across code revisions.

## 7. Shop `.bak`

Compile/six shop updates expect a clean base `.bak` beside the configured shop
JSON. Public `compile`/`six` read the base and write an output
`shop_catalog_1710.json` plus `.bak`; they never patch a live installation.
Back up a user-owned shop JSON as `.bak` before any external tool modifies it.
If a base `.bak` is missing, the command raises a clear configuration error.

## 8. Where to go next

- [Importing and batch](../guides/importing-and-batch.md)
- [Testing and parity](../guides/testing-and-parity.md)
- [Known issues](../known-issues.md) and [troubleshooting](../operations/troubleshooting.md)
