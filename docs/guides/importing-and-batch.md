# Importing and batch workflows

`Status: v0.1.0 · Applies to: public source tree`

## GT6 (experimental)

GT6 support currently covers the frontend, IR export (`modkit ir export --gen
gt6`), and shared target helper branches. The standard compile/batch/six-car
commands below remain GT5-centred and do not generically consume GT6 IR yet.
See [GT6 reference](../reference/gt6.md) and
[source-generation parity](source-generation-parity.md).

## GT4 (experimental)

GT4 target previews use the shared loader, registry allocation, `compile_gt7`
expansion, merge, and admission pipeline rather than the legacy GT5-centred
`batch` object cache:

- `modkit gt4 export` — emit `gt4-target-1` target IR bundles.
- `modkit registry build --gt4-ir-root <target-ir-root>` — allocate `gt4:` IDs.
- `modkit gt4 build` — compile a standalone plaintext preview.
- `modkit merge-previews` — merge named imported vehicles into a base preview.
- `modkit verify-preview` — read back and verify the resulting preview.

See [GT4 reference](../reference/gt4.md) for required arguments and limits.

## Verify any preview

`modkit verify-preview <out-dir>` reads back an assembled plaintext GT7 preview
using its manifest, without requiring the six-car reference pack. It checks the
PVFS index/volume hashes, inserted-slot uniqueness and resolution, inserted
model geometry, race lamp state when recorded, and the per-vehicle table graph
(CarCodeList, parts/categories, engine/gear/chassis/suspension, wheel, palette,
performance, turbine, and active-wing links). `modkit six` remains the legacy
GT5 six-car pack workflow; its table checks now delegate to the same
generation-neutral admission code.

## GT5 import prerequisites

GT5 import uses local state and a user-supplied external tool; it is **not** a
plaintext-only path:

1. Configure `[gt5] pdipfs_dir`, `[gt5] vol_path`, `[gt5] key_dir`, and
   `[gt5] cache_dir` (see configuration).
2. Provide a working external GTToolsSharp (`.exe` or `.dll`) and .NET 10.
3. Provide a `key.json` you are authorized to use in the configured key
   directory. Public code does not parse, copy, or store key material: `doctor`
   checks whether `key.json` exists there, and the archive reader launches
   GTToolsSharp with `cwd` set to `[gt5] key_dir` so the external tool can use
   it. The tool performs archive listing/unpacking; the public Python code does
   not implement key parsing or archive decryption.
4. The PDIPFS directory should match the documented layout (Master Mod marker
   and sibling `PDIPFS_before_mod`). `GT.VOL` is opened read-only.

`modkit doctor` reports layout/tool/cache status. Without a cache, GT5
archive/index operations invoke GTToolsSharp; with a pre-existing cache they
can reuse index text/raw data. This path is intended for personal research and
interoperability with GT5 copies you own or are authorized to use; nothing here
grants rights to game data, keys, or external tools.

## Queue and selection

`modkit queue` (aliases: `stock_queue`) scans registered GT5 vehicles against
the archive and writes `stock_queue.csv` and `factory_colors.csv`:

```powershell
python -m modkit queue --out <workspace>/data/modkit/build/gt7
```

`modkit batch` accepts an explicit selection or a queue file:

```powershell
# Explicit labels, optional @color; bare labels use the default color
python -m modkit batch --cars <label>@1 <label2> --runtime-pack <zip> --pack --out <out-dir>

# One selection per line; '#' starts a comment
python -m modkit batch --queue <queue.txt> --runtime-pack <zip> --pack --out <out-dir>
```

Selection validation rejects unknown labels, unavailable variations, multiple
colors for one vehicle, and entries marked missing/with notes. `--plan` prints
the resolved selection and physics gaps without building. `--all-variants`
applies only to candidate listing/screening.

## Batch inputs and output layout

| Input | Notes |
| --- | --- |
| IR roots | `--ir-root` (repeatable) or `ir.roots`; batch also considers `<build>/batch/ir` |
| Runtime pack | `--runtime-pack` or `runtime.pack`; must match `gt7.index`/`gt7.eboot` hashes |
| Registry | `<registry.dir>/id_allocations.json` |
| Published manifest | `--published-manifest` / `build.published_manifest` for stable slots and sound banks |
| Reference pack | `--reference-pack` for brand/pack data; missing pack fails only when needed |
| Plaintext PVFS | `--plaintext-archive` / `gt7.plaintext_archive` for slot allocation/brand preview |
| Output root | `--out` / `--build-dir`; default `build.dir` |

Output tree under `<out>`:

```text
batch/
  objects/<ir_key>/<color>/<cache-key>-<random>/   # loose payloads + report.json
  runs/<timestamp>/batch.json                      # progress/final report
  runs/<timestamp>/preview/                        # with --pack
      gt.pvfs, gt98.raw[, gt97.raw]                # plaintext PVFS preview
```

`--pack` writes and reads back a **plaintext PVFS preview**, not an encrypted
game index/volume. `--audio` implies `--pack`; it needs `[tools] vgmstream` and
GT5 audio in the IR. `--screen` runs read-only parts preflight for shortlisted
vehicle rows and writes `batch_screen.csv`/`batch_shortlist.csv` (no selection
arguments).

## Caching and `batch.json`

- Cache directories include a key derived from compiler hash, runtime pack
  hash, manifest data, color, and wheels. Reusing an object requires all seven
  base files/hashes to validate; corruption invalidates the cache entry.
- `compiler_hash` covers public `modkit/**/*.py` (excluding tests and
  `batch_volume.py`) and changes with code revisions; cache keys are not parity
  evidence.
- `batch.json` records `scope`, `deployed: false`, `pack`, `audio`, `compiler`,
  `runtime`, `selected`, per-car `status`/`error`/`model_codes`/`physics_gaps`,
  and optional `volume` summary (`verified`, `model_codes`, `audio`, `brands`,
  `slots`, `sha256`, optional `cockpits`/`interior_runtime_sha256`).
- A failed vehicle is recorded with `status: failed`; no partial volume is
  assembled. Inspect `volume_error` for PVFS assembly failures.

## Interpreting PVFS previews

The preview schema is documented in [GT7 reference](../reference/gt7.md#pvfs-plaintext-container).
Use read-only checks; the public layer does not mount or deploy the archive.
Slot/model-code allocation follows the original graph occupancy and published
manifest reservations, so published vehicles keep stable paths while new
vehicles use vacant slots.

## Known limitations

- Published manifest/model-code logic is frozen for v0.1. Code/compiler changes
  intentionally invalidate old cache keys; cold rebuilds are expected.
- Output metadata includes absolute paths and run IDs; normalization rules are
  in [testing and parity](testing-and-parity.md).
- Preview volumes are plaintext and have no compression/encryption flags;
  direct-read audio is separated into a second raw volume for structural
  parity but is not encrypted.
