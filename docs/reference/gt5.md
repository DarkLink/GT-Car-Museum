# GT5 source format reference

`Status: v0.1.0 format baseline · Applies to: GT5 Asia BCAS20108 / GT5-PC layout`

The GT5 frontend is intended for personal research and interoperability with
GT5 copies you own or are authorized to use. It reads configured GT5 PDIPFS
directories and read-only `GT.VOL` files, and delegates archive listing and
unpacking to user-supplied external **GTToolsSharp** (`.NET 10`) launched with
the configured `[gt5] key_dir` as its working directory. Public Python code does
not parse, copy, or bundle keys, dumps, or binaries and implements no archive
decryption; the external tool reads the user's `key.json` and performs archive
access. This boundary is not a plaintext-only chain and does not imply any
authorization or legal conclusion. See [PROVENANCE](../../PROVENANCE.md) and
[asset and legal policy](../contributing/asset-and-legal-policy.md).

## Archive layers: PDIPFS and GT.VOL

- **PDIPFS** is the user-installed game/patch directory tree (`K/...` hashed
  files). GT5-PC mod layouts may include `mod_installed.txt` and a sibling
  `PDIPFS_before_mod`; the reader stages a private sparse/copy view under the
  configured cache to avoid modifying the live installation.
- **GT.VOL** is a PS3 PFS-style container holding base files. The reader opens
  it read-only and creates temporary NTFS sparse slices for extraction of
  GT.VOL-only resources. It invokes external **GTToolsSharp** (`.NET 10`) for
  `listfiles`/`unpack`, running that process with its working directory set to
  the configured `[gt5] key_dir` (which must contain the user's `key.json`).
  Public Python code does not parse or embed key material or implement archive
  decryption.
- Index listings (`pdipfs-<patchsha>.txt`, `gtvol_files.txt`) and
  `vol_meta.json` are cached under `gt5.cache_dir`; extraction outputs are
  directed to a caller-supplied output/cache directory. `Gt5ArchiveReader`
  validates marker/backup layout and records source selection (`pdipfs` or
  `gtvol`) for each asset.

## SpecDB

`specdb.py` decodes binary GT5 SpecDB tables (GTID/GTDB and related `.dbt`/
`.idi` tables) into vehicle records: IDs, labels, year/price, maker/tuner
metadata, names, engine/chassis/transmission/suspension/LSD/brake/drivetrain
fields, variations, raw table hex, and localization names. `export_ir.py`
combines these with archived assets to create IR v1.0 bundles.

## MDL3 models and CAR5 BE

- `MDL3` is the GT5/PS3 model container; `mdl3.py` parses mesh tables, FVF
  attribute streams, materials/samplers, textures, source switch groups, and
  exports GLB inspection/reference geometry. Individual state scenes preserve
  switch axes (`GT_DAY/NIGHT`, `GT_BRAKE_ON/OFF`, LOD, wheel model/blur).
- `CAR5 BE` (`car5_be.py`) parses big-endian vehicle metadata embedded in the
  `car/info/<model-code>` source resource.
- `source_inventory.py` archives all locatable source assets and shared common
  assets (`shared/gt5/<patch>`), with per-file status/bytes/SHA-256 and mesh
  path metadata.

## TXS3 PS3 textures

`txs3_ps3.py` decodes PS3 `3SXT` descriptors/textures used by MDL3 and
thumbnail assets; decoded images become PNG textures and IR thumbnails.

## Audio and RT04 histories

- Engine/exhaust `ESGX` and startup `SGD` assets are archived into IR
  `audio/` and referenced in `gt5_asset_sources`; IR export copies verified
  source bytes without conversion.
- Vehicle history pages come from local GT5 RT04 description files; the
  reader extracts localized strings and pairs them with dealer dialogue pages
  supplied by a local reference pack. Public code contains parsing/merging
  logic only; narrative pages are not in the public tree (the six-car evidence
  matrix in [known issues](../known-issues.md) lists vehicle names/labels and
  historical facts as a documented exception).

## Localization tags and provenance

IR `localization.json` combines SpecDB names with a pack-provided generation
tag and provenance-header templates, formatted with source build/title ID and
original car ID. Vehicle display names and localization/provenance templates
are not hardcoded in public source; a small number of historical vehicle/brand
identifiers, body-map/template branches, and fixed reference constants remain
for v0.1 parity (see [PROVENANCE](../../PROVENANCE.md) and
`scripts/hygiene_allowlist.toml`).

## Constraints

- GT5 inputs stay read-only; the reader never switches live installations.
- External GTToolsSharp versions/packaging vary; see
  [installation](../getting-started/installation.md) and
  [supported versions](../getting-started/supported-versions.md).
- Format documentation intentionally omits key-location and encryption details.
- GT5 is the reference source for target behaviour. When extending another
  source generation, follow
  [source-generation parity](../guides/source-generation-parity.md).
