# GT7 public format reference

`Status: v0.1.0 format baseline · Applies to: GT7 v1.71 CUSA24769`

This reference describes GT7 format facts used by the public plaintext path. It
intentionally omits key location, decryption/encryption internals, and
anti-circumvention details. On the GT7 side, public code reads user-prepared
plaintext inputs and `PVFS` archives only and never decrypts GT7 containers.
GT5 archive access is a separate external-tool boundary described in the
[GT5 reference](gt5.md).

## PVFS plaintext container

`PVFS` is an independent plaintext archive format implemented by the
`public-vfs` candidate (`modkit/formats/gt7/vfs.py`, `vfs_writer.py`):

- Index file extension `.pvfs`; sibling raw volumes use simple `.raw` names.
- 32-byte little-endian header: magic `PVFS\x01\r\n\x1a`, 8-bit partition
  width, three 32-bit path parameters, volume count (≤128), and node count.
- Directory of `<32sQ>` entries (ASCII volume name, volume size); volumes are
  uncompressed raw files with a 32-byte `<QIIQII>` volume header: cluster magic
  `0x2B26958523AD`, sector size 2048, cluster size 65536, volume size, `RAW=2`
  flags, reserved seed.
- Vertex labels use 2 bits per vertex; occupancy uses one bit per slot in
  32-bit words; nodes are dense 24-byte `<II4sIIBBBB>` records containing an
  FNV-1a 32-bit path hash, sizes, volume/sector address, and plain contiguous
  flags.
- A minimal perfect hash over occupied slots is built with the documented path
  polynomial; writes append new payloads to new volume(s) and copy unchanged
  nodes byte-for-byte. `vfs_writer` exposes deterministic graph construction,
  delta insertion/patch, and vacant model-code/brand allocation helpers.

Known entry kinds commonly referenced by the public pipeline include car model
paths (`car/<4>/<4>/{hq,race}/{body,wheel}`, `info`, `meter`, thumbnail paths),
brand logos (`piece/<size>/brand_logo_*`), and sound banks. The container is
not the retail encrypted VFS and cannot be mounted by the game.

## GPB4 / DMSB tables

- `GPB4` is a custom archive of named DMSB tables (`CarCodeList`,
  `CAR_NAME_ALPHABET`, `CAR_NAME_JAPAN`, `TUNER`, `ENGINE`, `CHASSIS`, `GEAR`,
  `SUSPENSION`, `LSD`, `BRAKE`, `DRIVETRAIN`, `EngineList`, `EnginePartsList`,
  `PartsList`, `PartsCategoryList`, `NormalWHEEL`, `MODEL_INFO`, `MODEL_AERO`,
  `MODEL_ROLL_CAGE`, `MOTOR`, `PerformanceInfo`, `TUNE`/custom tables, etc.).
- `dmsb.py` provides read-only header/row/string helpers; `dmsb_writer.py`
  round-trips headers, row order (preserving col0 sort), and string pools.
- Public compile paths edit tables in memory for target registration and emit
  a modified GPB payload; they do not patch encrypted game databases.

## TXS3 textures

- `3SXT` texture sets include PS4 GCN descriptors for BC1/3/4/5/7 and linear/
  swizzled layouts, 1D-Thin 8x8 Morton micro-tiling (`txs3._MORTON_8X8`), and
  `.sepdat` streaming manifests.
- `txs3.py` decodes descriptors/images via `texture2ddecoder`; `bc7.py`
  provides BC7 Mode 6 linear encoding and 1D-Thin swizzle helpers for
  generated textures/logos/thumbnails.

## MDL4 and CAR5

- `4LDM` v0x25 model containers contain FVF vertex streams, index/draw tables,
  VM draw commands, skeleton/pivots, material/sampler tables, and TXS3
  textures (inline or `.sepdat`).
- `mdl4.py` parses/decodes meshes and exports glTF 2.0 (`.glb`); target
  compilers build MDL4 payloads for `hq/race` bodies and wheels using
  source-derived geometry and frozen engine layouts.
- CAR5 `info` payloads carry vehicle dimensions/axles/cameras/driver/steering
  bounds; `parse_car5_info` validates axle order in tests. Runtime packs strip
  template payloads for version-bound reuse.

## Audio

- GT5 `ESGX` (engine/exhaust ADPCM loops) and `SGXD` startup sounds are
  converted into GT7 `GTES2`/SNDZ-style control/stream/start payloads using
  the host runtime templates. `vgmstream-cli` is used for startup decoding;
  `engine_audio` documents/validates pack paths and compatible bank layouts.
- Audio payload naming in previews follows the bank paths (`carsound/gtes2/...`,
  `carsound/start/...`).

## Budget and policy constants

- `PROJECT_RACE_BODY_BUDGET` is 14,500,000 bytes: an empirical release policy
  guard, not an engine hard limit (native reference bodies can exceed it).
- Frozen generator strings and version-bound data path constants are
  allowlisted/documented in [PROVENANCE](../../PROVENANCE.md); they are
  preserved for v0.1 byte parity and planned for parameterization in v0.2.

## Related

- [GT5 reference](gt5.md), [Vehicle IR](../architecture/vehicle-ir.md),
  [importing and batch](../guides/importing-and-batch.md).
