# Supported versions and environments

`Status: v0.1.0 · Applies to: public source tree`

## Verified baseline

| Area | Baseline | Notes |
| --- | --- | --- |
| OS | Windows 11 x64 | Windows 10 x64 shares the same code paths; not separately re-verified |
| Python | CPython 3.12.10 | `requires-python = ">=3.12,<3.13"` |
| Public packages | numpy 2.5.5, Pillow 13.0.0, pyzstd 0.20.1, texture2ddecoder 1.0.6, crcmod 1.7 | Public requirements do not include `pycryptodome` |
| Transitive packages | backports.zstd 1.9.0, typing_extensions 4.16.0 | Installed automatically by `pyzstd` on Python 3.12 (resolved transitively; versions may vary); see `THIRD_PARTY_NOTICES.md` |
| .NET | .NET 10.0.15 | Needed by external `GTToolsSharp` |
| GTToolsSharp | 5.3.1 full DLL drop verified via `dotnet` + `DOTNET_ROLL_FORWARD=Major` | Local 5.3.5 drop was incomplete (missing runtimeconfig/hostpolicy); upstream is MIT, user-supplied (user-obtained drops may omit the upstream LICENSE and bundle third-party libraries) |
| vgmstream | vgmstream-cli r2168 (Oct 2026) | External user-supplied tool; ISC with bundled component licenses |
| Font | Windows `arialbd.ttf` (990,008 B) | System font; not redistributed |
| GT5 layout | GT5-PC (GT5-Recomp v0.1.266), GT5 Asia `BCAS20108`, Master Mod 2.0.1, `PDIPFS_before_mod`, `mod_installed.txt`, read-only `GT.VOL` | Other GT5 versions/regions untested |
| GT7 baseline | v1.71 `CUSA24769`; eboot 105,368,025 B, gt.idx 2,935,336 B | Public layer consumes a user-prepared plaintext `PVFS` archive; originals only hashed for runtime-pack binding |
| RyGT interoperability | CI `d4f4a794`, launcher 0.4.1, Proper Offline Patch `shop_catalog_1710.json(.bak)` | Plaintext shop JSON only; no RyGT/offline-patch files distributed |
| Runtime layout baseline | `runtime-v1.zip` (13 entries including `layout.json`) | Regenerated indirectly from plaintext templates; original zip reused when available |
| Pack baseline | `packs/six_signals` schema 0.1 | Local-only; public tests use synthetic example only |

## Experimental GT4 inputs

The [GT4 frontend](../reference/gt4.md) was exercised on US retail v1.01 with
a GT4_US2560 SQLite export. Static MDL4 readback and the experimental
four-wheel/single-front target-import pilot (`gt4-target-1`, including the 1886
Daimler and Benz carriages) require a version-bound runtime pack and now pass
shared `load_vehicle`, registry allocation, `compile_gt7`, `merge-previews`, and
`admission.verify_preview` offline readback. Other builds, single-layer discs,
legacy `batch` object-cache integration, and in-game verification remain
outside the verified baseline. External tools are user-supplied.

## Experimental GT6 inputs

GT6 frontend support is experimental and is not part of the verified v0.1.0
baseline. It consumes user-supplied extracted vehicle directories, an
already-decrypted SQLite SpecDB, extracted RT04 files, and optionally a GT6
PDIPFS directory accessed through external GTToolsSharp (with `[gt6] key_dir`).
No keys, tools, assets, or version-specific format guarantees are bundled.
Synthetic unit tests cover the parsers; end-to-end batch integration, parity
closure, and in-game verification are not claimed. See the
[GT6 reference](../reference/gt6.md) and
[source-generation parity](../guides/source-generation-parity.md).

## Untested environments

- Other GT5 editions/regions/disc dumps; other GT7 versions/regions; updates
  that change encrypted inputs, templates, or engine layouts.
- GT6 editions/regions/patch levels, quality tiers, and in-game behaviour;
  GT6 end-to-end batch integration and parity closure.
- Linux/macOS pipeline runs. CI may run synthetic Linux checks, but integration
  paths (Windows NTFS sparse files, `msvcrt`, `ctypes.windll`, NTFS junctions)
  are Windows-only.
- Other RyGT builds; local overlay release tables/checkpoints are user-built and
  not shipped.
- OpenBLAS/CPU floating-point variations; cross-machine byte identity is not
  guaranteed by the project.
- Any private companion workflows on non-Windows systems.

## Update / mismatch policy

- GT7 updates can change the user's plaintext archive, template payloads, or
  runtime-pack binding hashes. `doctor` reports missing/mismatched plaintext and
  runtime inputs; a runtime layout whose `layout.json` index/executable hashes
  do not match the configured originals is rejected by `runtime_pack.load`.
- GT5 cache/index metadata records the source build; exports record
  `source_build`. Rebuild caches with the user's external GTToolsSharp after
  changing the GT5 installation.
- Do not force a mismatch or copy hashes from another installation. Regenerate
  plaintext inputs/runtime pack/catalog/registry for the new version and
  re-baseline.
- GTToolsSharp versions/packaging differ: if a drop fails to start, verify
  `.NET` 10, `runtimeconfig.json`/host files, and try a complete drop or
  `DOTNET_ROLL_FORWARD=Major` with the DLL. Public code never bundles tools.

## Public scope vs private tools

The public Python layer has no key-location, decryption/encryption, encrypted
GT7 index/volume read/write, RT05 editing, or live deployment implementation.
GT5 archive access is different: the public GT5 reader delegates listing and
unpacking to user-supplied external GTToolsSharp, launched with `[gt5] key_dir`
as its working directory so the external tool can use the user's `key.json`.
This path is not plaintext-only and is intended for personal research and
interoperability with GT5 copies you own or are authorized to use; it does not
grant rights to game data, keys, or tools. See [installation](installation.md)
and [configuration](configuration.md).
