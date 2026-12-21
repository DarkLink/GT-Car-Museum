# Glossary

| Term | Meaning |
| --- | --- |
| Source-faithful (原汁原味) | Use the source game's assets/default state/behaviour; do not beautify, tune, or fit by car name/ID; record missing evidence instead of guessing |
| Public layer | Source/docs/tests implementing plaintext formats, conversion, PVFS, configuration, packs, and read-only checks; GT5 import delegates archive listing/unpacking to user-supplied external GTToolsSharp |
| Local workspace | Git-ignored local directory (`<workspace>/`, default `<repo>/workspace`) holding configured data, packs, baselines, logs, scratch |
| Reference pack | User-supplied local-only JSON data/text bundle (`<workspace>/packs/<id>/`) validated by `packs.py`; public tree ships empty/synthetic example |
| Local-only tooling | Optional tooling outside this repository under `<workspace>/private/`; public code never loads/probes it and it is not public evidence |
| PVFS | Independent plaintext archive container (`gt.pvfs` + sibling `.raw` volumes) from the `public-vfs` candidate; not retail encrypted VFS |
| Runtime pack | Version-bound archive (`runtime-v1.zip`) of stripped engine template payloads plus `layout.json` hashes |
| Overlay | Set of target files replacing/augmenting a game install; public layer only models plaintext preview/PVFS/shop/localization outputs and read-only status/rehearse |
| Overlay release table | Local JSON (`overlay-releases.json`) mapping release names/checkpoints to expected file hashes and shop checkpoint info |
| Volume assembly | Creating raw volume(s)+index from payloads; public uses plaintext PVFS only |
| IR | Vehicle Intermediate Representation (`manifest`, physics, localization, geometry GLB/PNG, media, source inventory) |
| DMSB / GPB4 | GT7 binary data tables and their archive container |
| MDL4 / TXS3 / CAR5 | GT7 model container, texture container, and vehicle info payload formats |
| PDIPFS / GT.VOL | GT5 installed patch directory / PS3 PFS-style base volume; read via user-supplied external GTToolsSharp |
| SpecDB | GT5 SQLite/binary vehicle database tables |
| MDL3 / CAR5 BE / TXS3 PS3 | GT5 model, big-endian car info, and texture formats |
| RT04 / RT05 | GT5/GT7 localization text formats; public layer reads RT04 history text, does not edit RT05 |
| Pack `six_signals` | Local reference pack id for six-car texts/reference data; not public content |
| Readback | Re-read generated artifacts with independent parsers/checks (offline evidence level 2) |
| Byte/metadata/environment equality | Public payload byte equality / normalized metadata equality / environment-assumption checks in parity verification |
| `BLOCKED` | Item that could not be read/verified due to ACL or missing inputs; explicitly recorded, not treated as pass |
| Model code | Target vehicle/file slot identifier (logical registry allocation vs VFS vacant-slot code are distinct) |
| Dealer slot | Reserved variation/paint IDs stored in pack reference data |
| `adopt` | Copy a hash-verified subset of legacy state into a workspace with optional whitelisted path rebasing |
| `compat` | Read-only mode where source data stays in a legacy data root and outputs/cache redirect elsewhere |
| Public-vfs candidate | Reviewed plaintext VFS implementation added with GPL headers; self-disclosure recorded in PROVENANCE |
| Offline verification | Verification using temporary/scratch directories and read-only original data; no live game or save writes |
