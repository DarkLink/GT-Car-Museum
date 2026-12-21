# Troubleshooting

`Status: v0.1.0 · Applies to: public source tree (GT7 plaintext inputs; GT5 import via external GTToolsSharp)`

Start with `python -m modkit doctor --json` and `python -m modkit config show`.
Most failures are missing/incorrect user inputs or stale bindings; do not work
around them by editing old/game data or disabling checks.

GT7 plaintext-input errors concern `[gt7] plaintext_archive` only. The retained
GT5 import path is not plaintext-only: it invokes user-supplied GTToolsSharp with
the configured key directory for `listfiles`/`unpack` on user-owned
PDIPFS/GT.VOL archives, for personal research. The public code contains no
key-extraction or decryption routines; users are responsible for authorization
and compliance.

| Symptom | Cause | Action |
| --- | --- | --- |
| `gt7.plaintext_archive` error | no plaintext input configured | set `[gt7] plaintext_archive` or `--plaintext-archive`; provide sibling `.raw` files |
| `Only PVFS v1 plaintext indexes are supported` | encrypted/retail GT7 index supplied as `[gt7] plaintext_archive` | prepare a plaintext PVFS archive outside this project; the separate GT5 import path uses GTToolsSharp and a user key directory |
| `plaintext archive not found` | wrong path | fix path; verify `.pvfs` + volumes exist read-only |
| `Runtime layout does not match the installed game` | index/eboot hash differs or stale runtime pack | rebuild runtime archive against current original hashes; do not patch `layout.json` |
| `pack member hash mismatch` / `pack ... not provide` | pack incomplete/modified or missing data file | re-extract local pack; verify `pack.json` hashes |
| `reference pack not found` | pack dir/id wrong or missing | set `--reference-pack`/`[packs] dir`; public tests need none |
| `tools.gttools is not configured` | external GT5 tool path missing | install user-supplied GTToolsSharp (.NET 10) and set `[tools] gttools`; needed only for GT5 import |
| GTToolsSharp fails to start (`hostpolicy`/`runtimeconfig`) | incomplete drop/missing runtime | use a complete drop; try DLL with .NET 10 and roll-forward |
| GTToolsSharp creates `log.txt` in cwd | tool side effect (public reader runs it with `[gt5] key_dir` as cwd) | point `[gt5] key_dir` at a dedicated writable key/scratch directory |
| `tools.vgmstream` missing | audio/startup decode path absent | install vgmstream-cli and set `[tools] vgmstream` |
| `GT5 audio: Missing or stale ...` | IR audio file/hash missing | re-export IR with audio assets; verify `manifest.file_sha256` |
| `gt5.cache_dir` / `pdipfs` layout errors | GT5 config wrong or marker/backup missing | check `mod_installed.txt`, `PDIPFS_before_mod`, cache path |
| `key.json` missing | user key directory wrong or unset | set `[gt5] key_dir` to your own user-supplied key directory; never commit or share key files; the project does not provide keys |
| `WinError 5`/ACL `PermissionError` | blocked old run/objects or read-only file | copy/prepare a writable workspace; record blocked items; do not alter old data |
| `Path ... inside the read-only compat data root` | output resolved under source data in compat mode | pass `--out`/`--build-dir` outside source data or redirect config |
| `doctor` offline errors | Python too old or required package missing | use Python 3.12.10, install `requirements.txt` |
| Font missing/thumbnail mismatch | `arialbd.ttf` unavailable/fallback used | install system Arial Bold; fallback can change bytes |
| `overlay release table not found` | local release JSON missing | generate it from your own script/checkpoints with `scripts/extract_overlay_releases.py` |
| overlay status hash mismatch | target/table mismatch or interrupted external switch | inspect local files/table; use external repair/rollback process; public layer only reports |
| `Six-car ... previous plaintext PVFS archive is required` | refresh build needs prior `info` payloads | supply `--previous-pvfs` or use `--cockpits` per workflow |
| `base shop catalog backup not found` | `shop_catalog_1710.json.bak` missing | restore/provide a user-owned `.bak`; commands write to output, not live |
| Compile cache misses/cold rebuild | compiler/config/code hash changed | expected for public v0.1; re-run; cache keys are not parity evidence |
| Parallel tests/DB locked | another process using temp/output dir | use fresh scratch dirs and close writers |
| Long path / non-ASCII path errors | Windows path limits/tool assumptions | use short ASCII workspace paths |
| Defender/AV throttling | scanning large generated payloads | exclude workspace if policy allows; keep sources read-only |
| `git` guard blocks a file | forbidden path/content/binary/secret | inspect violation path/rule; do not weaken guard; add reviewed allowlist only when justified |
| `pytest` not installed | tests use stdlib unittest | use `python -m modkit test unit` |
| `pycryptodome` import requested | old private examples, not public layer | public requirements omit it; private companion is outside repo |

## Diagnostic commands

```powershell
python -m modkit doctor --json
python -m modkit config show --json
python -m modkit packs validate <pack-dir>
python -m modkit overlay status --target <name> --target-root <dir>
python scripts/check_repo_hygiene.py --all
python scripts/check_repo_hygiene.py --history
python -m modkit test unit
```

## Pitfalls from the predecessor project (generalized)

- Do not mix IRs/runtime packs from different game versions; bindings will
  (and should) fail.
- Do not assume a skipped integration test passed; read the skip reason.
- Treat absolute paths in IR materials/manifests as relocation-sensitive;
  rebase only through the documented whitelist and update hashes.
- A compiler/code change intentionally changes cache keys; do not compare cache
  keys as parity proof.
- Old encrypted deployment scripts are not part of this project; live writes,
  process checks, and backups are the user's responsibility if they use other
  tools.
