# Runbook

`Status: v0.1.0 · Public source tree (GT7 plaintext inputs; optional GT5 import via external GTToolsSharp)`

This runbook covers local preparation, compilation, and read-only checks. It
never instructs writing a live game installation or save data. GT7 target inputs
are plaintext `PVFS`; the retained GT5 import path is not plaintext-only and
requires user-owned GT5 inputs, user-supplied GTToolsSharp (.NET 10), and a
user-provided key directory (`key.json`). It is intended for personal research;
no keys or tools are included, and users are responsible for confirming that
their inputs, tools, and use are authorized in their jurisdiction.

## 1. Pre-flight

```powershell
python -m modkit config show
python -m modkit doctor --json
python -m modkit test unit
```

Record the environment/tool/font/pack versions for any release evidence.
`doctor` exits non-zero only on hard errors (unsupported Python/missing required
packages/unsafe compat paths/live-write flag); missing user inputs are reported
as info/warn with remediation hints.

## 2. Workspace setup

Recommended workspace layout (local, ignored by Git):

```text
<workspace>/
  data/modkit/{ir,registry,cache/gt5,build/gt7,checkpoints/gt7}
  data/cars/catalog.json
  data/gt7/plaintext.pvfs + *.raw
  packs/<pack-id>/            # local reference pack (never committed)
  baselines/ logs/ screenshots/ local-docs/ tools/ scratch/
```

Two ways to attach state:

- **Compat (read-only legacy data)**: point `workspace.data` at a legacy data
  root, `compat=true`, redirect `build.dir`/`gt5.cache_dir` outside that root.
  `doctor` rejects output paths inside the source data root.
- **Adopt**: copy the essential subset to the workspace and verify hashes:

```powershell
python -m modkit workspace adopt --source <source-data> --dest <workspace> --profile essential --dry-run
python -m modkit workspace adopt --source <source-data> --dest <workspace> --profile essential --rebase-paths --verify
python -m modkit workspace adopt --source <source-data> --dest <workspace> --profile essential --verify-only
```

The essential profile copies IR, registry, GT5 cache (excluding `indexes/`),
build manifests/CSVs, runtime pack, selected checkpoints (three release
checkpoints), full `diagnostics/wheel-motion`, six-car shop JSON pair, catalog,
and active reference run `batch.json` (+ readable preview). ACL-blocked items
are recorded in `adopt-report.json`; never treat them as copied. `--rebase-paths`
rewrites only whitelisted path fields and updates the materials hash. Optional
`--link REL` creates an NTFS junction for a source-relative subtree (Windows).

## 3. Prepare runtime/catalog/registry

```powershell
python -m modkit runtime build --out <workspace>/data/runtime-v1.zip --plaintext-archive <pvfs>
python -m modkit catalog build --out <workspace>/data/cars/catalog.json --plaintext-archive <pvfs>
python -m modkit registry build --out <workspace>/data/modkit/registry --reference-pack <pack-dir>
```

Runtime build needs template nodes in the plaintext archive and original
index/eboot hashes for `layout.json`. Registry build needs GT5 inputs/cache and
a catalog. All outputs stay in the workspace.

## 4. Compile

```powershell
# GT5 IR export for personal research (GT5 inputs + user-supplied GTToolsSharp/key directory + pack)
python -m modkit ir export --gen gt5 --cars <label> --ir-root <workspace>/data/modkit/ir --reference-pack <pack-dir>

# Single loose models
python -m modkit single <ir-dir> --color 1 --runtime-pack <zip> --out <out-dir>

# Batch preview (PVFS)
python -m modkit batch --cars <label>@1 --runtime-pack <zip> --reference-pack <pack-dir> --plaintext-archive <pvfs> --pack --audio --out <out-dir>

# Six-car packaging/verification (plaintext outputs)
python -m modkit six <batch-run-or-id> <output-name> --cockpits --build-dir <build-root> --out-dir <out-dir> --reference-pack <pack-dir> --plaintext-archive <pvfs> --runtime-pack <zip> [--previous-pvfs <pvfs>]
```

Outputs include loose payloads, `batch.json`/`deploy_manifest.json`,
`localization_patch.json`, shop JSON(+`.bak`), and plaintext PVFS volumes.
`--previous-pvfs` supplies the prior overlay state's plaintext VFS when a
refresh build retains `info` payloads; missing it produces a clear error.

`ir export --gen gt5` passes the configured key directory to external
GTToolsSharp for `listfiles`/`unpack`; public code contains no key-extraction or
decryption routines. Verify authorization for your inputs and tools before use,
and never commit keys or outputs.

## 5. Read-only overlay checks

`overlay-releases.json` is a local table created from your own release script
and checkpoints:

```powershell
python scripts/extract_overlay_releases.py --ps1 <overlay.ps1> --out <workspace>/overlay-releases.json --checkpoints <checkpoints-root>
python -m modkit overlay status --target <release-name-or-checkpoint> --target-root <target-dir>
python -m modkit overlay rehearse --target <release-name-or-checkpoint> --target-root <target-dir>
```

`status` only hashes files; `rehearse` copies to a temporary directory and
verifies there without modifying the target. There is no public `switch` or
`repair` command; live deployment is outside this repository.

## 6. Tests and audits

```powershell
python -m modkit test unit
python -m modkit test integration
python -m modkit parity normalize <file.json> --kind deploy_manifest
python scripts/verify_parity.py run <left.json> <right.json> --kind batch
```

For local integration, set required configs/pack/env (e.g.
`GTCM_TEST_SIX_RUN`/`GTCM_TEST_SIX_OUTPUT` for six-car output verification);
otherwise tests skip with a concrete reason. Any local-only companion parity
results stay outside Git and are not cited as public evidence.

### Pre-public secret scan

The CI gitleaks job runs only after a ref is pushed and does not close the
pre-publication scan gap. Before the first public push or release tag, run a
dedicated secret scan (gitleaks or TruffleHog) locally/privately over the full
candidate commit range and every ref intended for publication; record tool
version, command, and result outside Git. Repository guard and ad-hoc regex
scans are not a substitute. CI downloads a pinned official gitleaks CLI release
with checksum verification; keep that version/checksum current when updating CI.

## 7. Checkpoints and rollback

- Keep known-good copies of plaintext outputs/manifests/shop JSON in your
  workspace and record hashes in the local parity log.
- Public `overlay rehearse` tests a temporary copy; external tooling is
  responsible for game process checks, atomic replacements, shop/save backups,
  and repair.
- If a compat run is interrupted, do not write into legacy data; discard the
  scratch output and rerun in a fresh directory.

## 8. Incident/cleanup

- On unexpected secrets/assets in Git: stop, remove from history/index locally,
  rotate exposed credentials, and follow [SECURITY](../../SECURITY.md). Do not
  push to a remote.
- On a rights-holder or platform notice (copyright, trademark, or DMCA): do not
  post legal correspondence or private evidence publicly; preserve the notice,
  affected version/path, and authorization records locally; pause distribution
  of the challenged material and follow platform deadlines. Do not send a
  counter-notice or private/game data without maintainer/legal authorization.
- Delete only workspace scratch outputs/junctions you created; never delete
  original data/game/checkpoint directories.
