# Parity verification template

`Status: v0.1.0 process/template · Local logs stay outside the repository`

Use this template for a local parity record only. Fill it outside Git; do not
commit or publish hashes, paths, batch IDs, private-companion results, or local
workspace details. Public release notes and docs cite only explainable
public-layer evidence from the Public result column.

## Record header

```text
Date:
Final commit (full hash):
Repo/branch:
Workspace (local only):
Environment: OS, Python, package/tool/font versions, pack content hash
Inputs: hashes of user-supplied plaintext GT7/GT5/runtime/catalog state (GT5 import uses user-supplied GTToolsSharp + key directory; not plaintext-only)
Old archive snapshot/HEAD (if applicable):
Conclusion: PASS/FAIL/PARTIAL; open release gates
```

## Public-layer verification matrix

| Area | Public result | Evidence / notes |
| --- | --- | --- |
| Repository hygiene/boundary | | guard `--all`/`--history`, dedicated local/private secret scan before first push (CI scans only after push), file audit |
| Compile/imports | | compileall, unit imports from arbitrary cwd |
| Synthetic unit tests | | unit count/result; includes public-vfs 19 |
| Local integration tests | | public-layer result; skips/BLOCKED reasons recorded |
| IR export | | payload/hash equality; materials path caveat |
| Registry/catalog rebuild | | JSON/SQLite logical equality; field comparison notes |
| Single-vehicle compile | | model hashes + report normalization |
| Batch/six-car plaintext previews | | payloads, slots/model codes/audio/brands, shop JSON, localization patch, PVFS readback |
| Regression set | | selection result, payloads, slots/model codes |
| Determinism | | double-run artifact hashes |
| Clean clone/first use | | install/doctor/unit/guard/docs commands |
| public-vfs re-golden | | candidate hashes/tests/diffs; provenance/legal review record status (distinguish maintainer-reported feedback from written sign-off) |

## Normalization checklist

- [ ] Public payload bytes/SHA-256 are never normalized.
- [ ] Metadata normalization uses declared rules only (overlay paths,
      run/compiler keys, absolute/random paths, PVFS-only fields, materials path
      hash caveat, zip timestamps, SQLite page layout).
- [ ] Pack/localization strings, slots/model codes/audio, stats/gaps, shop
      order, payload hashes preserved.
- [ ] Public PVFS previews are verified by public readback/structure; they are
      not compared by encrypted-container byte equality.
- [ ] Skips/BLOCKED items listed with reason; none reported as passed.
- [ ] Local-only companion results, if any, remain outside Git and separate from
      public evidence.

## Sign-off

```text
Automated verification performed by:
Maintainer review/sign-off:
Legal review record (date, scope, conditions, reviewer; distinguish maintainer-reported counsel feedback from written sign-off):
Residual risks accepted by / date:
Open items/follow-ups:
```
