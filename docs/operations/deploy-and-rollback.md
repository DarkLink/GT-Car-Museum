# Deploy and rollback (protocol guidance)

`Status: external/manual guidance · Public layer has no live-write path`

> The public repository has no live deployment path. It does not write a game
> installation or save data, and its CLI exposes no `switch`/`repair`/live
> write command. This page describes generic safety rules for a user who uses
> independent external tooling; it is not a public feature or verification
> claim.

## Scope boundary

| Operation | Public layer | External/local tooling |
| --- | --- | --- |
| Compile payloads/PVFS preview/localization patch/shop JSON | Yes | — |
| Read-only overlay `status`/`rehearse` (temporary copy) | Yes | — |
| Modify live game contents/shop/saves | **No** | User's own tools/manual process |
| Back up/restore saves | **No** | User/manual process |

## Safety protocol (for external deployment)

1. **Freeze inputs**: record commit/tool versions, target paths, hashes of
   compiled payloads, base manifest, shop base/backups, and save backups.
2. **Verify idle state**: ensure the game process is not running before any
   replacement; never replace files while the game or launcher holds them.
3. **Stage and validate**: copy new files to a temporary/pending directory on
   the same volume; verify hashes and manifest consistency before replacing.
4. **Replace in safe order**: keep old files/backup until the new set verifies.
   Publish/commit manifests last so an interrupted switch can be identified.
5. **Shop/save handling**: back up plaintext shop JSON (`.bak`) and saves
   separately; restore from the correct base on rollback.
6. **Verify**: compare hashes and perform user-level readback; record evidence
   level honestly. A successful status/hash check is not in-game verification.
7. **Rollback**: restore the previous verified file set/manifest/shop/save
   backups from a known-good checkpoint; re-verify hashes.

## Public read-only rehearsal

Public `overlay rehearse --target <name> --target-root <dir>` requires the
current target to match the local release table, copies the referenced files to
a temporary directory, verifies hashes there, then verifies the live target
remains unchanged. It never writes the target. If the release table/checkpoints
are missing or hashes mismatch, fix the local metadata rather than bypassing
checks.

## What not to do

- Do not rerun old scripts that delete live indexes without checking the running
  game or without removing related delta volumes; they are intentionally not
  part of this repository.
- Do not copy encrypted game containers, game files, or save data into the
  repository or any public issue/PR.
- Do not claim the public toolkit deployed or validated a live installation,
  is officially compatible, is an authorized mod, or produces a directly
  deployable game patch. The retained GT5 import path relies on user-supplied
  external tools and is for personal research on user-authorized inputs.
