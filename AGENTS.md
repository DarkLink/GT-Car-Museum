# Agent and maintainer rules

## Vehicle conversion principle — source-faithful

- Use the source game's assets, default states, and actual behaviour. Preserve
  the original model appearance. Do not beautify, patch, tune, or fit
  parameters by car name, car ID, or individual vehicle.
- Archive every locatable source resource and reference losslessly before
  conversion. Distinguish archived, converted, integrated, and unresolved
  entries. Keep unknown data, low-detail models, replacements, and inactive
  states. Record what is missing, the basis, and the applicable version.
- Shared format conversion, coordinate transforms, and unified target-engine
  rules may be reused. Reproduce source behaviour where supported. When
  evidence is missing, record the difference; do not guess parameters or borrow
  behaviour from unrelated cars.
- Verify lights, active aero, and effects separately against source meshes,
  conditions, control data, and target-engine entry points. Do not infer
  animation curves from a static state or reuse another feature's channel.
  Audit template content separately from generic runtime format.
- Keep GT5 and GT7 originals read-only. Source assets and game inputs are
  never committed or modified in place.

## Public repository boundary

- Never commit game assets, keys, saves, extracted data, screenshots, local
  paths, personal identifiers, reference packs, private companions, or build
  outputs. `local-plan/`, `workspace/`, `packs/`, and `private/` are ignored
  and guarded.
- Public code must not import, probe, load, or document a bypass to private
  companion code.
- The public VFS layer is plaintext `PVFS` only. Do not add in-repository key
  location, encryption, decryption, encrypted index/volume writing, RT05
  editing, or live deployment code. GT5 archive listing/unpacking is delegated
  to user-supplied external GTToolsSharp, which the public reader launches with
  `[gt5] key_dir` as its working directory; do not describe GT5 import as a
  plaintext-only path. It is intended for personal research and
  interoperability with copies users are authorized to use.
- New vehicle-specific narrative text (descriptions, dialogue, history pages),
  brand/dealer-slot reference tables, and baseline reference values belong only
  in a user-supplied non-public reference pack. Documented v0.1 exceptions are
  limited to: six vehicle names/pack labels and the historical feature matrix
  in `docs/known-issues.md` (and its Chinese mirror); allowlisted historical
  vehicle/brand identifiers, body-map/template/geometry branches, and fixed
  reference constants in source; and guard/test negative samples. Do not
  expand these exceptions without review, and do not claim all vehicle names or
  reference data are absent.
- Do not weaken the guard, allowlist, license headers, or CI to make a change
  pass. Every allowlist entry needs a reason, reviewer, and date. The
  `vehicle-specific-text` guard applies to code/config files, so Markdown
  documentation requires manual content review.

## Working agreements

- Prefer Python 3.12 and the cross-platform code paths; Windows is the
  supported integration platform.
- Run `python scripts/check_repo_hygiene.py --all` before committing, stage
  files explicitly, and never use `git add -A`.
- Use synthetic tests for CI. Integration tests must skip with a clear reason
  when their local configuration, pack, or plaintext fixture is missing.
- Never present a claim as in-game verification unless it was actually checked
  in-game. Offline readback, read-only parsing, and hypotheses are separate
  evidence levels.
