## Summary

<!-- What changed and why? -->

## Verification

- [ ] `python scripts/check_repo_hygiene.py --all`
- [ ] `python -m modkit test unit`
- [ ] `python -m compileall -q modkit scripts`
- [ ] Integration tests run or skipped with a stated reason:
- [ ] For a source-generation or shared-classifier change: parity matrix row(s)
      in `docs/guides/source-generation-parity.md` updated, positive/negative
      synthetic tests added, and assembled-output/cross-table readback checked.

## Boundary checklist

- [ ] No game assets, keys, saves, extracted data, screenshots, local paths,
      or generated outputs are committed.
- [ ] No vehicle-specific text/reference data was added to the public tree.
- [ ] No key-location, encryption/decryption, encrypted index/volume writing,
      RT05 editing, or live-deployment code was added.
- [ ] Commits include DCO `Signed-off-by:` and SPDX headers on new source.

## Notes for reviewers

<!-- Any byte-level parity, legal-review, or provenance implications? -->
