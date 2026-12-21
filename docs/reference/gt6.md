# GT6 reference (planned source)

`Status: research/placeholder · Not implemented in v0.1.0`

Gran Turismo 6 is planned as a future source frontend (v0.3 direction). No GT6
code, data, keys, or tools are included in this repository. This page records
the public research status without local paths or extracted game content.

## Known scope from local research

- A local prototype investigated GT6 archive/package extraction, MDL3
  variants, SpecDB tables, and patch/update workflows.
- Exported sample vehicles were used to study differences from GT5 (model
  formats, LOD/quality tiers, texture/audio variants, updated databases).
- GT6 tables/databases use a larger schema set than the GT5 subset; research
  notes describe dozens of tables and a generic-car dataset with many rows.
- Update/patch chains and encrypted package formats exist in the ecosystem;
  handling them would require user-supplied inputs you are authorized to use and external tooling. **No keys,
  package extraction keys, or local prototypes are part of this repository.**

## Planned integration

1. Sanitize/backup local prototype research; remove keys/local paths from any
   archive.
2. Implement `frontends/gt6` with the Frontend contract (see
   [adding a source game](../guides/adding-a-source-game.md)) and shared PS3
   helpers where verified.
3. Emit IR (v1.0 compatibility first, then v1.1/v2 fields) and close an offline
   single-vehicle loop before expanding coverage.
4. Add synthetic parser fixtures and explicit local integration skips.
5. Document verified format facts only; unknown/unresolved fields remain
   marked.

## Status table

| Area | Status |
| --- | --- |
| GT6 frontend module | Not present |
| GT6 archive/DB extraction | Research only; not in public tree |
| GT6 → IR export | Planned |
| Tests | None in public v0.1.0 |
| Keys/keysets/tools | Never included; user-supplied external only if/when documented |
