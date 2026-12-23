# GT4 reference (placeholder)

`Status: placeholder · No verified implementation`

Gran Turismo 4 is a possible future source generation. Only a local ISO was
available for research; no verified extraction/conversion pipeline exists.
This page intentionally makes **no format claims** for GT4 data structures,
compression, models, textures, audio, or databases until they are verified
against samples you own or are authorized to use and documented with evidence.

## Current state

| Area | Status |
| --- | --- |
| Generation table entry | `gt4` prefix `94` reserved in `modkit/generations.py` |
| Source frontend | Not implemented; no placeholder module in v0.1.0 |
| IR export | Not implemented |
| Tests/fixtures | None |

## Research principles

- Archive locatable source resources losslessly before any conversion.
- Distinguish read-only parsing, offline readback, in-game verification, and
  hypothesis.
- Record unknown/unresolved data and missing evidence rather than guessing.
- Do not publish game assets, extracted content, keys, or local paths.
- When implementation starts, carry forward the GT5 invariants through
  [source-generation parity](../guides/source-generation-parity.md).

See [roadmap](../roadmap.md) and [adding a source game](../guides/adding-a-source-game.md).
