# Evidence and claims

`Status: v0.1.0 · Applies to: issues, docs, tests, and release notes`

The project separates four evidence levels. Every technical claim should make
its level clear; higher levels do not follow automatically from lower ones.

| Level | Name | What it means | Examples |
| --- | --- | --- | --- |
| 1 | **In-game verification** | Observed in a running game with the stated build/deployment and recorded conditions | Gameplay check of lights/cockpit/audio/shop on a specific build |
| 2 | **Offline readback** | Generated files decoded/re-read by independent parsers; hashes/structure verified | PVFS/node readback, payload SHA-256 comparison, DMSB/MDL4/CAR5 parse checks, shop JSON comparison |
| 3 | **Read-only parsing** | Original/source archives inspected without writing | SpecDB/MDL3/GPOS parsing, archive listing, source inventory hashes |
| 4 | **Hypothesis** | Inference, planned behaviour, or unverified assumption | "Expected to animate", planned compatibility, untested target version |

## Claim rules

- Never write "verified in-game", "works in game", or "100% complete" unless
  level 1 evidence exists for that exact build/feature. Public v0.1.0 testing
  is levels 2–3 only; it does not claim in-game acceptance.
- Do not describe the public toolkit or workflow as "plaintext-only": GT7
  target/VFS inputs are plaintext `PVFS`, but the retained GT5 import path invokes
  user-supplied `GTToolsSharp` with a user-provided key directory on user-owned
  PDIPFS/GT.VOL archives. State that dependency and that no keys/tools are bundled.
- Do not claim legal approval, a personal-research exemption, official
  compatibility, or authorization to redistribute outputs. Personal research
  describes intended use, not a legal conclusion; users confirm compliance for
  their jurisdiction.
- Separate model/texture/audio/lights/cockpit/shop/overlay claims; one passing
  subsystem does not prove the others.
- Record build/version, date, inputs/tools, and known gaps with each result.
- Unknown, missing, or inactive data stays explicit; do not fill gaps with
  guesses or borrow behaviour from other vehicles.
- A test skip or ACL `BLOCKED` item is not a pass; record its reason.
- Error messages/metadata-only matches are not byte-level equivalence evidence;
  L1 evidence requires matching payload bytes/hashes under the documented
  conditions.

## Public vs private evidence

Public documentation/release notes cite only public-layer checks (synthetic
tests, plaintext readback, public parity) and must not include private
companion statistics, batch/run IDs, internal milestone IDs, or local workspace
paths. Local companion/encrypted-container checks may be recorded in a local
parity log private column outside Git, clearly separated; do not present them as
public capabilities or evidence.

## Reporting template

```text
Claim:
Evidence level (1-4):
Commit / tool / game versions:
Inputs (user-supplied, hashed locally):
Command/procedure:
Observed result:
Known limits/skips/BLOCKED:
Date:
```
