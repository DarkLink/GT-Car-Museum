# Design notes

Architecture and policy decisions are recorded as short, dated notes. They
describe rationale and boundaries; they are not a substitute for code, tests,
or legal advice.

| Note | Status | Topic |
| --- | --- | --- |
| [0001-license-and-provenance](0001-license-and-provenance.md) | accepted | GPL-2.0-only, public plaintext boundary, public-vfs provenance, pack/private separation |

Note 0002 (overlay delta volume and ID allocation) is planned/optional for a
later release; public v0.1.0 documents the plaintext PVFS and registry
behaviour in [reference/gt7](../reference/gt7.md) and
[vehicle-ir](../architecture/vehicle-ir.md).

## Adding a note

Use `NNNN-short-title.md`, include status/date/context/decision/consequences,
and link related docs. Avoid local paths, hashes, six-car narrative text, or
anti-circumvention details.
