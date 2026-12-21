# Provenance

This repository is a clean-history extraction and plaintext-layer refactor of
the vehicle-conversion pipeline developed in the local `GT7-Museum` repository
at snapshot `34dfb27694fd83ab751c07e1d91b3952cf4c6d21` (2026-12-21). Only
reviewed public-layer source, governance files, tests, and documentation are
included. The old repository's Git history, local workspace data, reference
packs, encrypted/RT05 helpers, screenshots, and game-derived files are **not**
part of this repository or its history.

## Scope correction and prior statements

An earlier internal note described the VFS layer as independently developed.
That statement was inaccurate: the old encrypted VFS/RT05 implementation had
been closely adapted from a third-party project for which no explicit license
was found and used key-location and re-encryption logic. Those modules are **not** included in
this repository. The public VFS implementation is a separate plaintext
container (`PVFS`) evaluated and fixed during P0. See "Public VFS candidate"
below.

## Public VFS candidate

The files now at `modkit/formats/gt7/vfs.py`, `modkit/formats/gt7/vfs_writer.py`,
and `modkit/tests/test_vfs.py` originate from the reviewed `public-vfs`
candidate in the old working tree, which was byte-identical to a sibling
`GT7-VFS-public` export. Their pre-license SHA-256 digests were:

- `vfs.py`: `e691c5e0b63590106aea084309b55bd7d137ea97e6f2058184d999fc0b1b8c75`
- `vfs_writer.py`: `497184fe9b56ebe82cf04731b48a177c64288473a6227085aa2fb910f8a4e935`
- `test_vfs.py`: `b4ad9e4940af8fc1a4786b0553dd4cff2637360a3c2bf6b77624b52bf689e142`

The candidate ships an independent plaintext `PVFS` container and only reads
uncompressed sibling `.raw` volumes. It does not parse encrypted game indexes,
locate keys, decrypt, or re-encrypt volumes, and it is not compatible with the
retail game's encrypted containers or in-game mounting.

The candidate's own release note disclosed that interface facts and black-box
comparisons were produced by the same implementer, without an independent
two-team clean-room process or legal certification. That limitation is
recorded here in full. The candidate is licensed under GPL-2.0-only together
with this repository. Legal review of its provenance and plaintext scope is a
release gate and is not implied by its inclusion.

## Generated text and reference data

Vehicle-specific narrative text (descriptions, dealer conversations, history
pages), brand metadata tables, dealer-slot reference data, baseline reference
values, and test expectations that existed in the old source were moved to a
local, non-public workspace pack (`<workspace>/packs/...`) and are loaded only
when a user supplies such a pack. They are not carried in the public tree as
narrative text or dedicated reference-data tables, subject to the documented
exceptions below and human content/provenance review.

**Documented exceptions (v0.1).** Claims that all vehicle-specific names and
reference data are absent would be inaccurate. The public tree retains:

- Six vehicle names/pack labels, brand names, color counts, tier/cockpit facts,
  and historical defect notes in the evidence matrix in `docs/known-issues.md`
  and `docs/zh-CN/known-issues.md`.
- Historical vehicle/brand identifiers, body-map/template conditions,
  material/geometry route names, and fixed reference constants in source kept
  for v0.1 byte parity; see "Frozen constants and template fragments" below.
- The vehicle-name guard pattern in `scripts/check_repo_hygiene.py` and the
  synthetic negative sample in `modkit/tests/test_hygiene.py` (both allowlisted).

Some of the old project's narrative text was written with AI assistance from
web-search information rather than verified verbatim source-game text. That
text was moved to the same non-public pack. It must not be represented as
original game text. Generated outputs may contain third-party or game-derived
content. Running this software does not by itself place its output under the
GPL; an output that constitutes a work based on the program may be covered by
the GPL. This project grants no rights to third-party game content. Do not
redistribute third-party material without authorization or another applicable
legal basis. Do not submit game-derived files to this repository.

## Public / private boundary

The public tree contains public-layer conversion logic: content pipelines, the
plaintext `PVFS` format layer, generic configuration, pack loading, tests, and
documentation. The GT7 and public `PVFS` paths accept plaintext inputs only.

The GT5 import path is different. `modkit/frontends/gt5/vol_reader.py` requires
a configured `[gt5] key_dir` and launches the user-supplied external
`GTToolsSharp` process (`listfiles`/`unpack`) with that directory as its
working directory, so the external tool can read the user's `key.json` and
list/unpack archive entries. Public Python code does not parse, copy, or bundle
keys and implements no key-location, ChaCha20/Salsa20, or archive-decryption
logic itself; the external tool performs archive access. This is not a
plaintext-only chain, and no legal conclusion about the external tool, keys, or
game terms is implied. The GT5 import path is intended for personal research and
interoperability with copies the user owns or is authorized to use.

Outside that external subprocess boundary, the public code contains no
key-location implementation for game executables, no ChaCha20/Salsa20
encryption/decryption or encrypted-container authoring implementation, no
encrypted GT7 index/volume writing, no RT05 editing, and no live game
deployment. Any local companion for private operations is outside this
repository and is never imported, probed, or loaded by public code.

## File-level provenance register (v0.1.0)

| Area | Origin and review notes |
| --- | --- |
| `modkit/frontends/gt5/vol_reader.py`, `specdb.py` | Adapted from the old pipeline. Launches user-supplied external GTToolsSharp (with `[gt5] key_dir` as working directory) for GT5 PDIPFS/GT.VOL `listfiles`/`unpack`; no keys or tools are bundled. GT5 import is intended for personal research and compatibility with copies you own or are authorized to use. |
| `modkit/frontends/gt5/mdl3.py`, `txs3_ps3.py`, `car5_be.py`, `factory_paint.py`, `variation.py`, `source_inventory.py`, `export_ir.py` | Adapted from the old pipeline. Personal local paths removed; localization display-name and provenance-header templates moved to the local pack. |
| `modkit/formats/gt7/{dmsb,mdl4,txs3}.py` | GT7 format parsers/writers from the old `pipeline` folder, relocated and re-imported. Reviewed as independent reverse-engineering work; third-party names and tool formats are acknowledged in `THIRD_PARTY_NOTICES.md`. |
| `modkit/formats/gt7/{vfs,vfs_writer}.py`, `modkit/tests/test_vfs.py` | Reviewed public VFS candidate described above; GPL-2.0-only headers added. |
| `modkit/formats/gt7/{dmsb_writer,bc7,catalog}.py` | DMSB writer and two BC7/swizzle helpers extracted from the old PoC; the rest of that PoC was discarded. Catalog extractor is new for the public plaintext workflow. |
| `modkit/targets/gt7/**` | Adapted from the old pipeline. Encrypted VFS/RT05 calls removed; plaintext inputs, config, pack loading, and new output parameters added. Historical per-vehicle reference branches are frozen for v0.1 parity and documented under "Frozen constants and template fragments" below. |
| `modkit/{config,workspace,paths,doctor,cli,packs,parity,overlay,generations}.py`, `scripts/**`, and new tests | New public-layer code written for this repository. |
| `docs/**`, governance files | New documentation summarizing verifiable format/interoperability facts; no six-car narrative text, dealer-slot/reference data tables, local hashes, or screenshots were copied from the old repository. `docs/known-issues.md` and its Chinese mirror retain the six vehicle names/pack labels and a historical feature matrix as a documented exception. |
| AI assistance | Claude Code assisted with refactoring, tests, and documentation. Maintainer review and the legal review gate remain required. |

## Frozen constants and template fragments (v0.1.0)

To keep deterministic payload bytes identical to the frozen predecessor
baseline, v0.1 retains the fixed constants, template fragments, and historical
per-vehicle compatibility branches below. They are format constants, template
bytecode/table values, or vehicle/material route identifiers; they are not
narrative text, reference tables, or game assets. The per-vehicle sections are
the known v0.1 historical reference exceptions. This register covers the
constants and fragments identified by the release review; other numeric layout
values in the parsers and builders are format facts documented in code and
`docs/reference/gt7.md`. `scripts/hygiene_allowlist.toml` records the related
file/rule exceptions with reviewer and date. This register states the evidence
visible in this repository and in maintainer-held predecessor records; it is
not a legal opinion. Maintainer provenance/content sign-off and legal review
remain release gates.

### `ZERO_BONE_P138` — `modkit/targets/gt7/mdl4_builder.py`

- **What it is:** A 32-byte (64-hex-character) constant written by
  `_assemble_mdl4` as the `p138` section of each generated 0-bone standalone
  `4LDM v0x25` body/wheel payload and included in its section-size calculation.
- **Basis / source evidence:** The code comment says it is a "minimal 0-bone
  p138 bytecode verified from official 0-bone 4LDM wheel binaries" that returns
  cleanly for init (`+0x00`), callback 1 (`+0x04`), and callback 2 (`+0x10`).
  A maintainer-held predecessor handover note describes `p138` as a 28-byte
  return stub, whereas the public constant is 32 bytes (the last four bytes are
  zero); confirm whether those four bytes are alignment padding. No source
  wheel binary, extraction script, or verification log is included in this
  repository.
- **Why v0.1 needs it:** Standalone bodies and wheels are assembled without a
  donor skeleton; the generated `p138` section must satisfy the layout and
  match the frozen reference bytes.
- **Alternatives / v0.2 plan:** Derive the zero-bone `p138` section from a
  user-supplied runtime template or pack-provided bytecode, or generate it from
  a documented VM emitter, then re-baseline. Keep the current literal only for
  v0.1 byte parity.
- **Review status:** **Provenance unconfirmed in the repository record (open
  release-review item).** Locate the source wheel samples and derivation record,
  resolve the 28-byte versus 32-byte discrepancy, and obtain maintainer/legal
  confirmation before release.

### `GPB_VFS_PATH` — `modkit/targets/gt7/compile_gt7.py`

- **What it is:** The in-game VFS path of the GT7 `GPB4` archive containing the
  DMSB tables (`dmsdata/<64-hex>.gpb`), imported by `catalog.py`,
  `batch_checks.py`, `batch_volume.py`, `audit_overlay.py`, `six_car.py`, and
  `state_audit.py`.
- **Basis / source evidence:** Predecessor Phase 0 notes identify this path as
  the `dmsdata` GPB4 archive observed in the GT7 v1.71 (`CUSA24769`) baseline
  (311 DMSB tables). It is a game path identifier, not a key, credential, or
  local fingerprint. How the 64-hex filename component was generated is not
  documented in this repository.
- **Why v0.1 needs it:** Batch compilation, catalog extraction, and read-only
  audits must locate and update the same archive as the frozen reference build.
- **Alternatives / v0.2 plan:** Discover the GPB4 archive by format/content in
  the user-supplied plaintext input, or make the path a version-profile/pack
  setting; retain the v0.1 literal for parity.
- **Review status:** Source is a factual game-path observation; maintainer
  should retain the baseline index evidence, and legal review of publishing the
  in-game path identifier remains pending. It is not a secret.

### `_room_program` template fragments — `modkit/targets/gt7/cockpit.py`

- **What it is:** Fixed byte fragments used to validate and rewrite the
  `car/0001/0102/interior` donor template before GT5 mirror geometry is bound:
  - `tail = bytes.fromhex('3e 19 00 3b 4b 00 50 00 0f 47 00')`: expected
    11-byte VM suffix of a 66-byte `GTBE_INTERIOR_SHADOW` program (encodes a
    draw of mesh 75 / material 80 in bone slot 25 and the end markers).
  - `bytes.fromhex('3b 4f 00 51 00 00')`: expected 6-byte start of the
    `GTBE_LEFT_SIDE_MIRROR` VM (draw of mesh 79 / material 81).
  - `bytes.fromhex('3b 4b 00 50 00 00')`: 6-byte VM written into the empty
    `GTBE_ROOM_MIRROR` slot (draw of mesh 75 / material 80).
  - The rewrite also reduces the shadow VM size from 66 to 57 bytes
    (`size - 9`), writes float `5.0` at `shadow+48`, copies 40 bytes from mesh
    slot 79 to slot 75 and 56 bytes from the left-side model row to the room
    row, and sets `room+72` to slot 75's bounds; guards include `src+8 == 17`
    and a zero-filled byte range from the room VM to the side-mirror VM.
  - The code comment says slot 75 held an unused template wiper shadow and
    that the GT5 shadow is supplied separately; GT5 mirror groups map through
    `_MIRRORS` (selectors `0x43/0x44/0x45`, slots `75/79/80`, CAR5 anchors
    `34/37/40`).
- **Basis / source evidence:** The donor template path is selected in
  `batch_volume.py` (`car/0001/0102/interior`); a maintainer-held predecessor
  handover note 09 describes using a disabled template slot for the interior
  mirror and drawing the source shadow separately. The exact byte sequences
  and slot/material IDs are empirical observations of the GT7 v1.71 donor
  template; no template binary or capture log is included in this repository.
- **Why v0.1 needs it:** GT5 interior mirror geometry must be attached to the
  native GT7 interior template without renumbering later draws; the validation
  rejects unrecognized template variants instead of emitting corrupt VMs.
- **Alternatives / v0.2 plan:** Parse or probe the donor VM to locate an empty
  slot and eligible material, emit draw commands through a VM emitter, and move
  slot/selector/anchor mapping into a versioned template profile or pack;
  re-baseline afterwards.
- **Review status:** Template-derived empirical fragments; retain the donor
  template identity/hash and capture notes locally; maintainer/legal
  confirmation pending. Short fragments are below the guard's 64-hex
  `long-hex` threshold, so they are covered only by manual review.

### Related cockpit VM constants — `modkit/targets/gt7/cockpit.py`, `modkit/formats/gt7/mdl4.py`

- **What they are:** `_live_programs` and `validate_programs` expect the
  `GTBE_INTERIOR` fourth-pass tail
  `46 5c0000 5c0100 5c0200 5c0300 47 00` and require the program to start with
  `0x46 0x55` plus `COCKPIT_SETUP_PAYLOAD`. `COCKPIT_SETUP_PAYLOAD` in
  `modkit/formats/gt7/mdl4.py` is
  `struct.pack('<HB4fB', 1, 8, 0.0, 0.0, 0.0, 1.0, 0x50)`. `_draw_stream`
  emits opcodes `0x46`, `0x55`, `0x35 0x1c 0x00`, `0x3e`, `0x3b`, `0x0f`,
  `0x47`, and a terminator.
- **Basis / source evidence:** `mdl4.py` comments that this exact setup
  precedes the 787B cockpit's normal draw stream; `test_premium_surfaces.py`
  checks serialization and the tail rewrite on synthetic data. The values are
  empirical GT7 interior template/VM facts; no template binary is included in
  this repository.
- **Why v0.1 needs it:** The rebuilt cockpit must preserve the template's
  fourth pass table, steering-bone scope, and setup instruction to remain
  compatible with the native interior program.
- **Alternatives / v0.2 plan:** Emit these through a parsed VM assembler and
  derive the setup payload/pass tail from the selected donor template.
- **Review status:** Template-derived; maintainer/legal confirmation pending.
  These values do not trigger the `long-hex` guard. Public tests do not cover
  `_room_program`; add synthetic coverage.

### Per-vehicle body-atlas branches — `modkit/targets/gt7/body_textures.py`

- **What they are:** `BodyAtlas` selects two compatibility atlases by exact
  vehicle label (`furai_concept_08__gt5`, `dome_zero_78__gt5`) and rejects all
  other labels. The branches control the primary diffuse map (`4` for the DOME
  vehicle, `8` otherwise), base fill and expected map size (`1024x512` versus
  `1024x1024`), the default charcoal tint `(0.46, 0.48, 0.51)` on the non-DOME
  primary map when no factory paint is supplied, the `canopy` detail path for
  texture `12` (`256x128`, composited over charcoal), the non-DOME `tid == 0`
  constant-UV ramp handling, the DOME front-wheel-arch triangle filter (model
  bounds `|x| > 0.65`, `|z - front_z| < 0.39`; texture window
  `94 <= u < 184`, `v < 137`, alpha `< 64`), and the DOME wiper-base decal bake
  (`tex_012`, projected onto the main diffuse map). Mesh/material slot numbers
  used in `bind` and `bind_ground` are donor template layout values, not
  vehicle-name branches.
- **Basis / source evidence:** Code comments describe each observation (for
  example the Furai map as a grayscale paint multiplier, the canopy map, and
  the DOME front-arch cutout and wiper base). The branch code is unchanged from
  the predecessor snapshot recorded at the top of this file, apart from SPDX
  headers and package imports. Maintainer-held experiment history records the
  offline observations and pinned face/pixel expectations; no public test
  exercises these branches. `single_vehicle.AutomaticAtlas` disables them and
  builds a generic atlas, showing that part of the flow is already independent
  of these branches.
- **Why v0.1 needs it:** These branches determine triangle counts, texture
  layout, and pixels for the two study-vehicle reference builds; changing them
  changes deterministic payload bytes and breaks parity.
- **Alternatives / v0.2 plan:** Move per-vehicle atlas parameters (primary
  texture ID, size, tint, cutout predicate windows, decal bake source and
  target) into the reference pack or a per-vehicle profile; generalize
  `AutomaticAtlas`; update the baseline in v0.2.
- **Review status:** Historical empirical compatibility branches; maintainer
  content sign-off and legal review pending. `scripts/hygiene_allowlist.toml`
  allows the `vehicle-specific-text` rule for this file; no narrative text or
  reference tables are present.

### Per-vehicle material branches — `modkit/targets/gt7/mdl4_compiler.py`

- **What they are:** Three branches selected by `atlas` flags set in
  `BodyAtlas` from the vehicle labels and profiles above:
  - `atlas.canopy` (Furai canopy profile): materials `orig_mi` 15 and 16 must
    be in the glass bucket with `gt5_diffuse == 12`; they are reclassified to
    paint.
  - `atlas.omit_splitter_glow` (Furai ground-v2/canopy profiles): a material
    name containing `|GT_DAY|Furai_H1_OC_Add_pPlane23|` must use shader `CAdd`,
    diffuse `5`, exactly `48 * 3` indices, `y` max `<= 0.10`, and `z` max
    `<= -2`; it is routed to `unresolved_additive` and omitted.
  - `atlas.finishing and atlas.dome` (DOME finishing profiles): material
    `orig_mi == 22` with 15 indices and diffuse `12` is routed to
    `baked_decal` and passed to `BodyAtlas.bake_wiper_base`.
- **Basis / source evidence:** Comments in `mdl4_compiler.py` and
  `body_textures.py` explain the observed material/geometry behaviour; the
  branch code is unchanged from the predecessor snapshot recorded at the top of
  this file, apart from SPDX headers and imports. Maintainer-held predecessor
  history records the empirical runs (including removal of the Furai splitter
  glow and the DOME wiper-base bake) and offline face/pixel checks. No public
  test exercises these branches.
- **Why v0.1 needs it:** These branches decide which triangles reach each
  material bucket and whether a decal is baked; changing them changes
  deterministic geometry/atlas bytes and breaks v0.1 parity.
- **Alternatives / v0.2 plan:** Replace with pack-driven material rules
  (material index/name, expected counts/bounds, action) and explicit per-vehicle
  atlas parameters; re-baseline in v0.2.
- **Review status:** Historical empirical compatibility branches; maintainer
  content sign-off and legal review pending. The allowlist entry covers the
  `vehicle-specific-text` rule for this file at file/rule level.

### Donor-template references and minor fixed values

- **What they are:** The GT7 `car/0001/0102/...` donor template path (selected
  in `compile_gt7.py`, `batch_volume.py`, `runtime_pack.py`,
  `single_vehicle.py`, `audit_overlay.py`, and documented in
  `mdl4_compiler.py`), the 13-byte `GTBE_BODY` fragment
  `56030002020010003b23005b00` checked in `mdl4_compiler.py` to confirm the
  native low-cockpit draw, the `0x1f418` shared texture-table pointer value used
  as a default in `mdl4_compiler.py` and verified in `mdl4_builder.py`, and
  comments naming `787B` (and `Countach` in `specdb.py`) as template/reference
  vehicles.
- **Basis / source evidence:** These are GT7 v1.71 donor-template layout
  observations. `mdl4.py` and `mdl4_compiler.py` comments name the 787B
  interior/body layout; a maintainer-held predecessor note 09 records the
  low-cockpit fragment. The template payloads are not included in this
  repository.
- **Why v0.1 needs it:** v0.1 compiles against this verified donor template and
  validates expected native runtime fragments before modifying them; changing
  the path or constants would require a new template/baseline.
- **Alternatives / v0.2 plan:** Make the donor template identity/path and
  parsed runtime offsets explicit inputs; derive the low-cockpit check and
  shared pointer from the template; remove hardcoded vehicle-name comments.
- **Review status:** Template-derived/empirical; maintainer content sign-off
  and legal review pending. `787B`, `Countach`, and `car/0001/0102` are not
  matched by the current `vehicle-specific-text` guard, so they require manual
  review. Fixed template slot maps (for example `HQ_*_TEMPLATE_SLOTS`,
  `RACE_*_TEMPLATE_SLOTS`) are part of the same template-layout dependency.

### Allowlist and guard coverage

`scripts/hygiene_allowlist.toml` records file/rule-level exceptions with a
reviewer and date. The two 64-hex constants above use exact `match` literals;
the per-vehicle branch files are allowlisted for `vehicle-specific-text` as a
whole-file rule; public-VFS naming exceptions are separately covered by the
`legacy-encrypted-vfs-api` rule (see "Public VFS candidate" above). In
candidate scans, `vehicle-specific-text` is applied only to code/config
suffixes (`.py`, `.toml`, `.yml`, `.yaml`, `.cfg`, `.ini`, `.ps1`, `.sh`), not
to `.md` documentation; it also does not match `787B`, `Countach`, or
`car/0001/0102`. Short fixed values and hex fragments below the guard's 64-hex
threshold (`COCKPIT_SETUP_PAYLOAD`, the `_room_program` fragments, or
`56030002020010003b23005b00`) are not detected by `long-hex`. These cases rely
on manual content review. The most explicit provenance gap is
`ZERO_BONE_P138`: its comment cites external wheel binaries, but no sample or
derivation log is recorded, and the predecessor note gives a different size.

Other allowlisted literals are outside this register: the two frozen GLB
generator strings keep the legacy repository name to preserve GLB bytes (rename
planned for v0.2), and the public-VFS naming exceptions retain the plaintext
delta-volume helper name without encryption parameters.

## Third-party references

The pipeline interoperates with or refers to projects listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No source code from RyGT,
GT5-Recomp, ps3recomp, GTToolsSharp, vgmstream, PDTools, or GTSpecDB is copied
into this repository, and no third-party binaries or game assets are bundled.
