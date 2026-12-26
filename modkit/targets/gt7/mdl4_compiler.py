#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
Compile GT5 Museum Vehicle IR 3D geometry (glTF 2.0 .glb) and CAR5 metadata
into valid GT7 MDL4 (4LDM v0x25) body/wheel models and CAR5 info files.

Design notes:
- Uses clean single-stream (stream=0), embedded (voff!=0), triangle-list (et=0)
  template slots inside a verified GT7 MDL4 donor container (e.g. car/0001/0102).
- Collapses all unused donor exterior meshes (GTBE_BODY & GTBE_SS_BODY, plus
  donor FIX1..FIX4 / NONBLUR / BLUR wheel meshes) by zeroing draw range counts,
  so zero donor exterior geometry remains while preserving interior/cockpit meshes.
- Translates wheel-origin GTM_SUSPENSION_{FL,FR,RL,RR} brake/caliper submeshes from
  local (0,0,0) to each corner's real axle/tread/hub coordinate so brake hardware
  sits inside the four wheels rather than floating at the origin.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4, txs3 as gt7_txs3

# Re-export existing compiler entry points for callers that build one resource at a time.
from .mdl4_mesh import (
    align_up, _read_accessor, _compute_smooth_normals, _compute_tangents,
    _pack_snorm_10_10_10_2, pack_vertices_for_fvf, _patch_mesh_entry_with_buffers,
    _sanitize_single_stream_descriptors, _collapse_mesh_ranges_r2, _HIDDEN_MIN, _HIDDEN_MAX,
    _collapse_mesh_ranges, _scale_mesh_in_place_to_bbox, _merge_bucket_geometry, _short_draws,
)
from .mdl4_geometry import (
    _window_surface, _atlas_uv, _decal_uv, _classify_gt5_material, _suspension_corner_offset,
    load_glb_buckets,
)
from .mdl4_wheels import (
    _wheel_groups, load_wheel_front_rear, wheel_branch, race_wheel_states,
    compile_wheel_mdl4_r2_control, compile_wheel_mdl4, compile_race_wheel_mdl4,
    retire_wheel_geometry, _retire_wheel_buffers,
)
from .mdl4_auxiliary import (
    _source_hulls, set_shadow_plane_y, _proxy_ellipsoid_geometry, _write_aux_slot,
    _merge_body_proxy_geometry, _caster_digest, _build_non_legacy_proxies, build_body_proxies,
    _AUX_VERIFY_GROUPS, verify_aux_passes,
)
from .mdl4_retirement import (
    _reuse_retired_buffers, retire_body_geometry, retire_unused_car_images, retire_body_streams,
)
from .car5_compiler import (
    _write_part_box, source_tail_boxes, _driving_cameras, _source_driver, compile_car5_info,
)


# Release policy from Round #5. See race_sizes.py for native distribution.
PROJECT_RACE_BODY_BUDGET = 14_500_000


def resolve_cross_model_duplicates(
    race_bytes: bytes,
    interior_bytes: bytes,
    race_slots: Sequence[int] = (81, 105),
    interior_slots: Sequence[int] = (16, 35),
    *,
    tolerance: float = 0.0001,
    bias: float = 0.001,
) -> tuple[bytes, dict]:
    """Bias near-coincident exterior race triangles outward from the cabin.

    GT5 race bodies and independent cockpits are compiled separately and share
    door/mirror/roof shell triangles within 0.1 mm. In cockpit view both draws
    z-fight. Moving only the race-body copies slightly outward keeps exterior
    geometry intact while letting the cockpit surface win depth.
    """
    race = gt7_mdl4.parse_mdl4(race_bytes, None)
    interior = gt7_mdl4.parse_mdl4(interior_bytes, None)
    interior_tris = []
    interior_points = []
    for slot in interior_slots:
        mesh = interior.decode_mesh(slot)
        if mesh is None:
            continue
        tris = mesh.positions[mesh.indices.reshape(-1, 3)].astype(np.float32)
        interior_tris.append(tris)
        interior_points.append(mesh.positions.astype(np.float32))
    if not interior_tris:
        return race_bytes, {'matched': {}, 'skipped': True}
    itris = np.vstack(interior_tris)
    center = np.vstack(interior_points).mean(axis=0)
    icen = itris.mean(axis=1)
    # Spatial buckets keep near-duplicate search linear for body meshes.
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, c in enumerate(icen):
        key = tuple(np.floor(c * 200.0).astype(int).tolist())
        buckets.setdefault(key, []).append(i)
    buf = bytearray(race_bytes)
    matched_counts: dict[str, int] = {}
    for slot in race_slots:
        mesh = race.decode_mesh(slot)
        if mesh is None:
            continue
        tris = mesh.positions[mesh.indices.reshape(-1, 3)].astype(np.float32)
        if not len(tris):
            continue
        rcen = tris.mean(axis=1)
        rnrm = mesh.normals.reshape(-1, 3)[mesh.indices.reshape(-1, 3)].mean(axis=1)
        rnrm_len = np.linalg.norm(rnrm, axis=1, keepdims=True)
        rnrm = np.divide(rnrm, np.maximum(rnrm_len, 1e-6))
        matched = []
        for i, c in enumerate(rcen):
            key = tuple(np.floor(c * 200.0).astype(int).tolist())
            hit = None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                            if np.linalg.norm(icen[j] - c) > tolerance:
                                continue
                            # same plane orientation and near-identical corners
                            a = itris[j]
                            b = tris[i]
                            if min(np.max(np.abs(a - b[[0, 1, 2]])),
                                   np.max(np.abs(a - b[[1, 2, 0]])),
                                   np.max(np.abs(a - b[[2, 0, 1]]))) > tolerance:
                                continue
                            # compare face normals
                            na = np.cross(a[1] - a[0], a[2] - a[0])
                            nb = np.cross(b[1] - b[0], b[2] - b[0])
                            if np.linalg.norm(na) < 1e-12 or np.linalg.norm(nb) < 1e-12:
                                continue
                            if np.dot(na, nb) / (np.linalg.norm(na) * np.linalg.norm(nb)) < 0.9:
                                continue
                            hit = i
                            break
                        if hit is not None:
                            break
                    if hit is not None:
                        break
                if hit is not None:
                    break
            if hit is not None:
                matched.append(i)
        if not matched:
            continue
        matched_counts[str(slot)] = len(matched)
        delta = np.zeros_like(mesh.positions)
        counts = np.zeros((len(mesh.positions), 1), dtype=np.float32)
        idx_tri = mesh.indices.reshape(-1, 3)
        for i in matched:
            n = rnrm[i]
            if np.dot(n, rcen[i] - center) < 0:
                n = -n
            for vi in idx_tri[i]:
                delta[vi] += n * bias
                counts[vi] += 1
        pos = mesh.positions.astype(np.float32).copy()
        pos += delta / np.maximum(counts, 1)
        idx = mesh.indices.reshape(-1).astype(np.uint32)
        _patch_mesh_entry_with_buffers(
            buf, race._mesh_tbl, slot, race.fvfs,
            pos, mesh.normals.astype(np.float32), mesh.uvs.astype(np.float32), idx,
        )
    if not matched_counts:
        return race_bytes, {'matched': {}}
    buf.extend(bytes(-len(buf) % 256))
    struct.pack_into('<I', buf, 12, len(buf) - struct.unpack_from('<I', buf, 8)[0])
    return bytes(buf), {'matched': matched_counts}


_PAINT_PALETTES: Dict[str, Dict[str, Tuple[Tuple[float, float, float], float, float]]] = {
    'charcoal': {
        'paint': ((0.055, 0.058, 0.065), 0.60, 0.30),
        'metal_chrome': ((0.78, 0.80, 0.84), 1.0, 0.18),
        'dark_trim': ((0.025, 0.025, 0.028), 0.10, 0.65),
        'red_accent': ((0.80, 0.03, 0.02), 0.30, 0.25),
        'glass': ((0.02, 0.025, 0.035), 0.0, 0.08),
        'light': ((0.95, 0.90, 0.75), 0.20, 0.15),
    },
    'silver': {
        'paint': ((0.68, 0.70, 0.74), 0.88, 0.20),
        'metal_chrome': ((0.88, 0.90, 0.92), 1.0, 0.14),
        'dark_trim': ((0.035, 0.035, 0.040), 0.10, 0.55),
        'red_accent': ((0.75, 0.04, 0.03), 0.30, 0.25),
        'glass': ((0.025, 0.03, 0.04), 0.0, 0.08),
        'light': ((0.95, 0.75, 0.35), 0.20, 0.18),
    },
    'crimson': {
        'paint': ((0.82, 0.035, 0.025), 0.18, 0.18),
        'metal_chrome': ((0.86, 0.88, 0.90), 1.0, 0.16),
        'dark_trim': ((0.028, 0.028, 0.032), 0.12, 0.55),
        'red_accent': ((0.85, 0.04, 0.03), 0.20, 0.22),
        'glass': ((0.02, 0.025, 0.035), 0.0, 0.07),
        'light': ((0.95, 0.22, 0.08), 0.20, 0.15),
    },
}


def _unlink_p150_materials(buf: bytearray, mat_indices: set[int]) -> None:
    """Remove material parameter bindings in p150 (sph_0_*/basicLight*) for active exterior materials."""
    p150 = struct.unpack_from('<Q', buf, 0x150)[0]
    if p150 == 0 or not mat_indices:
        return
    cnt150 = struct.unpack_from('<H', buf, p150)[0]
    arr150 = struct.unpack_from('<Q', buf, p150 + 8)[0]
    if arr150 == 0 or cnt150 == 0:
        return
    for i in range(cnt150):
        eoff = arr150 + i * 0x20
        _sp, code, _u1, tptr, _u2 = struct.unpack_from('<QIIQQ', buf, eoff)
        tcnt = code >> 16
        if tptr == 0 or tcnt == 0:
            continue
        recs = [bytes(buf[tptr + j * 16 : tptr + (j + 1) * 16]) for j in range(tcnt)]
        kept = [rec for rec in recs if struct.unpack_from('<H', rec, 0)[0] not in mat_indices]
        if len(kept) != tcnt:
            buf[tptr : tptr + tcnt * 16] = b''.join(kept) + b'\x00' * ((tcnt - len(kept)) * 16)
            struct.pack_into('<I', buf, eoff + 8, (len(kept) << 16) | (code & 0xFFFF))


def _set_material_hq_pbr_0x67(
    buf: bytearray,
    mat_idx: int,
    rgb: Tuple[float, float, float],
    metallic: float,
    roughness: float,
    shared_tptr: int = 0x1F418,
) -> None:
    """Convert an FVF[0] HQ material slot to clean zero-car-texture mdw2=0x67 PBR without overflowing 0x58."""
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    mat_set_off = struct.unpack_from('<Q', buf, 0x100)[0]
    p_mats = struct.unpack_from('<Q', buf, mat_set_off + 0x48)[0]
    m_off = p_mats + mat_idx * 0x30
    dws = struct.unpack_from('<12I', buf, m_off)
    uptr = dws[6]
    if uptr == 0 or uptr + 0x58 > hdr08:
        raise ValueError(f'Material {mat_idx} invalid for 0x67 HQ PBR rewrite (uptr=0x{uptr:x}, hdr08=0x{hdr08:x})')
    struct.pack_into('<4I', buf, m_off + 8, 0x67, 0x00020000, int(shared_tptr), 0)
    buf[uptr : uptr + 0x40] = b'\x00' * 0x40
    struct.pack_into(
        '<6f', buf, uptr + 0x40,
        float(rgb[0]), float(rgb[1]), float(rgb[2]), float(metallic), 0.60, float(roughness),
    )


def _set_material_hq_glass_0x72(
    buf: bytearray,
    mat_idx: int,
    rgb: Tuple[float, float, float],
    alpha: float = 0.60,
    clear_rgb: Tuple[float, float, float] = (0.10, 0.12, 0.16),
    clearcoat: float = 1.0,
    reflectance: float = 0.75,
    shared_tptr: int = 0x1F418,
) -> None:
    """Configure native transparent clearcoat glass shader mdw2=0x72 without overflowing 0x64."""
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    mat_set_off = struct.unpack_from('<Q', buf, 0x100)[0]
    p_mats = struct.unpack_from('<Q', buf, mat_set_off + 0x48)[0]
    m_off = p_mats + mat_idx * 0x30
    dws = struct.unpack_from('<12I', buf, m_off)
    uptr = dws[6]
    if dws[2] != 0x72 or dws[3] != 0x00020001 or dws[4] != shared_tptr or uptr == 0 or uptr + 0x64 > hdr08:
        raise ValueError(
            f'Material {mat_idx} invalid for 0x72 glass rewrite '
            f'(dw2=0x{dws[2]:x}, dw3=0x{dws[3]:x}, tptr=0x{dws[4]:x}, uptr=0x{uptr:x}, hdr08=0x{hdr08:x})'
        )
    buf[uptr : uptr + 0x40] = b'\x00' * 0x40
    struct.pack_into(
        '<9f', buf, uptr + 0x40,
        float(alpha),
        float(rgb[0]), float(rgb[1]), float(rgb[2]),
        float(clear_rgb[0]), float(clear_rgb[1]), float(clear_rgb[2]),
        float(clearcoat), float(reflectance),
    )


def _set_material_hq_pbr_0x00(
    buf: bytearray,
    mat_idx: int,
    rgb: Tuple[float, float, float],
    metallic: float,
    roughness: float,
) -> None:
    """Configure native zero-texture mdw2=0x00 PBR slot without overflowing 0x14."""
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    mat_set_off = struct.unpack_from('<Q', buf, 0x100)[0]
    p_mats = struct.unpack_from('<Q', buf, mat_set_off + 0x48)[0]
    m_off = p_mats + mat_idx * 0x30
    dws = struct.unpack_from('<12I', buf, m_off)
    tc = (dws[3] >> 16) & 0xFF
    sh = dws[3] & 0xFFFF
    uptr = dws[6]
    if dws[2] != 0x00 or tc != 0 or sh != 0 or uptr == 0 or uptr + 0x14 > hdr08:
        raise ValueError(
            f'Material {mat_idx} invalid for 0x00 PBR rewrite '
            f'(dw2=0x{dws[2]:x}, tc={tc}, sh={sh}, uptr=0x{uptr:x}, hdr08=0x{hdr08:x})'
        )
    struct.pack_into('<5f', buf, uptr, float(rgb[0]), float(rgb[1]), float(rgb[2]), float(metallic), float(roughness))


def _set_material_pbr_color(
    buf: bytearray,
    mat_idx: int,
    rgb: Tuple[float, float, float],
    roughness: float,
    opaque_shader_dw2: int,
    metallic: float = 1.0,
) -> None:
    """Convert a tc==0 MDL4 material to verified opaque PBR shader & write only its five declared floats."""
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    mat_set_off = struct.unpack_from('<Q', buf, 0x100)[0]
    p_mats = struct.unpack_from('<Q', buf, mat_set_off + 0x48)[0]
    m_off = p_mats + mat_idx * 0x30
    dws = struct.unpack_from('<12I', buf, m_off)
    tc = (dws[3] >> 16) & 0xFF
    sh = dws[3] & 0xFFFF
    uptr = dws[6]
    layouts, = struct.unpack_from('<Q', buf, mat_set_off + 80)
    size, = struct.unpack_from('<H', buf, layouts + 40 * opaque_shader_dw2 + 8)
    # A sampler can start immediately after roughness. Never pad into the next material.
    if size != 20 or tc != 0 or sh != 0 or uptr == 0 or uptr + size > hdr08:
        raise ValueError(
            f'Material {mat_idx} invalid for opaque PBR rewrite (tc={tc}, sh={sh}, uptr=0x{uptr:x}, hdr08=0x{hdr08:x})'
        )
    struct.pack_into('<I', buf, m_off + 8, int(opaque_shader_dw2))
    struct.pack_into(
        '<5f', buf, uptr,
        float(rgb[0]), float(rgb[1]), float(rgb[2]), float(metallic), float(roughness),
    )


class _RoleMaterialAllocator:
    """Clone donor material templates into retired material slots and bind roles.

    Non-legacy donor templates carry per-file material layout IDs and shader
    pointers.  The donor's own paint/trim shaders often depend on GT7 livery,
    LUT or pattern textures that a mod vehicle does not ship, so the compiler
    clones vetted role templates (solid PBR, glass, lens) into otherwise
    unused material records with private uniform storage.
    """

    def __init__(self, buf: bytearray, mdl, protected_rms: set[int]):
        self.buf = buf
        self.mdl = mdl
        self.ms = struct.unpack_from('<Q', buf, 0x100)[0]
        self.p_mats = struct.unpack_from('<Q', buf, self.ms + 0x48)[0]
        self.layouts = struct.unpack_from('<Q', buf, self.ms + 0x50)[0]
        self.p_t4 = struct.unpack_from('<Q', buf, self.ms + 0x60)[0]
        self.protected = {int(x) for x in protected_rms}
        self.assigned: dict[tuple[int, int], int] = {}
        self.by_uptr: dict[int, int] = {}
        self.by_tptr: dict[int, int] = {}
        self.cap: dict[int, int] = {}
        self.tc_orig: dict[int, int] = {}
        for i in range(len(mdl.materials)):
            dws = struct.unpack_from('<12I', buf, self.p_mats + i * 48)
            uptr = dws[6]
            tptr = int(struct.unpack_from('<Q', buf, self.p_mats + i * 48 + 16)[0])
            self.by_uptr.setdefault(uptr, 0)
            self.by_uptr[uptr] += 1
            self.by_tptr.setdefault(tptr, 0)
            self.by_tptr[tptr] += 1
            lay = dws[2] & 0xFFFF
            off = self.layouts + 40 * lay + 8
            self.cap[i] = int(struct.unpack_from('<H', buf, off)[0]) if off + 2 <= len(buf) else 0
            self.tc_orig[i] = int((dws[3] >> 16) & 0xFF)

    def _runtime_payload_offset(self, role: dict) -> int:
        return int(role['tc']) * 32

    def clone(self, role: dict, *, rgb=None, metallic=0.6, roughness=0.30) -> tuple[int, int]:
        t_rm = int(role['template_material'])
        t_off = self.p_mats + t_rm * 48
        t_dws = struct.unpack_from('<12I', self.buf, t_off)
        t_uptr = int(t_dws[6])
        cap = int(role['capacity'])
        tc = int(role['tc'])
        if cap < tc * 32 + (16 if rgb is not None else 0):
            raise ValueError(f'Role template {t_rm} capacity {cap} too small for tc={tc}')
        if not (0 < t_uptr and t_uptr + cap <= len(self.buf)):
            raise ValueError(f'Invalid role template uniform pointer 0x{t_uptr:x}')
        chosen = None
        for i in range(len(self.mdl.materials)):
            if i in self.protected:
                continue
            dws = struct.unpack_from('<12I', self.buf, self.p_mats + i * 48)
            uptr = int(dws[6])
            if not uptr or self.by_uptr.get(uptr) != 1:
                continue
            if self.cap.get(i, 0) < cap:
                continue
            if not (self.ms <= uptr and uptr + cap <= struct.unpack_from('<I', self.buf, 8)[0]):
                continue
            chosen = i
            break
        if chosen is None:
            raise ValueError(f'No free material slot with capacity {cap} for role template {t_rm}')
        dst_off = self.p_mats + chosen * 48
        d_dws = struct.unpack_from('<12I', self.buf, dst_off)
        d_uptr = int(d_dws[6])
        # Copy shader/layout/texture-binding record but keep the target's own
        # uniform storage pointer so every role owns private constants.
        self.buf[dst_off:dst_off + 24] = self.buf[t_off:t_off + 24]
        self.buf[d_uptr:d_uptr + cap] = self.buf[t_uptr:t_uptr + cap]
        self.protected.add(chosen)
        self.by_uptr[d_uptr] = 1
        uoff = d_uptr + tc * 32
        if rgb is not None:
            r, g, b = [float(x) for x in rgb]
            mode = role.get('mode')
            if mode == 'pbr6':
                struct.pack_into('<6f', self.buf, uoff, r, g, b, float(metallic), 0.60, float(roughness))
            elif mode == 'pbr5':
                struct.pack_into('<5f', self.buf, uoff, r, g, b, float(metallic), float(roughness))
            elif mode == 'pbr4':
                struct.pack_into('<4f', self.buf, uoff, r, g, b, float(roughness))
            else:
                # Generic untextured role: write only the RGB prefix.
                struct.pack_into('<3f', self.buf, uoff, r, g, b)
        return chosen, uoff

    def clone_combined0(self, comb_rm: int, comb_tc: int, tex_off: int, new_tid: int) -> int:
        """Clone a vetted combined0 material with private uniform and sampler tables."""
        comb_rm = int(comb_rm)
        comb_tc = int(comb_tc)
        comb_off = self.p_mats + comb_rm * 48
        comb_dws = struct.unpack_from('<12I', self.buf, comb_off)
        comb_cap = self.cap.get(comb_rm, 0)
        comb_uptr = int(comb_dws[6])
        comb_tptr = int(struct.unpack_from('<Q', self.buf, comb_off + 16)[0])
        cpu_end = struct.unpack_from('<I', self.buf, 8)[0]
        if not (comb_uptr and comb_tptr and comb_tc > 0 and comb_cap > 0):
            raise ValueError(f'Invalid combined0 source material {comb_rm}')
        chosen = None
        for i in range(len(self.mdl.materials)):
            if i in self.protected:
                continue
            dws = struct.unpack_from('<12I', self.buf, self.p_mats + i * 48)
            uptr = int(dws[6])
            tptr = int(struct.unpack_from('<Q', self.buf, self.p_mats + i * 48 + 16)[0])
            if not uptr or not tptr:
                continue
            if self.by_uptr.get(uptr) != 1 or self.by_tptr.get(tptr) != 1:
                continue
            if self.cap.get(i, 0) < comb_cap or self.tc_orig.get(i, 0) < comb_tc:
                continue
            if not (self.ms <= uptr and uptr + comb_cap <= cpu_end):
                continue
            if not (self.ms <= tptr and tptr + comb_tc * 4 <= cpu_end):
                continue
            chosen = i
            break
        if chosen is None:
            raise ValueError(f'No free material slot with private uptr/tptr for combined0 clone of rm={comb_rm}')
        dst_off = self.p_mats + chosen * 48
        dst_uptr = int(struct.unpack_from('<I', self.buf, dst_off + 24)[0])
        dst_tptr = int(struct.unpack_from('<Q', self.buf, dst_off + 16)[0])
        # Copy shader/layout/flags2 while preserving the destination's own dws[1]
        # so cloned weave materials never alias paint's material group/ID.
        self.buf[dst_off:dst_off + 4] = self.buf[comb_off:comb_off + 4]
        self.buf[dst_off + 8:dst_off + 16] = self.buf[comb_off + 8:comb_off + 16]
        self.buf[dst_uptr:dst_uptr + comb_cap] = self.buf[comb_uptr:comb_uptr + comb_cap]
        self.buf[dst_tptr:dst_tptr + comb_tc * 4] = self.buf[comb_tptr:comb_tptr + comb_tc * 4]
        struct.pack_into('<I', self.buf, dst_tptr + int(tex_off), int(new_tid))
        self.protected.add(chosen)
        self.by_uptr[dst_uptr] = 1
        self.by_tptr[dst_tptr] = 1
        return chosen

    def clone_material_private(self, src_rm: int, new_tid: int | None = None, tex_off: int = 0) -> int:
        """Clone an arbitrary material record into a private slot if its tables are shared."""
        src_rm = int(src_rm)
        src_off = self.p_mats + src_rm * 48
        src_dws = struct.unpack_from('<12I', self.buf, src_off)
        src_cap = self.cap.get(src_rm, 0)
        src_tc = self.tc_orig.get(src_rm, 0)
        src_uptr = int(src_dws[6])
        src_tptr = int(struct.unpack_from('<Q', self.buf, src_off + 16)[0])
        if src_uptr and self.by_uptr.get(src_uptr) == 1 and (new_tid is None or (src_tptr and self.by_tptr.get(src_tptr) == 1)):
            if new_tid is not None:
                struct.pack_into('<I', self.buf, src_tptr + int(tex_off), int(new_tid))
            return src_rm
        cpu_end = struct.unpack_from('<I', self.buf, 8)[0]
        chosen = None
        for i in range(len(self.mdl.materials)):
            if i in self.protected:
                continue
            dws = struct.unpack_from('<12I', self.buf, self.p_mats + i * 48)
            uptr = int(dws[6])
            tptr = int(struct.unpack_from('<Q', self.buf, self.p_mats + i * 48 + 16)[0])
            if not uptr or self.by_uptr.get(uptr) != 1:
                continue
            if src_tc > 0 and (not tptr or self.by_tptr.get(tptr) != 1 or self.tc_orig.get(i, 0) < src_tc):
                continue
            if self.cap.get(i, 0) < src_cap:
                continue
            if not (self.ms <= uptr and uptr + src_cap <= cpu_end):
                continue
            if src_tc > 0 and not (self.ms <= tptr and tptr + src_tc * 4 <= cpu_end):
                continue
            chosen = i
            break
        if chosen is None:
            raise ValueError(f'No free material slot with private storage to clone rm={src_rm}')
        dst_off = self.p_mats + chosen * 48
        dst_uptr = int(struct.unpack_from('<I', self.buf, dst_off + 24)[0])
        dst_tptr = int(struct.unpack_from('<Q', self.buf, dst_off + 16)[0])
        self.buf[dst_off:dst_off + 16] = self.buf[src_off:src_off + 16]
        if src_cap > 0:
            self.buf[dst_uptr:dst_uptr + src_cap] = self.buf[src_uptr:src_uptr + src_cap]
        if src_tc > 0:
            self.buf[dst_tptr:dst_tptr + src_tc * 4] = self.buf[src_tptr:src_tptr + src_tc * 4]
            if new_tid is not None:
                struct.pack_into('<I', self.buf, dst_tptr + int(tex_off), int(new_tid))
        self.protected.add(chosen)
        self.by_uptr[dst_uptr] = 1
        if src_tc > 0:
            self.by_tptr[dst_tptr] = 1
        return chosen

    def assign_slot(self, slot: int, new_rm: int) -> None:
        base = self.mdl._mesh_tbl + int(slot) * 128
        tbl_idx = struct.unpack_from('<H', self.buf, base + 0x14)[0]
        col = struct.unpack_from('<I', self.buf, base + 4)[0]
        if tbl_idx < len(self.mdl.t4_tables) and self.mdl.t4_tables[tbl_idx].rows:
            key = (int(tbl_idx), int(col))
            if key in self.assigned and self.assigned[key] != new_rm:
                raise ValueError(f't4 table {tbl_idx} column {col} already bound to material {self.assigned[key]}')
            self.assigned[key] = new_rm
            desc = self.mdl.t4_tables[tbl_idx]
            if col >= desc.cnt:
                raise ValueError(f't4 table {tbl_idx} column {col} out of range ({desc.cnt})')
            hdr = self.p_t4 + 24 * tbl_idx
            row_ptr = struct.unpack_from('<Q', self.buf, hdr + 16)[0]
            if not row_ptr or row_ptr + (col + 1) * 4 > len(self.buf):
                raise ValueError(f'Invalid t4 row pointer for table {tbl_idx}')
            struct.pack_into('<I', self.buf, row_ptr + col * 4, int(new_rm))
        else:
            struct.pack_into('<I', self.buf, base + 4, int(new_rm))
        self.protected.add(int(new_rm))


def _copy_fvf_index(buf: bytearray, mdl, dst_slot: int, ref_slot: int) -> None:
    src = struct.unpack_from('<I', buf, mdl._mesh_tbl + int(ref_slot) * 128 + 8)[0]
    struct.pack_into('<I', buf, mdl._mesh_tbl + int(dst_slot) * 128 + 8, src)


def _set_fvf_index(buf: bytearray, mdl, dst_slot: int, fvf_idx: int) -> None:
    struct.pack_into('<I', buf, mdl._mesh_tbl + int(dst_slot) * 128 + 8, int(fvf_idx))


def _single_stream_fvf(buf: bytearray, mdl, fvf_idx: int) -> int:
    """Return a single-stream FVF index with this role template's attribute order.

    Donor lens/glass templates often keep secondary attributes in stream 5 while
    inline mod draws are single-stream.  Prefer an existing donor FVF with the
    exact semantic sequence; otherwise rewrite this FVF entry (same semantics,
    packed offsets, all stream=0).
    """
    fvf_idx = int(fvf_idx)
    src = mdl.fvfs[fvf_idx]
    if all(a.stream == 0 for a in src.attrs):
        return fvf_idx
    sig = tuple((a.name, a.dtype, a.count, a.norm) for a in src.attrs)
    for j, cand in enumerate(mdl.fvfs):
        if all(a.stream == 0 for a in cand.attrs) and tuple(
                (a.name, a.dtype, a.count, a.norm) for a in cand.attrs) == sig:
            return int(j)
    # Deterministic single-stream layout matching the role template's order.
    if 'map1map2' in {a.name for a in src.attrs}:
        offsets = {'position': 0, 'map1map2': 12, 'dirtUVDensity': 28,
                   'B1G1R1': 32, 'damageData': 40, 'normal': 44,
                   'tangent1': 48, 'tangent2': 52}
        stride = 56
    elif 'map2' in {a.name for a in src.attrs}:
        offsets = {'position': 0, 'map2': 12, 'B1G1R1': 20,
                   'dirtUVDensity': 26, 'damageData': 28, 'normal': 32,
                   'tangent2': 36}
        stride = 40
    else:
        raise ValueError(f'FVF {fvf_idx} has unsupported stream-5 attribute set {sorted(a.name for a in src.attrs)}')
    foff = struct.unpack_from('<Q', buf, 0xf8)[0]
    attr_ptr, cnt0, _cnt1, _s0, _s1 = struct.unpack_from('<QHHHH', buf, foff + fvf_idx * 0x18)
    if cnt0 != len(src.attrs):
        raise ValueError(f'FVF {fvf_idx} attribute count mismatch')
    new_attrs = []
    for k, a in enumerate(src.attrs):
        if a.name not in offsets:
            raise ValueError(f'FVF {fvf_idx} unsupported attribute {a.name}')
        off = offsets[a.name]
        rec_off = attr_ptr + k * 16
        noff, _old, _vstr, dt, dc, nmf, _strm = struct.unpack_from('<IIIBBBB', buf, rec_off)
        struct.pack_into('<IIIBBBB', buf, rec_off, noff, off, stride, dt, dc, nmf, 0)
        new_attrs.append(gt7_mdl4.FvfAttr(a.name, off, stride, dt, dc, nmf, 0))
    struct.pack_into('<QHHHH', buf, foff + fvf_idx * 0x18, attr_ptr, len(new_attrs), 0, 0, stride)
    mdl.fvfs[fvf_idx] = gt7_mdl4.FvfFormat(new_attrs, 0, stride)
    return fvf_idx


def _role_fvf_index(buf: bytearray, mdl, template_bytes: bytes, ref_mesh_slot: int) -> int:
    raw_fvf = struct.unpack_from('<I', template_bytes, mdl._mesh_tbl + int(ref_mesh_slot) * 128 + 8)[0]
    return _single_stream_fvf(buf, mdl, raw_fvf)


def _copy_mesh_layout(buf: bytearray, mdl, dst_slot: int, ref_slot: int) -> None:
    src = mdl._mesh_tbl + int(ref_slot) * 128
    dst = mdl._mesh_tbl + int(dst_slot) * 128
    buf[dst:dst + 12] = buf[src:src + 12]
    buf[dst + 20:dst + 22] = buf[src + 20:src + 22]


def _compile_body_with_slots(
    template_bytes: bytes,
    exterior_glb_path: str,
    materials_json_path: str,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float,
    paint_style: str,
    body_slot_map: Dict[str, int],
    opaque_shader_dw2: Optional[int],
    shadow_box_slot: Optional[int],
    scale_in_place_slots: Sequence[int],
    shadow_plane_slots: Sequence[int],
    *,
    hq_mode: bool = False,
    patch_lod_and_bbox: bool = True,
    collapse_mode: str = 'all_non_active',
    hide_animated_interior: bool = False,
    atlas=None,
    suppress_race_patches: bool = False,
    inset_race_proxies: bool = False,
    shrink_ss_body_bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
) -> Tuple[bytes, dict]:
    """Compile GT5 exterior geometry into a GT7 MDL4 body template using pure PBR & clean occlusion."""
    mdl = gt7_mdl4.parse_mdl4(template_bytes, None)
    signals = getattr(atlas, 'signal_sources', {})
    signal_drivers = {}
    if signals and getattr(atlas, 'donor_profile', None) and atlas.donor_profile['name'] != 'legacy_787b':
        from modkit.targets.gt7 import signal_lights
        tier = atlas.donor_profile['hq' if hq_mode else 'race']
        signal_drivers = signal_lights.discover(mdl, tier['body_vm_cmds'], signals)
        atlas.textured_reverse_paths = ({e['path'] for e, _ in signals['reverse']}
                                        if 'reverse' in signal_drivers else set())
    if getattr(atlas, 'reverse_sources', None):
        from modkit.targets.gt7 import reverse_lights
        tier = atlas.donor_profile['hq' if hq_mode else 'race']
        atlas.reverse_driver = reverse_lights.discover(mdl, tier['body_vm_cmds'])
    buckets = load_glb_buckets(
        exterior_glb_path,
        materials_json_path,
        front_z=front_z,
        rear_z=rear_z,
        half_tread_f=half_tread_f,
        half_tread_r=half_tread_r,
        hub_y=hub_y,
        atlas=atlas,
    )
    palette = _PAINT_PALETTES.get(paint_style, _PAINT_PALETTES['charcoal'])

    buf = bytearray(template_bytes)
    active_slots: set[int] = set()
    active_rms: set[int] = set()
    used_uoffs: set[int] = set()
    mat_set_off = struct.unpack_from('<Q', buf, 0x100)[0]
    p_mats = struct.unpack_from('<Q', buf, mat_set_off + 0x48)[0]
    total_tris = 0
    total_verts = 0
    texture_info = None

    # Unconditional unskinned body draws in the shared runtime.
    prof = getattr(atlas, 'donor_profile', None)
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    tier_prof = (prof['hq'] if hq_mode else prof['race']) if non_legacy else None
    role_alloc = None
    roles = {}
    fvf_expect: Dict[int, int] = {}
    body_geometry_slots: list[int] = []
    if non_legacy:
        roles = tier_prof.get('material_roles') or {}
        if not roles:
            raise ValueError('Donor profile has no material_roles (rebuild runtime pack with role discovery)')
        _prot = set()
        if signal_drivers:
            for binding in signal_drivers.values():
                _prot.add(binding['material'])
                active_slots.add(binding['slot'])
                fvf_expect[binding['slot']] = binding['fvf']
        if 'reverse' in buckets:
            driver = atlas.reverse_driver
            _prot.add(driver['material'])
            active_slots.add(driver['slot'])
            fvf_expect[driver['slot']] = driver['fvf']
        _c_rm, _ = mdl.resolve_mesh_material(int(tier_prof['combined0']['source_mesh']))
        _prot.add(int(_c_rm))
        for _rk in ('solid_pbr', 'glass', 'lens', 'cabin'):
            _r = roles.get(_rk)
            if _r is not None:
                _prot.add(int(_r['template_material']))
                _t_rm, _ = mdl.resolve_mesh_material(int(_r['template_mesh']))
                _prot.add(int(_t_rm))
        _weave_ref = (tier_prof.get('surface_slots') or {}).get('weave_ref')
        if _weave_ref:
            _w_rm, _ = mdl.resolve_mesh_material(int(_weave_ref['source_mesh']))
            _prot.add(int(_w_rm))
        _lp0 = tier_prof.get('lights') or {}
        for _k in ('basic_light', 'basic_light2'):
            if _lp0.get(_k):
                _prot.add(int(_lp0[_k]['material']))
                _mrm, _ = mdl.resolve_mesh_material(int(_lp0[_k]['mesh']))
                _prot.add(int(_mrm))
        for _lm in (_lp0.get('light_meshes') or {}).values():
            for _e in _lm:
                _prot.add(int(_e['material']))
                _mrm, _ = mdl.resolve_mesh_material(int(_e['mesh']))
                _prot.add(int(_mrm))
        for _bp in (_lp0.get('basic_tail_pair') or ()):
            _brm, _ = mdl.resolve_mesh_material(int(_bp))
            _prot.add(int(_brm))
        _sp = int(tier_prof['shadow_plane_slot'])
        _sp_rm, _ = mdl.resolve_mesh_material(_sp)
        _prot.add(int(_sp_rm))
        for _aux in (tier_prof.get('aux_proxies') or {}).values():
            if isinstance(_aux, dict) and _aux.get('slot') is not None:
                _arm, _ = mdl.resolve_mesh_material(int(_aux['slot']))
                _prot.add(int(_arm))
        for _slot in list(body_slot_map.values()) + [int(x) for x in (tier_prof.get('unconditional_slots') or ())]:
            try:
                _srm, _ = mdl.resolve_mesh_material(int(_slot))
                _prot.add(int(_srm))
            except Exception:
                pass
        role_alloc = _RoleMaterialAllocator(buf, mdl, _prot)
    if non_legacy:
        _res_nl = {int(tier_prof['shadow_plane_slot'])}
        _res_nl.update(active_slots)
        _lp = tier_prof.get('lights') or {}
        for _k in ('basic_light', 'basic_light2'):
            if _lp.get(_k) and not _lp[_k].get('needs_borrow'):
                _res_nl.add(int(_lp[_k]['mesh']))
        _res_nl.update(int(x) for x in (_lp.get('basic_tail_pair') or ()))
        _ss_nl = tier_prof.get('surface_slots') or {}
        for _sk in ('lens_ref', 'cabin_ref'):
            if _ss_nl.get(_sk) is not None:
                _res_nl.add(int(_ss_nl[_sk]))
        if _ss_nl.get('weave_ref'):
            _res_nl.add(int(_ss_nl['weave_ref']['source_mesh']))
        if tier_prof.get('combined0'):
            _res_nl.add(int(tier_prof['combined0']['source_mesh']))
        for _rk in ('solid_pbr', 'glass', 'lens', 'cabin'):
            _rr = (tier_prof.get('material_roles') or {}).get(_rk)
            if isinstance(_rr, dict) and _rr.get('template_mesh') is not None:
                _res_nl.add(int(_rr['template_mesh']))
        pool = tuple(
            int(s) for s in list(tier_prof.get('unconditional_slots') or ()) + sorted(int(k) for k in (tier_prof.get('body_vm_cmds') or ()))
            if int(s) not in _res_nl
        )
        # Deduplicate while preserving priority order (unconditional first).
        _seen_p = set()
        pool = tuple(s for s in pool if not (s in _seen_p or _seen_p.add(s)))
    else:
        pool = (145, 147, 146, 23, 135, 143, 144, 141, 138, 139, 140) if hq_mode else (16, 14, 15, 107, 115)
    separate = {'cabin','weave','lens','factory','tail','stop','reverse'}
    reserved = {body_slot_map[key] for key in buckets if key not in separate}
    if reserved & active_slots:
        raise ValueError('Emitter and base material assigned the same draw')
    spare = iter(i for i in pool if i not in reserved)
    # Sort paint first on non-legacy donors so untextured buckets can safely borrow its inline material.
    bucket_items = sorted(buckets.items(), key=lambda kv: (0 if kv[0] == 'paint' else 1)) if non_legacy else list(buckets.items())
    for bname, geom in bucket_items:
        if bname in separate:
            continue
        pos, nrm, uv, idx = geom
        b_mi = body_slot_map[bname]
        clear_race = (not non_legacy) and (not hq_mode) and bname == 'glass' and getattr(atlas, 'source_uv', False)
        if clear_race:
            # Reuse the native race pane layout in a live unconditional draw.
            _glass_ref = 96
            if non_legacy:
                _lr = (tier_prof.get('surface_slots') or {}).get('lens_ref')
                if _lr is None:
                    _glass_ref = b_mi
                else:
                    _glass_ref = int(_lr)
            if _glass_ref != b_mi:
                src, dest = (mdl._mesh_tbl + i*128 for i in (_glass_ref, b_mi))
                buf[dest:dest+12] = template_bytes[src:src+12]
                buf[dest+20:dest+22] = template_bytes[src+20:src+22]
        textured_paint = atlas is not None and bname == 'paint'
        if textured_paint:
            rm, texture_info = atlas.bind(buf, mdl, p_mats, b_mi, hq_mode)
            if non_legacy:
                _p_base = mdl._mesh_tbl + b_mi * 128
                _p_tbl = int(struct.unpack_from('<H', buf, _p_base + 0x14)[0])
                _p_col = int(struct.unpack_from('<I', buf, _p_base + 4)[0])
                if _p_tbl < len(mdl.t4_tables) and mdl.t4_tables[_p_tbl].rows:
                    role_alloc.assigned[(_p_tbl, _p_col)] = int(rm)
                fvf_expect[b_mi] = int(struct.unpack_from('<I', buf, mdl._mesh_tbl + b_mi * 128 + 8)[0])
            if hasattr(atlas, 'selector'):
                # Keep mixed triangles and decal regions on the GT5 texture.
                tri = idx.reshape(-1, 3)
                sample = uv[tri] * atlas.image.size
                sample = np.concatenate((sample, sample.mean(axis=1, keepdims=True)), axis=1)
                x, y = sample.astype(int).transpose(2, 0, 1)
                h, w = atlas.selector.shape
                inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                panel = np.all(inside & (atlas.selector[y.clip(0,h-1), x.clip(0,w-1)] == 0), axis=1)
                if non_legacy:
                    _fp = (tier_prof.get('surface_slots') or {}).get('factory_paint')
                    if not _fp:
                        raise ValueError('Donor missing factory_paint descriptor')
                    slot = next((s for s in pool if s not in reserved and s not in active_slots), None)
                    if slot is None:
                        raise ValueError('No free slot for non-legacy factory paint panel')
                    struct.pack_into('<I', buf, mdl._mesh_tbl + slot * 128 + 4, int(_fp['t4_col']))
                    struct.pack_into('<H', buf, mdl._mesh_tbl + slot * 128 + 20, 1)
                else:
                    slot = 137 if hq_mode else 81
                    native = mdl.materials[mdl.resolve_mesh_material(slot)[0]]
                    if native.paint_group != 'body' or not panel.any() or panel.all():
                        raise ValueError('Missing native paint channel or invalid selector')
                if not panel.any() or panel.all():
                    raise ValueError('Invalid factory paint selector')
                if getattr(atlas, 'factory_rows', False):
                    sample_slot = body_slot_map['paint'] if non_legacy else (145 if hq_mode else 14)
                    offset = mdl._mesh_tbl + sample_slot*128
                    buf[mdl._mesh_tbl+slot*128+8:mdl._mesh_tbl+slot*128+12] = buf[offset+8:offset+12]
                vertices, remap = np.unique(tri[panel].reshape(-1), return_inverse=True)
                _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, pos[vertices],
                                               nrm[vertices], uv[vertices], remap.astype(np.uint32))
                active_slots.add(slot)
                total_tris += int(panel.sum())
                total_verts += len(vertices)
                texture_info['native_paint'] = {'slot': slot, 'triangles': int(panel.sum())}
                if non_legacy:
                    texture_info['native_paint'].update(_fp)
                idx = tri[~panel].reshape(-1)
        else:
            if non_legacy:
                _paint_ref = int(tier_prof['combined0']['source_mesh'])
                # V12 used the native clear glass shader for HQ and native
                # GT5 batch race panes; non-native race glass (DOME/Furai)
                # used a dark opaque PBR pane instead.
                _race_opaque_glass = (bname == 'glass' and not hq_mode
                                      and not getattr(atlas, 'source_uv', False))
                if bname == 'glass' and not _race_opaque_glass:
                    _role = roles.get('glass') or roles.get('lens')
                    if _role is None:
                        raise ValueError(f'Donor missing glass role for {prof.get("name")}')
                    rm, _ = role_alloc.clone(_role)
                else:
                    _role = roles.get('solid_pbr')
                    if _role is None:
                        raise ValueError(f'Donor missing solid_pbr role for {prof.get("name")}')
                    rgb, metallic, rough = palette[bname]
                    rm, _ = role_alloc.clone(_role, rgb=rgb, metallic=metallic, roughness=rough)
                role_alloc.assign_slot(b_mi, rm)
                # Vertex declaration belongs to the role's material shader, not
                # to the paint atlas. Mixing a map1map2 FVF with a compressed
                # solid/glass/lens layout corrupts GPU vertex interpretation.
                if _role.get('template_mesh') is None:
                    raise ValueError(f'Donor {prof.get("name")} role for {bname} missing template_mesh')
                _fvf_mesh = int(_role['template_mesh'])
                _role_fvf = _role_fvf_index(buf, mdl, template_bytes, _fvf_mesh)
                _set_fvf_index(buf, mdl, b_mi, _role_fvf)
                if bname == 'glass' and not _race_opaque_glass:
                    _src_w0 = mdl._mesh_tbl + _fvf_mesh * 128
                    _dst_w0 = mdl._mesh_tbl + b_mi * 128
                    buf[_dst_w0:_dst_w0 + 4] = template_bytes[_src_w0:_src_w0 + 4]
                    _w0_val = struct.unpack_from('<I', buf, _dst_w0)[0]
                    if not (_w0_val & 0x08):
                        raise ValueError(f'Glass role template mesh {_fvf_mesh} is not transparent (w0=0x{_w0_val:x})')
                fvf_expect[b_mi] = _role_fvf
            else:
                rm, _ = mdl.resolve_mesh_material(96 if clear_race else b_mi)
        dws = struct.unpack_from('<12I', buf, p_mats + rm * 0x30)
        u_off = dws[6]
        if not non_legacy:
            assert u_off not in used_uoffs, f'Duplicate uniform offset 0x{u_off:x} for bucket {bname} (mi={b_mi})'
        used_uoffs.add(u_off)

        rgb, metallic, rough = palette[bname]
        if non_legacy and not textured_paint:
            pass  # role material already cloned/assigned above
        elif not textured_paint and hq_mode:
            if bname == 'glass':
                if non_legacy:
                    _lr = (tier_prof.get('surface_slots') or {}).get('lens_ref')
                    if _lr is not None and int(_lr) != b_mi:
                        _src, _dst = mdl._mesh_tbl + int(_lr) * 128, mdl._mesh_tbl + b_mi * 128
                        buf[_dst:_dst + 12] = template_bytes[_src:_src + 12]
                        buf[_dst + 20:_dst + 22] = template_bytes[_src + 20:_src + 22]
                        rm, _ = mdl.resolve_mesh_material(int(_lr))
                elif getattr(atlas, 'source_uv', False):
                    if dws[2] != 0x72:
                        raise ValueError('Expected native clear glass')
                else:
                    _set_material_hq_glass_0x72(buf, rm, rgb, alpha=0.58 if paint_style == 'charcoal' else 0.62)
            elif non_legacy:
                # Borrow the already-bound inline paint material (zero streamed textures).
                _src_p = mdl._mesh_tbl + body_slot_map['paint'] * 128
                _dst_p = mdl._mesh_tbl + b_mi * 128
                buf[_dst_p:_dst_p + 12] = buf[_src_p:_src_p + 12]
                buf[_dst_p + 20:_dst_p + 22] = buf[_src_p + 20:_src_p + 22]
                rm, _ = mdl.resolve_mesh_material(int(tier_prof['combined0']['source_mesh']))
            elif bname == 'light':
                _set_material_hq_pbr_0x00(buf, rm, rgb, metallic, rough)
            else:
                _set_material_hq_pbr_0x67(buf, rm, rgb, metallic, rough)
        elif clear_race:
            if not non_legacy and (dws[2:4] != (0x40, 0x20001) or mdl.materials[rm].tex_ids != [0xffffffff]*2):
                raise ValueError('Unknown race pane material')
        elif not textured_paint:
            if non_legacy:
                # Borrow the already-bound inline paint material on non-legacy race donors.
                _src_p = mdl._mesh_tbl + body_slot_map['paint'] * 128
                _dst_p = mdl._mesh_tbl + b_mi * 128
                buf[_dst_p:_dst_p + 12] = buf[_src_p:_src_p + 12]
                buf[_dst_p + 20:_dst_p + 22] = buf[_src_p + 20:_src_p + 22]
                rm, _ = mdl.resolve_mesh_material(int(tier_prof['combined0']['source_mesh']))
            else:
                if opaque_shader_dw2 is None:
                    raise ValueError('opaque_shader_dw2 must be set when hq_mode is False')
                _set_material_pbr_color(buf, rm, rgb, rough, opaque_shader_dw2=opaque_shader_dw2, metallic=metallic)
        active_rms.add(rm)
        draws = _short_draws(pos, nrm, uv, idx) if (getattr(atlas, 'short_indices', False) or len(pos) > 65535) else [(pos,nrm,uv,idx)]
        for part, (xyz, normals, tex, indices) in enumerate(draws):
            slot = next(spare, None) if part else b_mi
            if slot is None:
                raise ValueError(f'No remaining body draw for {bname}')
            if part:
                src, dst = (mdl._mesh_tbl + k*128 for k in (b_mi, slot))
                buf[dst+4:dst+12] = buf[src+4:src+12]
                if non_legacy:
                    buf[dst:dst+4] = buf[src:src+4]
                    buf[dst+20:dst+22] = buf[src+20:src+22]
            active_slots.add(slot)
            if non_legacy:
                fvf_expect[slot] = int(struct.unpack_from('<I', buf, mdl._mesh_tbl + slot * 128 + 8)[0])
            _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs,
                                           xyz, normals, tex, indices, patch_lod_and_bbox=patch_lod_and_bbox or getattr(atlas, "separate_cabin", False))
            total_tris += len(indices) // 3
            total_verts += len(xyz)

    if 'factory' in buckets:
        geometry = buckets['factory']
        source = body_slot_map['paint']
        ref = mdl.resolve_mesh_material(source)[0]
        if non_legacy:
            if len(geometry[0]) > 65535 or not texture_info:
                raise ValueError('Invalid non-legacy factory paint panel')
            if len(mdl.t4_tables) < 2:
                raise ValueError('Donor missing t4 variant table for factory paint rows')
            slot = next((s for s in pool if s not in reserved and s not in active_slots), None)
            if slot is None:
                raise ValueError('No free slot for non-legacy factory paint panel')
            _factory_col = 1
            if _factory_col >= mdl.t4_tables[1].cnt:
                raise ValueError('Donor t4 variant table too narrow for factory paint rows')
            struct.pack_into('<I', buf, mdl._mesh_tbl + slot * 128 + 4, _factory_col)
            struct.pack_into('<H', buf, mdl._mesh_tbl + slot * 128 + 20, 1)
            _solid = roles.get('solid_pbr')
            _fvf_ref = int(_solid['template_mesh']) if _solid else source
            _factory_fvf = _role_fvf_index(buf, mdl, template_bytes, _fvf_ref)
            _set_fvf_index(buf, mdl, slot, _factory_fvf)
            _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, *geometry)
            active_slots.add(slot)
            fvf_expect[slot] = int(struct.unpack_from('<I', buf, mdl._mesh_tbl + slot * 128 + 8)[0])
            total_tris += len(geometry[3]) // 3
            total_verts += len(geometry[0])
            texture_info['native_paint'] = {
                'slot': slot, 'triangles': len(geometry[3]) // 3,
                'factory_t4': 'solid_pbr', 't4_col': _factory_col,
                't4_n_rows': int(mdl.t4_tables[1].n_rows),
            }
        else:
            slot = 137 if hq_mode else 81
            native = mdl.materials[mdl.resolve_mesh_material(slot)[0]]
            if native.paint_group != 'body' or len(geometry[0]) > 65535 or not texture_info:
                raise ValueError('Invalid factory paint panel')
            fvf = struct.unpack_from('<I', template_bytes, mdl._mesh_tbl + source * 128 + 8)[0]
            struct.pack_into('<I', buf, mdl._mesh_tbl + slot * 128 + 8, fvf)
            _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, *geometry)
            active_slots.add(slot)
            total_tris += len(geometry[3]) // 3
            total_verts += len(geometry[0])
            texture_info['native_paint'] = dict(slot=slot, triangles=len(geometry[3]) // 3, reference_material=ref)
    if non_legacy:
        body_geometry_slots = sorted(int(s) for s in active_slots)
    passes = {}
    cabin_transfer = {}
    cabin_skipped_reason = None
    panes = []
    lens_fvf_ref = None
    for kind in ('cabin', 'weave', 'lens'):
        if kind not in buckets:
            continue
        if kind == 'lens':
            if non_legacy:
                _role = roles.get('lens') or roles.get('glass')
                if _role is None:
                    raise ValueError(f'Donor missing lens/glass role for {prof.get("name")}')
                reference = int(tier_prof['combined0']['source_mesh'])
                if _role.get('template_mesh') is None:
                    raise ValueError(f'Donor {prof.get("name")} lens role missing template_mesh')
                lens_fvf_ref = int(_role['template_mesh'])
                lens_fvf = _role_fvf_index(buf, mdl, template_bytes, lens_fvf_ref)
                rm, _ = role_alloc.clone(_role)
                lens_rm = rm
                targets = (s for s in pool if s not in reserved and s not in active_slots)
                active_rms.add(rm)
            else:
                # Native transparent front lamp covers have a separate two-tangent
                # layout with no external samplers, distinct from windscreen glass.
                reference = 152 if hq_mode else 101
                rm = mdl.resolve_mesh_material(reference)[0]
                if (mdl.materials[rm].tex_ids != [0xffffffff]*4 or
                        struct.unpack_from('<I',buf,p_mats+48*rm+8)[0] != (0x76 if hq_mode else 0x44)):
                    raise ValueError('Unexpected lens shader')
                # Keep the native cover after the bulbs in the transparent pass.
                # Early spare draws run before both emitters in the race program.
                targets = (reference,) if hq_mode or getattr(atlas, 'race_lamps', False) else spare
                active_rms.add(rm)
        elif kind == 'cabin':
            if non_legacy:
                # Non-legacy race donors have no GTBE_MENU_INTERIOR draws;
                # emitting the cabin into GTBE_BODY caused an opaque layer.
                if not hq_mode:
                    cabin_skipped_reason = 'non-legacy race donor has no menu interior model'
                    passes[kind] = []
                    continue
                cabin_slots = [int(s) for s in (roles.get('cabin_slots') or [])]
                if not cabin_slots:
                    cabin_skipped_reason = 'donor has no GTBE_MENU_INTERIOR slots'
                    passes[kind] = []
                    continue
                cabin_tpl = roles.get('cabin')
                if not isinstance(cabin_tpl, dict):
                    raise ValueError(
                        f'Donor {prof.get("name")} missing native cabin material template'
                    )
                reference = int(cabin_tpl['template_mesh'])
                if reference not in cabin_slots:
                    raise ValueError(f'Cabin template mesh {reference} is not a GTBE_MENU_INTERIOR draw')
                if not texture_info:
                    raise ValueError('Cabin requires the bound diffuse atlas slot')
                # Use the donor's native interior shader/FVF (single atlas
                # sampler) instead of the exterior paint shader, which rendered
                # the whole cabin as an opaque grey canopy from above.
                rm_cabin = mdl.resolve_mesh_material(reference)[0]
                if rm_cabin != int(cabin_tpl['template_material']):
                    raise ValueError('Cabin template material changed during compile')
                tptr = struct.unpack_from('<Q', buf, p_mats + rm_cabin * 48 + 16)[0]
                tex_off = int(cabin_tpl.get('sampler_tex_offset', 0))
                if not tptr or struct.unpack_from('<i', buf, tptr + tex_off)[0] != int(cabin_tpl['tex_id']):
                    raise ValueError('Cabin template sampler does not match donor profile')
                # Clone if shared so rebinding the diffuse atlas cannot leak.
                # Clean sRGB diffuse cabin shaders carry const_roughnessMap0 only;
                # leave their native roughness multiplier intact.
                rm_cabin = role_alloc.clone_material_private(rm_cabin, new_tid=int(texture_info['slot']), tex_off=tex_off)
                active_rms.add(rm_cabin)
                targets = tuple(dict.fromkeys(
                    [reference] + [s for s in cabin_slots if s not in active_slots]
                ))[:8]
                panes = []
                if hasattr(atlas, 'source_root'):
                    from modkit.targets.gt7 import cabin_light
                    panes = cabin_light.source_apertures(atlas.source_root)
            else:
                # Use the native exterior-only low cockpit or static menu interior.
                reference = body_slot_map['paint']
                if hasattr(atlas,'source_root'):
                    from modkit.targets.gt7 import cabin_light
                    panes = cabin_light.source_apertures(atlas.source_root)
                    if panes:
                        if non_legacy:
                            pass
                        else:
                            # An exterior paint program also reflects the room on upholstery.
                            # Use the native interior program and share only the albedo atlas.
                            reference,old_tex,layout = (65,90,16) if hq_mode else (35,60,6)
                            rm = mdl.resolve_mesh_material(reference)[0]
                            record = p_mats+48*rm
                            sampler, = struct.unpack_from('<Q',buf,record+16)
                            if (mdl.materials[rm].tex_ids != [old_tex]
                                    or struct.unpack_from('<I',buf,record+8)[0] != layout
                                    or struct.unpack_from('<I',buf,sampler)[0] != old_tex):
                                raise ValueError('Unexpected native cabin shader')
                            struct.pack_into('<I',buf,sampler,texture_info['slot'])
                            active_rms.add(rm)
                targets = (41,68,39,48) if hq_mode else (35,)
                if hq_mode:
                    fixed = {d.mesh_idx for d in mdl.walk_model_vm('GTBE_MENU_INTERIOR') if d.bone_slot < 0}
                    targets = tuple(i for i in targets if i in fixed)
                else:
                    start,end = mdl.model_vm_ranges[mdl.models['GTBE_BODY']]
                    if bytes.fromhex('56030002020010003b23005b00') not in template_bytes[start:end]:
                        raise ValueError('Missing native low cockpit draw')
        else:
            # Dedicated repeat sampler retains unwrapped GT5 UV across seams.
            from modkit.targets.gt7.body_textures import _append_bc7
            if non_legacy:
                _surf = tier_prof.get('surface_slots') or {}
                _wt = _surf.get('weave_tex_slot')
                _c0_prof = tier_prof.get('combined0') or {}
                if _wt is None or _c0_prof.get('source_mesh') is None:
                    raise ValueError('Donor missing combined0 or inline sRGB slot for weave')
                reference = int(_c0_prof['source_mesh'])
                comb_rm = mdl.resolve_mesh_material(reference)[0]
                comb_tc = int(_c0_prof.get('tc', 3))
                comb_tex_off = int(_c0_prof.get('sampler_tex_offset', 8))
                tid = int(_wt)
                digest = _append_bc7(buf, mdl, tid, atlas._read(atlas.weave_id).convert('RGBA'), srgb=True)
                # Clone the vetted combined0 paint shader into a private material
                # slot instead of reusing depthOffset/decal weave templates.
                rm = role_alloc.clone_combined0(comb_rm, comb_tc, comb_tex_off, tid)
                active_rms.add(rm)
                texture_info['repeat'] = dict(source=atlas.weave_id, slot=tid, sha256=digest, cloned_from=int(comb_rm), material=int(rm))
                targets = (s for s in pool if s not in reserved and s not in active_slots)
            else:
                reference, tid, old_tid, layout = (153,59,92,101) if hq_mode else (102,36,48,53)
                rm = mdl.resolve_mesh_material(reference)[0]
                record = p_mats+48*rm
                table, = struct.unpack_from('<Q',buf,record+16)
                if (struct.unpack_from('<II',buf,record+8) != (layout,0x01030000)
                        or struct.unpack_from('<3i',buf,table) != (-1,-1,old_tid)):
                    raise ValueError('Unexpected repeat sampler')
                digest = _append_bc7(buf, mdl, tid, atlas._read(atlas.weave_id).convert('RGBA'), srgb=True)
                struct.pack_into('<I', buf, table+8, tid)
                active_rms.add(rm)
                texture_info['repeat'] = dict(source=atlas.weave_id, slot=tid, sha256=digest)
                targets = spare
        passes[kind] = []
        choices = iter(targets)
        for chunk in _short_draws(*buckets[kind]):
            slot = next(choices, None)
            if slot is None or slot in active_slots:
                raise ValueError('No free draw for '+kind)
            src, dst = (mdl._mesh_tbl+i*128 for i in (reference,slot))
            if non_legacy and kind == 'lens':
                _src_w0 = mdl._mesh_tbl + lens_fvf_ref * 128
                buf[dst:dst + 4] = template_bytes[_src_w0:_src_w0 + 4]
                _w0_val = struct.unpack_from('<I', buf, dst)[0]
                if not (_w0_val & 0x08):
                    raise ValueError(f'Lens role template mesh {lens_fvf_ref} is not transparent (w0=0x{_w0_val:x})')
                _set_fvf_index(buf, mdl, slot, lens_fvf)
                role_alloc.assign_slot(slot, rm)
            elif non_legacy and kind == 'weave':
                buf[dst:dst + 4] = buf[src:src + 4]
                buf[dst + 8:dst + 12] = buf[src + 8:src + 12]
                role_alloc.assign_slot(slot, rm)
            elif non_legacy and kind == 'cabin':
                buf[dst:dst + 12] = buf[src:src + 12]
                buf[dst + 20:dst + 22] = buf[src + 20:src + 22]
                if rm_cabin != mdl.resolve_mesh_material(reference)[0]:
                    role_alloc.assign_slot(slot, rm_cabin)
            else:
                buf[dst:dst + 12] = buf[src:src + 12]
                buf[dst + 20:dst + 22] = buf[src + 20:src + 22]
            if non_legacy:
                fvf_expect[slot] = lens_fvf if kind == 'lens' else int(struct.unpack_from(
                    '<I', buf, mdl._mesh_tbl + slot * 128 + 8)[0])
            _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, *chunk)
            if kind == 'cabin' and panes:
                cabin_transfer[slot] = cabin_light.bind(buf,mdl,slot,chunk,panes,low=not hq_mode)
            passes[kind].append(slot)
            active_slots.add(slot)
            total_tris += len(chunk[-1])//3
            total_verts += len(chunk[0])

    if hasattr(atlas,'night_tail'):
        day = atlas.brake_states[1]
        off_tid,marker = atlas.night_tail[0]
        on_tid,braking = atlas.night_tail[1]
        if (set(atlas.brake_states) != {1} or not getattr(atlas, 'source_tail', False) or off_tid!=on_tid
                or atlas.tail_image.tobytes()!=atlas._read(on_tid).tobytes()
                or not all(np.array_equal(x,y) for x,y in zip(day,braking))
                or not np.array_equal(day[0],marker[0])):
            raise ValueError('Independent night brake inputs require more states')
        atlas.brake_states[0] = marker
    paired_cards = set(getattr(atlas, 'tail_cards', {})) == {0, 1}
    if paired_cards:
        from modkit.targets.gt7.source_lights import paired_tail_sheet
        cards = atlas.tail_cards
        atlas.tail_image, atlas.brake_states = paired_tail_sheet(
            [atlas._read(cards[k][0]) for k in (0, 1)], {k: card[1] for k, card in cards.items()})
    if hasattr(atlas, 'brake_states'):
        if 1 not in atlas.brake_states:
            raise ValueError('Missing GT5 braking surface')
        source = mdl._mesh_tbl + body_slot_map['paint'] * 128
        marker = paired_cards or hasattr(atlas, 'night_tail')
        if non_legacy:
            _bt_slot = tier_prof.get('basic_tail_slot')
            _tail_tid = (tier_prof.get('surface_slots') or {}).get('tail_tex_slot')
            _brk_pair = [s for s in pool if s not in reserved and s not in active_slots]
            if len(_brk_pair) < 2:
                raise ValueError('Insufficient free slots for non-legacy brake states')
            _slot_pair = (_brk_pair[0], _brk_pair[1])
            _ref_tail = int(_bt_slot) if _bt_slot is not None else body_slot_map['paint']
            _tail_fvf = mdl.fvfs[struct.unpack_from('<I', buf, mdl._mesh_tbl + _ref_tail * 128 + 8)[0]]
            _r1_attr = next((a for a in _tail_fvf.attrs if a.name == 'R1' and a.dtype == 7), None)
            _r1_val = 0.5
            _r1_off = _r1_attr.offset if _r1_attr is not None else 20
            _stride = _tail_fvf.stride1
            for branch in sorted(atlas.brake_states, reverse=True):
                geom = atlas.brake_states[branch]
                slot = _slot_pair[branch]
                dest = mdl._mesh_tbl + slot * 128
                buf[dest + 4:dest + 12] = buf[source + 4:source + 12]
                buf[dest + 20:dest + 22] = buf[source + 20:source + 22]
                if branch == 0 and marker:
                    ref = mdl._mesh_tbl + _slot_pair[1] * 128
                    buf[dest:dest + 12] = buf[ref:ref + 12]
                    buf[dest + 20:dest + 22] = buf[ref + 20:ref + 22]
                tail = branch == 1 and getattr(atlas, 'native_tail', False) and _bt_slot is not None
                if tail:
                    ref = mdl._mesh_tbl + _ref_tail * 128
                    rm = mdl.resolve_mesh_material(_ref_tail)[0]
                    sampler = struct.unpack_from('<Q', buf, p_mats + rm * 48 + 16)[0]
                    buf[dest:dest + 12] = buf[ref:ref + 12]
                    buf[dest + 20:dest + 22] = buf[ref + 20:ref + 22]
                    if getattr(atlas, 'source_tail', False) and _tail_tid is not None:
                        from modkit.targets.gt7.body_textures import _append_bc7
                        digest = _append_bc7(buf, mdl, int(_tail_tid), atlas.tail_image, srgb=True)
                        texture_info['tail'] = dict(slot=int(_tail_tid), material=rm, bc7_sha256=digest)
                        if marker:
                            texture_info['tail']['marker'] = True
                        struct.pack_into('<I', buf, sampler, int(_tail_tid))
                    else:
                        struct.pack_into('<I', buf, sampler, texture_info['slot'])
                    src_p = struct.unpack_from('<Q', buf, ref + 112)[0]
                    n_v, = struct.unpack_from('<I', buf, src_p)
                    vb_t, = struct.unpack_from('<Q', buf, src_p + 24)
                    if n_v > 0 and _r1_attr is not None:
                        vals = np.ndarray((n_v,), dtype='<f2', buffer=bytes(buf), offset=vb_t + _r1_off, strides=(_stride,))
                        if np.isfinite(vals[0]):
                            _r1_val = float(vals[0])
                _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, *geom)
                if (tail or marker) and _r1_attr is not None:
                    ptr, = struct.unpack_from('<Q', buf, dest + 112)
                    vb_w, = struct.unpack_from('<Q', buf, ptr + 24)
                    np.ndarray((len(geom[0]),), dtype='<f2', buffer=buf, offset=vb_w + _r1_off, strides=(_stride,))[:] = _r1_val
                active_slots.add(slot)
            texture_info['brake_slots'] = list(_slot_pair)
        else:
            # Install the emissive layout before its released-state consumer.
            for branch in sorted(atlas.brake_states, reverse=True):
                geom = atlas.brake_states[branch]
                slot = ((158, 8) if hq_mode else (108, 20))[branch]
                dest = mdl._mesh_tbl + slot * 128
                buf[dest+4:dest+12] = buf[source+4:source+12]
                buf[dest+20:dest+22] = buf[source+20:source+22]
                if branch == 0 and marker:
                    ref = mdl._mesh_tbl+20*128
                    buf[dest:dest+12] = buf[ref:ref+12]
                    buf[dest+20:dest+22] = buf[ref+20:ref+22]
                tail = branch == 1 and getattr(atlas, 'native_tail', False)
                if tail:
                    # Native race basicTail uses one atlas sampler and a constant R1 attribute.
                    ref = mdl._mesh_tbl + 12 * 128
                    rm = mdl.resolve_mesh_material(12)[0]
                    mat = mdl.materials[rm]
                    sampler = struct.unpack_from('<Q', buf, p_mats + rm * 48 + 16)[0]
                    if (hq_mode or mat.light_channel != 'taillight' or mat.tex_ids != [41]
                            or struct.unpack_from('<I', buf, sampler)[0] != 41
                            or struct.unpack_from('<I', buf, ref + 8)[0] != 10):
                        raise ValueError('Unknown native tail material')
                    buf[dest:dest+12] = buf[ref:ref+12]
                    buf[dest+20:dest+22] = buf[ref+20:ref+22]
                    if getattr(atlas, 'source_tail', False):
                        from modkit.targets.gt7.body_textures import _append_bc7
                        # A separate inline texture keeps the emissive mip chain free of body pixels.
                        digest = _append_bc7(buf, mdl, 42, atlas.tail_image, srgb=True)
                        texture_info['tail'] = dict(slot=42, material=rm, bc7_sha256=digest)
                        if marker:
                            texture_info['tail']['marker'] = True
                        struct.pack_into('<I', buf, sampler, 42)
                    else:
                        struct.pack_into('<I', buf, sampler, texture_info['slot'])
                    src = struct.unpack_from('<Q', buf, ref+112)[0]
                    n, = struct.unpack_from('<I', buf, src)
                    vb, = struct.unpack_from('<Q', buf, src+24)
                    values = np.ndarray((n,), dtype='<f2', buffer=bytes(buf), offset=vb+20, strides=(28,))
                    if not n or not np.all(values == values[0]):
                        raise ValueError('Missing constant tail attribute')
                _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, *geom)
                if tail or marker:
                    ptr, = struct.unpack_from('<Q', buf, dest+112)
                    vb, = struct.unpack_from('<Q', buf, ptr+24)
                    np.ndarray((len(geom[0]),), dtype='<f2', buffer=buf, offset=vb+20, strides=(28,))[:] = values[0]
                active_slots.add(slot)
    if 'tail' in buckets or 'stop' in buckets:
        from modkit.targets.gt7 import source_lights
        if hq_mode or hasattr(atlas, 'brake_states'):
            raise ValueError('Conflicting rear lamp layouts')
        texture_info['controlled_tail'] = source_lights.bind_tail(
            buf, mdl, p_mats, texture_info['slot'], body_slot_map['paint'],
            buckets.get('tail'), buckets.get('stop'), active_slots, donor_profile=prof)
        for kind in ('tail', 'stop'):
            if kind in buckets:
                total_tris += len(buckets[kind][3]) // 3
                total_verts += len(buckets[kind][0])
    light_states = None
    if getattr(atlas,'light_groups',None):
        from modkit.targets.gt7 import source_lights
        light_states = source_lights.bind(buf,mdl,hq_mode,body_slot_map['paint'],atlas.light_groups,active_slots,
                                          donor_profile=prof)
    if 'reverse' in buckets:
        if driver['material'] in active_rms:
            raise ValueError('Reverse material also assigned to a static surface')
        reverse_emitter, reverse_boxes = reverse_lights.bind(buf, mdl, driver, buckets['reverse'])
        total_tris += reverse_emitter['triangles']
        total_verts += len(buckets['reverse'][0])
    if signal_drivers:
        emitters, signal_boxes = signal_lights.bind(
            buf, mdl, signal_drivers, signals, active_slots, active_rms)
        total_tris += sum(d['triangles'] for d in emitters.values())
        total_verts += sum(d['vertices'] for d in emitters.values())
    _unlink_p150_materials(buf, active_rms)

    gmin = [0.0, 0.0, 0.0]
    gmax = [0.0, 0.0, 0.0]
    if buckets:
        all_pos, all_nrm, all_uv, all_idx = _merge_bucket_geometry(buckets)
        gmin = [float(x) for x in all_pos.min(axis=0).tolist()]
        gmax = [float(x) for x in all_pos.max(axis=0).tolist()]

        if shadow_box_slot is not None:
            active_slots.add(shadow_box_slot)
            shadow = all_pos, all_nrm, all_uv, all_idx
            if getattr(atlas, 'native_lod', False) and not hq_mode:
                fmt = mdl.fvfs[struct.unpack_from('<I', buf, mdl._mesh_tbl + shadow_box_slot*128+8)[0]]
                if fmt.stride1 != 12:
                    raise ValueError('Expected position-only shadow geometry')
                # Merge only bit-identical positions in the shadow pass.
                words = np.ascontiguousarray(all_pos).view('V12').reshape(-1)
                _, first, remap = np.unique(words, return_index=True, return_inverse=True)
                shadow = (all_pos[first], all_nrm[first], all_uv[first], remap[all_idx].astype(np.uint32))
            _patch_mesh_entry_with_buffers(
                buf, mdl._mesh_tbl, shadow_box_slot, mdl.fvfs, *shadow,
                patch_lod_and_bbox=patch_lod_and_bbox,
            )

        # A 787B shell scaled to the full car bounds crosses the sloping GT5
        # nose and rear deck. Keep the proxy topology and CPU/GPU placement,
        # but fit it inside the body. The actual silhouette and ground quad
        # above/below still use the full exterior dimensions.
        proxy_min, proxy_max = gmin, gmax
        if inset_race_proxies:
            proxy_min = [gmin[0] * 0.55, 0.16, gmin[2] * 0.55]
            proxy_max = [gmax[0] * 0.55, gmax[1] * 0.60, gmax[2] * 0.55]
        for occ_mi in scale_in_place_slots:
            active_slots.add(occ_mi)
            _scale_mesh_in_place_to_bbox(buf, mdl._mesh_tbl, occ_mi, mdl.fvfs, proxy_min, proxy_max)

        for sp_mi in shadow_plane_slots:
            active_slots.add(sp_mi)
            _scale_mesh_in_place_to_bbox(
                buf, mdl._mesh_tbl, sp_mi, mdl.fvfs, gmin, gmax, xz_only=True, xz_margin=1.18
            )

    if shrink_ss_body_bounds is not None:
        ss_min, ss_max = shrink_ss_body_bounds
        for dc in mdl.walk_model_vm('GTBE_SS_BODY'):
            _scale_mesh_in_place_to_bbox(buf, mdl._mesh_tbl, dc.mesh_idx, mdl.fvfs, ss_min, ss_max)

    prof = getattr(atlas, 'donor_profile', None)
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    tier_prof = (prof['hq'] if hq_mode else prof['race']) if non_legacy else None
    if collapse_mode == 'r2_body_only':
        # Include the 7 unwalked GTBE_BODY VM meshes and zero+shrink all unused GTBE_BODY meshes inside mid-engine bay
        unwalked_body = set() if non_legacy else {0, 1, 2, 106, 108, 111, 132}
        all_body_meshes = {dc.mesh_idx for dc in mdl.walk_model_vm('GTBE_BODY')} | unwalked_body
        tiny_min, tiny_max = _HIDDEN_MIN, _HIDDEN_MAX
        for mi in sorted(all_body_meshes - active_slots):
            if mi not in mdl.mesh_sep:
                _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)
                _scale_mesh_in_place_to_bbox(buf, mdl._mesh_tbl, mi, mdl.fvfs, tiny_min, tiny_max)
            else:
                _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)

        if non_legacy:
            sh_slot = int(tier_prof['shadow_plane_slot'])
            aux_prof = tier_prof.get('aux_proxies')
            if isinstance(aux_prof, dict):
                raw_slots = [v.get('slot') for v in aux_prof.values() if isinstance(v, dict)]
            else:
                raw_slots = list(tier_prof.get('proxy_slots') or ())
            core_proxies = tuple(int(s) for s in raw_slots
                                 if s is not None and int(s) != sh_slot and int(s) not in mdl.mesh_sep)
        else:
            sh_slot = 171
            core_proxies = (165, 190, 191, 192, 193)
        if buckets:
            if sh_slot < mdl._mesh_cnt and sh_slot not in mdl.mesh_sep:
                _scale_mesh_in_place_to_bbox(
                    buf, mdl._mesh_tbl, sh_slot, mdl.fvfs, gmin, gmax, xz_only=True, xz_margin=1.10
                )
            inner_min = [gmin[0] * 0.65, 0.12, gmin[2] * 0.65]
            inner_max = [gmax[0] * 0.65, max(0.45, gmax[1] * 0.72), gmax[2] * 0.65]
            for mi in core_proxies:
                if mi < mdl._mesh_cnt:
                    _scale_mesh_in_place_to_bbox(buf, mdl._mesh_tbl, mi, mdl.fvfs, inner_min, inner_max)

        core_keep = all_body_meshes | set(core_proxies) | {sh_slot} | active_slots
        for mi in range(mdl._mesh_cnt):
            if mi not in core_keep:
                if non_legacy:
                    _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)
                elif mi not in mdl.mesh_sep:
                    _scale_mesh_in_place_to_bbox(buf, mdl._mesh_tbl, mi, mdl.fvfs, tiny_min, tiny_max)
        if hide_animated_interior:
            # Transforming a tiny steering wheel or pedal can still put it
            # outside the car. Stop its draws while preserving the proxy passes.
            animated = ({dc.mesh_idx for dc in mdl.walk_model_vm('GTBE_MENU_INTERIOR') if dc.bone_slot >= 0}
                        if 'GTBE_MENU_INTERIOR' in mdl.models else set())
            if animated & active_slots:
                raise ValueError('Animated cockpit overlaps active body draws')
            for mi in sorted(animated - core_keep if non_legacy else animated):
                _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)
    else:
        for mi in range(mdl._mesh_cnt):
            if mi not in active_slots:
                _collapse_mesh_ranges(
                    buf, mdl._mesh_tbl, mi, patch_fvfs=mdl.fvfs if suppress_race_patches else None,
                )

    ground = None
    if atlas is not None and atlas.finishing:
        ground = atlas.bind_ground(buf, mdl, p_mats, hq_mode, all_pos, all_idx)
    tail_pad = align_up(len(buf), 256) - len(buf)
    if tail_pad:
        buf.extend(b'\x00' * tail_pad)
    _stream_cleared = _sanitize_single_stream_descriptors(buf, mdl)
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    struct.pack_into('<I', buf, 0x0C, len(buf) - hdr08)

    if non_legacy:
        _layouts_chk = struct.unpack_from('<Q', buf, mat_set_off + 0x50)[0]
        _chk_mdl = gt7_mdl4.parse_mdl4(bytes(buf), None)
        _lens_set = set(passes.get('lens') or ())
        _glass_chk = (
            {int(body_slot_map['glass'])}
            if ('glass' in buckets and not (not hq_mode and not getattr(atlas, 'source_uv', False)))
            else set()
        )
        for _slot, _exp_fvf in sorted(fvf_expect.items()):
            _got_fvf = struct.unpack_from('<I', buf, mdl._mesh_tbl + int(_slot) * 128 + 8)[0]
            if _got_fvf != _exp_fvf:
                raise ValueError(
                    f'Role FVF mismatch at body slot {_slot}: got {_got_fvf}, expected {_exp_fvf}'
                )
        _factory_slot = int(texture_info['native_paint']['slot']) if (texture_info and 'native_paint' in texture_info) else None
        for _slot in sorted(active_slots):
            _base = mdl._mesh_tbl + int(_slot) * 128
            _w0 = struct.unpack_from('<I', buf, _base)[0]
            _fidx = struct.unpack_from('<I', buf, _base + 8)[0]
            _p4 = struct.unpack_from('<Q', buf, _base + 120)[0]
            if _p4 and struct.unpack_from('<I', buf, _p4)[0] != 0:
                raise ValueError(f'Active slot {_slot} uses subdivision draw range p4[0]=0x{struct.unpack_from("<I", buf, _p4)[0]:x}')
            _fvf = _chk_mdl.fvfs[_fidx]
            if any('patch' in a.name.lower() for a in _fvf.attrs):
                raise ValueError(f'Active slot {_slot} FVF[{_fidx}] contains patch attribute')
            if any(a.stream != 0 for a in _fvf.attrs):
                raise ValueError(f'Active slot {_slot} FVF[{_fidx}] is multi-stream')
            # t4 factory paint rows are still pointing at donor defaults until
            # install_factory_rows() replaces them with cloned solid_pbr rows.
            if _slot != _factory_slot:
                _rm = _chk_mdl.resolve_mesh_material(int(_slot))[0]
                _lay = struct.unpack_from('<H', buf, p_mats + _rm * 48 + 8)[0]
                _lw1 = struct.unpack_from('<I', buf, _layouts_chk + 40 * _lay + 4)[0]
                if _lw1 != 0xFFFFFFFF:
                    raise ValueError(f'Active slot {_slot} (rm={_rm}, lay=0x{_lay:x}) uses tessellation shader 0x{_lw1:x}')
            if (_slot in _glass_chk or _slot in _lens_set) and not (_w0 & 0x08):
                raise ValueError(f'Transparent slot {_slot} missing transparent render flag (w0=0x{_w0:x})')
    stats = {
        'buckets': {k: int(len(v[3]) // 3) for k, v in buckets.items()},
        'total_tris': total_tris,
        'total_verts': total_verts,
        'bbox_min': gmin,
        'bbox_max': gmax,
        'output_size': len(buf),
        'paint_style': paint_style,
        'mode': 'hq_pbr_preserve_special' if collapse_mode == 'r2_body_only' else 'race_opaque',
    }
    if non_legacy:
        stats['body_geometry_slots'] = body_geometry_slots
        stats['role_fvf_contract'] = {str(k): int(v) for k, v in sorted(fvf_expect.items())}
        stats['stream_descriptors_cleared'] = int(_stream_cleared)
    if passes:
        stats['surface_passes'] = passes
    if 'reverse' in buckets:
        stats['reverse_emitter'] = reverse_emitter
        stats['reverse_lamp_boxes'] = reverse_boxes
    if signal_drivers:
        stats['signal_emitters'] = emitters
        if signal_boxes:
            if 'reverse_lamp_boxes' in stats:
                raise ValueError('Multiple reverse paths claimed the same pair')
            stats['reverse_lamp_boxes'] = signal_boxes
            dedicated = [r for r in atlas.routes if r['route'] == 'textured_reverse']
            if ({r['path'] for r in dedicated} != atlas.textured_reverse_paths
                    or sum(r['triangles'] for r in dedicated) != emitters['reverse']['triangles']):
                raise ValueError('Textured reverse draw and dedicated source surfaces disagree')
            emitters['reverse']['exclusive'] = True
    if signals.keys() - signal_drivers.keys():
        stats['signal_unresolved'] = sorted(signals.keys() - signal_drivers.keys())
    if light_states:
        stats['light_states'] = light_states
        if hasattr(atlas,'night_tail'):
            light_states['night_marker'] = (
                texture_info['brake_slots'][0] if (non_legacy and texture_info and 'brake_slots' in texture_info) else 108
            )
    if non_legacy:
        stats['donor_profile'] = prof
        if 'glass' in buckets:
            stats['glass_slot'] = int(body_slot_map['glass'])
    if cabin_transfer:
        stats['cabin_transfer'] = cabin_transfer
    if cabin_skipped_reason:
        stats['cabin_skipped'] = cabin_skipped_reason
    if 'cabin' in buckets and hq_mode:
        floor = float(buckets['cabin'][0][:,1].min())
        if floor > 0:
            stats['cabin_floor'] = floor
    if hasattr(atlas, 'routes'):
        stats['source_routes'] = atlas.routes
    if texture_info:
        stats['diffuse_atlas'] = texture_info
    if ground:
        stats['ground_shadow'] = ground
    if prof is not None:
        stats['donor_profile'] = prof
    return bytes(buf), stats


def _nonlegacy_reserved_slots(tier_prof: dict, roles: dict) -> set[int]:
    res = {int(tier_prof['shadow_plane_slot'])}
    lp = tier_prof.get('lights') or {}
    for k in ('basic_light', 'basic_light2'):
        if lp.get(k) and not lp[k].get('needs_borrow'):
            res.add(int(lp[k]['mesh']))
    res.update(int(x) for x in (lp.get('basic_tail_pair') or ()))
    ss = tier_prof.get('surface_slots') or {}
    for k in ('lens_ref', 'cabin_ref'):
        if ss.get(k) is not None:
            res.add(int(ss[k]))
    if ss.get('weave_ref'):
        res.add(int(ss['weave_ref']['source_mesh']))
    if tier_prof.get('combined0'):
        res.add(int(tier_prof['combined0']['source_mesh']))
    for k in ('solid_pbr', 'glass', 'lens', 'cabin'):
        r = (roles or {}).get(k)
        if isinstance(r, dict) and r.get('template_mesh') is not None:
            res.add(int(r['template_mesh']))
    return res


def _mesh_t4_col(template_bytes: bytes, mdl, slot: int) -> tuple[int, int]:
    base = mdl._mesh_tbl + int(slot) * 128
    return (struct.unpack_from('<H', template_bytes, base + 0x14)[0],
            struct.unpack_from('<I', template_bytes, base + 4)[0])


def _nonlegacy_body_slot_map(template_bytes: bytes, mdl, tier_prof: dict, roles: dict) -> dict[str, int]:
    if mdl is None:
        mdl = gt7_mdl4.parse_mdl4(template_bytes, None)
    res = _nonlegacy_reserved_slots(tier_prof, roles)
    cands = [int(tier_prof['paint_slot'])]
    for x in list(tier_prof.get('unconditional_slots') or ()) + sorted(int(k) for k in (tier_prof.get('body_vm_cmds') or ())):
        if int(x) not in res and int(x) not in cands:
            cands.append(int(x))
    src = int(tier_prof['combined0']['source_mesh'])
    used = {_mesh_t4_col(template_bytes, mdl, src)}
    chosen: list[int] = []
    for sl in cands:
        col = _mesh_t4_col(template_bytes, mdl, sl)
        if col in used:
            continue
        chosen.append(sl)
        used.add(col)
        if len(chosen) >= 6:
            break
    if len(chosen) < 6:
        raise ValueError('Insufficient distinct body target slots with unique t4 columns')
    return {k: chosen[i] for i, k in enumerate(('paint', 'glass', 'metal_chrome', 'dark_trim', 'red_accent', 'light'))}


def compile_body_mdl4(
    template_body_bytes: bytes,
    exterior_glb_path: str,
    materials_json_path: str,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float = 0.30,
    paint_style: str = 'charcoal',
    collapse_interior: bool = False,
    atlas=None,
    patch_lod_and_bbox: bool = True,
) -> Tuple[bytes, dict]:
    """
    Graft real GT5 exterior_hq.glb into car/0001/0102/hq/body MDL4 template using strictly
    verified zero-lightIdxs, zero-car-texture FVF[0]/FVF[13] slots, gentle p4-only collapse on GTBE_BODY,
    in-place shrunk GTBE_SS_BODY and optionally suppressed bone-driven menu interior draws.
    """
    prof = getattr(atlas, 'donor_profile', None)
    if prof is not None and prof.get('name') != 'legacy_787b':
        tp = prof['hq']
        _roles = tp.get('material_roles') or {}
        body_slot_map = _nonlegacy_body_slot_map(template_body_bytes, None, tp, _roles)
        sh_plane_slots = (int(tp['shadow_plane_slot']),)
    else:
        body_slot_map = {
            'paint': 136,
            'metal_chrome': 145,
            'dark_trim': 146,
            'red_accent': 147,
            'glass': 148,
            'light': 23,
        }
        sh_plane_slots = ()
    return _compile_body_with_slots(
        template_body_bytes,
        exterior_glb_path,
        materials_json_path,
        front_z,
        rear_z,
        half_tread_f,
        half_tread_r,
        hub_y,
        paint_style,
        body_slot_map=body_slot_map,
        opaque_shader_dw2=None,
        shadow_box_slot=None,
        scale_in_place_slots=(),
        shadow_plane_slots=sh_plane_slots,
        hq_mode=True,
        patch_lod_and_bbox=patch_lod_and_bbox,
        collapse_mode='r2_body_only',
        hide_animated_interior=collapse_interior,
        atlas=atlas,
        shrink_ss_body_bounds=None,
    )


def compile_body_mdl4_r2_control(
    template_body_bytes: bytes,
    exterior_glb_path: str,
    materials_json_path: str,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float = 0.30,
    paint_style: str = 'silver',
    collapse_interior: bool = False,
) -> Tuple[bytes, dict]:
    """
    Exact Round #2 (e2cd4e6) gold-standard control for A/B Showroom/Scene diagnostics:
    uses original R2 slots (135/121/114/143/120 + SS 177/178/173/175/174), legacy packing,
    p4-only collapse on body+SS, ZERO mat_set/p150 edits, and ZERO changes to non-body models.
    """
    _ = (paint_style, collapse_interior)
    mdl = gt7_mdl4.parse_mdl4(template_body_bytes, None)
    buckets = load_glb_buckets(
        exterior_glb_path,
        materials_json_path,
        front_z=front_z,
        rear_z=rear_z,
        half_tread_f=half_tread_f,
        half_tread_r=half_tread_r,
        hub_y=hub_y,
        raw_uvs=True,
    )

    body_slot_map = {
        'paint': 135,
        'metal_chrome': 121,
        'dark_trim': 114,
        'glass': 143,
        'light': 120,
        'red_accent': 135,
    }
    ss_slot_map = {
        'paint': 177,
        'metal_chrome': 178,
        'dark_trim': 173,
        'glass': 175,
        'light': 174,
        'red_accent': 177,
    }

    body_meshes = {dc.mesh_idx for dc in mdl.walk_model_vm('GTBE_BODY')}
    ss_meshes = {dc.mesh_idx for dc in mdl.walk_model_vm('GTBE_SS_BODY')}
    interior_meshes = {dc.mesh_idx for dc in mdl.walk_model_vm('GTBE_INTERIOR_SHARE')} | {
        dc.mesh_idx for dc in mdl.walk_model_vm('GTBE_MENU_INTERIOR')
    }
    assert not ((body_meshes | ss_meshes) & interior_meshes), 'Unexpected interior/body mesh overlap'

    buf = bytearray(template_body_bytes)
    active_slots: set[int] = set()
    total_tris = 0
    total_verts = 0

    for bname, geom in buckets.items():
        pos, nrm, uv, idx = geom
        b_mi = body_slot_map[bname]
        s_mi = ss_slot_map[bname]
        active_slots.add(b_mi)
        active_slots.add(s_mi)

        b_fvf = struct.unpack_from('<I', buf, mdl._mesh_tbl + b_mi * 0x80 + 8)[0]
        s_fvf = struct.unpack_from('<I', buf, mdl._mesh_tbl + s_mi * 0x80 + 8)[0]

        vb_ib = _patch_mesh_entry_with_buffers(
            buf, mdl._mesh_tbl, b_mi, mdl.fvfs, pos, nrm, uv, idx,
            patch_lod_and_bbox=False, r2_legacy_pack=True,
        )
        _patch_mesh_entry_with_buffers(
            buf, mdl._mesh_tbl, s_mi, mdl.fvfs, pos, nrm, uv, idx,
            existing_vb_ib=vb_ib if b_fvf == s_fvf else None,
            patch_lod_and_bbox=False, r2_legacy_pack=True,
        )
        total_tris += len(idx) // 3
        total_verts += len(pos)

    for mi in sorted((body_meshes | ss_meshes) - active_slots):
        _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)

    tail_pad = align_up(len(buf), 256) - len(buf)
    if tail_pad:
        buf.extend(b'\x00' * tail_pad)
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    struct.pack_into('<I', buf, 0x0C, len(buf) - hdr08)

    all_pos = _merge_bucket_geometry(buckets)[0] if buckets else np.zeros((1, 3), dtype=np.float32)
    return bytes(buf), {
        'buckets': {k: int(len(v[3]) // 3) for k, v in buckets.items()},
        'total_tris': total_tris,
        'total_verts': total_verts,
        'bbox_min': [float(x) for x in all_pos.min(axis=0).tolist()],
        'bbox_max': [float(x) for x in all_pos.max(axis=0).tolist()],
        'output_size': len(buf),
        'mode': 'r2_control',
    }


def compile_race_body_mdl4(
    template_race_body_bytes: bytes,
    exterior_glb_path: str,
    materials_json_path: str,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float = 0.30,
    paint_style: str = 'charcoal',
    *,
    suppress_race_patches: bool = False,
    inset_race_proxies: bool = True,
    atlas=None,
    offline_preview: bool = False,
) -> Tuple[bytes, dict]:
    """
    Graft real GT5 exterior_hq.glb into compact car/0001/0102/race/body MDL4 template
    using verified unconditional opaque PBR (mdw2=0x4a, FVF[1]) slots. The live compiler applies the project budget.
    """
    prof = getattr(atlas, 'donor_profile', None)
    if prof is not None and prof.get('name') != 'legacy_787b':
        tp = prof['race']
        _roles = tp.get('material_roles') or {}
        race_slot_map = _nonlegacy_body_slot_map(template_race_body_bytes, None, tp, _roles)
        sh_box = None
        scale_slots = ()
        sh_plane_slots = (int(tp['shadow_plane_slot']),)
        dw2 = None
    else:
        race_slot_map = {
            'paint': 105,
            'metal_chrome': 16,
            'dark_trim': 115,
            'red_accent': 14,
            'glass': 107,
            'light': 15,
        }
        sh_box = 117
        scale_slots = (131, 132, 134)
        sh_plane_slots = (123,)
        dw2 = 0x4A
    compiled, stats = _compile_body_with_slots(
        template_race_body_bytes,
        exterior_glb_path,
        materials_json_path,
        front_z,
        rear_z,
        half_tread_f,
        half_tread_r,
        hub_y,
        paint_style,
        body_slot_map=race_slot_map,
        opaque_shader_dw2=dw2,
        shadow_box_slot=sh_box,
        scale_in_place_slots=scale_slots,
        shadow_plane_slots=sh_plane_slots,
        suppress_race_patches=suppress_race_patches,
        inset_race_proxies=inset_race_proxies,
        atlas=atlas,
    )
    stats['suppress_race_patches'] = suppress_race_patches
    stats['inset_race_proxies'] = inset_race_proxies
    # Historical project guard for live builds, not a GT7 engine constant.
    stats['over_project_budget'] = len(compiled) >= PROJECT_RACE_BODY_BUDGET
    if stats['over_project_budget'] and not offline_preview:
        raise ValueError(f'race/body exceeds compiler budget: {len(compiled):,} B')
    return compiled, stats


def _p150_bound_mats(raw: bytes) -> set[int]:
    p150 = struct.unpack_from('<Q', raw, 0x150)[0]
    if p150 == 0:
        return set()
    cnt150 = struct.unpack_from('<H', raw, p150)[0]
    arr150 = struct.unpack_from('<Q', raw, p150 + 8)[0]
    bound: set[int] = set()
    for i in range(cnt150):
        _sp, code, _u1, tptr, _u2 = struct.unpack_from('<QIIQQ', raw, arr150 + i * 0x20)
        tcnt = code >> 16
        if tptr and tcnt:
            for j in range(tcnt):
                bound.add(struct.unpack_from('<H', raw, tptr + j * 16)[0])
    return bound


def retain_live_bindings(raw, stats):
    """Drop p150 targets only when no live mesh references their material."""
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    live = {mdl.resolve_mesh_material(i)[0] for i in stats['geometry_cleanup']['live']}
    if not live or not live <= set(range(len(mdl.materials))):
        raise ValueError('Invalid live material set')
    out = bytearray(raw)
    _unlink_p150_materials(out, set(range(len(mdl.materials))) - live)
    check = gt7_mdl4.parse_mdl4(out, None)
    for i in live:
        if check.materials[i] != mdl.materials[i]:
            raise ValueError(f'Live material binding changed: {i}')
    return bytes(out), sorted(live)


def rebuild_body_vm(raw: bytes, donor_profile: dict, *, hq: bool, stats: dict) -> bytes:
    """Emit a clean GTBE_BODY VM program for a non-legacy donor without byte-tetris."""
    tier_prof = donor_profile['hq'] if hq else donor_profile['race']
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    out = bytearray(raw)
    v0, v1 = mdl.model_vm_ranges[mdl.models['GTBE_BODY']]
    orig_len = v1 - v0
    cmd_map = {int(k): int(v) for k, v in (tier_prof.get('body_vm_cmds') or {}).items()}
    next_cmd = max(cmd_map.values(), default=-1) + 1

    def _draw(slot: int) -> bytes:
        nonlocal next_cmd
        cid = cmd_map.get(int(slot))
        if cid is None:
            cid = next_cmd
            next_cmd += 1
        return struct.pack('<BHH', 0x3b, int(slot), int(cid))

    # Preserve 0x46 + optional 0x55 LOD header verbatim on Race donors.
    if (not hq) and orig_len >= 4 and out[v0 + 1] == 0x55:
        lod_cnt = struct.unpack_from('<H', out, v0 + 2)[0]
        pos = v0 + 4
        for _ in range(lod_cnt):
            fl = out[pos]
            pos += 17 + (fl & 1) + (fl & 2) + (fl >> 3)
        prog = bytearray(out[v0:pos])
        has_lod = lod_cnt > 0
    else:
        prog = bytearray(b'\x46')
        has_lod = False

    live = list((stats.get('geometry_cleanup') or {}).get('live') or ())
    shadow_slot = int(tier_prof['shadow_plane_slot'])
    proxies = set(int(s) for s in (stats.get('generated_proxies') or ())) | {shadow_slot}
    lights = stats.get('light_states') or {}
    tail = ((stats.get('diffuse_atlas') or {}).get('controlled_tail') or {})
    brake = stats.get('brake') or {}
    lens_slots = set(int(s) for s in ((stats.get('surface_passes') or {}).get('lens') or ()))
    cabin_slots = set(int(s) for s in ((stats.get('surface_passes') or {}).get('cabin') or ()))
    glass_slot = stats.get('glass_slot')

    switched = set()
    if lights:
        switched.update(int(s) for s in (lights.get('draws') or {}).values())
    if tail.get('draws'):
        switched.update(int(s) for s in tail['draws'])
    if brake:
        switched.update((int(brake['released']), int(brake['braking'])))
    transparent = sorted(s for s in live if s in lens_slots or (glass_slot is not None and s == int(glass_slot)))
    transparent_set = set(transparent)

    # 1. Opaque body draws (including factory paint panel, cabin, weave).
    for slot in sorted(live):
        if slot in proxies or slot in switched or slot in transparent_set or slot in cabin_slots:
            continue
        prog.extend(_draw(slot))

    # 2. Headlights (fixed bulbs or pop-up day/night/lit switch).
    if lights:
        draws_map = lights.get('draws') or {}
        if lights.get('fixed'):
            for slot in sorted(set(int(s) for s in draws_map.values())):
                prog.extend(_draw(slot))
        else:
            day = _draw(draws_map['day']) if 'day' in draws_map else b''
            night = b''.join(_draw(draws_map[k]) for k in ('night', 'lit') if k in draws_map)
            if day and night:
                prog.extend(struct.pack('<BHBH', 0x36, int(lights['variable']), 1, len(night) + 2))
                prog.extend(night)
                prog.extend(bytes((0x09, len(day))))
                prog.extend(day)
            else:
                prog.extend(day or night)

    # 3. Race controlled tail (with distance branch when 2 slots exist).
    rear = [int(s) for s in (tail.get('draws') or ())]
    if len(rear) == 2 and has_lod:
        near_b = _draw(rear[0])
        far_b = _draw(rear[1])
        prog.extend(struct.pack('<BHBHH', 0x56, 0, 2, 2, len(near_b) + 2))
        prog.extend(near_b)
        prog.extend(bytes((0x5d, len(far_b))))
        prog.extend(far_b)
    elif rear:
        prog.extend(_draw(rear[-1]))

    # 4. BRAKE switch (with optional night_marker nested switch).
    if brake:
        b_var = int(brake['variable'])
        on_b = _draw(brake['braking'])
        off_b = _draw(brake['released'])
        marker_var = brake.get('marker_var')
        if marker_var is not None:
            m_blk = struct.pack('<BHBH', 0x36, int(marker_var), 1, len(off_b)) + off_b
        else:
            m_blk = off_b
        prog.extend(struct.pack('<BHBH', 0x36, b_var, 1, len(on_b) + 2))
        prog.extend(on_b)
        prog.extend(bytes((0x09, len(m_blk))))
        prog.extend(m_blk)

    # 5. Transparent glass & lens covers strictly after bulbs.
    for slot in transparent:
        if slot not in lens_slots:
            prog.extend(_draw(slot))
    for slot in sorted(lens_slots):
        if slot in transparent_set:
            prog.extend(_draw(slot))

    prog.append(0x47)
    if len(prog) > orig_len:
        raise ValueError(f'Rebuilt GTBE_BODY VM ({len(prog)} B) exceeds donor capacity ({orig_len} B)')
    out[v0:v0 + len(prog)] = prog
    out[v0 + len(prog):v1] = bytes(orig_len - len(prog))
    return bytes(out)


def bind_factory_rows(raw, out, mdl, stats, slot, ids):
    """Share the exact same T4 names, fallback rows and storage for solid and textured paints."""
    def q(at):
        return struct.unpack_from('<Q', raw, at)[0]
    ms = q(0x100)
    table = q(ms + 96) + 24
    desc = mdl.t4_tables[1]
    keep = set()
    if 'controlled_tail' in stats['diffuse_atlas']:
        keep.add(stats['diffuse_atlas']['controlled_tail']['material'])
    tail_d = stats['diffuse_atlas'].get('tail')
    if tail_d:
        keep.add(tail_d['material'])
    if 'material' in stats.get('light_states', {}):
        keep.add(stats['light_states']['material'])
    keep.update(stats.get('light_states', {}).get('materials', {}).values())
    if stats.get('reverse_emitter'):
        keep.add(stats['reverse_emitter']['material'])
    keep.update(d['material'] for d in stats.get('signal_emitters', {}).values())
    _unlink_p150_materials(out, set(range(len(mdl.materials))) - keep)
    from modkit.targets.gt7 import mdl4_storage
    # Allocate t4 rows inside reclaimed p150 target arrays, or fallback to 0x188 arena.
    rows = []
    for n, material in enumerate(ids + [ids[0], ids[0]]):
        row = list(desc.rows[0 if n < len(ids) else min(n - len(ids) + 1, desc.n_rows - 1)])
        row[slot] = material
        rows.extend(row)
    p = q(0x150)
    ar = q(p + 8)
    start = end = 0
    for i in range(struct.unpack_from('<H', raw, p)[0]):
        entry = ar + i * 32
        if struct.unpack_from('<H', out, entry + 10)[0]:
            start = end = 0
            continue
        cur = q(entry + 16)
        if cur != end:
            start = end = cur
        end += struct.unpack_from('<H', raw, entry + 10)[0] * 16
        if end - start >= 4 * len(rows):
            break
    if end - start < len(rows) * 4 or any(out[start:end]):
        start = mdl4_storage.allocate(out, 4 * len(rows), high=True)
    struct.pack_into('<I', out, table + 8, len(ids) + 2)
    struct.pack_into('<Q', out, table + 16, start)
    struct.pack_into(f'<{len(rows)}I', out, start, *rows)
    pool_p = q(ms + 64)
    names = q(ms + 112)
    first, = struct.unpack_from('<I', raw, table + 12)
    keys = [f'extColor{i}' for i in range(len(ids))] + ['patternPaint', 'paint']
    required = 8 * (first + len(keys)) + sum(len(key) + 1 for key in keys)
    directory = mdl4_storage.allocate(out, required)
    strings = directory + 8 * (first + len(keys))
    blob = bytearray()
    records = bytearray(raw[names:names + 8 * first])
    for key, index in sorted((key, i) for i, key in enumerate(keys)):
        records.extend(struct.pack('<II', strings + len(blob) - pool_p, index))
        blob.extend(key.encode('ascii') + b'\0')
    limit = strings + len(blob)
    out[directory:limit] = records + blob
    struct.pack_into('<Q', out, ms + 112, directory)
    struct.pack_into('<I', out, ms + 32, first + len(keys))


def install_factory_rows(raw, stats, colors, hq, donor_profile=None):
    """Use GT7's per-variation material rows plus the two reserved fallback rows."""
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    out = bytearray(raw)
    def q(at):
        return struct.unpack_from('<Q', raw, at)[0]
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    ms = q(0x100)
    mats, layouts, table = q(ms+72), q(ms+80), q(ms+96)+24
    if non_legacy:
        np_info = stats['diffuse_atlas'].get('native_paint') or {}
        if 'slot' not in np_info:
            raise ValueError('Missing non-legacy factory paint panel metadata')
        panel = int(np_info['slot'])
        tier_key = 'hq' if hq else 'race'
        tier_prof = donor_profile.get(tier_key) or {}
        roles = tier_prof.get('material_roles') or {}
        solid = roles.get('solid_pbr')
        if not solid:
            raise ValueError(f'Donor {donor_profile.get("name")} missing solid_pbr role for factory rows')
        desc = mdl.t4_tables[1]
        if desc.n_rows < 1:
            raise ValueError('Empty donor paint variant table')
        slot = struct.unpack_from('<I', raw, mdl._mesh_tbl + panel * 128 + 4)[0]
        if slot >= desc.cnt:
            raise ValueError(f'Factory paint t4 column {slot} out of range {desc.cnt}')
        live = stats['geometry_cleanup']['live']
        protected = {mdl.resolve_mesh_material(i)[0] for i in live}
        protected.add(int(solid['template_material']))
        for rk in ('glass', 'lens'):
            if roles.get(rk):
                protected.add(int(roles[rk]['template_material']))
        if tier_prof.get('combined0'):
            try:
                protected.add(int(mdl.resolve_mesh_material(int(tier_prof['combined0']['source_mesh']))[0]))
            except Exception:
                pass
        _lp_f = tier_prof.get('lights') or {}
        for _k in ('basic_light', 'basic_light2'):
            if _lp_f.get(_k):
                protected.add(int(_lp_f[_k]['material']))
        for _lm in (_lp_f.get('light_meshes') or {}).values():
            for _e in _lm:
                protected.add(int(_e['material']))
        uniforms = [q(mats + i * 48 + 24) for i in range(len(mdl.materials))]
        t_ref = int(solid['template_material'])
        t_off = mats + t_ref * 48
        t_dws = struct.unpack_from('<12I', out, t_off)
        t_uptr = int(t_dws[6])
        t_cap = int(solid['capacity'])
        t_pay = int(solid['payload_offset'])
        t_mode = solid.get('mode')
        if not (t_uptr and ms <= t_uptr and t_uptr + t_cap <= q(0x108)):
            raise ValueError('Invalid solid_pbr template uniform storage')
        ids = []
        for i, ptr in enumerate(uniforms):
            dest = mats + i * 48
            layout, = struct.unpack_from('<H', raw, dest + 8)
            capacity, = struct.unpack_from('<H', raw, layouts + 40 * layout + 8)
            if (not ptr or i in protected or not q(dest + 16) or capacity < t_cap
                    or uniforms.count(ptr) != 1 or not ms <= ptr < ptr + t_cap <= q(0x108)):
                continue
            out[dest:dest + 24] = raw[t_off:t_off + 24]
            out[ptr:ptr + t_cap] = raw[t_uptr:t_uptr + t_cap]
            # Match the V12 legacy factory-row convention: the stock PBR
            # payload stores sRGB-normalised RGB directly (v / 255).
            lin_rgb = tuple(float(v) / 255.0 for v in colors[len(ids)])
            uoff = ptr + t_pay
            if t_mode == 'pbr6':
                struct.pack_into('<6f', out, uoff, *lin_rgb, 0.60, 0.60, 0.30)
            elif t_mode == 'pbr5':
                struct.pack_into('<5f', out, uoff, *lin_rgb, 0.60, 0.30)
            elif t_mode == 'pbr4':
                struct.pack_into('<4f', out, uoff, *lin_rgb, 0.30)
            else:
                struct.pack_into('<3f', out, uoff, *lin_rgb)
            ids.append(i)
            if len(ids) == len(colors):
                break
        if len(ids) != len(colors):
            raise ValueError(f'Insufficient independent material storage ({len(ids)}/{len(colors)})')
        bind_factory_rows(raw, out, mdl, stats, slot, ids)
        stats['factory_rows'] = dict(mesh=panel, materials=ids, colors=colors)
        return bytes(out)

    panel, sample = (137, 145) if hq else (81, 14)
    desc = mdl.t4_tables[1]
    live = stats['geometry_cleanup']['live']
    def group(i):
        return struct.unpack_from('<H', raw, mdl._mesh_tbl+i*128+20)[0]
    solid_ref = stats['diffuse_atlas']['native_paint'].get('reference_material')
    if (desc.n_rows != 3 or [i for i in live if group(i) == 1] != [panel]
            or (sample not in live and solid_ref is None) or panel not in live):
        raise ValueError('Unexpected paint table consumers')
    slot = struct.unpack_from('<I', raw, mdl._mesh_tbl+panel*128+4)[0]
    ref = mats + (solid_ref if solid_ref is not None else mdl.resolve_mesh_material(sample)[0])*48
    if struct.unpack_from('<I', raw, ref+8)[0] != (103 if hq else 74):
        raise ValueError('Unexpected solid surface shader')
    protected = {mdl.resolve_mesh_material(i)[0] for i in live}
    if solid_ref is not None:
        protected.add(solid_ref)
    uniforms = [q(mats+i*48+24) for i in range(len(mdl.materials))]
    ids = []
    for i, ptr in enumerate(uniforms):
        dest = mats+i*48
        layout, = struct.unpack_from('<H', raw, dest+8)
        capacity, = struct.unpack_from('<H', raw, layouts+40*layout+8)
        if (not ptr or i in protected or not q(dest+16) or capacity < 88
                or uniforms.count(ptr) != 1 or not ms <= ptr < ptr+88 <= q(0x108)):
            continue
        out[dest:dest+24] = raw[ref:ref+24]
        size = 88 if hq else 20
        out[ptr:ptr+size] = raw[q(ref+24):q(ref+24)+size]
        struct.pack_into('<3f', out, ptr+(64 if hq else 0), *(v/255 for v in colors[len(ids)]))
        ids.append(i)
        if len(ids) == len(colors):
            break
    if len(ids) != len(colors):
        raise ValueError('Insufficient independent material storage')
    tail = stats['diffuse_atlas'].get('tail')
    keep = {tail['material']} if tail else set()
    if 'controlled_tail' in stats['diffuse_atlas']:
        keep.add(stats['diffuse_atlas']['controlled_tail']['material'])
    if 'material' in stats.get('light_states',{}):
        keep.add(stats['light_states']['material'])
    keep.update(stats.get('light_states', {}).get('materials', {}).values())
    # Keep the native tail controller outside the reclaimed area.
    # Reuse only consecutive cleared p150 target arrays, never pointer records.
    _unlink_p150_materials(out, set(range(len(mdl.materials))) - keep)
    p = q(0x150)
    ar = q(p+8)
    start = end = q(ar+16)
    rows = []
    for n, material in enumerate(ids + [ids[0], ids[0]]):
        row = list(desc.rows[0 if n < len(ids) else n-len(ids)+1])
        row[slot] = material
        rows.extend(row)
    for i in range(struct.unpack_from('<H', raw, p)[0]):
        entry = ar+i*32
        if struct.unpack_from('<H', out, entry+10)[0]:
            start = end = 0
            continue
        if q(entry+16) != end:
            start = end = q(entry+16)
        end += struct.unpack_from('<H', raw, entry+10)[0]*16
        if end-start >= 4*len(rows):
            break
    if end-start < len(rows)*4 or any(out[start:end]):
        raise ValueError('Insufficient retired control storage')
    struct.pack_into('<I', out, table+8, len(ids)+2)
    struct.pack_into('<Q', out, table+16, start)
    struct.pack_into(f'<{len(rows)}I', out, start, *rows)
    # Each t4 record also indexes a sorted (pool-relative name, local row)
    # slice in ms+0x70. Leaving the original 3 entries reads into TXS3.
    pool = q(ms+64)
    names = q(ms+112)
    first, = struct.unpack_from('<I', raw, table+12)
    count, = struct.unpack_from('<I', raw, ms+32)
    if first != 1 or count != first + desc.n_rows or pool != q(0xc8):
        raise ValueError('Unexpected material name directory')
    keys = [f'extColor{i}' for i in range(len(ids))] + ['patternPaint', 'paint']
    directory = q(0x188) + 256
    strings = directory + 8*(first+len(keys))
    blob = bytearray()
    records = bytearray(raw[names:names+8*first])
    for key, index in sorted((key, i) for i, key in enumerate(keys)):
        records.extend(struct.pack('<II', strings+len(blob)-pool, index))
        blob.extend(key.encode('ascii') + b'\0')
    limit = strings + len(blob)
    if not q(0x188) or limit > q(0x1a8) or any(raw[directory:limit]):
        raise ValueError('No retired stream space for material names')
    out[directory:limit] = records + blob
    struct.pack_into('<Q', out, ms+112, directory)
    struct.pack_into('<I', out, ms+32, first+len(keys))
    stats['factory_rows'] = dict(mesh=panel, materials=ids, colors=colors)
    return bytes(out)
