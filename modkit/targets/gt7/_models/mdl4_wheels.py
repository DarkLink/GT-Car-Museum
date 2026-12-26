# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Wheel geometry, rotation states and wheel resource retirement."""
from __future__ import annotations

import json
import struct
from typing import List, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4
from .mdl4_mesh import (
    align_up, _read_accessor, _compute_smooth_normals, _patch_mesh_entry_with_buffers,
    _collapse_mesh_ranges_r2, _collapse_mesh_ranges, _scale_mesh_in_place_to_bbox,
)
from .mdl4_geometry import (
    load_glb_buckets,
)


def _wheel_groups(mesh_geoms):
    """Resolve instanced names only when an alternate FIX confirms the axle geometry."""
    result = list(mesh_geoms)
    seen = set()
    for i, (name, geom) in enumerate(mesh_geoms):
        if '|FIX|' not in name:
            continue
        if name in seen:
            axle = name.strip('|').split('|')[0]
            matches = {n.strip('|').split('|')[0] for n, other in mesh_geoms
                       if '|FIX|' not in n and '|FIX' in n
                       and np.array_equal(geom[0], other[0]) and np.array_equal(geom[3], other[3])}
            if len(matches) == 1 and axle not in matches and matches <= {'FIX1','FIX3'}:
                result[i] = (name.replace(axle, next(iter(matches)), 1), geom)
        seen.add(name)
    return result


def load_wheel_front_rear(
    wheel_glb_path: str,
    *,
    raw_uvs: bool = False,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Extract deduplicated single front and rear wheel meshes from wheel_hq.glb,
    avoiding overlapping 8x LOD/duplicate merges and preserving staggered front/rear sizes.
    """
    raw = open(wheel_glb_path, 'rb').read()
    jlen = struct.unpack_from('<I', raw, 12)[0]
    g = json.loads(raw[20 : 20 + jlen])
    bin_data = raw[20 + jlen + 8 :]

    mesh_geoms: List[Tuple[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for mesh in g.get('meshes', []):
        all_p, all_n, all_u, all_i = [], [], [], []
        vbase = 0
        for prim in mesh.get('primitives', []):
            attrs = prim['attributes']
            pos = _read_accessor(g, bin_data, attrs['POSITION']).astype(np.float32)
            idx = _read_accessor(g, bin_data, prim['indices']).astype(np.uint32).reshape(-1)
            idx = idx[: (len(idx) // 3) * 3]
            if len(idx) < 3:
                continue
            if 'NORMAL' in attrs:
                nrm = _read_accessor(g, bin_data, attrs['NORMAL']).astype(np.float32)
            else:
                nrm = _compute_smooth_normals(pos, idx)
            if 'TEXCOORD_0' in attrs:
                uv = _read_accessor(g, bin_data, attrs['TEXCOORD_0']).astype(np.float32)
                if not raw_uvs:
                    uv = np.where(np.isfinite(uv) & (np.abs(uv) <= 8.0), uv, 0.0).astype(np.float32)
                    uv = np.mod(uv, 1.0).astype(np.float32)
            else:
                uv = np.zeros((len(pos), 2), dtype=np.float32)
            all_p.append(pos)
            all_n.append(nrm)
            all_u.append(uv)
            all_i.append(idx + vbase)
            vbase += len(pos)
        if all_p:
            merged = (
                np.concatenate(all_p, axis=0).astype(np.float32),
                np.concatenate(all_n, axis=0).astype(np.float32),
                np.concatenate(all_u, axis=0).astype(np.float32),
                np.concatenate(all_i, axis=0).astype(np.uint32),
            )
            mesh_geoms.append((mesh.get('name', '').upper(), merged))

    if not mesh_geoms:
        raise ValueError(f'No valid wheel meshes found in {wheel_glb_path}')

    def _pick(
        tokens: Sequence[str],
        default_geom: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # A stock rim may be split across several material primitives. Merge
        # one FIX group only, never FIX5/FIX6 duplicates or optional variants.
        stock = [(name, geom) for name, geom in mesh_geoms
                 if '|FIX|' in name and any(tok in name for tok in tokens)]
        if stock:
            group = stock[0][0].strip('|').split('|')[0]
            pieces = [geom for name, geom in stock if name.strip('|').split('|')[0] == group]
            if len(pieces) > 1:
                offsets = np.cumsum([0]+[len(g[0]) for g in pieces[:-1]])
                return (*[np.concatenate([g[i] for g in pieces]) for i in range(3)],
                        np.concatenate([g[3]+int(off) for g, off in zip(pieces, offsets)]))
            return pieces[0]
        for name_up, geom in mesh_geoms:
            if any(tok in name_up for tok in tokens):
                return geom
        return default_geom

    mesh_geoms = _wheel_groups(mesh_geoms)
    front_geom = _pick(('FIX1', 'FRONT_LEFT', 'H_F_WHEEL', '_WHEEL_FRONT|'), mesh_geoms[0][1])
    rear_geom = _pick(('FIX3', 'REAR_LEFT', 'H_R_WHEEL', '_WHEEL_REAR|'), front_geom)
    return front_geom, rear_geom


def wheel_branch(node):
    # Re-read names for archived IR created before numbered switches were known.
    from modkit.frontends.gt5.mdl3 import wheel_switch
    return wheel_switch(node['name'].split('|')) or node['extras']['switches'].get('wheel', 'common')


def race_wheel_states(path):
    """Read the explicit GT5 MODEL and BLUR branches, retaining the common barrel."""
    with open(path, 'rb') as fp:
        raw = fp.read()
    n = struct.unpack_from('<I', raw, 12)[0]
    doc = json.loads(raw[20:20 + n])
    binary = raw[28 + n:]
    groups = {}
    for node in doc['nodes']:
        tokens = node['name'].strip('|').split('|')
        if 'FIX' not in tokens:
            continue
        group = tokens[0].upper()
        axis = wheel_branch(node)
        groups.setdefault(group, {}).setdefault(axis, []).append(node)
    axles = {}
    for group, parts in groups.items():
        if 'model' not in parts or 'blur' not in parts:
            continue
        if 'SHADOW' in group:
            continue
        if group == 'FIX1' or 'FRONT_LEFT' in group or group.endswith('_WHEEL_FRONT'):
            axle = 'front'
        elif group == 'FIX3' or 'REAR_LEFT' in group or group.endswith('_WHEEL_REAR'):
            axle = 'rear'
        else:
            continue
        if axle in axles:
            raise ValueError('Ambiguous GT5 wheel groups')
        axles[axle] = parts
    if 'front' not in axles:
        raise ValueError('No GT5 front wheel speed switch')
    if 'rear' not in axles and any('REAR' in k or k == 'FIX3' for k in groups):
        raise ValueError('Rear wheel exists without a mapped speed switch')
    report = {}
    def merge(axle, branch):
        parts = axles.get(axle, axles['front'])
        arrays = [[], [], [], []]
        base = 0
        sources = report[axle + '_' + branch] = {'used': [], 'deferred_billboards': []}
        for node in parts.get('common', []) + parts[branch]:
            prim, = doc['meshes'][node['mesh']]['primitives']
            attrs = prim['attributes']
            pos, normal, uv = [_read_accessor(doc, binary, attrs[k]).astype(np.float32)
                               for k in ('POSITION', 'NORMAL', 'TEXCOORD_0')]
            idx = _read_accessor(doc, binary, prim['indices']).astype(np.uint32).reshape(-1)
            mid = node['extras']['gt5_mesh']
            # A flat two-triangle effect needs its mask. An opaque rim shader
            # would turn it into a square. Keep it in the source scene.
            if branch == 'blur' and len(idx) == 6 and np.ptp(pos[:, 0]) < 1e-6:
                sources['deferred_billboards'].append(mid)
                continue
            if idx.max() >= len(pos) or len(idx) % 3 or not np.isfinite(pos).all():
                raise ValueError('Invalid GT5 race wheel mesh')
            sources['used'].append(mid)
            for dst, values in zip(arrays, (pos, normal, uv, idx + base)):
                dst.append(values)
            base += len(pos)
        if not any(node['extras']['gt5_mesh'] in sources['used'] for node in parts[branch]):
            raise ValueError('Missing renderable GT5 wheel branch')
        return tuple(np.concatenate(a) for a in arrays)
    return {key: [merge(axle, key) for axle in ('front', 'rear')] for key in ('model', 'blur')}, report


def compile_wheel_mdl4_r2_control(template_wheel_bytes: bytes, wheel_glb_path: str) -> Tuple[bytes, dict]:
    """Exact Round #2 (e2cd4e6) hq/wheel control: raw_uvs, FVF[1] slots (1,7,13,18), p4-only collapse, shadows untouched."""
    mdl = gt7_mdl4.parse_mdl4(template_wheel_bytes, None)
    merged = load_glb_buckets(wheel_glb_path, materials_json_path=None, raw_uvs=True)
    pos, nrm, uv, idx = merged['all']

    wheel_slots = (1, 7, 13, 18)
    all_draw_meshes: set[int] = set()
    for mn in ('FIX1_wheel_front_left|FIX', 'FIX2_wheel_front_right|FIX', 'FIX3_wheel_rear_left|FIX', 'FIX4_wheel_rear_right|FIX'):
        all_draw_meshes.update(dc.mesh_idx for dc in mdl.walk_model_vm(mn))

    buf = bytearray(template_wheel_bytes)
    shared_vb_ib = _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, wheel_slots[0], mdl.fvfs, pos, nrm, uv, idx,
        patch_lod_and_bbox=False, r2_legacy_pack=True,
    )
    for slot in wheel_slots[1:]:
        _patch_mesh_entry_with_buffers(
            buf, mdl._mesh_tbl, slot, mdl.fvfs, pos, nrm, uv, idx,
            existing_vb_ib=shared_vb_ib, patch_lod_and_bbox=False, r2_legacy_pack=True,
        )

    for mi in sorted(all_draw_meshes - set(wheel_slots)):
        _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)

    tail_pad = align_up(len(buf), 256) - len(buf)
    if tail_pad:
        buf.extend(b'\x00' * tail_pad)
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    struct.pack_into('<I', buf, 0x0C, len(buf) - hdr08)
    return bytes(buf), {'wheel_tris': int(len(idx) // 3), 'wheel_verts': int(len(pos)), 'output_size': len(buf), 'mode': 'r2_control'}


def compile_wheel_mdl4(template_wheel_bytes: bytes, wheel_glb_path: str, *, source_shadows=False) -> Tuple[bytes, dict]:
    """Keep native draw programs. Optionally cast shadows from the actual GT5 rims."""
    mdl = gt7_mdl4.parse_mdl4(template_wheel_bytes, None)
    (f_pos, f_nrm, f_uv, f_idx), (r_pos, r_nrm, r_uv, r_idx) = load_wheel_front_rear(wheel_glb_path)

    all_draw_meshes: set[int] = set()
    for mn in ('FIX1_wheel_front_left|FIX', 'FIX2_wheel_front_right|FIX', 'FIX3_wheel_rear_left|FIX', 'FIX4_wheel_rear_right|FIX'):
        all_draw_meshes.update(dc.mesh_idx for dc in mdl.walk_model_vm(mn))

    buf = bytearray(template_wheel_bytes)
    # Outer FVF[1] slots: front=(1, 7), rear=(13, 18)
    f_out_vb = _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 1, mdl.fvfs, f_pos, f_nrm, f_uv, f_idx, patch_lod_and_bbox=False
    )
    _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 7, mdl.fvfs, f_pos, f_nrm, f_uv, f_idx, existing_vb_ib=f_out_vb, patch_lod_and_bbox=False
    )
    r_out_vb = _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 13, mdl.fvfs, r_pos, r_nrm, r_uv, r_idx, patch_lod_and_bbox=False
    )
    _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 18, mdl.fvfs, r_pos, r_nrm, r_uv, r_idx, existing_vb_ib=r_out_vb, patch_lod_and_bbox=False
    )

    # Inner FVF[0] slots: front=(0, 6), rear=(12, 17)
    f_in_vb = _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 0, mdl.fvfs, f_pos, f_nrm, f_uv, f_idx, patch_lod_and_bbox=False
    )
    _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 6, mdl.fvfs, f_pos, f_nrm, f_uv, f_idx, existing_vb_ib=f_in_vb, patch_lod_and_bbox=False
    )
    r_in_vb = _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 12, mdl.fvfs, r_pos, r_nrm, r_uv, r_idx, patch_lod_and_bbox=False
    )
    _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, 17, mdl.fvfs, r_pos, r_nrm, r_uv, r_idx, existing_vb_ib=r_in_vb, patch_lod_and_bbox=False
    )

    keep_wheel = {0, 1, 6, 7, 12, 13, 17, 18}
    wheel_shadows = {27, 28, 29, 30}
    w_tiny_min = (-0.005, -0.005, -0.005)
    w_tiny_max = (0.005, 0.005, 0.005)
    if source_shadows:
        for corner in range(4):
            side = ('front_left', 'front_right', 'rear_left', 'rear_right')[corner]
            name = f'FIX{corner + 1}_wheel_shadow_{side}|FIX'
            draw, = mdl.walk_model_vm(name)
            if draw.mesh_idx != 27 + corner:
                raise ValueError('Unexpected wheel shadow draw')
            geom = (f_pos, f_nrm, f_uv, f_idx) if corner < 2 else (r_pos, r_nrm, r_uv, r_idx)
            _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, draw.mesh_idx, mdl.fvfs, *geom)
    for mi in range(mdl._mesh_cnt):
        if mi not in (keep_wheel | wheel_shadows):
            _collapse_mesh_ranges_r2(buf, mdl._mesh_tbl, mi)
            _scale_mesh_in_place_to_bbox(buf, mdl._mesh_tbl, mi, mdl.fvfs, w_tiny_min, w_tiny_max)

    tail_pad = align_up(len(buf), 256) - len(buf)
    if tail_pad:
        buf.extend(b'\x00' * tail_pad)
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    struct.pack_into('<I', buf, 0x0C, len(buf) - hdr08)
    front_tris = int(len(f_idx) // 3)
    rear_tris = int(len(r_idx) // 3)
    return bytes(buf), {
        'wheel_tris': front_tris,
        'source_shadows': source_shadows,
        'wheel_front_tris': front_tris,
        'wheel_rear_tris': rear_tris,
        'wheel_verts': int(len(f_pos)),
        'output_size': len(buf),
    }


def compile_race_wheel_mdl4(template_race_wheel_bytes: bytes, wheel_glb_path: str, *, state_path=None) -> bytes:
    """Keep the native draw programs and pack each axle and FVF independently."""
    mdl = gt7_mdl4.parse_mdl4(template_race_wheel_bytes, None)
    if state_path:
        states, _ = race_wheel_states(state_path)
    else:
        states = {'model': load_wheel_front_rear(wheel_glb_path)}
    buf = bytearray(template_race_wheel_bytes)
    # Order preserves the byte-identical legacy output when BLUR shares MODEL.
    shared = {}
    for axle, slots in enumerate(((3, 11, 8, 16), (20, 28, 24, 32))):
        for slot in slots:
            branch = 'blur' if state_path and slot in slots[:2] else 'model'
            key = (axle, branch)
            shared[key] = _patch_mesh_entry_with_buffers(
                buf, mdl._mesh_tbl, slot, mdl.fvfs, *states[branch][axle], existing_vb_ib=shared.get(key))
    # Inner faces have their own FVF and cannot alias the outer vertex buffers.
    for axle, slots in enumerate(((9, 17), (25, 33))):
        pair = None
        for slot in slots:
            pair = _patch_mesh_entry_with_buffers(
                buf, mdl._mesh_tbl, slot, mdl.fvfs, *states['model'][axle], existing_vb_ib=pair)

    keep_slots = {3, 8, 9, 11, 16, 17, 20, 24, 25, 28, 32, 33}
    for mi in range(mdl._mesh_cnt):
        if mi not in keep_slots:
            _collapse_mesh_ranges(buf, mdl._mesh_tbl, mi)

    tail_pad = align_up(len(buf), 256) - len(buf)
    if tail_pad:
        buf.extend(b'\x00' * tail_pad)
    hdr08 = struct.unpack_from('<I', buf, 0x08)[0]
    struct.pack_into('<I', buf, 0x0C, len(buf) - hdr08)
    return bytes(buf)


def retire_wheel_geometry(template, compiled, shader_start):
    cleaned, stats = _retire_wheel_buffers(template, compiled, shader_start)
    if len(stats['live']) != 12:
        raise ValueError('Expected twelve independent wheel draws')
    return cleaned, stats


def _retire_wheel_buffers(template, compiled, shader_start):
    """Blank only original wheel VB/IB spans after every live draw has moved."""
    original = gt7_mdl4.parse_mdl4(template, None)
    model = gt7_mdl4.parse_mdl4(compiled, None)
    gpu = struct.unpack_from('<I', template, 8)[0]
    if (original._mesh_cnt != model._mesh_cnt or original._mesh_tbl != model._mesh_tbl
            or not gpu < shader_start < len(template) < len(compiled)
            or compiled[shader_start:len(template)] != template[shader_start:]):
        raise ValueError('Wheel runtime or shader boundary changed')
    out = bytearray(compiled)
    retired = bytearray(shader_start - gpu)
    live = []
    for i in range(model._mesh_cnt):
        mesh = model._mesh_tbl + i * 128
        p3, p4 = struct.unpack_from('<QQ', template, mesh + 112)
        if not p3 or not p4 or (p3, p4) != struct.unpack_from('<QQ', compiled, mesh + 112):
            raise ValueError('Unexpected wheel range pointers')
        vs, size, vb, ib = struct.unpack_from('<IIQQ', template, p3 + 16)
        for start, length in ((vb, vs), (ib, size)):
            if not length or not gpu <= start < start + length <= shader_start:
                raise ValueError('Wheel buffer outside geometry region')
            retired[start-gpu:start-gpu+length] = b'\x01' * length
            out[start:start+length] = bytes(length)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', compiled, p3 + 16)
        if model.decode_mesh(i) is None:
            a, b = struct.unpack_from('<HH', compiled, mesh + 56)
            for j in range(max(1, a + b)):
                if any(struct.unpack_from('<II', compiled, p4 + 16*j + 4)):
                    raise ValueError('Undecoded wheel slot still has a draw range')
        elif len(template) <= vb < vb + vs <= ib < ib + size <= len(compiled):
            live.append(i)
        else:
            raise ValueError('Live wheel draw still uses template storage')
    return bytes(out), {'live': live, 'retired_bytes': sum(retired), 'runtime_size': len(template)}
