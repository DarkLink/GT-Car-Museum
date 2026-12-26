# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Build and read back body shadows and occlusion passes."""
from __future__ import annotations

import hashlib
import json
import struct
from typing import Optional

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4
from .mdl4_mesh import (
    _patch_mesh_entry_with_buffers, _merge_bucket_geometry,
)


def _source_hulls(root):
    import hashlib
    from pathlib import Path
    from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
    root = Path(root)
    inv = json.loads((root/'source_inventory.json').read_text('utf8'))
    key = 'car/hq/'+inv['model_code']
    raw = (root/'source'/key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != inv['files'][key]['sha256']:
        raise ValueError('Stale GT5 shadow source')
    model = Mdl3ModelSet(raw, textured=True)
    result = {}
    for name,slot in [('GTBE_SHADOW_BOX',165), ('GTBE_SS_SHADOW_BOX',190)]:
        parts = {}
        for i,path in sorted(model.mesh_names.items()):
            if not path.startswith('|'+name+'|') or any(t in path.upper() for t in (
                    '|OPTION_', '|GT_NIGHT|', '|GT_BRAKE_ON|', '|GT5_CUSTOM_')):
                continue
            mesh = model.decode_mesh(i)
            if mesh:
                parts[i] = mesh.positions, mesh.normals, mesh.uvs, mesh.indices.reshape(-1)
        if parts:
            xyz, _, _, indices = _merge_bucket_geometry(parts)
            if np.max(np.abs(xyz)) > 20 or len(xyz)>65535 or indices.max()>=len(xyz):
                raise ValueError('Invalid GT5 shadow volume')
            result[slot] = (xyz,indices.astype('<u2'),list(parts))
    return result


def set_shadow_plane_y(raw: bytes, y_level: float, hq: bool, *, slot: Optional[int] = None) -> bytes:
    """Move the ground shadow plane (default HQ slot 171 / race slot 123) to a body-local Y."""
    buf = bytearray(raw)
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    slot = int(slot) if slot is not None else (171 if hq else 123)
    if slot >= mdl._mesh_cnt:
        return raw
    base = mdl._mesh_tbl + slot * 0x80
    fvf_idx = struct.unpack_from('<I', buf, base + 8)[0]
    p0 = struct.unpack_from('<Q', buf, base + 0x58)[0]
    p3 = struct.unpack_from('<Q', buf, base + 0x70)[0]
    if p3 == 0:
        return raw
    nv, _, _ni, _unk, _vsz, _isz, voff, _ioff = struct.unpack_from('<IIIIIIQQ', buf, p3)
    if nv == 0 or voff == 0:
        return raw
    fvf = mdl.fvfs[fvf_idx]
    pos_attr = next((a for a in fvf.attrs if a.name == 'position'), None)
    if pos_attr is None or pos_attr.offset != 0 or pos_attr.dtype not in (6, 7) or pos_attr.stream != 0:
        raise ValueError(f'Shadow plane slot {slot} FVF[{fvf_idx}] incompatible for Y update')
    stride = fvf.stride1
    end = voff + nv * stride
    if end > len(buf):
        raise ValueError(f'Shadow plane slot {slot} VB out of bounds: 0x{end:x} > 0x{len(buf):x}')
    vb_view = np.frombuffer(memoryview(buf)[voff:end], dtype=np.uint8).reshape(nv, stride)
    if pos_attr.dtype == 6:
        pos = vb_view[:, :12].copy().view(np.float32).reshape(nv, 3)
        pos[:, 1] = float(y_level)
        vb_view[:, :12] = pos.view(np.uint8).reshape(nv, 12)
    else:
        pos = vb_view[:, :6].copy().view(np.float16).astype(np.float32).reshape(nv, 3)
        pos[:, 1] = float(y_level)
        vb_view[:, :6] = pos.astype(np.float16).view(np.uint8).reshape(nv, 6)
    del vb_view
    if p0 != 0 and p0 + 96 <= len(buf):
        x0, y0, z0 = [float(v) for v in pos.min(axis=0)]
        x1, y1, z1 = [float(v) for v in pos.max(axis=0)]
        corners = [
            (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1),
            (x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1),
        ]
        for ci, (cx, cy, cz) in enumerate(corners):
            struct.pack_into('<3f', buf, p0 + ci * 12, cx, cy, cz)
    return bytes(buf)


def _proxy_ellipsoid_geometry(center, extent, scale):
    """Generate the closed 62-vertex / 120-triangle proxy ellipsoid."""
    rings, sides = 5, 12
    angles = np.arange(sides) * (2*np.pi/sides)
    pos = [(0, 0, -1)]
    tris = []
    for ring in range(rings):
        lat = (ring+1)*np.pi/(rings+1)
        pos.extend(zip(np.cos(angles)*np.sin(lat), np.sin(angles)*np.sin(lat),
                       np.full(sides, -np.cos(lat))))
        for i in range(sides):
            a = 1+ring*sides+i
            b = 1+ring*sides+(i+1)%sides
            if ring == 0:
                tris.append((0, b, a))
            else:
                tris.extend(((a-sides, b-sides, b), (a-sides, b, a)))
            if ring == rings-1:
                tris.append((a, b, 1+rings*sides))
    pos.append((0, 0, 1))
    unit = np.asarray(pos, dtype=float)
    points = (np.asarray(center, dtype=float) + unit*np.asarray(extent, dtype=float)*scale).astype('<f4')
    idx = np.asarray(tris, '<u2').ravel()
    return points, idx, unit


def _write_aux_slot(buf, mdl, slot, points, idx):
    """Write one closed auxiliary proxy into a static donor FVF slot.

    Uses the existing capacity when possible, otherwise appends aligned VB/IB
    storage (the legacy append behaviour). Supports position-only stride-12
    and position + colorSet1 stride-20 FVFs.
    """
    base = mdl._mesh_tbl + 128*slot
    fmt = mdl.fvfs[struct.unpack_from('<I', buf, base+8)[0]]
    stride = fmt.stride1
    pos_attr = next((a for a in fmt.attrs if a.name == 'position'), None)
    if (stride not in (12, 20) or pos_attr is None or pos_attr.offset != 0
            or pos_attr.dtype != 6 or pos_attr.stream != 0 or pos_attr.count != 3):
        raise ValueError(f'Auxiliary slot {slot}: incompatible FVF {fmt.stride1}')
    if stride == 12:
        if any(a.name != 'position' for a in fmt.attrs):
            raise ValueError(f'Auxiliary slot {slot}: unexpected stride-12 attributes')
        color = None
    else:
        color = next((a for a in fmt.attrs if a.name == 'colorSet1'), None)
        if (color is None or color.offset != 12 or color.dtype != 7 or color.count != 4
                or any(a.name not in ('position', 'colorSet1') for a in fmt.attrs)):
            raise ValueError(f'Auxiliary slot {slot}: unexpected stride-20 attributes')
    p3, p4 = struct.unpack_from('<QQ', buf, base+112)
    if not p3 or not p4 or p4 + 16 > len(buf):
        raise ValueError(f'Auxiliary slot {slot}: missing mesh range storage')
    vs, size, vb, ib = struct.unpack_from('<IIQQ', buf, p3+16)
    points = np.ascontiguousarray(points, dtype='<f4')
    idx = np.ascontiguousarray(idx, dtype='<u2').ravel()
    need_vs, need_is = len(points)*stride, idx.nbytes
    appended = False
    if not (need_vs <= vs and need_is <= size and vb and ib
            and vb + vs <= len(buf) and ib + size <= len(buf)):
        pad = (-len(buf)) % 256
        if pad:
            buf.extend(bytes(pad))
        vb, vs = len(buf), need_vs
        buf.extend(bytes(vs))
        pad = (-len(buf)) % 256
        if pad:
            buf.extend(bytes(pad))
        ib, size = len(buf), need_is
        buf.extend(bytes(size))
        appended = True
    else:
        buf[vb:vb+vs] = bytes(vs)
        buf[ib:ib+size] = bytes(size)
    np.ndarray((len(points), 3), '<f4', buf, vb, (stride, 4))[:] = points
    if stride == 20:
        ys = points[:, 1]
        span = max(float(ys.max() - ys.min()), 1e-6)
        unit_y = 2*(ys - ys.min())/span - 1
        col = np.ndarray((len(points), 4), '<f2', buf, vb+12, (stride, 2))
        col[:] = 0
        col[:, 3] = (1.0 - unit_y)/2
    buf[ib:ib+idx.nbytes] = idx.tobytes()
    _patch_mesh_entry_with_buffers(
        buf, mdl._mesh_tbl, slot, mdl.fvfs, points, None, None, idx,
        existing_vb_ib=(vb, ib, need_vs, need_is),
    )
    return appended


def _merge_body_proxy_geometry(mdl, slots, *, scale, center):
    """Build a silhouette-following shadow/occlusion hull from compiled body draws."""
    parts = []
    offset = 0
    for slot in slots:
        mesh = mdl.decode_mesh(int(slot))
        if mesh is None or not len(mesh.indices):
            continue
        pos = mesh.positions.astype(np.float64, copy=True)
        if scale != 1.0:
            pos = np.asarray(center, dtype=np.float64) + (pos - np.asarray(center, dtype=np.float64)) * float(scale)
        idx = mesh.indices.astype(np.uint32) + offset
        parts.append((pos.astype('<f4'), idx))
        offset += len(pos)
    if not parts:
        raise ValueError('No compiled body geometry for auxiliary proxy')
    if offset > 65535 or max(int(p[1].max()) for p in parts) >= 65535:
        raise ValueError(f'Body proxy geometry too large for uint16 indices ({offset} verts)')
    points = np.concatenate([p[0] for p in parts], axis=0)
    idx = np.concatenate([p[1] for p in parts], axis=0).astype('<u2')
    return points, idx


def _caster_digest(points, idx):
    return hashlib.sha256(np.asarray(points, '<f4').tobytes() + np.asarray(idx, '<u2').tobytes()).hexdigest()


def _build_non_legacy_proxies(raw, stats, hq, root, shadow_caster=None):
    """Assign one semantic shadow/occlusion proxy to each donor program.

    GT5 hulls drive the shadow programs when available. Sparse bodies can
    provide an independent HQ caster while keeping screen-space and occlusion
    geometry inside their solid core.
    """
    buf = bytearray(raw)
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    low, high = np.array(stats['bbox_min'], dtype=float), np.array(stats['bbox_max'], dtype=float)
    if not np.all(high > low):
        raise ValueError('Empty source exterior')
    prof = stats['donor_profile']
    tier_prof = prof['hq'] if hq else prof['race']
    sh_slot = int(tier_prof['shadow_plane_slot'])
    aux = tier_prof.get('aux_proxies')
    if not isinstance(aux, dict):
        raise ValueError('Donor profile missing aux_proxies; rebuild runtime pack')
    # Full-car footprint. Do not inherit the legacy proxy_box (tiny steering
    # core) or the cabin_floor ceiling cap here; those flattened the shadow box.
    if hq:
        extent = (high-low)*0.65/2
    else:
        extent = (high-low)*0.55/2
    center = (high+low)/2
    center[1] = high[1]*0.39
    extent[1] = high[1]*0.20
    scales = {
        'shadow_box': 1.0,
        'ss_shadow_box': 0.95 if hq else 1.0,
        'occlusion_main': 0.90 if hq else 0.95,
        'occlusion': 0.85 if hq else 0.90,
    }
    # Compute a strict floor-hugging ceiling for OCCLUSION/OCCLUSION_MAIN so
    # occluders never poke above low roofs or into open cabins.
    occ_ceiling = float(low[1]) + 0.55 * float(high[1] - low[1])
    if stats.get('cabin_floor'):
        occ_ceiling = min(occ_ceiling, float(stats['cabin_floor']) - 0.005)
    if stats.get('proxy_ceiling'):
        occ_ceiling = min(occ_ceiling, float(stats['proxy_ceiling']))
    if prof.get('meta', {}).get('open_top'):
        occ_ceiling = min(occ_ceiling, float(low[1]) + 0.35 * float(high[1] - low[1]))
    occ_ceiling = min(occ_ceiling, float(high[1]) - 0.01)
    occ_min_y = max(float(low[1]) + 0.01, 0.01)
    occ_max_y = occ_ceiling
    if occ_max_y < occ_min_y + 0.01:
        occ_min_y = max(float(low[1]) + 0.002, 0.002)
        occ_max_y = max(occ_min_y + 0.01, min(occ_ceiling, float(high[1])))
        if occ_max_y <= occ_min_y:
            occ_min_y = float(low[1]) + 0.001
            occ_max_y = occ_min_y + max(0.005, min(0.015, float(high[1] - low[1]) * 0.25))

    def _clamp_hull_to_bbox(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        out_p = np.asarray(pts, dtype=np.float64).copy()
        for axis in range(3):
            pmin = float(out_p[:, axis].min())
            pmax = float(out_p[:, axis].max())
            span = pmax - pmin
            if span <= 1e-6:
                continue
            target_lo = float(lo[axis])
            target_hi = float(hi[axis])
            if pmin < target_lo - 0.01 or pmax > target_hi + 0.01:
                clamped_lo = max(pmin, target_lo)
                clamped_hi = min(pmax, target_hi)
                if clamped_hi > clamped_lo + 1e-4:
                    out_p[:, axis] = clamped_lo + (out_p[:, axis] - pmin) * ((clamped_hi - clamped_lo) / span)
                else:
                    out_p[:, axis] = np.clip(out_p[:, axis], target_lo, target_hi)
        return out_p.astype('<f4')

    hull_keys = {'shadow_box': 165, 'ss_shadow_box': 190}
    hulls = _source_hulls(root) if root else {}
    proxy_box = stats.get('proxy_box')
    p_lo = p_hi = None
    if proxy_box is not None:
        p_lo = np.asarray(proxy_box[0], dtype=float)
        p_hi = np.asarray(proxy_box[1], dtype=float)
        if not np.all(p_hi > p_lo):
            raise ValueError('Invalid proxy_box')
    appended = False
    generated = []
    written = {}
    for role in ('shadow_box', 'ss_shadow_box', 'occlusion_main', 'occlusion'):
        entry = aux.get(role)
        if not isinstance(entry, dict) or entry.get('slot') is None:
            continue
        slot = int(entry['slot'])
        if slot == sh_slot or slot >= mdl._mesh_cnt or slot in mdl.mesh_sep:
            raise ValueError(f'Invalid {role} proxy slot {slot}')
        is_occ = role in ('occlusion_main', 'occlusion')
        hull = hulls.get(hull_keys[role]) if (role in hull_keys and not is_occ) else None
        if role == 'shadow_box' and shadow_caster is not None:
            if not hq or hull is not None or entry['stride'] != 12:
                raise ValueError('Conflicting shadow caster layouts')
            points, idx = shadow_caster
            source = 'opaque_source_faces'
            stats['caster_digest'] = _caster_digest(points, idx)
        elif hull is not None:
            points, idx, meshes = hull
            points = _clamp_hull_to_bbox(points, low, high)
            source = 'source_hull'
            stats.setdefault('source_hulls', {})[slot] = dict(
                role=role, meshes=meshes, triangles=len(idx)//3, clamped=True,
            )
        elif hulls and not is_occ:
            # GT5 race SS_SHADOW_BOX has no dedicated source hull; reuse hull190
            # clamped strictly inside the actual car BODY_BB (never a 1.35 m sedan).
            base_key = 190 if 190 in hulls else sorted(hulls)[0]
            base_hull = hulls[base_key]
            _hull_scale = 0.95 if role == 'ss_shadow_box' else 0.97
            _c = (low + high) / 2.0
            points = _clamp_hull_to_bbox(
                (_c + (base_hull[0] - _c) * _hull_scale), low, high,
            )
            idx = base_hull[1]
            source = 'source_hull_scaled'
            stats.setdefault('source_hulls', {})[slot] = dict(
                role=role, meshes=base_hull[2], triangles=len(idx)//3,
                base=base_key, scale=_hull_scale, clamped=True,
            )
        elif p_lo is not None and p_hi is not None:
            # Open sparse vehicles (1886 carriages/tricycle): hide tiny nested
            # ellipsoids strictly inside the solid seat/engine proxy_box so they
            # never produce a grey ghost silhouette.
            points, idx, _unit = _proxy_ellipsoid_geometry(
                (p_lo + p_hi) * 0.5, (p_hi - p_lo) * 0.5, scales[role],
            )
            source = 'proxy_box_ellipsoid'
        elif is_occ:
            # Always use low floor-hugging nested ellipsoids for occlusion passes
            # (never a full-height GT5 sedan hull or scaled body copy).
            _occ_scale_xz = 0.90 if role == 'occlusion_main' else 0.85
            _occ_scale_y = 1.00 if role == 'occlusion_main' else 0.90
            _occ_c = np.array([(low[0] + high[0]) * 0.5, (occ_min_y + occ_max_y) * 0.5, (low[2] + high[2]) * 0.5])
            _occ_e = np.array([
                float(extent[0]) * _occ_scale_xz,
                float(occ_max_y - occ_min_y) * 0.5 * _occ_scale_y,
                float(extent[2]) * _occ_scale_xz,
            ])
            points, idx, _unit = _proxy_ellipsoid_geometry(_occ_c, _occ_e, 1.0)
            source = 'ellipsoid_floor'
        else:
            # Tucked ellipsoid stays well inboard of protruding mirrors.
            _e = extent.copy()
            if root is None:
                _e[0] = float(high[0] - low[0]) * 0.55 / 2.0
                _e[2] = float(high[2] - low[2]) * 0.55 / 2.0
            points, idx, _unit = _proxy_ellipsoid_geometry(center, _e, scales[role])
            source = 'ellipsoid'
        appended = _write_aux_slot(buf, mdl, slot, points, idx) or appended
        generated.append(slot)
        written[role] = {
            'slot': slot, 'source': source, 'stride': int(entry.get('stride', 0)),
            'triangles': int(len(idx)//3), 'vertices': int(len(points)),
        }
    stats['occlusion_ceiling'] = float(occ_max_y)
    if shadow_caster is not None and 'caster_digest' not in stats:
        raise ValueError('Missing dedicated HQ shadow draw')
    if not written:
        raise ValueError('No auxiliary proxies selected from donor profile')
    if appended:
        pad = (-len(buf)) % 256
        if pad:
            buf.extend(bytes(pad))
        struct.pack_into('<I', buf, 12, len(buf) - struct.unpack_from('<I', buf, 8)[0])
    stats['generated_proxies'] = generated
    stats['aux_proxies'] = written
    return bytes(buf)


def build_body_proxies(raw, stats, hq, *, root=None, shadow_caster=None):
    """Generate closed auxiliary hulls, keeping CPU and GPU allocations separate."""
    _prof = stats.get('donor_profile')
    if _prof is not None and _prof.get('name') != 'legacy_787b':
        return _build_non_legacy_proxies(raw, stats, hq, root, shadow_caster)
    buf = bytearray(raw)
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    low, high = np.array(stats['bbox_min']), np.array(stats['bbox_max'])
    if not np.all(high > low):
        raise ValueError('Empty source exterior')
    proxy_box = stats.get('proxy_box')
    if proxy_box is not None:
        p_lo = np.asarray(proxy_box[0], dtype=float)
        p_hi = np.asarray(proxy_box[1], dtype=float)
        if not np.all(p_hi > p_lo):
            raise ValueError('Invalid proxy_box')
    else:
        # The roof envelope includes aerials. A proxy extending into the open
        # cockpit can occlude the windshield. Keep it below the wheel centre.
        ceiling = stats.get('proxy_ceiling')
        if hq and ceiling is not None and stats.get('cabin_floor'):
            ceiling = min(ceiling,stats['cabin_floor'])
            stats['proxy_ceiling'] = ceiling
        if ceiling is not None:
            if not 0 < ceiling < high[1]:
                raise ValueError('Invalid proxy ceiling')
            high[1] = ceiling / .59
    prof = stats.get('donor_profile')
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    if non_legacy:
        tier_prof = prof['hq'] if hq else prof['race']
        sh_slot = int(tier_prof['shadow_plane_slot'])
        cand_slots = [int(s) for s in tier_prof.get('proxy_slots', ()) if int(s) != sh_slot and int(s) not in mdl.mesh_sep]
        slots = []
        for s in cand_slots:
            if s >= mdl._mesh_cnt:
                continue
            m = mdl._mesh_tbl + 128 * s
            fmt = mdl.fvfs[struct.unpack_from('<I', raw, m + 8)[0]]
            p3, p4 = struct.unpack_from('<QQ', raw, m + 112)
            if not p3 or not p4:
                continue
            vs, size, vb, ib = struct.unpack_from('<IIQQ', raw, p3 + 16)
            if (fmt.stride1 in (12, 20) and vb and ib and vs >= 62 * fmt.stride1 and size >= 120 * 2
                    and struct.unpack_from('<4I', raw, p4) == (0, 0, size // 2, 0)):
                slots.append(s)
        slots = tuple(slots[:5])
    else:
        slots = (165, 190, 191, 192, 193) if hq else (131, 132, 134)
    hulls = _source_hulls(root) if root and hq else {}
    for slot in slots:
        # Latitude rings along Z. Leave clearance under sloping decks.
        rings, sides = 5, 12
        angles = np.arange(sides) * (2*np.pi/sides)
        pos = [(0, 0, -1)]
        tris = []
        for ring in range(rings):
            lat = (ring+1)*np.pi/(rings+1)
            pos.extend(zip(np.cos(angles)*np.sin(lat), np.sin(angles)*np.sin(lat),
                           np.full(sides, -np.cos(lat))))
            for i in range(sides):
                a = 1+ring*sides+i
                b = 1+ring*sides+(i+1)%sides
                if ring == 0:
                    tris.append((0, b, a))
                else:
                    tris.extend(((a-sides, b-sides, b), (a-sides, b, a)))
                if ring == rings-1:
                    tris.append((a, b, 1+rings*sides))
        pos.append((0, 0, 1))
        unit = np.asarray(pos)
        # Distinct nested passes avoid coincident triangles.
        if proxy_box is not None:
            center = (p_lo + p_hi) / 2
            extent = (p_hi - p_lo) / 2
        else:
            extent = (high-low)*(.65 if hq else .55)/2
            center = (high+low)/2
            center[1] = high[1]*.39
            extent[1] = high[1]*.20
        points = (center + unit*extent*(1-slots.index(slot)*.05)).astype('<f4')
        idx = np.asarray(tris, '<u2').ravel()
        mesh = mdl._mesh_tbl + 128*slot
        fmt = mdl.fvfs[struct.unpack_from('<I', raw, mesh+8)[0]]
        p3, p4 = struct.unpack_from('<QQ', raw, mesh+112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', raw, p3+16)
        stride = fmt.stride1
        if struct.unpack_from('<4I', raw, p4) != (0, 0, size//2, 0):
            raise ValueError('Unexpected auxiliary draw range')
        if slot in hulls:
            points, idx, meshes = hulls[slot]
            stats.setdefault('source_hulls', {})[slot] = dict(meshes=meshes, triangles=len(idx)//3)
            if slot == 165:
                if stride != 12:
                    raise ValueError('Expected position-only shadow hull')
                _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs,
                    points, np.zeros_like(points), np.zeros((len(points),2)), idx)
                continue
            unit = points.copy()
            unit[:,1] = 2*(points[:,1]-points[:,1].min()) / np.ptp(points[:,1])-1
            if stride == 20 and (len(points)*stride > vs or idx.nbytes > size):
                # Previously generated SS hulls may have a compact allocation.
                buf.extend(bytes(-len(buf)%256))
                vb, vs = len(buf), len(points)*stride
                buf.extend(bytes(vs))
                buf.extend(bytes(-len(buf)%256))
                ib, size = len(buf), idx.nbytes
                buf.extend(bytes(size))
        if stride not in (12, 20) or len(points)*stride > vs or idx.nbytes > size:
            raise ValueError('Unexpected auxiliary mesh storage')
        buf[vb:vb+vs] = bytes(vs)
        buf[ib:ib+size] = bytes(size)
        np.ndarray(points.shape, '<f4', buf, vb, (stride, 4))[:] = points
        if stride == 20:
            np.ndarray((len(points),), '<f2', buf, vb+18, (stride,))[:] = (1-unit[:, 1])/2
        buf[ib:ib+idx.nbytes] = idx.tobytes()
        _patch_mesh_entry_with_buffers(buf, mdl._mesh_tbl, slot, mdl.fvfs, points, None, None, idx,
                                       existing_vb_ib=(vb, ib, len(points)*stride, idx.nbytes))
    if hulls:
        buf.extend(bytes(-len(buf)%256))
        struct.pack_into('<I',buf,12,len(buf)-struct.unpack_from('<I',buf,8)[0])
    stats['generated_proxies'] = [i for i in slots if i not in hulls]
    return bytes(buf)


_AUX_VERIFY_GROUPS = (
    # (VM program, tiers that must have live geometry, min X/Z bbox fraction, min Y fraction)
    ("GTBE_SS_SHADOW_BOX", ("hq", "race"), 0.35, 0.15),
    ("GTBE_OCCLUSION", ("hq", "race"), 0.35, 0.005),
    ("GTBE_OCCLUSION_MAIN", ("hq", "race"), 0.35, 0.005),
    ("GTBE_SHADOW_BOX", ("hq",), 0.35, 0.15),
)


def verify_aux_passes(raw, *, hq: bool, bbox_min=None, bbox_max=None, label: str = "",
                      enforce_bbox: bool = True, cabin_floor: float | None = None,
                      proxy_box=None, caster_digest=None) -> dict:
    """Fail closed when showroom shadow/occlusion passes have invalid or protruding geometry."""
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    tier = "hq" if hq else "race"
    body_lo = np.asarray(bbox_min, dtype=float) if bbox_min is not None else None
    body_hi = np.asarray(bbox_max, dtype=float) if bbox_max is not None else None
    body_ext = (body_hi - body_lo) if (body_lo is not None and body_hi is not None) else None
    p_lo = np.asarray(proxy_box[0], dtype=float) if proxy_box is not None else None
    p_hi = np.asarray(proxy_box[1], dtype=float) if proxy_box is not None else None
    report = {}
    for group, tiers, min_xz, min_y in _AUX_VERIFY_GROUPS:
        required = tier in tiers
        rec = {"required": required, "live": [], "triangles": 0}
        if group not in mdl.models:
            if required:
                raise ValueError(f"{label}/{tier}: missing auxiliary program {group}")
            report[group] = rec
            continue
        live, tris = [], 0
        mn = np.array([np.inf, np.inf, np.inf], dtype=float)
        mx = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
        for call in mdl.walk_model_vm(group):
            mesh = mdl.decode_mesh(call.mesh_idx)
            if mesh is None or len(mesh.positions) == 0:
                continue
            live.append(int(call.mesh_idx))
            tris += len(mesh.indices) // 3
            mn = np.minimum(mn, mesh.positions.min(axis=0))
            mx = np.maximum(mx, mesh.positions.max(axis=0))
        rec.update(live=sorted(set(live)), triangles=int(tris))
        if live:
            extent = mx - mn
            rec.update(bbox_min=[round(float(v), 4) for v in mn],
                       bbox_max=[round(float(v), 4) for v in mx],
                       extent=[round(float(v), 4) for v in extent])
        else:
            extent = None
        if required:
            if not live:
                raise ValueError(f"{label}/{tier}: {group} has no live geometry (draws={len(mdl.walk_model_vm(group))})")
            dedicated = group == 'GTBE_SHADOW_BOX' and caster_digest is not None
            if dedicated:
                caster = mdl.decode_mesh(live[0])
                if len(live) != 1 or _caster_digest(caster.positions, caster.indices) != caster_digest:
                    raise ValueError(f"{label}/{tier}: changed HQ caster geometry")
            if not dedicated and p_lo is not None and p_hi is not None:
                if np.any(mn < p_lo - 1e-3) or np.any(mx > p_hi + 1e-3):
                    raise ValueError(
                        f"{label}/{tier}: {group} escapes proxy_box "
                        f"(proxy={mn.round(4).tolist()}..{mx.round(4).tolist()}, "
                        f"box={p_lo.round(4).tolist()}..{p_hi.round(4).tolist()})"
                    )
            if body_ext is not None and np.all(body_ext > 1e-6):
                fractions = extent / body_ext
                rec["bbox_fraction"] = [round(float(v), 3) for v in fractions]
                bad = enforce_bbox and (dedicated or p_lo is None) and (
                    (fractions[0] < min_xz) or (fractions[2] < min_xz)
                    or (fractions[1] < min_y)
                )
                if bad:
                    raise ValueError(
                        f"{label}/{tier}: {group} proxy too small for body bbox "
                        f"(fractions={[round(float(v), 3) for v in fractions]})"
                    )
                if enforce_bbox:
                    if np.any(mn < body_lo - 0.03) or np.any(mx > body_hi + 0.03):
                        raise ValueError(
                            f"{label}/{tier}: {group} protrudes outside body bbox "
                            f"(proxy={mn.round(3).tolist()}..{mx.round(3).tolist()}, "
                            f"body={body_lo.round(3).tolist()}..{body_hi.round(3).tolist()})"
                        )
                    if group in ("GTBE_OCCLUSION", "GTBE_OCCLUSION_MAIN"):
                        if mx[1] > body_hi[1] + 0.01:
                            raise ValueError(
                                f"{label}/{tier}: {group} y_max={mx[1]:.3f} exceeds body max_y={body_hi[1]:.3f}"
                            )
                        if cabin_floor is not None and mx[1] > float(cabin_floor) + 0.01:
                            raise ValueError(
                                f"{label}/{tier}: {group} y_max={mx[1]:.3f} exceeds cabin_floor={float(cabin_floor):.3f}"
                            )
        report[group] = rec
    return report
