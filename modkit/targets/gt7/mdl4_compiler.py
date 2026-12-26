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

import hashlib
import json
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import lod as gt7_lod
from modkit.formats.gt7 import mdl4 as gt7_mdl4, txs3 as gt7_txs3


# Release policy from Round #5. See race_sizes.py for native distribution.
PROJECT_RACE_BODY_BUDGET = 14_500_000


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def _read_accessor(g: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = g['accessors'][acc_idx]
    bv = g['bufferViews'][acc['bufferView']]
    off = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    count = acc['count']
    ctype = acc['componentType']
    tp = acc['type']
    ncomp = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[tp]
    dtype_map = {
        5121: np.uint8,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dt = dtype_map[ctype]
    byte_stride = bv.get('byteStride', 0)
    elem_bytes = np.dtype(dt).itemsize * ncomp
    if byte_stride and byte_stride != elem_bytes:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=count * byte_stride, offset=off).reshape(count, byte_stride)
        arr = raw[:, :elem_bytes].copy().view(dt).reshape(count, ncomp)
    else:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=off).reshape(count, ncomp).copy()
    return arr[:, 0] if ncomp == 1 else arr


def _compute_smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = np.zeros_like(pos, dtype=np.float32)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(lens > 1e-6, vn / np.maximum(lens, 1e-6), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))


def _compute_tangents(pos: np.ndarray, normals: np.ndarray, uvs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]].astype(np.float64), pos[tris[:, 1]].astype(np.float64), pos[tris[:, 2]].astype(np.float64)
    uv_clean = np.clip(np.nan_to_num(uvs, nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4).astype(np.float64)
    uv0, uv1, uv2 = uv_clean[tris[:, 0]], uv_clean[tris[:, 1]], uv_clean[tris[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]
    det = du1 * dv2 - du2 * dv1
    safe = np.abs(det) > 1e-8
    inv_det = np.where(safe, 1.0 / np.where(safe, det, 1.0), 0.0)
    t_tri = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tan = np.zeros(pos.shape, dtype=np.float64)
    np.add.at(tan, tris[:, 0], t_tri)
    np.add.at(tan, tris[:, 1], t_tri)
    np.add.at(tan, tris[:, 2], t_tri)
    n64 = normals.astype(np.float64)
    tan = tan - n64 * np.sum(tan * n64, axis=1, keepdims=True)
    lens = np.linalg.norm(tan, axis=1, keepdims=True)
    alt = np.where(np.abs(n64[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    fallback = np.cross(alt, n64)
    fb_len = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = fallback / np.maximum(fb_len, 1e-6)
    return np.where(lens > 1e-5, tan / np.maximum(lens, 1e-6), fallback).astype(np.float32)


def _pack_snorm_10_10_10_2(normals: np.ndarray, set_w_neg1: bool = True) -> np.ndarray:
    q = np.clip(np.rint(normals * 511.0), -511, 511).astype(np.int32).astype(np.uint32)
    packed = (q[:, 0] & 0x3FF) | ((q[:, 1] & 0x3FF) << 10) | ((q[:, 2] & 0x3FF) << 20)
    if set_w_neg1:
        packed |= np.uint32(0xC0000000)
    return packed.astype(np.uint32)


def pack_vertices_for_fvf(
    fvf: gt7_mdl4.FvfFormat,
    pos: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    indices: np.ndarray,
    *,
    r2_legacy_pack: bool = False,
) -> bytes:
    """Pack vertices dynamically into a single-stream (stream==0) GT7 FvfFormat buffer."""
    if any(a.stream != 0 for a in fvf.attrs):
        raise ValueError('pack_vertices_for_fvf requires single-stream (stream=0) FVF')
    nv = len(pos)
    stride = fvf.stride1
    buf = np.zeros((nv, stride), dtype=np.uint8)
    tan = _compute_tangents(pos, normals, uvs, indices)

    for attr in fvf.attrs:
        off = attr.offset
        nm = attr.name
        dt = attr.dtype
        cnt = attr.count

        if nm == 'position':
            if dt == 6:
                buf[:, off : off + 12] = pos.astype(np.float32).view(np.uint8).reshape(nv, 12)
            elif dt == 7:
                buf[:, off : off + 6] = pos.astype(np.float16).view(np.uint8).reshape(nv, 6)
            else:
                raise ValueError(f'Unsupported position dtype {dt}')
        elif nm == 'normal':
            if dt == 9:
                pk = _pack_snorm_10_10_10_2(normals, set_w_neg1=not r2_legacy_pack)
                buf[:, off : off + 4] = pk.view(np.uint8).reshape(nv, 4)
            elif dt == 6:
                buf[:, off : off + 12] = normals.astype(np.float32).view(np.uint8).reshape(nv, 12)
            else:
                raise ValueError(f'Unsupported normal dtype {dt}')
        elif nm in ('tangent1', 'tangent2'):
            if dt == 0 and cnt == 4:
                s8 = np.empty((nv, 4), dtype=np.int8)
                s8[:, :3] = np.clip(np.rint(tan * 127.0), -127, 127).astype(np.int8)
                s8[:, 3] = 127
                buf[:, off : off + 4] = s8.view(np.uint8)
        elif nm in ('map1', 'map2'):
            if dt == 6 and cnt == 2:
                buf[:, off : off + 8] = uvs.astype(np.float32).view(np.uint8).reshape(nv, 8)
            elif dt == 3 and cnt == 2 and attr.norm:
                u16 = np.clip(np.rint(np.mod(uvs, 1.0) * 65535.0), 0, 65535).astype(np.uint16)
                buf[:, off : off + 4] = u16.view(np.uint8)
        elif nm == 'map1map2':
            if dt == 6 and cnt == 4:
                uv4 = np.concatenate([uvs, uvs], axis=1).astype(np.float32)
                buf[:, off : off + 16] = uv4.view(np.uint8).reshape(nv, 16)
        elif nm == 'map2damageData' and not r2_legacy_pack:
            if dt == 6 and cnt == 3:
                uv3 = np.column_stack([uvs[:, 0], uvs[:, 1], np.zeros(nv, dtype=np.float32)]).astype(np.float32)
                buf[:, off : off + 12] = uv3.view(np.uint8).reshape(nv, 12)
        elif nm in ('B1G1R1', 'R1'):
            if not r2_legacy_pack and dt == 7 and nm == 'B1G1R1' and cnt == 3:
                ao = np.tile(np.array([0.25, 0.85, 0.50], dtype=np.float16), (nv, 1))
                buf[:, off : off + 6] = ao.view(np.uint8).reshape(nv, 6)
            elif dt == 7:
                ones = np.ones((nv, cnt), dtype=np.float16)
                buf[:, off : off + cnt * 2] = ones.view(np.uint8).reshape(nv, cnt * 2)
            elif dt == 1:
                buf[:, off : off + cnt] = 255 if attr.norm else 1
            elif dt == 6:
                ones = np.ones((nv, cnt), dtype=np.float32)
                buf[:, off : off + cnt * 4] = ones.view(np.uint8).reshape(nv, cnt * 4)
        elif nm == 'dirtUVDensity':
            if dt == 1:
                buf[:, off : off + cnt] = 64
        elif nm == 'damageData':
            # leave 0.0
            pass
        elif nm == 'lightIdxs':
            # leave 0
            pass
        elif nm == 'colorSet1':
            if dt == 7:
                ones = np.ones((nv, cnt), dtype=np.float16)
                buf[:, off : off + cnt * 2] = ones.view(np.uint8).reshape(nv, cnt * 2)
            elif dt == 1:
                buf[:, off : off + cnt] = 255 if attr.norm else 1

    return buf.tobytes()


def _window_surface(name):
    parts = name.upper().split('|')
    return ('OUTSIDE_WINDOW_GLASS' in parts or 'GRASS' in parts
            or any(t.startswith(('FRONT_GRASS_', 'REAR_GRASS', 'SIDE_GRASS', 'WIN_OUT')) for t in parts)
            or ('GLASS' in parts and any(t.startswith(('FRONT_GLASS', 'LEFT_SIDE_DOOR', 'RIGHT_SIDE_DOOR'))
                                         for t in parts)))


def _atlas_uv(uv):
    # Preserve the edges of decals with a small UV bleed across the unit square.
    uv = np.where(np.isfinite(uv) & (np.abs(uv) < 4096), uv, 0.)
    # Some signed fixed-point islands encode the full rectangle at 0x4000.
    # Require both exact end codes on both axes, allowing only small seam bleed.
    if (np.all(uv >= -.015625) and np.all(uv <= .515625)
            and (uv == 0).any(axis=0).all() and (uv == .5).any(axis=0).all()
            and np.all(uv * 32768 == np.rint(uv * 32768))):
        uv = uv * 2.
    bounded = (uv.min(axis=0) >= -.0625) & (uv.max(axis=0) <= 1.0625)
    wrapped = np.where((uv >= 0) & (uv <= 1), uv, np.mod(uv, 1.))
    return np.where(bounded, np.clip(uv, 0., 1.), wrapped).astype(np.float32)


def _decal_uv(uv):
    if (uv.min() >= -.1 and .48 <= uv.max() <= .6
            and np.all(uv * 32768 == np.rint(uv * 32768))):
        return np.clip(uv * 2., 0., 1.)
    return _atlas_uv(uv)


def _classify_gt5_material(shader_name: str, base_color: Sequence[float]) -> str:
    sh = shader_name.lower()
    if 'decalalpha' in sh or 'glass' in sh or 'window' in sh:
        return 'glass'
    if base_color and len(base_color) >= 3 and base_color[0] > 0.8 and base_color[1] < 0.2 and base_color[2] < 0.2:
        return 'red_accent'
    if 'cadd' in sh or any(tok in sh for tok in ('tail_brake', 'tail_winker', 'headlight', 'taillight', 'lamp', 'illmi')):
        return 'light'
    if any(tok in sh for tok in ('shadow', 'carbon', 'cabon', 'black', 'rubber', 'gum', 'sponge', 'ami_nm')):
        return 'dark_trim'
    if 'clr_vari_' in sh or (sh.startswith('body_') and 'pin' not in sh and 'camera' not in sh):
        return 'paint'
    if any(tok in sh for tok in ('silver', 'metal', 'mekki', 'chrome', 'muffler', 'neji')):
        return 'metal_chrome'
    if 'cbaseenv' in sh:
        if (base_color and base_color[0] < 0.7) or any(tok in sh for tok in ('env5', 'env7')):
            return 'metal_chrome'
        return 'paint'
    if 'cbase' in sh:
        if base_color and max(base_color[:3]) < 0.25:
            return 'dark_trim'
        return 'paint'
    if 'env' in sh:
        if base_color and (base_color[0] < 0.7 or (len(base_color) >= 4 and base_color[3] < 0.9)):
            return 'metal_chrome'
        return 'glass'
    if 'flex' in sh or 'reflectcolorshift' in sh or sh == '' or 'steeringshader' in sh:
        if base_color and max(base_color[:3]) < 0.25:
            return 'dark_trim'
        return 'paint'
    return 'dark_trim'


def _suspension_corner_offset(
    mesh_name: str,
    pts: np.ndarray,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float,
) -> Optional[np.ndarray]:
    if '|GTM_SUSPENSION_' not in mesh_name:
        return None
    cx = abs(float(pts[:, 0].mean()))
    if 'GTM_SUSPENSION_FL' in mesh_name:
        return np.array([max(0.0, half_tread_f - cx - 0.06), hub_y, front_z], dtype=np.float32)
    if 'GTM_SUSPENSION_FR' in mesh_name:
        return np.array([-max(0.0, half_tread_f - cx - 0.06), hub_y, front_z], dtype=np.float32)
    if 'GTM_SUSPENSION_RL' in mesh_name:
        return np.array([max(0.0, half_tread_r - cx - 0.06), hub_y, rear_z], dtype=np.float32)
    if 'GTM_SUSPENSION_RR' in mesh_name:
        return np.array([-max(0.0, half_tread_r - cx - 0.06), hub_y, rear_z], dtype=np.float32)
    return None


def load_glb_buckets(
    glb_path: str,
    materials_json_path: Optional[str] = None,
    front_z: float = -1.35,
    rear_z: float = 1.35,
    half_tread_f: float = 0.80,
    half_tread_r: float = 0.80,
    hub_y: float = 0.30,
    *,
    raw_uvs: bool = False,
    atlas=None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load glTF 2.0 .glb into merged material buckets:
    bucket_name -> (positions (N,3), normals (N,3), uvs (N,2), indices (M,)).
    """
    with open(glb_path, 'rb') as stream:
        raw = stream.read()
    jlen = struct.unpack_from('<I', raw, 12)[0]
    g = json.loads(raw[20 : 20 + jlen])
    bin_off = 20 + jlen + 8
    bin_data = raw[bin_off:]

    em_by_idx: Dict[int, dict] = {}
    if materials_json_path and os.path.exists(materials_json_path):
        with open(materials_json_path, encoding='utf-8') as stream:
            mj = json.load(stream)
        em_by_idx = {e['mat_index']: e for e in mj.get('exterior_materials', [])}

    g_mats = g.get('materials', [])
    wiper_base = None
    buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    if getattr(atlas, 'paired_tail', False):
        # Only use the emissive shader with an explicit matching release state.
        # A standalone ON overlay still uses the verified diffuse brake switch.
        modes = set()
        for mesh in g['meshes']:
            name = mesh.get('name', '')
            if ('GT5_CUSTOM_C_' in name or 'GT_WING_' in name.upper()
                    or ('|GT_NIGHT|' in name and not atlas.night)
                    or (atlas.night and ('|GT_DAY|' in name or '|GT_DAYTIME|' in name))):
                continue
            modes.update(k for k in ('ON', 'OFF') if f'|GT_BRAKE_{k}|' in name)
        atlas.native_tail = atlas.source_tail = modes == {'ON', 'OFF'}
    lighting = hasattr(atlas, 'source_root') or getattr(atlas, 'race_lamps', False)
    if lighting:
        from modkit.targets.gt7 import source_lights
        atlas.light_groups = {}
    if hasattr(atlas, 'routes') or hasattr(atlas, 'brake_states'):
        atlas.routes = []
    level0_prefixes = set()
    if materials_json_path is not None:
        level0_prefixes = gt7_lod.level0_prefixes(mesh.get('name', '') for mesh in g.get('meshes', []))
    for mesh in g.get('meshes', []):
        mname = mesh.get('name', '')
        record = {'path': mname, 'route': 'empty'}
        if hasattr(atlas, 'routes'):
            atlas.routes.append(record)
        if materials_json_path is not None:
            up_name = mname.upper()
            if hasattr(atlas, 'axles') and '|GTM_DISK_' in up_name:
                record['route'] = 'wheel_disc'
                continue
            if (getattr(atlas, 'defer_exterior_canopy', False)
                    and getattr(atlas, 'window_glass', None) is False
                    and 'WIN_OUT' in up_name):
                # Exterior canopy glass encloses the driver eye with outward
                # normals; drawing it in the cockpit creates a translucent
                # hourglass film. Keep showroom (HQ) glass, defer race body.
                if hasattr(atlas, 'deferred_windows'):
                    atlas.deferred_windows.add(mname)
                record['route'] = 'deferred_exterior_canopy'
                continue
            if (getattr(atlas, 'source_uv', False) and getattr(atlas, 'window_glass', None) is False
                    and _window_surface(up_name) and 'FRONT_GRASS_IN' in up_name):
                atlas.deferred_windows.add(mname)
                record['route'] = 'deferred_window'
                continue
            if getattr(atlas, 'source_uv', False) and '|GT_CUSTOM_' in up_name and '|OPTION_' in up_name:
                continue
            if 'GT5_CUSTOM_C_' in mname or 'GT_WING_' in up_name:
                record['route'] = 'custom'
                continue
            if gt7_lod.is_lower_lod(mname, level0_prefixes):
                record['route'] = 'duplicate_lod'
                continue
            if (getattr(atlas, 'separate_cabin', False)
                    and 'BACKMIRROR' in up_name and '|INTE|' in up_name):
                # The separate cockpit supplies the reflective room mirror;
                # drawing the body's interior-share copy too z-fights in cockpit.
                record['route'] = 'deferred_interior_mirror'
                continue
            if (lighting and '|GT_NIGHT|' in up_name and
                    ('|GT_BRAKE_' not in up_name or hasattr(atlas,'brake_states'))
                    and 'OC_ADD_' not in up_name):
                pass
            elif hasattr(atlas, 'brake_states'):
                if atlas.night and ('|GT_DAYTIME|' in mname or '|GT_DAY|' in mname):
                    record['route'] = 'day_only'
                    continue
                if not atlas.night and '|GT_NIGHT|' in mname:
                    record['route'] = 'night_only'
                    continue
            elif '|GT_NIGHT|' in mname or '|GT_BRAKE_ON|' in mname:
                record['route'] = 'night_only' if '|GT_NIGHT|' in mname else 'race_brake_only'
                continue
        for prim in mesh.get('primitives', []):
            attrs = prim['attributes']
            pos = _read_accessor(g, bin_data, attrs['POSITION']).astype(np.float32)
            idx = _read_accessor(g, bin_data, prim['indices']).astype(np.uint32).reshape(-1)
            tri_len = (len(idx) // 3) * 3
            idx = idx[:tri_len]
            if len(idx) < 3:
                continue

            if materials_json_path is None and hasattr(atlas, 'prepared_draw'):
                # Static assemblies carry final transforms and explicit local
                # diffuse bindings. They require no name-based part routing.
                if len(idx) != g['accessors'][prim['indices']]['count']:
                    raise ValueError('Incomplete static triangle list')
                geometry = atlas.prepared_draw(g, bin_data, prim, pos, idx)
                if geometry is not None:
                    buckets.setdefault('paint', []).append(geometry)
                continue

            # Reposition origin-local GTM_SUSPENSION_{FL,FR,RL,RR} calipers/discs into the 4 wheel wells
            shift = _suspension_corner_offset(mname, pos, front_z, rear_z, half_tread_f, half_tread_r, hub_y)
            mirror_x = False
            if shift is not None and hasattr(atlas, 'axles'):
                from modkit.targets.gt7.brake_surfaces import wheel_origins
                if not hasattr(atlas,'origins'):
                    atlas.origins = wheel_origins(atlas.source_root,atlas.axles,
                                                  (front_z,rear_z,half_tread_f,half_tread_r))
                tag, = {t[-2:] for t in mname.split('|') if t.startswith('GTM_SUSPENSION_')}
                shift = atlas.origins[tag]
                pos = pos + shift
                record['fixed_origin'] = shift.tolist()
            elif shift is not None:
                # GT5 right-side brake disc clones sometimes store +X vertices; mirror X onto -X side cleanly
                if ('GTM_SUSPENSION_FR' in mname or 'GTM_SUSPENSION_RR' in mname) and float(pos[:, 0].min()) >= 0.0:
                    pos[:, 0] = -pos[:, 0]
                    mirror_x = True
                pos = pos + shift[None, :]

            if 'NORMAL' in attrs:
                nrm = _read_accessor(g, bin_data, attrs['NORMAL']).astype(np.float32)
                if mirror_x:
                    nrm[:, 0] = -nrm[:, 0]
            else:
                nrm = _compute_smooth_normals(pos, idx)

            if mirror_x:
                tris = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
                idx = tris.astype(np.uint32)

            if 'TEXCOORD_0' in attrs:
                uv = _read_accessor(g, bin_data, attrs['TEXCOORD_0']).astype(np.float32)
                if getattr(atlas, 'source_uv', False):
                    from modkit.targets.gt7.source_surfaces import fixed_sheet
                    if fixed_sheet(uv):
                        uv = np.clip(uv * 2, 0, 1).astype(np.float32)
                    original_uv = uv
                elif not raw_uvs:
                    uv = np.where(np.isfinite(uv) & (np.abs(uv) <= 8.0), uv, 0.0).astype(np.float32)
                    uv = np.mod(uv, 1.0).astype(np.float32)
            else:
                uv = np.zeros((len(pos), 2), dtype=np.float32)

            if materials_json_path is None:
                bucket = 'all'
            else:
                gi = prim.get('material', -1)
                gm_name = g_mats[gi].get('name', '') if 0 <= gi < len(g_mats) else ''
                orig_mi = int(gm_name.split('_')[1]) if gm_name.startswith('mat_') and gm_name.split('_')[1].isdigit() else -1
                em = em_by_idx.get(orig_mi, {})
                sh_name = (em.get('shader_ref') or {}).get('name', gm_name)
                bcol = em.get('base_color', [1.0, 1.0, 1.0, 1.0])
                record.update(material=orig_mi, shader=sh_name, triangles=len(idx)//3)
                if (orig_mi in getattr(atlas, 'reverse_sources', {})
                        and mname.startswith('|GTBE_BODY|') and pos[:, 2].min() > 0):
                    record['reverse_source'] = atlas.reverse_sources[orig_mi]
                    if atlas.reverse_driver:
                        record.update(route='reverse', emitted_triangles=len(idx)//3)
                        buckets.setdefault('reverse', []).append((pos, nrm, uv, idx))
                        continue
                    record['lamp_unresolved'] = 'no compatible paired reverse emitter on donor'
                bucket = _classify_gt5_material(sh_name, bcol)
                if getattr(atlas, 'source_uv', False) and 0 <= gi < len(g_mats):
                    # GT5 decal sheets also use half-scale islands without exact
                    # endpoints. Include sticker surfaces using diffuse only.
                    if ('TEXCOORD_0' in attrs and (
                            (em.get('shader_ref') or {}).get('source_decal')
                            or '_STK_' in sh_name.upper() or '|DECAL|' in up_name)):
                        if (original_uv.min() >= -.12 and .48 <= original_uv.max() <= .7
                                and np.all(original_uv * 32768 == np.rint(original_uv * 32768))):
                            uv = np.clip(original_uv * 2.0, 0.0, 1.0).astype(np.float32)
                            original_uv = uv
                    # Preserve actual diffuse bindings even on named carbon or trim shaders.
                    if g_mats[gi].get('extras', {}).get('gt5_diffuse') is not None and bucket != 'glass':
                        bucket = 'paint'
                if getattr(atlas, 'window_glass', False) and any(
                        token in {'GLASS', 'GRASS', 'TRANSPARENCY_GLASS', 'OUTSIDE_WINDOW_GLASS'}
                        or token.startswith(('FRONT_GRASS_OUT', 'FRONT_GRASS_IN'))
                        for token in up_name.split('|')):
                    bucket = 'glass'

                if getattr(atlas, 'source_uv', False) and _window_surface(up_name):
                    bucket = 'glass'
                # Untextured GT6 exterior lamp covers & HUD combiner glass use shader names with GRASS.
                if (getattr(atlas, 'source_uv', False) and 'GRASS' in sh_name.upper()
                        and (em.get('shader_ref') or {}).get('diffuse_texture') is None):
                    toks = up_name.split('|')
                    if any(t.startswith(('LIT_COVER', 'LENS_LOW', 'LENS_HI')) for t in toks):
                        bucket = 'lens'
                    elif any('HUD' in t for t in toks):
                        if getattr(atlas, 'separate_cabin', False):
                            record['route'] = 'deferred_hud_glass'
                            continue
                        bucket = 'glass'
                # The lower LOD may flatten Transparency_Glass into the
                # shape name instead of retaining a parent group.
                if getattr(atlas, 'source_uv', False) and ('|LIGHT|GLASS|' in up_name or (
                        '|TRANSPARENCY_GLASS_' in up_name and pos[:,2].min()>0
                        and not (em.get('shader_ref') or {}).get('samplers'))):
                    bucket = 'lens'
                if (hasattr(atlas,'axles') and bucket == 'metal_chrome' and sh_name.lower().startswith('cbaseenv')
                        and g_mats[gi].get('extras',{}).get('gt5_diffuse') is not None
                        and 'alphaMapSampler' in em.get('shader_ref',{}).get('samplers',{})
                        and atlas._read(g_mats[gi]['extras']['gt5_diffuse']).height > 4):
                    bucket = 'paint'
                if hasattr(atlas, 'brake_states') and ('|GT_BRAKE_ON|' in mname or '|GT_BRAKE_OFF|' in mname):
                    branch = int('|GT_BRAKE_ON|' in mname)
                    if lighting and '|GT_NIGHT|' in up_name:
                        tid = g_mats[gi]['extras']['gt5_diffuse']
                        if not hasattr(atlas,'night_tail'):
                            atlas.night_tail = {}
                        if branch in atlas.night_tail:
                            raise ValueError('Multiple night brake cards')
                        atlas.night_tail[branch] = (tid,(pos,nrm,uv,idx))
                        record.update(route='night_brake' if branch else 'night_marker',texture=tid)
                        continue
                    if branch in atlas.brake_states:
                        raise ValueError('Multiple brake surfaces need an explicit merge')
                    tid = g_mats[gi]['extras']['gt5_diffuse']
                    samplers = (em.get('shader_ref') or {}).get('samplers', {})
                    if (lighting and getattr(atlas, 'source_tail', False)
                            and 'emissionMapSampler' in samplers
                            and samplers['emissionMapSampler'] == samplers.get('diffuseMapSampler')):
                        # Keep the original UVs before mapping the unlit body atlas.
                        if not hasattr(atlas, 'tail_cards'):
                            atlas.tail_cards = {}
                        atlas.tail_cards[branch] = (tid, (pos, nrm, uv, idx))
                    if branch and getattr(atlas, 'source_tail', False):
                        atlas.tail_image = atlas._read(tid)
                        record['texture'] = tid
                    else:
                        uv, idx = atlas.map_mesh(tid, pos, uv, idx, front_z)
                    record['route'] = 'brake_on' if branch else 'brake_off'
                    atlas.brake_states[branch] = (pos, nrm, uv, idx)
                    continue
                if atlas and atlas.canopy and orig_mi in (15, 16):
                    if bucket != 'glass' or g_mats[gi]['extras']['gt5_diffuse'] != 12:
                        raise ValueError('Unexpected Furai roof material')
                    bucket = 'paint'
                # Furai's GT_DAY glow is an additive overlay on top of the
                # carbon splitter. An opaque GT7 lamp turns it into a white
                # panel. Leave the actual splitter and other lights intact.
                if atlas and atlas.omit_splitter_glow and '|GT_DAY|Furai_H1_OC_Add_pPlane23|' in mname:
                    if (sh_name != 'CAdd' or g_mats[gi]['extras']['gt5_diffuse'] != 5
                            or len(idx) != 48 * 3 or pos[:, 1].max() > .10 or pos[:, 2].max() > -2):
                        raise ValueError('Unexpected Furai splitter glow geometry')
                    record['route'] = 'unresolved_additive'
                    continue
                if atlas and atlas.finishing and atlas.dome and orig_mi == 22:
                    if len(idx) != 15 or g_mats[gi]['extras']['gt5_diffuse'] != 12:
                        raise ValueError('Unexpected wiper base decal')
                    record['route'] = 'baked_decal'
                    wiper_base = (pos, uv, idx)
                    continue
                if orig_mi in getattr(atlas,'panel_slots',()):
                    if bucket != 'paint':
                        raise ValueError('Solid paint material in non-opaque pass')
                    bucket = 'factory'
                if atlas is not None and bucket == 'paint':
                    tid = g_mats[gi].get('extras', {}).get('gt5_diffuse') if 0 <= gi < len(g_mats) else None
                    cabin = getattr(atlas, 'separate_cabin', False) and atlas.cabin_surface(mname)
                    sh_ref = em.get('shader_ref') or {}
                    samplers_map = sh_ref.get('samplers', {})
                    up_toks = up_name.split('|')
                    if 'TO_DELETE' in sh_name.upper() and any(t.startswith(('DEC_H_', 'DEC_L_', 'DEC_LINE_')) for t in up_toks):
                        record['route'] = 'deleted_decal'
                        continue
                    is_cutout_window_frame = (
                        tid is not None and 'TEXCOORD_0' in attrs
                        and 'alphaMapSampler' in samplers_map
                        and any(t.startswith('WIN_WAKU') for t in up_toks)
                    )
                    decal_segments = [seg for seg in up_name.split('/') if seg]
                    material_decal = bool(sh_ref.get('source_decal'))
                    is_body_decal = (
                        tid is not None and 'TEXCOORD_0' in attrs
                        and 'alphaMapSampler' in samplers_map
                        and (material_decal or (
                            bool(decal_segments)
                            and all(
                                any(t.split(':')[-1].startswith(('DEC_H_', 'DEC_L_', 'DEC_RB_', 'DEC_LINE_'))
                                    for t in seg.split('|'))
                                for seg in decal_segments
                            )
                        ))
                    )
                    if is_body_decal:
                        try:
                            d_img = atlas._read(tid)
                        except FileNotFoundError:
                            d_img = None
                        if d_img is not None and d_img.mode == 'RGBA':
                            d_alpha = np.asarray(d_img.getchannel('A'))
                            a_min, a_max = int(d_alpha.min()), int(d_alpha.max())
                            if a_min < 128:
                                ah, aw = d_alpha.shape
                                faces = idx.reshape(-1, 3)
                                uv_c = original_uv[faces].mean(axis=1)
                                cx = np.floor(uv_c[:, 0] * aw).astype(int) % aw
                                cy = np.floor(uv_c[:, 1] * ah).astype(int) % ah
                                ca = d_alpha[cy, cx]
                                if a_max < 128:
                                    keep = ca >= 8
                                else:
                                    vx = np.floor(original_uv[:, 0] * aw).astype(int) % aw
                                    vy = np.floor(original_uv[:, 1] * ah).astype(int) % ah
                                    va = d_alpha[vy, vx][faces]
                                    keep = ~((ca < 64) & (va.max(axis=1) < 128))
                                if not keep.any():
                                    record['route'] = 'clear_decal'
                                    continue
                                if not keep.all():
                                    ids, remap = np.unique(faces[keep].ravel(), return_inverse=True)
                                    pos, nrm, uv, original_uv, idx = (
                                        pos[ids], nrm[ids], uv[ids], original_uv[ids], remap.astype(np.uint32))
                        # Bias coplanar decals slightly outward along normals to prevent Z-fighting.
                        n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
                        unit_n = np.divide(nrm, np.maximum(n_len, 1e-6))
                        pos = (pos + unit_n * 0.0010).astype(np.float32)
                    elif (tid is not None and 'TEXCOORD_0' in attrs
                          and 'CARBON' in sh_name.upper() and 'alphaMapSampler' in samplers_map):
                        # Carbon overlays share exact triangles with painted
                        # body/fender layers in X2014; a tiny outward offset
                        # avoids depth fighting without changing source mesh.
                        n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
                        unit_n = np.divide(nrm, np.maximum(n_len, 1e-6))
                        pos = (pos + unit_n * 0.0005).astype(np.float32)
                    if is_cutout_window_frame:
                        w_img = atlas._read(tid)
                        if w_img.mode == 'RGBA' and int(np.asarray(w_img.getchannel('A')).min()) < 128:
                            alpha_ch = np.asarray(w_img.getchannel('A'))
                            ah, aw = alpha_ch.shape
                            faces = idx.reshape(-1, 3)
                            vx = np.floor(original_uv[:, 0] * aw).astype(int) % aw
                            vy = np.floor(original_uv[:, 1] * ah).astype(int) % ah
                            clear = alpha_ch[vy, vx][faces].min(axis=1) < 128
                            if clear.any():
                                # Transparent window-frame triangles are holes in the
                                # frame. Rendering them as an extra glass/lens layer
                                # produced a translucent window-shaped mask on top of
                                # the real cabin glass; drop them and keep only frame.
                                record['window_cutout_dropped'] = int(clear.sum())
                                if clear.all():
                                    record.update(route='clear_cutout', emitted_triangles=0)
                                    continue
                                ids, remap = np.unique(faces[~clear].ravel(), return_inverse=True)
                                pos, nrm, uv, original_uv, idx = (
                                    pos[ids], nrm[ids], uv[ids], original_uv[ids], remap.astype(np.uint32))
                    if (lighting and tid is not None and 'TEXCOORD_0' in attrs
                            and ((sh_ref.get('front_lamp_alpha') and pos[:,2].max()<0)
                                 or (sh_ref.get('rear_cover') and pos[:,2].min()>0))):
                        faces = idx.reshape(-1,3)
                        clear = source_lights.cover_faces(atlas._read(tid),original_uv,idx,
                                                          trim=bool(em['shader_ref'].get('rear_cover')))
                        if clear.any():
                            ids, remap = np.unique(faces[clear].ravel(),return_inverse=True)
                            buckets.setdefault('lens',[]).append(
                                (pos[ids],nrm[ids],original_uv[ids],remap.astype(np.uint32)))
                            record['lens_triangles'] = int(clear.sum())
                            record.update(route='lens',emitted_triangles=int(clear.sum()))
                            if clear.all():
                                continue
                            ids, remap = np.unique(faces[~clear].ravel(),return_inverse=True)
                            pos,nrm,uv,original_uv,idx = (pos[ids],nrm[ids],uv[ids],original_uv[ids],
                                                         remap.astype(np.uint32))
                    if (not cabin and tid is not None and tid == getattr(atlas, 'weave_id', None)
                            and 'TEXCOORD_0' in attrs):
                        if not np.isfinite(original_uv).all():
                            raise ValueError('Invalid repeat coordinates')
                        bucket, uv = 'weave', original_uv
                    else:
                        if getattr(atlas,'source_uv',False) and tid is not None:
                            pos,nrm,uv,idx = atlas.chart(tid,(pos,nrm,uv,idx))
                            uv = np.clip(uv,0.,1.)
                            record['texture'] = tid
                        uv, idx = atlas.map_mesh(tid, pos, uv, idx, front_z)
                    if not len(idx):
                        continue

            if lighting:
                shader = em.get('shader_ref') or {}
                targets = shader.get('lamp_controls', [])
                if targets:
                    record.update(lamp_slot=shader['slot_word'] >> 16, lamp_controls=targets)
                if (not getattr(atlas, 'window_glass', False)
                        and shader.get('tail_control') and pos[:,2].min()>0 and bucket=='paint'):
                    bucket = 'stop' if any(t.get('brake_only') for t in targets) else 'tail'
                elif (not getattr(atlas, 'window_glass', False) and targets
                        and pos[:,2].min()>0 and bucket=='paint'
                        and all(t.get('channel') == 'position'
                                and t.get('parameter') == 'emissionColor' for t in targets)):
                    # Rear position-light emitters share the tail cluster;
                    # sending them through the unlit paint atlas made the
                    # outer ring vanish when the brake lamp was off.
                    bucket = 'tail'
                    record['lamp_role'] = 'position_tail'
                elif (getattr(atlas,'window_glass',False) and shader.get('tail_control')
                        and pos[:,2].min()>0 and bucket=='paint'):
                    # HQ template has no verified controlled-tail draw path yet.
                    record['lamp_unresolved'] = 'hq_tail'
                role = source_lights.classify(mname, shader, pos)
                if role == 'projector_lens':
                    bucket, role = 'lens', None
                if targets and not role and bucket not in ('tail', 'stop'):
                    record['lamp_unresolved'] = 'no matching single emitter in this pass'
                if role in source_lights.BEAMS and targets[0]['modes'][1]:
                    record['lamp_unresolved'] = 'position-only mode has no separate native bulb pair'
                if role == 'projector' and 'lamp_controls' in shader:
                    record['lamp_unresolved'] = 'projector fallback without an authored beam target'
                if role:
                    if bucket not in ('paint','factory'):
                        uv,idx = atlas.map_mesh(None,pos,uv,idx,front_z)
                    if bucket == 'factory':
                        raise ValueError('Lamp requires body colour')
                    record['route'] = 'light_'+role
                    atlas.light_groups.setdefault(role,{})[len(atlas.routes)] = (pos,nrm,uv,idx)
                    continue
            if (getattr(atlas, 'separate_cabin', False) and atlas.cabin_surface(mname)
                    and bucket not in ('glass','weave','lens','factory','tail','stop')):
                if bucket != 'paint':
                    uv, idx = atlas.map_mesh(None, pos, uv, idx, front_z)
                bucket = 'cabin'
            record.update(route=bucket, emitted_triangles=len(idx)//3+record.get('lens_triangles',0))
            buckets.setdefault(bucket, []).append((pos, nrm, uv, idx))

    merged: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for bname, parts in buckets.items():
        all_p, all_n, all_u, all_i = [], [], [], []
        vbase = 0
        for p, n, u, i in parts:
            all_p.append(p)
            all_n.append(n)
            all_u.append(u)
            all_i.append(i + vbase)
            vbase += len(p)
        merged[bname] = (
            np.concatenate(all_p, axis=0).astype(np.float32),
            np.concatenate(all_n, axis=0).astype(np.float32),
            np.concatenate(all_u, axis=0).astype(np.float32),
            np.concatenate(all_i, axis=0).astype(np.uint32),
        )
    if wiper_base is not None:
        atlas.bake_wiper_base(merged['paint'], wiper_base)
    if getattr(atlas, 'tail_geometry_mapped', None) is not None and not getattr(atlas, 'collecting', False):
        merged['tail'] = tuple(
            np.asarray(arr, dtype=np.uint32 if i == 3 else np.float32)
            for i, arr in enumerate(atlas.tail_geometry_mapped)
        )
    return merged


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


def _patch_mesh_entry_with_buffers(
    buf: bytearray,
    mesh_tbl: int,
    mesh_idx: int,
    fvfs: List[gt7_mdl4.FvfFormat],
    pos: np.ndarray,
    nrm: np.ndarray,
    uv: np.ndarray,
    idx: np.ndarray,
    existing_vb_ib: Optional[Tuple[int, int, int, int]] = None,
    *,
    patch_lod_and_bbox: bool = True,
    r2_legacy_pack: bool = False,
) -> Tuple[int, int, int, int]:
    """
    Append packed VB+IB for (pos, nrm, uv, idx) at end of buf (or reuse existing_vb_ib)
    and patch mesh[mesh_idx]'s ptr3 and ptr4 cleanly.
    """
    base = mesh_tbl + mesh_idx * 0x80
    fvf_idx = struct.unpack_from('<I', buf, base + 8)[0]
    u14 = struct.unpack_from('<I', buf, base + 0x38)[0]
    p3, p4 = struct.unpack_from('<QQ', buf, base + 0x70)
    if p3 == 0 or p4 == 0:
        raise RuntimeError(f'Mesh {mesh_idx} missing ptr3/ptr4')

    nv = len(pos)
    ni = len(idx)

    if existing_vb_ib is None:
        vb = pack_vertices_for_fvf(fvfs[fvf_idx], pos, nrm, uv, idx, r2_legacy_pack=r2_legacy_pack)
        if nv <= 65535:
            ib = idx.astype(np.uint16).tobytes()
        else:
            ib = idx.astype(np.uint32).tobytes()

        pad1 = align_up(len(buf), 256) - len(buf)
        if pad1:
            buf.extend(b'\x00' * pad1)
        voff = len(buf)
        buf.extend(vb)

        pad2 = align_up(len(buf), 256) - len(buf)
        if pad2:
            buf.extend(b'\x00' * pad2)
        ioff = len(buf)
        buf.extend(ib)
        vsz, isz = len(vb), len(ib)
    else:
        voff, ioff, vsz, isz = existing_vb_ib

    # Single-stream inline geometry: zero the legacy stream-count/unknown
    # field and clear any inherited secondary-stream descriptor.  FWRKR reads
    # p3+0xc and p3+0x38 and divides by the FVF's second-stream count when both
    # are nonzero; a stale pointer divided by zero crashes on menu load.
    struct.pack_into('<IIIIIIQQ', buf, p3, nv, nv, ni, 0, vsz, isz, voff, ioff)
    if p4 and p4 >= p3 + 0x40 and p3 + 0x40 <= len(buf):
        struct.pack_into('<Q', buf, p3 + 0x38, 0)
    struct.pack_into('<Q', buf, base + 0x68, 0)

    if patch_lod_and_bbox:
        # Single-stream, one triangle range. Clear the old range metadata
        # and secondary stream field together with the new draw descriptor.
        if any(a.stream != 0 for a in fvfs[fvf_idx].attrs):
            raise ValueError('Unexpected secondary stream in inline draw')
        struct.pack_into('<II', buf, base + 0x18, 0, 0)
        # Update mesh_tbl LOD0/LOD1 index counts (+0x30 = u12, +0x3C = u15) & single-range flags
        struct.pack_into('<IIIIII', buf, base + 0x28, 4, 0x10000, ni, 4, 0x10000, ni)

        # Update p0 (+0x58, 96 bytes = 8 bounding-box corners)
        p0 = struct.unpack_from('<Q', buf, base + 0x58)[0]
        if p0 != 0 and p0 + 96 <= len(buf) and len(pos) > 0:
            x0, y0, z0 = [float(v) for v in pos.min(axis=0)]
            x1, y1, z1 = [float(v) for v in pos.max(axis=0)]
            corners = [
                (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1),
                (x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1),
            ]
            for ci, (cx, cy, cz) in enumerate(corners):
                struct.pack_into('<3f', buf, p0 + ci * 12, cx, cy, cz)

    # Set draw range 0 to full triangle list (et = 0x00000000), zero any remaining ranges
    n_ranges = max(1, (u14 & 0xFFFF) + ((u14 >> 16) & 0xFFFF))
    struct.pack_into('<IIII', buf, p4, 0x00000000, 0, ni, 0)
    for ri in range(1, n_ranges):
        struct.pack_into('<IIII', buf, p4 + ri * 16, 0x00000000, 0, 0, 0)

    return voff, ioff, vsz, isz


def _sanitize_single_stream_descriptors(buf: bytearray, mdl) -> int:
    """Clear stale secondary-stream metadata on every single-stream mesh.

    FWRKR initializes each mesh descriptor, including retired/unused donor
    meshes.  Leaving a donor p3+0x38 secondary-stream pointer while the FVF's
    second-stream count is zero causes an integer divide-by-zero.
    """
    if len(buf) < 0x100:
        return 0
    fvf_tbl = struct.unpack_from('<Q', buf, 0xf8)[0]
    cleared = 0
    for i in range(mdl._mesh_cnt):
        base = mdl._mesh_tbl + i * 128
        if base + 128 > len(buf):
            break
        fvf_idx = struct.unpack_from('<I', buf, base + 8)[0]
        if fvf_idx >= len(mdl.fvfs):
            continue
        if fvf_tbl + (fvf_idx + 1) * 0x18 > len(buf):
            continue
        cnt1 = struct.unpack_from('<H', buf, fvf_tbl + fvf_idx * 0x18 + 0x0a)[0]
        if cnt1 != 0:
            continue
        p3, p4 = struct.unpack_from('<QQ', buf, base + 0x70)
        if not (p3 and p4 and p4 >= p3 + 0x40 and p3 + 0x40 <= len(buf)):
            continue
        if struct.unpack_from('<Q', buf, p3 + 0x38)[0]:
            struct.pack_into('<Q', buf, p3 + 0x38, 0)
            struct.pack_into('<Q', buf, base + 0x68, 0)
            cleared += 1
    return cleared


def _collapse_mesh_ranges_r2(buf: bytearray, mesh_tbl: int, mesh_idx: int) -> None:
    """Zero ALL 4 p4 draw-range words (including tess/subdiv flags and patch count) while preserving p3, u12/u15, and p0."""
    base = mesh_tbl + mesh_idx * 0x80
    u14 = struct.unpack_from('<I', buf, base + 0x38)[0]
    p4 = struct.unpack_from('<Q', buf, base + 0x78)[0]
    if p4 == 0:
        return
    n_ranges = max(1, (u14 & 0xFFFF) + ((u14 >> 16) & 0xFFFF))
    for ri in range(n_ranges):
        struct.pack_into('<4I', buf, p4 + ri * 16, 0, 0, 0, 0)


_HIDDEN_MIN = (-0.08, 0.22, 0.45)
_HIDDEN_MAX = (0.08, 0.32, 0.65)


def _collapse_mesh_ranges(
    buf: bytearray, mesh_tbl: int, mesh_idx: int, *,
    patch_fvfs: Optional[List[gt7_mdl4.FvfFormat]] = None,
    clear_patches: bool = False,
) -> None:
    base = mesh_tbl + mesh_idx * 0x80
    u14 = struct.unpack_from('<I', buf, base + 0x38)[0]
    p3, p4 = struct.unpack_from('<QQ', buf, base + 0x70)
    n_ranges = max(1, (u14 & 0xFFFF) + (u14 >> 16))
    if patch_fvfs is not None and p4:
        # The race LOD VM still addresses unused meshes (including 787B
        # wing endplates, mesh 24). Move their control points before
        # clearing p3, while the original vertex count is still available.
        ranges = struct.iter_unpack('<4I', buf[p4:p4 + n_ranges * 16])
        if any(flags or patches for flags, _, _, patches in ranges):
            _scale_mesh_in_place_to_bbox(buf, mesh_tbl, mesh_idx, patch_fvfs, _HIDDEN_MIN, _HIDDEN_MAX)
        _collapse_mesh_ranges_r2(buf, mesh_tbl, mesh_idx)
    elif clear_patches:
        if not p4 or p4 + n_ranges * 16 > len(buf):
            raise ValueError(f'Invalid retired mesh ranges at {mesh_idx}')
        _collapse_mesh_ranges_r2(buf, mesh_tbl, mesh_idx)
    elif p4:
        # Preserve the original Round #10 encoding for reference builds.
        for ri in range(n_ranges):
            struct.pack_into('<II', buf, p4 + ri * 16 + 4, 0, 0)
    struct.pack_into('<I', buf, base + 0x30, 0)
    struct.pack_into('<I', buf, base + 0x3C, 0)
    if p3 != 0 and p3 + 12 <= len(buf):
        struct.pack_into('<III', buf, p3, 0, 0, 0)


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


def _scale_mesh_in_place_to_bbox(
    buf: bytearray,
    mesh_tbl: int,
    mesh_idx: int,
    fvfs: List[gt7_mdl4.FvfFormat],
    target_min: Sequence[float],
    target_max: Sequence[float],
    *,
    xz_only: bool = False,
    xz_margin: float = 1.0,
) -> None:
    """Scale native MDL4 mesh vertices in-place to target bounds, preserving winding, FVF attrs & inline voff."""
    base = mesh_tbl + mesh_idx * 0x80
    fvf_idx = struct.unpack_from('<I', buf, base + 8)[0]
    p0 = struct.unpack_from('<Q', buf, base + 0x58)[0]
    p3 = struct.unpack_from('<Q', buf, base + 0x70)[0]
    if p3 == 0:
        return
    nv, _, _ni, _unk, _vsz, _isz, voff, _ioff = struct.unpack_from('<IIIIIIQQ', buf, p3)
    if nv == 0 or voff == 0:
        return
    fvf = fvfs[fvf_idx]
    pos_attr = next((a for a in fvf.attrs if a.name == 'position'), None)
    if pos_attr is None or pos_attr.offset != 0 or pos_attr.dtype not in (6, 7) or pos_attr.stream != 0:
        raise ValueError(f'Mesh {mesh_idx} FVF[{fvf_idx}] incompatible for in-place position scaling')
    stride = fvf.stride1
    end = voff + nv * stride
    if end > len(buf):
        raise ValueError(f'Mesh {mesh_idx} VB out of bounds: 0x{end:x} > 0x{len(buf):x}')

    vb_view = np.frombuffer(memoryview(buf)[voff:end], dtype=np.uint8).reshape(nv, stride)
    if pos_attr.dtype == 6:
        pos = vb_view[:, :12].copy().view(np.float32).reshape(nv, 3)
    else:
        pos = vb_view[:, :6].copy().view(np.float16).astype(np.float32).reshape(nv, 3)
    smin = pos.min(axis=0)
    smax = pos.max(axis=0)
    sspan = np.where((smax - smin) > 1e-5, smax - smin, 1.0)

    tmin = np.array(target_min, dtype=np.float32)
    tmax = np.array(target_max, dtype=np.float32)
    if xz_margin != 1.0:
        for ax in (0, 2):
            mid = 0.5 * (tmin[ax] + tmax[ax])
            half = 0.5 * (tmax[ax] - tmin[ax]) * float(xz_margin)
            tmin[ax] = mid - half
            tmax[ax] = mid + half

    norm = (pos - smin) / sspan
    new_pos = (tmin + norm * (tmax - tmin)).astype(np.float32)
    if xz_only:
        new_pos[:, 1] = pos[:, 1]

    if pos_attr.dtype == 6:
        vb_view[:, :12] = new_pos.view(np.uint8).reshape(nv, 12)
    else:
        vb_view[:, :6] = new_pos.astype(np.float16).view(np.uint8).reshape(nv, 6)
    del vb_view

    if p0 != 0 and p0 + 96 <= len(buf):
        x0, y0, z0 = [float(v) for v in new_pos.min(axis=0)]
        x1, y1, z1 = [float(v) for v in new_pos.max(axis=0)]
        corners = [
            (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1),
            (x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1),
        ]
        for ci, (cx, cy, cz) in enumerate(corners):
            struct.pack_into('<3f', buf, p0 + ci * 12, cx, cy, cz)


def _merge_bucket_geometry(
    buckets: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge all material buckets into one contiguous geometry buffer."""
    all_p, all_n, all_u, all_i = [], [], [], []
    vbase = 0
    for pos, nrm, uv, idx in buckets.values():
        all_p.append(pos)
        all_n.append(nrm)
        all_u.append(uv)
        all_i.append(idx + vbase)
        vbase += len(pos)
    return (
        np.concatenate(all_p, axis=0).astype(np.float32),
        np.concatenate(all_n, axis=0).astype(np.float32),
        np.concatenate(all_u, axis=0).astype(np.float32),
        np.concatenate(all_i, axis=0).astype(np.uint32),
    )


def _short_draws(pos, nrm, uv, idx):
    # Preserve triangle order and complete vertex attributes across UV seams.
    if len(pos) <= 65535:
        yield pos, nrm, uv, idx
        return
    tri = idx.reshape(-1, 3)
    while len(tri):
        vertices, first = np.unique(tri, return_index=True)
        count = len(tri)
        if len(vertices) > 65535:
            count = int(np.partition(first, 65535)[65535]) // 3
        src = tri[:count].reshape(-1)
        vertices, local = np.unique(src, return_inverse=True)
        local = local.reshape(-1).astype(np.uint32)
        if len(vertices) > 65535 or not np.array_equal(vertices[local], src):
            raise ValueError('Invalid body index remap')
        yield pos[vertices], nrm[vertices], uv[vertices], local
        tri = tri[count:]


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
    # occluders never poke above low roofs (DOME/Furai) or into open cabins (Elise).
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


def _reuse_retired_buffers(out, model, active, mask, template_size):
    """Repack only the contiguous appended VB/IB tail into retired race storage."""
    spans = {}
    for i in active:
        p3, = struct.unpack_from('<Q', out, model._mesh_tbl + 128*i + 112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', out, p3+16)
        for offset, length, field in ((vb, vs, p3+24), (ib, size, p3+32)):
            if offset >= template_size:
                spans.setdefault((offset, length), []).append(field)
    if not spans:
        return 0
    # A repeat texture may sit between the atlas and geometry chains.
    txs, = struct.unpack_from('<Q', out, 0x108)
    images, = struct.unpack_from('<Q', out, txs+40)
    for slot in (36, 37):
        record = images+slot*48
        tex, size = struct.unpack_from('<QI', out, record)
        if tex >= template_size and size:
            spans.setdefault((tex, size), []).append(record)
    original = len(out)
    first = cursor = min(spans)[0]
    for start, length in sorted(spans):
        if start != cursor or start % 256 or length <= 0:
            raise ValueError(f'Unexpected appended mesh layout {start=} {length=} {cursor=} {spans=}')
        cursor = align_up(start + length, 256)
    txs, = struct.unpack_from('<Q', out, 0x108)
    images, = struct.unpack_from('<Q', out, txs+40)
    ground = images + 8*48
    offset, length = struct.unpack_from('<QI', out, ground)
    if offset != cursor or align_up(offset+length, 256) != original:
        raise ValueError('Expected only the ground BC7 chain after race geometry')
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    holes = [(align_up(int(a), 256), int(b)) for a, b in runs]
    tail = bytearray()
    for (start, length), fields in sorted(spans.items(), key=lambda item: -item[0][1]):
        payload = out[start:start+length]
        choices = [(b-a, a, b) for a, b in holes if b-a >= length]
        if choices:
            _, dest, end = min(choices)
            holes.remove((dest, end))
            holes.append((align_up(dest+length, 256), end))
            out[dest:dest+length] = payload
        else:
            dest = first + len(tail)
            tail.extend(payload)
            tail.extend(bytes(-len(tail) % 256))
        for field in fields:
            struct.pack_into('<Q', out, field, dest)
    struct.pack_into('<Q', out, ground, first+len(tail))
    tail.extend(out[cursor:])
    out[first:] = tail
    struct.pack_into('<I', out, 12, len(out)-struct.unpack_from('<I', out, 8)[0])
    return original-len(out)


def retire_body_geometry(template, compiled, shader_start, *, hq, repack=False, donor_profile=None, generated_proxies=None):
    """Discard legacy geometry while protecting shared buffers and proxy passes."""
    mdl = gt7_mdl4.parse_mdl4(compiled, None)
    gpu = struct.unpack_from('<I', template, 8)[0]
    if not gpu < shader_start < len(template) or mdl._mesh_tbl != struct.unpack_from('<Q', template, 0xe8)[0]:
        raise ValueError('Unknown body geometry layout')
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if non_legacy:
        tier_prof = donor_profile['hq'] if hq else donor_profile['race']
        aux_slots = {
            int(entry['slot']) for entry in (tier_prof.get('aux_proxies') or {}).values()
            if isinstance(entry, dict) and entry.get('slot') is not None
        }
        proxies = ({int(tier_prof['shadow_plane_slot'])}
                   | {int(s) for s in (generated_proxies or ())} | aux_slots)
    else:
        proxies = {165, 171, 190, 191, 192, 193} if hq else {123, 131, 132, 134}
    out = bytearray(compiled)
    mask = np.zeros(shader_start, dtype=bool)
    protected, patches, hidden, active = [], [], [], []
    for i in range(mdl._mesh_cnt):
        base = mdl._mesh_tbl + i * 128
        p3, p4 = struct.unpack_from('<QQ', template, base + 112)
        if not p3 or not p4 or (p3, p4) != struct.unpack_from('<QQ', compiled, base + 112):
            raise ValueError('Body mesh pointers changed')
        nv, _, _, _, vs, size, vb, ib = struct.unpack_from('<6IQQ', template, p3)
        if not (non_legacy and i in mdl.mesh_sep):
            for start, length in ((vb, vs), (ib, size)):
                if start < gpu and (i in proxies or non_legacy):
                    continue
                if non_legacy and (start == 0 or length == 0):
                    continue
                if not gpu <= start < start + length <= shader_start:
                    raise ValueError(f'Unexpected body GPU span {i}')
                mask[start:start+length] = True
        mesh = mdl.decode_mesh(i)
        if mesh is not None and i not in proxies:
            if (hq and np.all(mesh.positions >= np.asarray(_HIDDEN_MIN) - 1e-5)
                    and np.all(mesh.positions <= np.asarray(_HIDDEN_MAX) + 1e-5)):
                hidden.append(i)
                mesh = None
        if mesh is not None:
            active.append(i)
            vs2, size2, vb2, ib2 = struct.unpack_from('<IIQQ', compiled, p3 + 16)
            if i not in proxies and min(vb2, ib2) < len(template):
                if non_legacy:
                    # Unused donor mesh survived collapse; retire it explicitly.
                    _collapse_mesh_ranges_r2(out, mdl._mesh_tbl, i)
                    struct.pack_into('<3I', out, p3, 0, 0, 0)
                    for delta in (48, 60):
                        struct.pack_into('<I', out, base + delta, 0)
                    active.pop()
                    continue
                raise ValueError(f'Unclassified template draw {i}')
            protected.extend(((vb2, vs2), (ib2, size2)))
            continue
        if i in proxies:
            raise ValueError(f'Missing proxy {i}')
        _collapse_mesh_ranges_r2(out, mdl._mesh_tbl, i)
        struct.pack_into('<3I', out, p3, 0, 0, 0)
        for delta in (48, 60):
            struct.pack_into('<I', out, base + delta, 0)
        # Race subdivision can read control points even with an empty draw.
        if not non_legacy:
            a, b = struct.unpack_from('<HH', template, base + 56)
            if not hq and any(flags or count for flags, _, _, count in struct.iter_unpack(
                    '<4I', template[p4:p4 + 16 * max(1, a+b)])):
                stride = mdl.fvfs[struct.unpack_from('<I', template, base+8)[0]].stride1
                if nv * stride > vs or stride < 12:
                    raise ValueError('Invalid control point stride')
                patches.append((vb, nv, stride))
    if repack and not hq and not non_legacy:
        # Adjacent GPU allocations have 16-byte alignment padding. Never
        # bridge a live proxy, patch or any nonzero bytes.
        spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        for end, start in zip(spans[:-1, 1], spans[1:, 0]):
            if start == align_up(int(end), 16) and not any(out[end:start]):
                mask[end:start] = True
    for start, length in protected:
        mask[start:start+length] = False
    np.frombuffer(out, dtype=np.uint8, count=shader_start)[mask] = 0
    for start, count, stride in patches:
        if not mask[start:start + count*stride].all():
            raise ValueError('Shared patch and proxy storage')
        np.ndarray((count, 3), '<f4', out, start, (stride, 4))[:] = (0, .27, .55)
    saved = 0
    if repack and not hq and not non_legacy:
        for start, count, stride in patches:
            mask[start:start+count*stride] = False
        saved = _reuse_retired_buffers(out, mdl, active, mask, len(template))
    if hq:
        from modkit.targets.gt7.cockpit import _write_model_bounds
        for group in ('GTBE_BODY','GTBE_MENU_INTERIOR','GTBE_SHADOW_BOX','GTBE_SHADOW_PLANE',
                      'GTBE_SS_SHADOW_BOX','GTBE_OCCLUSION','GTBE_OCCLUSION_MAIN'):
            slots = {v.mesh_idx for v in mdl.walk_model_vm(group)} & set(active)
            if slots:
                points = np.vstack([mdl.decode_mesh(i).positions for i in sorted(slots)])
                _write_model_bounds(out, mdl, group, points)
    result = bytes(out)
    check = gt7_mdl4.parse_mdl4(result, None)
    for i in range(mdl._mesh_cnt):
        after = check.decode_mesh(i)
        if i in active:
            before = mdl.decode_mesh(i)
            if after is None or not np.array_equal(before.positions, after.positions) or not np.array_equal(before.indices, after.indices):
                raise ValueError(f'Live body geometry changed at {i}')
        elif after is not None:
            raise ValueError(f'Legacy draw remains at {i}')
    return result, dict(live=active, hidden=hidden, retired_bytes=int(mask.sum()), patches=len(patches), saved=saved)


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


def retire_unused_car_images(raw, resource, stats):
    """Keep named engine effects and every live binding. Blank dormant ct_ BC7 slots."""
    import hashlib
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    cpu = struct.unpack_from('<I', raw, 8)[0]
    txs = struct.unpack_from('<Q', raw, 0x108)[0]
    descs = struct.unpack_from('<Q', raw, txs + 32)[0]
    prof = stats.get('donor_profile')
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    used = set(stats.get('retired_images', []))
    used_img_idxs = set()
    for i in stats['geometry_cleanup']['live']:
        for tid in mdl.materials[mdl.resolve_mesh_material(i)[0]].tex_ids:
            used.add(tid)
            if 0 <= tid < len(mdl.txs3.descs):
                used_img_idxs.add(mdl.txs3.descs[tid].img_idx)
    out = bytearray(raw)
    removed = []
    # Transparent black BC7 mode 6 block. Fill all tiled mip levels and padding.
    block = bytes([0x40]) + bytes(15)
    for i, td in enumerate(mdl.txs3.descs):
        if i in used or not td.name.startswith('ct_'):
            continue
        start, length, *_ = mdl.txs3.img_entries[td.img_idx]
        if non_legacy:
            if (td.img_idx in used_img_idxs or td.img_idx in mdl.img_sep
                    or td.dfmt != gt7_txs3.DFMT_BC7 or not start or not length
                    or not cpu <= start < start + length <= len(raw) or length % 16):
                continue
            key = struct.unpack_from('<Q', raw, descs + 72 * i + 64)[0]
            if len(td.name) >= 51 and key + 51 < cpu and out[key:key + 51] == td.name.encode():
                tag = hashlib.sha256(f'{resource}/{i}/unused'.encode()).hexdigest()[:48]
                out[key:key + 51] = ('ct_' + tag).encode()
            out[start:start + length] = block * (length // 16)
            removed.append(i)
            continue
        key = struct.unpack_from('<Q', raw, descs + 72*i + 64)[0]
        if (td.img_idx != i or td.dfmt != gt7_txs3.DFMT_BC7 or len(td.name) != 51
                or not cpu <= start < start+length <= len(raw) or length % 16
                or key+51 >= cpu or out[key:key+51] != td.name.encode()):
            raise ValueError(f'Unsupported inactive texture {resource}/{i}')
        for j, other in enumerate(mdl.txs3.descs):
            if i == j:
                continue
            off, size, *_ = mdl.txs3.img_entries[other.img_idx]
            if off < start+length and start < off+size:
                raise ValueError('Aliased texture storage')
        tag = hashlib.sha256(f'{resource}/{i}/unused'.encode()).hexdigest()[:48]
        out[key:key+51] = ('ct_' + tag).encode()
        out[start:start+length] = block * (length//16)
        removed.append(i)
    stats['inactive_images'] = removed
    return bytes(out)


def retire_body_streams(raw, resource, *, hq, donor_profile=None):
    """Retire the compatibility body's unneeded external images without moving CPU pointers."""
    from modkit.targets.gt7.body_textures import _bc7_mips
    import hashlib
    from PIL import Image

    mdl = gt7_mdl4.parse_mdl4(raw)
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if not non_legacy and (mdl.mesh_sep or not mdl.img_sep):
        raise ValueError('Only image-only manifests can be retired')
    if non_legacy and not mdl.img_sep and not mdl.mesh_sep:
        return raw, {'retired_images': [], 'retired_meshes': [], 'hidden_consumers': [], 'output_size': len(raw)}
    # Reject a new active texture consumer. The compatibility HQ body keeps
    # several old draws inside the documented hidden bounds.
    hidden = []
    for mi in range(mdl._mesh_cnt):
        mesh = mdl.decode_mesh(mi)
        if mesh is None:
            continue
        material = mdl.materials[mdl.resolve_mesh_material(mi)[0]]
        mat_img_idxs = {
            mdl.txs3.descs[tid].img_idx
            for tid in material.tex_ids
            if 0 <= tid < len(mdl.txs3.descs)
        }
        if not mat_img_idxs.intersection(mdl.img_sep):
            continue
        if (not hq or not np.isfinite(mesh.positions).all()
                or np.any(mesh.positions < np.asarray(_HIDDEN_MIN) - 1e-5)
                or np.any(mesh.positions > np.asarray(_HIDDEN_MAX) + 1e-5)):
            raise ValueError(f'Visible mesh {mi} still uses streamed images')
        hidden.append(mi)

    buf = bytearray(raw)
    cpu = struct.unpack_from('<I', raw, 8)[0]
    txs = struct.unpack_from('<Q', raw, 0x108)[0]
    descs, images = struct.unpack_from('<QQ', raw, txs + 32)
    # Keep texture indices and color space stable for dormant shader layouts.
    # Each 32x32 BC7 binding receives six complete padded mip levels.
    blank = _bc7_mips(Image.new('RGBA', (32, 32), (0, 0, 0, 0)))
    retired_imgs = []
    if non_legacy:
        handled_img_idxs = set()
        for tid, td in enumerate(mdl.txs3.descs):
            if td.img_idx not in mdl.img_sep or td.img_idx in handled_img_idxs:
                continue
            if td.dfmt != gt7_txs3.DFMT_BC7 or td.tile_mode != 13:
                continue
            desc = descs + tid * 72
            key = struct.unpack_from('<Q', raw, desc + 64)[0]
            if len(td.name) >= 51 and key + 51 < cpu and raw[key:key + 51] == td.name.encode('ascii'):
                tag = hashlib.sha256(f'{resource}/{tid}/inline-bc7'.encode()).hexdigest()[:48]
                buf[key:key + 51] = ('ct_' + tag).encode()
            buf.extend(bytes(-len(buf) % 256))
            struct.pack_into('<3I', buf, desc + 8, 0x7007C01F, 0x96D50FAC, 31 << 13)
            struct.pack_into('<I', buf, desc + 28, len(blank))
            struct.pack_into('<QIIHHI', buf, images + 48 * td.img_idx, len(buf), len(blank), 0x01060700, 32, 32, 1)
            buf.extend(blank)
            handled_img_idxs.add(td.img_idx)
            retired_imgs.append(tid)
        start = struct.unpack_from('<Q', raw, 0x188)[0]
        end_arena = struct.unpack_from('<Q', raw, 0x1a8)[0]
        if start and start + 256 <= end_arena <= cpu:
            buf[start:end_arena] = bytes(end_arena - start)
            struct.pack_into('<5I', buf, start, 0, 1, 1, 1, 0)
            struct.pack_into('<4Q', buf, start + 32, start + 96, start + 112, start + 128, 0)
            struct.pack_into('<II', buf, start + 96, 0, 1)
        elif start and start + 64 <= cpu:
            a, b, chunks, _entries = struct.unpack_from('<4Q', raw, start + 32)
            struct.pack_into('<5I', buf, start, 0, 1, 1, 1, 0)
            struct.pack_into('<4Q', buf, start + 32, a, b, chunks, 0)
            if a and a + 8 <= cpu:
                struct.pack_into('<II', buf, a, 0, 1)
        struct.pack_into('<I', buf, 12, len(buf) - cpu)
        return bytes(buf), {'retired_images': sorted(retired_imgs),
                            'retired_meshes': sorted(mdl.mesh_sep),
                            'hidden_consumers': hidden, 'output_size': len(buf)}
    for tid in sorted(mdl.img_sep):
        td = mdl.txs3.descs[tid]
        if (td.img_idx != tid or td.dfmt != gt7_txs3.DFMT_BC7 or td.tile_mode != 13
                or mdl.txs3.img_entries[tid][0] or len(td.name) < 51):
            raise ValueError(f'Unexpected streamed image {tid}')
        desc = descs + tid * 72
        key = struct.unpack_from('<Q', raw, desc + 64)[0]
        if key + len(td.name) >= cpu or raw[key:key+len(td.name)] != td.name.encode('ascii'):
            raise ValueError('Invalid texture name range')
        tag = hashlib.sha256(f'{resource}/{tid}/inline-bc7'.encode()).hexdigest()[:48]
        buf[key:key+len(td.name)] = ('ct_' + tag).encode().ljust(len(td.name), b'\0')
        buf.extend(bytes(-len(buf) % 256))
        struct.pack_into('<3I', buf, desc + 8, 0x7007C01F, 0x96D50FAC, 31 << 13)
        struct.pack_into('<I', buf, desc + 28, len(blank))
        struct.pack_into('<QIIHHI', buf, images + 48 * tid, len(buf), len(blank), 0x01060700, 32, 32, 1)
        buf.extend(blank)
    start = struct.unpack_from('<Q', raw, 0x188)[0]
    a, b, chunks, entries = struct.unpack_from('<4Q', raw, start + 32)
    end = entries + len(mdl.img_sep) * 16
    if ((a, b, chunks, entries) != (start+96, start+112, start+128, start+256)
            or end > cpu or struct.unpack_from('<5I', raw, start) != (0, 1, 1, 5, len(mdl.img_sep))):
        raise ValueError('Unsupported body stream directory')
    buf[start:end] = bytes(end - start)
    struct.pack_into('<5I', buf, start, 0, 1, 1, 1, 0)
    struct.pack_into('<3Q', buf, start + 32, a, b, chunks)
    struct.pack_into('<II', buf, a, 0, 1)
    struct.pack_into('<I', buf, 12, len(buf) - cpu)
    return bytes(buf), {'retired_images': sorted(mdl.img_sep), 'hidden_consumers': hidden,
                        'output_size': len(buf)}


def _write_part_box(buf, name, low, high):
    ref = buf.index(struct.pack('<Q', buf.index(name + bytes(1))))
    if struct.unpack_from('<I', buf, ref+8)[0] != 8:
        raise ValueError('Unexpected CAR5 part box')
    for i in range(8):
        corner = (high[0] if i & 1 else low[0],
                  high[1] if i in (2, 3, 4, 5) else low[1],
                  high[2] if i < 4 else low[2])
        struct.pack_into('<3f', buf, ref+12+12*i, *corner)


def source_tail_boxes(info, body, switch):
    """Derive CAR5 rear light bounds from the compiled GT5 brake surfaces."""
    mdl = gt7_mdl4.parse_mdl4(body, None)
    points = mdl.decode_mesh(switch['braking']).positions
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError('Invalid rear brake geometry')
    out = bytearray(info)
    for name, group in ((b'L_TAILLIGHT', points[points[:, 0] < 0]),
                        (b'R_TAILLIGHT', points[points[:, 0] > 0]), (b'TAIL_BB', points)):
        if len(group) < 3:
            raise ValueError('Expected bilateral brake lamps')
        low, high = group.min(axis=0), group.max(axis=0)
        # Enclose planar additive cards in a nonzero box at millimetre precision.
        _write_part_box(out, name, np.floor(low*1000-0.5)/1000, np.ceil(high*1000+0.5)/1000)
    return bytes(out)


def _driving_cameras(raw, buf, main):
    """CAR5 camera translations are already in view space in both generations."""
    count, src = struct.unpack_from('>II', raw, 0x58)
    size, dst = struct.unpack_from('<I4xQ', buf, main+0x78)
    if (count != 30 or size != 34 or not 0 < src <= len(raw)-count*32
            or not 0 < dst <= len(buf)-size*32):
        raise ValueError('Unknown CAR5 camera table')
    # GT7 keeps a second array of the same camera transforms, stride 40.
    count2, mirror = struct.unpack_from('<I4xQ', buf, main+0x1a8)
    if count2 or mirror:
        if count2 != size or not 0 < mirror <= len(buf)-40*size:
            raise ValueError('Unknown CAR5 extended camera table')
        if any(buf[dst+32*i:dst+32*i+28] != buf[mirror+40*i:mirror+40*i+28]
               for i in (26,27,33)):
            raise ValueError('Inconsistent native eye transforms')
    for index in (3,4,14,15,16,17,18,19,26,27,28,29,33):
        row = struct.unpack_from('>7f', raw, src+32*(26 if index == 33 else index))
        if not np.isfinite(row).all() or not 0 < row[6] < 10:
            if index not in (26,33):
                continue
            raise ValueError('Invalid GT5 camera')
        # The extra GT7 driving view has its own lens, sharing the eye position.
        values = row[:6] if index == 33 else row
        struct.pack_into('<%df' % len(values), buf, dst+32*index, *values)
        if mirror:
            buf[mirror+40*index:mirror+40*index+28] = buf[dst+32*index:dst+32*index+28]
    if mirror:
        # The lateral observation offset points toward the other seat.
        side = mirror+40*33+32
        x, = struct.unpack_from('<f',buf,dst+26*32)
        base, = struct.unpack_from('<f',buf,side)
        if abs(abs(base)-.35) < 1e-5 and abs(x) > .001:
            struct.pack_into('<f',buf,side,float(np.copysign(abs(base),x)))


def _source_driver(buf, main, source_dir, bbox_min, bbox_max):
    """Translate the shared CAR5 pose prefix and re-anchor GT7 camera/seat records."""
    import hashlib
    import json
    gt5_info_dir = source_dir / 'source/car/info'
    if gt5_info_dir.is_dir():
        path, = gt5_info_dir.iterdir()
        has_interior = any((source_dir / 'source/car/interior').glob('????????'))
    else:
        path, = (source_dir / 'source').glob('*__info')
        has_interior = any((source_dir / 'source').glob('*__interior'))
    raw = path.read_bytes()
    meta = json.loads((source_dir / 'car_info.json').read_text('utf8'))
    if (raw[:4] != b'CAR5' or buf[:4] != b'CAR5' or hashlib.sha256(raw).hexdigest() != meta['sha256']
            or struct.unpack_from('>I', raw, 8)[0] != len(raw)):
        raise ValueError('Unexpected CAR5 source')
    src, = struct.unpack_from('>I', raw, 0x68)
    dst, = struct.unpack_from('<Q', buf, main+0x98)
    if not (0 < src <= len(raw)-104 and 0 < dst <= len(buf)-312):
        raise ValueError('Missing CAR5 driver')
    pose = np.array(struct.unpack_from('>26f', raw, src))
    hip = pose[13:16]
    if (not np.isfinite(pose).all() or np.any(hip < bbox_min) or np.any(hip > bbox_max)
            or abs(np.linalg.norm(pose[3:6])-1) > .01 or not .08 < pose[6] < .3):
        raise ValueError('Unsupported driver pose')
    old_hip = np.array(struct.unpack_from('<3f', buf, dst+0x34))
    delta = hip - old_hip
    # Wheel, pedals, hip, back angle and shift controls share the same layout.
    struct.pack_into('<26f', buf, dst, *pose)
    if has_interior:
        _driving_cameras(raw, buf, main)
        # The common block extends through secondary controls and mirror positions.
        controls = struct.unpack_from('>23f', raw, src+104)
        if not np.isfinite(controls).all() or max(map(abs, controls)) > 10:
            raise ValueError('Unexpected CAR5 controls')
        struct.pack_into('<23f', buf, dst+104, *controls)
        # The second seat reference uses the opposite lateral convention.
        struct.pack_into('<3f', buf, dst+196, -hip[0], hip[1], hip[2])
        axis = pose[3:6]
        radius = pose[6]
        extent = radius * np.sqrt(np.maximum(0., 1.-axis**2))
        _write_part_box(buf, b'STEERING_BB', pose[:3]-extent, pose[:3]+extent)

    def translate(offset):
        xyz = struct.unpack_from('<3f', buf, offset)
        struct.pack_into('<3f', buf, offset, *(xyz+delta))

    def record(name):
        at = buf.index(name + bytes(1))
        return buf.index(struct.pack('<Q', at))

    for offset in (0x120, 0x12c):
        translate(dst+offset)
    seat = record(b'SEAT_BB')
    if struct.unpack_from('<I', buf, seat+8)[0] != 8:
        raise ValueError('Unexpected CAR5 seat box')
    for i in range(8):
        translate(seat+12+12*i)
    from modkit.targets.gt7 import car5_cameras
    car5_cameras.retarget_car5_boxes_and_cameras(
        buf,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        donor_hip=old_hip,
        source_hip=hip,
    )


def compile_car5_info(
    template_car5_bytes: bytes,
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    front_axle_z: float,
    rear_axle_z: float,
    tire_diameter: Optional[float] = None,
    driver_pos: Optional[Tuple[float, float, float]] = None,
    seat_dy: float = 0.0,
    driver_blk_dy: float = 0.0,
    source_dir=None,
) -> bytes:
    """Update GT7 CAR5 info bounds, axle Z coordinates, tire diameter, and track/replay driver poses."""
    buf = bytearray(template_car5_bytes)
    off_main = struct.unpack_from('<Q', buf, 0x10)[0]
    off_bbox_n = struct.unpack_from('<Q', buf, 0x28)[0]

    struct.pack_into('<6f', buf, off_bbox_n, *bbox_min[:3], *bbox_max[:3])

    cnt_axles = struct.unpack_from('<I', buf, off_main + 0x58)[0]
    off_axles = struct.unpack_from('<Q', buf, off_main + 0x60)[0]
    if off_axles != 0 and 0 < cnt_axles <= 8:
        for i in range(cnt_axles):
            ax, ay, az = struct.unpack_from('<3f', buf, off_axles + i * 16)
            if az < 0.0:
                struct.pack_into('<f', buf, off_axles + i * 16 + 8, float(front_axle_z))
            else:
                struct.pack_into('<f', buf, off_axles + i * 16 + 8, float(rear_axle_z))

    if tire_diameter is not None and 0.40 <= tire_diameter <= 1.00:
        struct.pack_into('<f', buf, off_main + 0xA8, float(tire_diameter))

    if source_dir is not None:
        _source_driver(buf, off_main, source_dir, bbox_min, bbox_max)
        return bytes(buf)

    if driver_blk_dy != 0.0:
        p_drv = struct.unpack_from('<Q', buf, off_main + 0x98)[0]
        if p_drv != 0 and p_drv + 0x138 <= len(buf):
            for rel in (0x004, 0x020, 0x02C, 0x038, 0x050, 0x124, 0x130):
                cur_y = struct.unpack_from('<f', buf, p_drv + rel)[0]
                struct.pack_into('<f', buf, p_drv + rel, max(0.02, cur_y + float(driver_blk_dy)))

    if driver_pos is not None:
        s_drv = buf.find(b'interior_driver\x00')
        if s_drv != -1:
            ref_drv = buf.find(struct.pack('<Q', s_drv))
            if ref_drv != -1 and ref_drv + 0x1C <= len(buf):
                struct.pack_into('<3f', buf, ref_drv + 0x10, *[float(v) for v in driver_pos])

    if seat_dy != 0.0:
        s_seat = buf.find(b'SEAT_BB\x00')
        if s_seat != -1:
            ref_seat = buf.find(struct.pack('<Q', s_seat))
            if ref_seat != -1 and ref_seat + 0x0C + 8 * 12 <= len(buf):
                for i in range(8):
                    off_c = ref_seat + 0x0C + i * 12
                    cur_y = struct.unpack_from('<f', buf, off_c + 4)[0]
                    struct.pack_into('<f', buf, off_c + 4, max(0.01, cur_y + float(seat_dy)))

    return bytes(buf)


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
        _unlink_p150_materials(out, set(range(len(mdl.materials))) - keep)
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
            # Append new table rows safely at end of CPU? No — use 0x188 arena tail if it fits.
            arena_s, arena_e = q(0x188), q(0x1a8)
            need = 4 * len(rows)
            if arena_s and arena_e - arena_s >= need + 512:
                start = arena_e - need
                end = arena_e
            else:
                raise ValueError(f'Insufficient retired control storage ({end - start} < {4 * len(rows)})')
        struct.pack_into('<I', out, table + 8, len(ids) + 2)
        struct.pack_into('<Q', out, table + 16, start)
        struct.pack_into(f'<{len(rows)}I', out, start, *rows)
        pool_p = q(ms + 64)
        names = q(ms + 112)
        first, = struct.unpack_from('<I', raw, table + 12)
        keys = [f'extColor{i}' for i in range(len(ids))] + ['patternPaint', 'paint']
        directory = q(0x188) + 256
        strings = directory + 8 * (first + len(keys))
        blob = bytearray()
        records = bytearray(raw[names:names + 8 * first])
        for key, index in sorted((key, i) for i, key in enumerate(keys)):
            records.extend(struct.pack('<II', strings + len(blob) - pool_p, index))
            blob.extend(key.encode('ascii') + b'\0')
        limit = strings + len(blob)
        arena_end = q(0x1a8)
        if not q(0x188) or limit > arena_end:
            raise ValueError('No retired stream space for material names')
        if limit > start and start >= q(0x188):
            raise ValueError('Material names collide with t4 rows in arena')
        out[directory:limit] = records + blob
        struct.pack_into('<Q', out, ms + 112, directory)
        struct.pack_into('<I', out, ms + 32, first + len(keys))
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
