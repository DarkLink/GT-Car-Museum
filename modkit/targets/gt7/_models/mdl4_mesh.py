# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Vertex packing, mesh buffers and geometry range checks."""
from __future__ import annotations

import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4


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
