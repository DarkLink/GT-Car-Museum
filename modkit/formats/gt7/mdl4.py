#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
GT7 MDL4 (4LDM v0x25) 3D model parser & rigged glTF 2.0 (.glb) exporter.
Supports multi-stream FVF vertex decoding, subdivision control meshes (0x01000000),
.sepdat streaming geometry/textures, VM draw traversal, skeleton pivots, and PBR materials.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

from modkit.formats.gt7 import txs3 as gt7_txs3

MDL4_MAGIC = b'4LDM'
COCKPIT_SETUP_PAYLOAD = struct.pack('<HB4fB', 1, 8, 0.0, 0.0, 0.0, 1.0, 0x50)
EMPTY_LIVERY_OVERLAY_TEXTURES = frozenset({
    'ct_40d248779ed2e9af014ebab5942d36725833eb9cefb83427',  # opaque black
    'ct_d9c77ee6473dfcbfd63ec51b6384ab051bf4d708faff4a82',  # transparent black
})


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def _read_cstr(data: bytes, offset: int) -> str:
    if offset <= 0 or offset >= len(data):
        return ''
    end = data.find(b'\x00', offset)
    if end == -1:
        end = len(data)
    return data[offset:end].decode('ascii', 'ignore')


def _sign_extend_10(v: np.ndarray) -> np.ndarray:
    s = (v & 0x3FF).astype(np.int32)
    return np.where(s >= 512, s - 1024, s).astype(np.float32)


def quat_to_axes(
    q: Tuple[float, float, float, float]
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
    """Return local (X, Y, Z) unit axes in parent/car space for quaternion (qx, qy, qz, qw)."""
    qx, qy, qz, qw = q
    lx = (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qz * qw), 2.0 * (qx * qz - qy * qw))
    ly = (2.0 * (qx * qy - qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qx * qw))
    lz = (2.0 * (qx * qz + qy * qw), 2.0 * (qy * qz - qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy))
    return lx, ly, lz


@dataclass
class FvfAttr:
    name: str
    offset: int
    stride: int
    dtype: int
    count: int
    norm: int
    stream: int


@dataclass
class FvfFormat:
    attrs: List[FvfAttr]
    stride0: int
    stride1: int


@dataclass
class MaterialInfo:
    index: int
    shader_id: int
    tex_ids: List[int]
    base_color: Tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)
    metallic: float = 0.0
    roughness: float = 0.45
    is_paint: bool = False
    is_glass: bool = False
    paint_group: Optional[str] = None
    has_transparent_placeholder: bool = False
    light_channel: Optional[str] = None  # headlight | taillight | brake | blinker | reverse | dash
    base_tex_idx: Optional[int] = None
    emissive_tex_idx: Optional[int] = None
    normal_tex_idx: Optional[int] = None
    unbound_livery_overlay: bool = False
    authored_paint: bool = False


def reconstruct_normal_map(img: Image.Image) -> Tuple[Image.Image, float]:
    """Reconstruct tangent-space RGB normal map from GT7 linear RG-normal + B-roughness texture."""
    arr = np.array(img.convert('RGB'), dtype=np.float32)
    nx = (arr[:, :, 0] / 127.5) - 1.0
    ny = (arr[:, :, 1] / 127.5) - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    rgb = np.stack(
        [
            np.clip(arr[:, :, 0], 0.0, 255.0).astype(np.uint8),
            np.clip(arr[:, :, 1], 0.0, 255.0).astype(np.uint8),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8),
        ],
        axis=-1,
    )
    mean_b = float(arr[:, :, 2].mean())
    roughness = max(0.25, min(0.88, mean_b / 255.0))
    return Image.fromarray(rgb, 'RGB'), roughness


def reconstruct_masked_normal_map(img: Image.Image) -> Image.Image:
    """Reconstruct tangent-space RGB normal map inside alpha > 64 and flat neutral outside."""
    arr = np.array(img.convert('RGBA'), dtype=np.float32)
    nx = (arr[:, :, 0] / 127.5) - 1.0
    ny = (arr[:, :, 1] / 127.5) - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    nz_u8 = np.clip((nz * 0.5 + 0.5) * 255.0, 0.0, 255.0)
    mask = arr[:, :, 3] > 64.0
    rgb = np.empty((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    rgb[:, :, 0] = np.where(mask, np.clip(arr[:, :, 0], 0.0, 255.0), 128.0).astype(np.uint8)
    rgb[:, :, 1] = np.where(mask, np.clip(arr[:, :, 1], 0.0, 255.0), 128.0).astype(np.uint8)
    rgb[:, :, 2] = np.where(mask, nz_u8, 255.0).astype(np.uint8)
    return Image.fromarray(rgb, 'RGB')


@dataclass
class MatVariantTable:
    cnt: int
    n_rows: int
    rows: List[Tuple[int, ...]]


@dataclass
class DecodedMesh:
    mesh_idx: int
    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray    # (N, 3) float32
    uvs: np.ndarray        # (N, 2) float32
    indices: np.ndarray    # (M,) uint32
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]


@dataclass
class DrawCall:
    mesh_idx: int
    mat_idx: int
    bone_slot: int
    translation: Optional[Tuple[float, float, float]] = None


@dataclass
class SkeletonBone:
    index: int
    name: str
    parent: int
    pivot: Tuple[float, float, float]
    rot_min: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_max: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    draw_slot: Optional[int] = None
    kind: int = 0


@dataclass
class CarInfo5:
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    front_axle_z: Optional[float]
    rear_axle_z: Optional[float]
    tire_diameter: Optional[float]
    steer_pos: Optional[Tuple[float, float, float]]
    steer_axis: Optional[Tuple[float, float, float]]


def parse_car5_info(data: bytes) -> Optional[CarInfo5]:
    """Parse authoritative vehicle bounds, axle coordinates, tire diameter, and steering axis from GT7 CAR5 info."""
    if len(data) < 0x120 or data[:4] != b'CAR5':
        return None
    off_main = struct.unpack_from('<Q', data, 0x10)[0]
    off_bbox_n = struct.unpack_from('<Q', data, 0x28)[0]
    if off_main == 0 or off_main + 0xB0 > len(data) or off_bbox_n == 0 or off_bbox_n + 24 > len(data):
        return None

    bx0, by0, bz0, bx1, by1, bz1 = struct.unpack_from('<6f', data, off_bbox_n)
    cnt_axles = struct.unpack_from('<I', data, off_main + 0x58)[0]
    off_axles = struct.unpack_from('<Q', data, off_main + 0x60)[0]
    front_z: Optional[float] = None
    rear_z: Optional[float] = None
    if off_axles != 0 and 0 < cnt_axles <= 8 and off_axles + cnt_axles * 16 <= len(data):
        neg_zs: List[float] = []
        pos_zs: List[float] = []
        for i in range(cnt_axles):
            _ax, _ay, az = struct.unpack_from('<3f', data, off_axles + i * 16)
            if az < -0.4:
                neg_zs.append(az)
            elif az > 0.4:
                pos_zs.append(az)
        if neg_zs:
            front_z = float(min(neg_zs))
        if pos_zs:
            rear_z = float(max(pos_zs))

    tire_d = float(struct.unpack_from('<f', data, off_main + 0xA8)[0])
    if not (0.35 <= tire_d <= 1.10):
        tire_d = None

    off_steer = struct.unpack_from('<Q', data, off_main + 0x98)[0]
    steer_pos: Optional[Tuple[float, float, float]] = None
    steer_axis: Optional[Tuple[float, float, float]] = None
    if off_steer != 0 and off_steer + 24 <= len(data):
        sx, sy, sz, ax, ay, az = struct.unpack_from('<6f', data, off_steer)
        if all(np.isfinite([sx, sy, sz, ax, ay, az])):
            steer_pos = (float(sx), float(sy), float(sz))
            v = np.array([ax, ay, az], dtype=np.float64)
            nlen = float(np.linalg.norm(v))
            if nlen > 1e-4:
                v /= nlen
                if v[2] < 0.0:
                    v = -v
                steer_axis = (float(v[0]), float(v[1]), float(v[2]))

    return CarInfo5(
        bbox_min=(float(bx0), float(by0), float(bz0)),
        bbox_max=(float(bx1), float(by1), float(bz1)),
        front_axle_z=front_z,
        rear_axle_z=rear_z,
        tire_diameter=tire_d,
        steer_pos=steer_pos,
        steer_axis=steer_axis,
    )


@dataclass
class MDL4Model:
    data: bytes
    sepdat: Optional[bytes]
    models: Dict[str, int]
    model_vm_ranges: Dict[int, Tuple[int, int]]
    txs3: gt7_txs3.TXS3TextureSet
    mesh_sep: Dict[int, Tuple[int, int]]
    img_sep: Dict[int, Tuple[int, int]]
    materials: List[MaterialInfo]
    t4_tables: List[MatVariantTable]
    bones: List[SkeletonBone]
    bones_by_name: Dict[str, SkeletonBone]
    fvfs: List[FvfFormat]
    _mesh_tbl: int
    _mesh_cnt: int
    _mesh_cache: Dict[Tuple[int, bool], Optional[DecodedMesh]] = field(default_factory=dict)

    def resolve_mesh_material(
        self, mesh_idx: int, use_last_row: bool = True, variant_row: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Resolve (mat_idx, mesh_flags) via mat_set t4 variant tables."""
        if mesh_idx < 0 or mesh_idx >= self._mesh_cnt:
            return 0, 0
        base = self._mesh_tbl + mesh_idx * 0x80
        mesh_flags, slot = struct.unpack_from('<II', self.data, base)
        tbl_idx = struct.unpack_from('<H', self.data, base + 0x14)[0]
        if tbl_idx < len(self.t4_tables) and self.t4_tables[tbl_idx].rows:
            rows = self.t4_tables[tbl_idx].rows
            row_index = -1 if use_last_row else 0
            if variant_row is not None and 0 <= variant_row < len(rows):
                row_index = variant_row
            row = rows[row_index]
            if slot < len(row):
                return row[slot], mesh_flags
        return min(slot, max(0, len(self.materials) - 1)), mesh_flags

    def decode_mesh(self, mesh_idx: int, *, subdivide: bool = False) -> Optional[DecodedMesh]:
        key = (mesh_idx, subdivide)
        if key not in self._mesh_cache:
            self._mesh_cache[key] = self._decode_mesh_uncached(mesh_idx, subdivide)
        return self._mesh_cache[key]

    def _decode_mesh_uncached(self, mesh_idx: int, subdivide: bool) -> Optional[DecodedMesh]:
        if mesh_idx < 0 or mesh_idx >= self._mesh_cnt:
            return None
        base = self._mesh_tbl + mesh_idx * 0x80
        flags, _unk1, fvf_idx = struct.unpack_from('<III', self.data, base)
        u14 = struct.unpack_from('<I', self.data, base + 0x38)[0]
        _ptr0, _ptr1, ptr2, ptr3, ptr4 = struct.unpack_from('<5Q', self.data, base + 0x58)
        if ptr3 == 0 or ptr4 == 0 or fvf_idx >= len(self.fvfs):
            return None

        vtx_cnt0, vtx_cnt1, idx_cnt, _unk, vsz, isz, voff, ioff = struct.unpack_from(
            '<IIIIIIQQ', self.data, ptr3
        )
        if vtx_cnt0 == 0 or idx_cnt == 0:
            return None

        # Locate vertex and index raw buffers (embedded in MDL4 or in .sepdat)
        if voff != 0 and ioff != 0 and voff + vsz <= len(self.data) and ioff + isz <= len(self.data):
            src_v = self.data
            src_i = self.data
            v_base = voff
            i_base = ioff
        elif self.sepdat is not None and mesh_idx in self.mesh_sep:
            abs_off, ssz = self.mesh_sep[mesh_idx]
            if abs_off + ssz > len(self.sepdat):
                return None
            src_v = self.sepdat
            src_i = self.sepdat
            v_base = abs_off
            # Index buffer follows vertex buffer, aligned to 16 bytes (or at end of slice)
            cand_i = abs_off + align_up(vsz, 16)
            if cand_i + isz <= abs_off + ssz:
                i_base = cand_i
            elif vsz + isz <= ssz:
                i_base = abs_off + vsz
            else:
                i_base = abs_off + ssz - isz
        else:
            return None

        # Parse draw ranges in ptr4 to find standard triangle list (0x0) or subdiv control triangles (0x01000000)
        n_ranges = (u14 & 0xFFFF) + ((u14 >> 16) & 0xFFFF)
        if n_ranges <= 0:
            n_ranges = 1
        sel_start, sel_count = 0, 0
        patch_start, patch_count = 0, 0
        has_control_triangles = False
        for ri in range(n_ranges):
            et, estart, ecnt, _eunk = struct.unpack_from('<IIII', self.data, ptr4 + ri * 16)
            if et == 0x01000000 and not has_control_triangles:
                sel_start, sel_count = estart, ecnt
                has_control_triangles = True
                if not subdivide:
                    break
            elif subdivide and et == 0x00020000:
                patch_start, patch_count = estart, ecnt
            elif et == 0x00000000 and sel_count == 0 and not has_control_triangles:
                sel_start, sel_count = estart, ecnt

        if sel_count < 3:
            return None

        use_u32 = (isz == idx_cnt * 4) or (vtx_cnt0 > 65535 and isz >= idx_cnt * 4)
        idx_dtype = np.uint32 if use_u32 else np.uint16
        elem_sz = 4 if use_u32 else 2
        byte_start = i_base + sel_start * elem_sz
        byte_end = byte_start + sel_count * elem_sz
        if byte_end > len(src_i):
            return None

        raw_idx = np.frombuffer(src_i[byte_start:byte_end], dtype=idx_dtype).astype(np.uint32)
        if len(raw_idx) < 3:
            return None

        # Trim trailing partial triangle if any
        tri_len = (len(raw_idx) // 3) * 3
        raw_idx = raw_idx[:tri_len]
        max_idx = int(raw_idx.max())
        nv = max(vtx_cnt0, max_idx + 1)
        if max_idx >= vtx_cnt0 and vtx_cnt1 > max_idx:
            nv = vtx_cnt1

        # Determine stream1 offset from ptr2 if multi-stream
        stream1_off = 0
        if ptr2 != 0 and ptr2 + 4 <= len(self.data):
            stream1_off = struct.unpack_from('<I', self.data, ptr2)[0]

        fvf = self.fvfs[fvf_idx]
        positions = self._read_attr(fvf, ['position'], src_v, v_base, stream1_off, nv, 3)
        if positions is None or not np.isfinite(positions).all():
            return None

        normals = self._read_attr(fvf, ['normal'], src_v, v_base, stream1_off, nv, 3)
        if normals is None or not np.isfinite(normals).all():
            normals = _compute_smooth_normals(positions, raw_idx)
        else:
            lens = np.linalg.norm(normals, axis=1, keepdims=True)
            bad = lens[:, 0] < 1e-4
            if bad.any():
                fallback = _compute_smooth_normals(positions, raw_idx)
                normals = np.where(bad[:, None], fallback, normals / np.maximum(lens, 1e-6))
            else:
                normals = normals / lens

        uvs = self._read_attr(
            fvf, ['map1', 'map1map2', 'map1ao', 'map1damageData', 'map2'], src_v, v_base, stream1_off, nv, 2
        )
        if uvs is None or not np.isfinite(uvs).all():
            uvs = np.zeros((nv, 2), dtype=np.float32)

        # Keep only used vertices in range and clamp indices safely
        if max_idx >= len(positions):
            return None

        if has_control_triangles and patch_count and (patch_count // 16) * 6 == len(raw_idx) and patch_count % 16 == 0:
            patch_offset = i_base + patch_start * elem_sz
            if patch_offset + patch_count * elem_sz <= min(len(src_i), i_base + isz):
                patches = np.frombuffer(src_i, dtype=idx_dtype, count=patch_count, offset=patch_offset)
                refined = _subdivide_control_mesh(positions, uvs, raw_idx, patches.reshape(-1, 16)[:, :4])
                if refined is not None:
                    positions, normals, uvs, raw_idx = refined

        bmin = tuple(float(x) for x in positions.min(axis=0))
        bmax = tuple(float(x) for x in positions.max(axis=0))
        return DecodedMesh(
            mesh_idx=mesh_idx,
            positions=positions.astype(np.float32, copy=False),
            normals=normals.astype(np.float32, copy=False),
            uvs=uvs.astype(np.float32, copy=False),
            indices=raw_idx,
            bbox_min=bmin,
            bbox_max=bmax,
        )

    def _read_attr(
        self,
        fvf: FvfFormat,
        names: List[str],
        src: bytes,
        v_base: int,
        stream1_off: int,
        nv: int,
        want_comps: int,
    ) -> Optional[np.ndarray]:
        attr: Optional[FvfAttr] = None
        for nm in names:
            for a in fvf.attrs:
                if a.name == nm:
                    attr = a
                    break
            if attr is not None:
                break
        if attr is None or attr.stride <= 0:
            return None

        base = v_base + (stream1_off if attr.stream == 5 else 0)
        end = base + (nv - 1) * attr.stride + attr.offset + 16
        if base + (nv - 1) * attr.stride + attr.offset + 4 > len(src):
            return None

        buf = np.frombuffer(src[base : base + nv * attr.stride], dtype=np.uint8)
        if len(buf) < nv * attr.stride:
            return None
        rows = buf.reshape(nv, attr.stride)

        dt = attr.dtype
        off = attr.offset
        cnt = attr.count

        if dt == 6:  # float32
            n_read = min(cnt, want_comps)
            raw = rows[:, off : off + n_read * 4].copy().view(np.float32).reshape(nv, n_read)
            if n_read < want_comps:
                pad = np.zeros((nv, want_comps - n_read), dtype=np.float32)
                raw = np.concatenate([raw, pad], axis=1)
            return raw
        if dt == 7:  # float16
            n_read = min(cnt, want_comps)
            raw = rows[:, off : off + n_read * 2].copy().view(np.float16).reshape(nv, n_read).astype(np.float32)
            if n_read < want_comps:
                pad = np.zeros((nv, want_comps - n_read), dtype=np.float32)
                raw = np.concatenate([raw, pad], axis=1)
            return raw
        if dt == 9:  # 10_10_10_2 SNORM (packed u32)
            packed = rows[:, off : off + 4].copy().view(np.uint32).reshape(nv)
            x = _sign_extend_10(packed) / 511.0
            y = _sign_extend_10(packed >> 10) / 511.0
            z = _sign_extend_10(packed >> 20) / 511.0
            out = np.stack([x, y, z], axis=1)
            return out[:, :want_comps]
        if dt == 3:  # uint16 / int16
            n_read = min(cnt, want_comps)
            if attr.norm:
                raw = rows[:, off : off + n_read * 2].copy().view(np.uint16).reshape(nv, n_read).astype(np.float32) / 65535.0
            else:
                raw = rows[:, off : off + n_read * 2].copy().view(np.int16).reshape(nv, n_read).astype(np.float32)
            return raw[:, :want_comps]
        if dt == 1:  # uint8
            n_read = min(cnt, want_comps)
            raw = rows[:, off : off + n_read].astype(np.float32)
            if attr.norm:
                raw /= 255.0
            return raw
        if dt == 0:  # int8
            n_read = min(cnt, want_comps)
            raw = rows[:, off : off + n_read].copy().view(np.int8).astype(np.float32)
            if attr.norm:
                raw = np.maximum(raw / 127.0, -1.0)
            return raw
        return None

    def walk_model_vm(
        self, model_name: str, case_map: Optional[Dict[int, int]] = None, *,
        lod_map: Optional[Dict[int, int]] = None, require_end: bool = False,
    ) -> List[DrawCall]:
        """Follow one draw path. Distance selectors and named switches have separate indices."""
        if model_name not in self.models:
            return []
        midx = self.models[model_name]
        if midx not in self.model_vm_ranges:
            return []
        v0, v1 = self.model_vm_ranges[midx]
        vm_bytes = self.data[v0:v1]
        case_map = case_map or {}
        lod_map = lod_map or {}
        lod_count = 0

        pos = 0
        n = len(vm_bytes)
        stack: List[Tuple[str, Any]] = []
        draws: List[DrawCall] = []
        steps = 0
        while pos < n and steps < 50000:
            steps += 1
            op = vm_bytes[pos]
            pos += 1
            if op in (0x46, 0x00, 0x01, 0x02):
                continue
            if op == 0x47:
                return draws
            if op == 0x0F:
                if stack:
                    stack.pop()
            elif op in (0x3E, 0x35):
                if pos + 2 > n:
                    break
                val = struct.unpack_from('<H', vm_bytes, pos)[0]
                pos += 2
                if op == 0x3E:
                    stack.append(('bone', val))
            elif op == 0x0E:
                if pos + 13 > n:
                    break
                _fl, tx, ty, tz = struct.unpack_from('<B3f', vm_bytes, pos)
                pos += 13
                stack.append(('pos', (float(tx), float(ty), float(tz))))
            elif op == 0x25:
                # Draw-state pair enclosing biased surfaces, including windshields and decals.
                if pos + 8 > n:
                    break
                pos += 8
            elif op == 0x03:
                if pos + 1 > n:
                    break
                m_idx = vm_bytes[pos]
                pos += 1
                cur_bone = next((v for k, v in reversed(stack) if k == 'bone'), -1)
                pos_entries = [v for k, v in stack if k == 'pos']
                cur_trans = (
                    (sum(p[0] for p in pos_entries), sum(p[1] for p in pos_entries), sum(p[2] for p in pos_entries))
                    if pos_entries
                    else None
                )
                draws.append(DrawCall(m_idx, min(m_idx, max(0, len(self.materials) - 1)), cur_bone, cur_trans))
            elif op == 0x3B:
                if pos + 4 > n:
                    break
                m_idx, mat_idx = struct.unpack_from('<HH', vm_bytes, pos)
                pos += 4
                cur_bone = next((v for k, v in reversed(stack) if k == 'bone'), -1)
                pos_entries = [v for k, v in stack if k == 'pos']
                cur_trans = (
                    (sum(p[0] for p in pos_entries), sum(p[1] for p in pos_entries), sum(p[2] for p in pos_entries))
                    if pos_entries
                    else None
                )
                draws.append(DrawCall(m_idx, mat_idx, cur_bone, cur_trans))
            elif op == 0x09 or (op == 0x5D and lod_count):
                if pos + 1 > n:
                    break
                rel = vm_bytes[pos]
                pos += 1 + rel
            elif op == 0x0A:
                if pos + 2 > n:
                    break
                rel = struct.unpack_from('<H', vm_bytes, pos)[0]
                pos += 2 + rel
            elif op == 0x55 and ((pos == 2 and model_name == 'GTBE_BODY')
                                 or (pos == 1 and '_wheel_shadow_' in model_name)):
                # Race body and wheel shadow distance groups. The flags precede a float4 and
                # a distance byte, with an extra pair of bytes for flag 0x0a.
                if pos + 2 > n:
                    break
                lod_count, = struct.unpack_from('<H', vm_bytes, pos)
                pos += 2
                for _ in range(lod_count):
                    if pos >= n:
                        break
                    fl = vm_bytes[pos]
                    step = 17 + (fl & 1) + (fl & 2) + (fl >> 3)
                    if (fl >> 3) == 0 or pos + step > n:
                        break
                    pos += step
                else:
                    continue
                break
            elif op == 0x36 or (op == 0x56 and lod_count):
                if pos + 3 > n:
                    break
                var = struct.unpack_from('<H', vm_bytes, pos)[0]
                cnt = vm_bytes[pos + 2]
                tbl = pos + 3
                if tbl + cnt * 2 > n:
                    break
                offs = struct.unpack_from(f'<{cnt}H', vm_bytes, tbl)
                if op == 0x56 and var >= lod_count:
                    break
                ci = (lod_map if op == 0x56 else case_map).get(var, 0)
                if 0 <= ci < cnt:
                    pos = tbl + ci * 2 + 2 + offs[ci]
                else:
                    pos = tbl + cnt * 2
            elif op == 0x4E:
                pos += 34
            elif (
                op == 0x55 and pos <= 2 and model_name in ('GTBE_INTERIOR', 'GTBE_INTERIOR_SHARE')
                and vm_bytes.startswith(COCKPIT_SETUP_PAYLOAD, pos)
            ):
                # This exact setup precedes the 787B cockpit's normal draw stream.
                pos += len(COCKPIT_SETUP_PAYLOAD)
            else:
                break
        if require_end:
            raise ValueError(f'Incomplete {model_name} draw program at byte {pos}')
        return draws


def _compute_smooth_normals(pos: np.ndarray, idx: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    tris = idx.reshape(-1, 3)
    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vnorm = np.zeros_like(pos, dtype=np.float32)
    np.add.at(vnorm, tris[:, 0], fn)
    np.add.at(vnorm, tris[:, 1], fn)
    np.add.at(vnorm, tris[:, 2], fn)
    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
    return np.where(lens > epsilon, vnorm / np.maximum(lens, epsilon), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))


def _subdivide_control_mesh(
    positions: np.ndarray, uvs: np.ndarray, indices: np.ndarray, quads: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Refine the quad cage only when it reconstructs the oriented control triangles."""
    triangulation = np.array([0, 1, 2, 2, 3, 0])

    def ordered_triangles(corners: np.ndarray) -> np.ndarray:
        tris = corners.reshape(-1, 3)
        oriented = np.take_along_axis(tris, (tris.argmin(axis=1)[:, None] + np.arange(3)) % 3, axis=1)
        return oriented[np.lexsort(oriented.T[::-1])]

    if not np.array_equal(ordered_triangles(quads[:, triangulation]), ordered_triangles(indices)):
        return None

    # Weld matching positions for a continuous surface across texture seams.
    # Carry each face's own UV corners through both refinement steps.
    points, merged = np.unique(positions[quads.ravel()], axis=0, return_inverse=True)
    face_uv = uvs[quads]
    faces = merged.reshape(-1, 4)
    for _ in range(2):
        refined = _refine_quad_cage(points, faces, face_uv)
        if refined is None:
            return None
        points, faces, face_uv = refined

    tri_points = faces[:, triangulation].ravel()
    normals = _compute_smooth_normals(points, tri_points, epsilon=1e-12)
    # Rejoin identical (point, UV) pairs for indexed glTF without crossing UV seams.
    corners = np.column_stack((faces.ravel(), face_uv.reshape(-1, 2)))
    vertices, remap = np.unique(corners, axis=0, return_inverse=True)
    point_ids = vertices[:, 0].astype(np.intp)
    triangles = remap.reshape(-1, 4)[:, triangulation].ravel().astype(np.uint32)
    return points[point_ids], normals[point_ids], vertices[:, 1:].astype(np.float32), triangles


def _refine_quad_cage(
    points: np.ndarray, faces: np.ndarray, face_uv: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """One Catmull–Clark step with open boundaries and face-varying UVs."""
    next_corner = np.roll(faces, -1, axis=1)
    edge_pairs = np.stack((faces, next_corner), axis=-1).reshape(-1, 2)
    edges, edge_ids, edge_counts = np.unique(
        np.sort(edge_pairs, axis=1), axis=0, return_inverse=True, return_counts=True,
    )
    if (np.diff(np.sort(faces, axis=1), axis=1) == 0).any() or (edge_counts > 2).any():
        return None

    face_points = points[faces].mean(axis=1)
    edge_midpoints = points[edges].mean(axis=1)
    edge_points = 2 * edge_midpoints
    np.add.at(edge_points, edge_ids, np.repeat(face_points, 4, axis=0))
    boundary_edges = edge_counts == 1
    edge_points[~boundary_edges] *= 0.25
    edge_points[boundary_edges] = edge_midpoints[boundary_edges]

    edge_sums = np.zeros_like(points)
    np.add.at(edge_sums, edges.ravel(), np.repeat(edge_midpoints, 2, axis=0))
    valence = np.bincount(edges.ravel(), minlength=len(points))[:, None]
    face_sums = np.zeros_like(points)
    np.add.at(face_sums, faces.ravel(), np.repeat(face_points, 4, axis=0))
    moved = ((face_sums + 2 * edge_sums) / valence + (valence - 3) * points) / valence
    border = edges[boundary_edges]
    border_counts = np.bincount(border.ravel(), minlength=len(points))
    border_sums = np.zeros_like(points)
    np.add.at(border_sums, border.ravel(), points[border[:, ::-1]].reshape(-1, 3))
    moved[border_counts > 0] = points[border_counts > 0]
    smooth_border = border_counts == 2
    moved[smooth_border] = (6 * points[smooth_border] + border_sums[smooth_border]) / 8

    out_points = np.concatenate((moved, edge_points, face_points)).astype(np.float32, copy=False)
    face_edges = edge_ids.reshape(-1, 4) + len(points)
    face_ids = np.broadcast_to((np.arange(len(faces)) + len(points) + len(edges))[:, None], faces.shape)
    out_faces = np.stack((faces, face_edges, face_ids, np.roll(face_edges, 1, axis=1)), axis=-1).reshape(-1, 4)
    uv_edges = (face_uv + np.roll(face_uv, -1, axis=1)) * 0.5
    uv_centers = np.broadcast_to(face_uv.mean(axis=1, keepdims=True), face_uv.shape)
    out_uv = np.stack((face_uv, uv_edges, uv_centers, np.roll(uv_edges, 1, axis=1)), axis=2).reshape(-1, 4, 2)
    return out_points, out_faces, out_uv


def _authored_paint_color(data: bytes, uniform_offset: int) -> Optional[Tuple[float, float, float, float]]:
    # The stock solid paints place linear RGB after the neutral reflection tint.
    # The longer layout has five additional scalars before these two triples.
    for offset in (uniform_offset + 8, uniform_offset + 28):
        if offset + 24 > len(data):
            continue
        tint_r, tint_g, tint_b, r, g, b = struct.unpack_from('<6f', data, offset)
        if all(abs(t - 0.0137) < 1e-4 for t in (tint_r, tint_g, tint_b)) and all(0 <= c <= 1 for c in (r, g, b)):
            return (r, g, b, 1.0)
    return None


def parse_mdl4(
    data: bytes, sepdat: Optional[bytes] = None, is_interior: bool = False, factory_materials: bool = False,
) -> MDL4Model:
    if data[:4] != MDL4_MAGIC:
        raise ValueError(f'Not an MDL4 file (magic={data[:4]!r})')

    model_cnt = struct.unpack_from('<I', data, 0x2C)[0]
    mesh_cnt = struct.unpack_from('<I', data, 0x34)[0]
    fvf_cnt = struct.unpack_from('<I', data, 0x3C)[0]

    str_tbl = struct.unpack_from('<Q', data, 0x0C8)[0]
    model_tbl = struct.unpack_from('<Q', data, 0x0D8)[0]
    model_name_tbl = struct.unpack_from('<Q', data, 0x0E0)[0]
    mesh_tbl = struct.unpack_from('<Q', data, 0x0E8)[0]
    fvf_tbl = struct.unpack_from('<Q', data, 0x0F8)[0]
    mat_set_off = struct.unpack_from('<Q', data, 0x100)[0]
    txs_off = struct.unpack_from('<Q', data, 0x108)[0]
    skel_off = struct.unpack_from('<Q', data, 0x120)[0]
    p128_off = struct.unpack_from('<Q', data, 0x128)[0]
    p150_off = struct.unpack_from('<Q', data, 0x150)[0] if len(data) >= 0x158 else 0

    models: Dict[str, int] = {}
    for i in range(model_cnt):
        noff, midx = struct.unpack_from('<II', data, model_name_tbl + i * 8)
        nm = _read_cstr(data, str_tbl + noff)
        if nm:
            models[nm] = midx

    # Collect VM ranges per model_idx (sorted by vm_ptr)
    vm_starts: List[Tuple[int, int]] = []
    for midx in range(model_cnt):
        vm_p, bb_p = struct.unpack_from('<QQ', data, model_tbl + midx * 0x58 + 0x40)
        if vm_p != 0:
            vm_starts.append((vm_p, midx))
    vm_starts.sort()
    model_vm_ranges: Dict[int, Tuple[int, int]] = {}
    for idx_v, (vstart, midx) in enumerate(vm_starts):
        _vm_p, bb_p = struct.unpack_from('<QQ', data, model_tbl + midx * 0x58 + 0x40)
        next_vm = vm_starts[idx_v + 1][0] if idx_v + 1 < len(vm_starts) else len(data)
        vend = bb_p if (bb_p != 0 and bb_p > vstart and bb_p <= next_vm) else next_vm
        model_vm_ranges[midx] = (vstart, vend)

    # TXS3 + sepdat manifest
    txs3 = gt7_txs3.TXS3TextureSet(data, txs_off)
    mesh_sep, img_sep = gt7_txs3.parse_sepdat_map(data)

    # FVF table
    fvfs: List[FvfFormat] = []
    for fi in range(fvf_cnt):
        attr_ptr, cnt0, _cnt1, stride0, stride1 = struct.unpack_from('<QHHHH', data, fvf_tbl + fi * 0x18)
        attrs: List[FvfAttr] = []
        for ai in range(cnt0):
            noff, voff, vstr, dt, dc, nm_flag, strm = struct.unpack_from('<IIIBBBB', data, attr_ptr + ai * 16)
            attrs.append(FvfAttr(_read_cstr(data, str_tbl + noff), voff, vstr, dt, dc, nm_flag, strm))
        fvfs.append(FvfFormat(attrs, stride0, stride1))

    # Skeleton
    bones: List[SkeletonBone] = []
    bones_by_name: Dict[str, SkeletonBone] = {}
    if skel_off != 0 and skel_off + 0x28 <= len(data):
        bc, nc = struct.unpack_from('<II', data, skel_off + 8)
        p_bones = struct.unpack_from('<Q', data, skel_off + 0x10)[0]
        if 0 < bc <= 512 and p_bones != 0 and p_bones + bc * 0x80 <= len(data):
            name_map: Dict[int, str] = {}
            if p128_off != 0 and nc <= 512 and p128_off >= nc * 8:
                name_arr = p128_off - nc * 8
                for i in range(nc):
                    no, bi = struct.unpack_from('<II', data, name_arr + i * 8)
                    name_map[bi] = _read_cstr(data, str_tbl + no)
            for bi in range(bc):
                bone_off = p_bones + bi * 0x80
                kind = struct.unpack_from('<I', data, bone_off)[0]
                par, _ = struct.unpack_from('<hh', data, bone_off + 4)
                draw_slot = struct.unpack_from('<h', data, bone_off + 0x0A)[0]
                slot_copy = struct.unpack_from('<h', data, bone_off + 0x6A)[0]
                rot_min = struct.unpack_from('<3f', data, bone_off + 0x28)
                rot_max = struct.unpack_from('<3f', data, bone_off + 0x34)
                quat = struct.unpack_from('<4f', data, bone_off + 0x40)
                piv = struct.unpack_from('<3f', data, bone_off + 0x50)
                bname = name_map.get(bi, f'bone_{bi}')
                sb = SkeletonBone(
                    bi, bname, par, piv, rot_min=rot_min, rot_max=rot_max, quat=quat,
                    draw_slot=draw_slot if draw_slot >= 0 and draw_slot == slot_copy else None,
                    kind=kind,
                )
                bones.append(sb)
                if bi in name_map:
                    bones_by_name[bname] = sb

    # Material parameter bindings from 0x150 (paint & lights & dashboard key2)
    paint_group_by_mat: Dict[int, str] = {}
    light_mats: Set[int] = set()
    tail_mats: Set[int] = set()
    pos_light_mats: Set[int] = set()
    dash_key_mats: Set[int] = set()
    bulb_mats: Set[int] = set()
    blinker_mats: Set[int] = set()
    safety_mats: Set[int] = set()
    if p150_off != 0 and p150_off + 0x10 <= len(data):
        cnt150 = struct.unpack_from('<H', data, p150_off)[0]
        arr150 = struct.unpack_from('<Q', data, p150_off + 8)[0]
        if arr150 != 0:
            for i in range(cnt150):
                sp, code, _u1, tptr, _u2 = struct.unpack_from('<QIIQQ', data, arr150 + i * 0x20)
                nm = _read_cstr(data, sp)
                tcnt = code >> 16
                if tptr == 0 or tcnt == 0:
                    continue
                if nm.startswith('paintBaseColor'):
                    suffix = nm[len('paintBaseColor_'):] if nm.startswith('paintBaseColor_') else nm
                    for j in range(tcnt):
                        mi = struct.unpack_from('<H', data, tptr + j * 16)[0]
                        paint_group_by_mat[mi] = suffix
                elif nm == 'basicTail':
                    for j in range(tcnt):
                        mi = struct.unpack_from('<H', data, tptr + j * 16)[0]
                        tail_mats.add(mi)
                elif nm in ('basicLight2', 'position'):
                    for j in range(tcnt):
                        mi = struct.unpack_from('<H', data, tptr + j * 16)[0]
                        pos_light_mats.add(mi)
                elif nm == 'key2':
                    for j in range(tcnt):
                        mi = struct.unpack_from('<H', data, tptr + j * 16)[0]
                        dash_key_mats.add(mi)
                elif nm == 'bulbColorR':
                    for j in range(tcnt):
                        mi = struct.unpack_from('<H', data, tptr + j * 16)[0]
                        bulb_mats.add(mi)
                elif nm in ('leftBlinker', 'rightBlinker', 'steadylight'):
                    targets = safety_mats if nm == 'steadylight' else blinker_mats
                    targets.update(struct.unpack_from('<H', data, tptr + j * 16)[0] for j in range(tcnt))
                elif 'basicLight' in nm:
                    for j in range(tcnt):
                        mi = struct.unpack_from('<H', data, tptr + j * 16)[0]
                        light_mats.add(mi)

    # Materials & variant lookup tables (t4)
    materials: List[MaterialInfo] = []
    t4_tables: List[MatVariantTable] = []
    if mat_set_off != 0:
        m_cnt = struct.unpack_from('<I', data, mat_set_off + 0x0C)[0]
        c4 = struct.unpack_from('<I', data, mat_set_off + 0x18)[0]
        p_mats = struct.unpack_from('<Q', data, mat_set_off + 0x48)[0]
        p_t4 = struct.unpack_from('<Q', data, mat_set_off + 0x60)[0]

        if p_t4 != 0 and c4 > 0:
            for ti in range(c4):
                _nm_off, cnt, n_rows, _u3, ptr = struct.unpack_from('<IIIIQ', data, p_t4 + ti * 24)
                rows: List[Tuple[int, ...]] = []
                if ptr != 0 and cnt > 0 and n_rows > 0 and ptr + cnt * n_rows * 4 <= len(data):
                    for r in range(n_rows):
                        rows.append(struct.unpack_from(f'<{cnt}I', data, ptr + r * cnt * 4))
                t4_tables.append(MatVariantTable(cnt=cnt, n_rows=n_rows, rows=rows))

        for i in range(m_cnt):
            dws = struct.unpack_from('<12I', data, p_mats + i * 0x30)
            sh_id = dws[3] & 0xFFFF
            tc = (dws[3] >> 16) & 0xFF
            tptr = dws[4]
            uptr = dws[6]
            tids = list(struct.unpack_from(f'<{tc}I', data, tptr)) if tptr and tc else []

            paint_grp = paint_group_by_mat.get(i)
            is_paint = paint_grp in ('body', 'bonnet', 'mirror', 'wing', 'aero')

            # Pick only true sRGB albedo textures (>=4x4, skip LUTs & livery decals); dual same-size sRGB pairs encode [emissive_night, base_day]
            base_tex: Optional[int] = None
            emissive_tex: Optional[int] = None
            normal_tex: Optional[int] = None
            normal_roughness: Optional[float] = None
            has_transparent_placeholder = False
            if not is_paint:
                srgb_tids: List[int] = []
                for tid in tids:
                    if 0 <= tid < len(txs3.descs):
                        td = txs3.descs[tid]
                        low_nm = td.name.lower()
                        if 'lut_' in low_nm or 'liverydecal' in low_nm:
                            continue
                        if td.is_srgb:
                            if td.width >= 4 and td.height >= 4:
                                srgb_tids.append(tid)
                            elif td.width <= 2 and td.height <= 2:
                                p_img = txs3.decode_texture(tid, sepdat, img_sep)
                                if p_img is not None and p_img.mode == 'RGBA' and p_img.getextrema()[3][1] == 0:
                                    has_transparent_placeholder = True
                        elif td.width >= 32 and normal_tex is None:
                            n_img = txs3.decode_texture(tid, sepdat, img_sep)
                            if n_img is not None:
                                na = np.array(n_img.convert('RGB'), dtype=np.float32)
                                mr, mg = float(na[:, :, 0].mean()), float(na[:, :, 1].mean())
                                sr, sg = float(na[:, :, 0].std()), float(na[:, :, 1].std())
                                if abs(mr - 128.0) < 20.0 and abs(mg - 128.0) < 20.0 and sr > 2.5 and sg > 2.5:
                                    normal_tex = tid
                                    # Only interior normal maps encode smoothness in B; exterior lens/grille normal maps often have B=0
                                    if is_interior:
                                        normal_roughness = max(0.62, min(0.86, 1.0 - float(na[:, :, 2].mean()) / 255.0))
                if (
                    len(srgb_tids) >= 2
                    and txs3.descs[srgb_tids[0]].width == txs3.descs[srgb_tids[1]].width
                    and txs3.descs[srgb_tids[0]].height == txs3.descs[srgb_tids[1]].height
                ):
                    emissive_tex = srgb_tids[0]
                    base_tex = srgb_tids[1]
                elif len(srgb_tids) >= 1:
                    base_tex = srgb_tids[0]

            # Uniform parameters sit after the tc * 32-byte texture descriptors.
            rgba = (0.042, 0.042, 0.046, 1.0) if is_interior else (0.12, 0.12, 0.13, 1.0)
            metallic = 0.05 if is_interior else 0.10
            roughness = 0.70 if (is_interior and base_tex is None) else (0.55 if base_tex is None else 0.45)
            authored_color = None
            if factory_materials and uptr and dws[2] >> 16 == 0x0102 and base_tex is None:
                authored_color = _authored_paint_color(data, uptr + tc * 32)
            if authored_color is not None:
                rgba, metallic, roughness = authored_color, 0.03, 0.26
            elif is_paint:
                rgba = (0.435, 0.45, 0.47, 1.0)
                metallic = 0.72
                roughness = 0.16
            elif uptr != 0:
                u_off = uptr + tc * 32
                if u_off + 20 <= len(data):
                    r, g, b, w, f4 = struct.unpack_from('<5f', data, u_off)
                    if (
                        not is_interior and sh_id in (0, 3) and tids[:3] == [0xFFFFFFFF] * 3
                        and r == 0.0 and 0.1 <= g <= 1.0 and 0.005 <= b <= 0.25
                        and abs(b - w) < 1e-4 and abs(b - f4) < 1e-4
                    ):
                        # This untextured trim layout starts with controls, then linear RGB.
                        rgba = (b, w, f4, 1.0)
                        metallic = 0.08
                        roughness = g
                    elif (
                        not is_interior and sh_id == 0 and base_tex is None
                        and tids[:3] == [0xFFFFFFFF] * 3 and r == g == b == w == f4 == 0.0
                        and u_off + 52 <= len(data)
                    ):
                        # Fixed silver coating on the second aerofoil and other untextured panels.
                        tr, tg, tb, reflect, scale, _coating, _flag, finish = struct.unpack_from('<8f', data, u_off + 20)
                        if reflect == scale == 1.0 and all(0.05 <= c <= 1 for c in (tr, tg, tb, finish)):
                            rgba, metallic, roughness = (tr, tg, tb, 1.0), 0.76, finish
                    elif (
                        not is_interior and sh_id == 2 and base_tex is None and all(t == 0xFFFFFFFF for t in tids[:2])
                        and r == g == 1.0 and (abs(b - 0.1) < 1e-5 or b == 0.5) and u_off + 44 <= len(data)
                    ):
                        # This trim shader starts with mapping controls followed by the RGB and finish.
                        tint_offset = 24 if b == 0.5 else 20
                        tr, tg, tb, reflection, finish = struct.unpack_from('<5f', data, u_off + tint_offset)
                        if all(0.0 <= c <= 1.0 for c in (tr, tg, tb, reflection)):
                            rgba = (tr, tg, tb, 1.0)
                            metallic = 0.88 if reflection > 0.85 else 0.08
                            roughness = finish if 0.05 <= finish <= 0.90 else 0.65
                    elif (
                        not is_interior and dws[2] >> 16 == 0x0101 and r == g == 0.0
                        and u_off + 32 <= len(data) and all(0.001 <= c <= 0.03 for c in (b, w, f4))
                        and all(abs(c - t) < 1e-4 for c, t in zip((b, w, f4), struct.unpack_from('<3f', data, u_off + 20)))
                    ):
                        # The fixed black trim variant stores the same tint in both colour triples.
                        rgba, metallic, roughness = (b, w, f4, 1.0), 0.08, 0.66
                    elif all(0.0 <= x <= 1.2 for x in (r, g, b)) and (r + g + b) > 0.001:
                        is_uv_scale = (r >= 0.95 and g >= 0.95 and b <= 0.05)
                        is_shader_param = (
                            max(r, g, b) >= 0.45
                            and min(r, g, b) <= 0.02
                            and (g >= 0.90 or (r <= 0.02 and b >= 0.40))
                        )
                        if is_interior and r == 1.0 and g == 1.0 and b < 0.08:
                            rgba = (0.038, 0.038, 0.042, 1.0)
                            metallic = 0.05
                            roughness = max(0.55, min(0.82, w)) if (0.05 <= w <= 0.95) else 0.68
                        elif not is_uv_scale and not is_shader_param:
                            rgba = (min(1.0, r), min(1.0, g), min(1.0, b), 1.0)
                            if 0.85 <= w <= 1.15:
                                metallic = 0.85
                                roughness = max(0.12, min(0.65, f4)) if (0.05 <= f4 <= 0.95) else 0.25
                            else:
                                metallic = 0.08
                                roughness = max(0.15, min(0.85, w)) if (0.05 <= w <= 0.95) else 0.42
                    elif is_interior and base_tex is None and u_off + 48 <= len(data):
                        r2, g2, b2, _w2 = struct.unpack_from('<4f', data, u_off + 32)
                        if (
                            all(0.0 <= x <= 1.2 for x in (r2, g2, b2))
                            and (r2 + g2 + b2) > 0.05
                            and not (r2 >= 0.95 and g2 >= 0.95 and b2 <= 0.05)
                        ):
                            rgba = (min(1.0, r2), min(1.0, g2), min(1.0, b2), 1.0)
                            metallic = 0.05
                            roughness = 0.38
            if normal_roughness is not None:
                roughness = normal_roughness

            light_ch: Optional[str] = None
            if is_interior:
                if i in dash_key_mats:
                    light_ch = 'dash'
            else:
                if i in safety_mats:
                    light_ch = 'safety_bar'
                elif i in blinker_mats:
                    light_ch = 'blinker'
                elif i in tail_mats:
                    light_ch = 'taillight'
                elif i in light_mats or i in bulb_mats:
                    r, g, b_, _ = rgba
                    if r > 0.5 and g < 0.25 and b_ < 0.25:
                        light_ch = 'taillight'
                    elif r > 0.5 and g > 0.25 and b_ < 0.25:
                        light_ch = 'blinker'
                    else:
                        light_ch = 'headlight'

            # These shared 1x1 textures stand in for runtime livery inputs.
            # A stock export has no overlay to draw when those inputs are unbound.
            unbound_livery_overlay = (
                dws[2] >> 24 == 1 and not is_paint and light_ch is None
                and base_tex is None and normal_tex is None
                and any(
                    tid < len(txs3.descs) and txs3.descs[tid].name in EMPTY_LIVERY_OVERLAY_TEXTURES
                    for tid in tids
                )
            )
            materials.append(
                MaterialInfo(
                    index=i,
                    shader_id=sh_id,
                    tex_ids=tids,
                    base_color=rgba,
                    metallic=metallic,
                    roughness=roughness,
                    is_paint=is_paint,
                    is_glass=False,
                    paint_group=paint_grp,
                    has_transparent_placeholder=has_transparent_placeholder,
                    light_channel=light_ch,
                    base_tex_idx=base_tex,
                    emissive_tex_idx=emissive_tex,
                    normal_tex_idx=normal_tex,
                    unbound_livery_overlay=unbound_livery_overlay,
                    authored_paint=authored_color is not None,
                )
            )

    return MDL4Model(
        data=data,
        sepdat=sepdat,
        models=models,
        model_vm_ranges=model_vm_ranges,
        txs3=txs3,
        mesh_sep=mesh_sep,
        img_sep=img_sep,
        materials=materials,
        t4_tables=t4_tables,
        bones=bones,
        bones_by_name=bones_by_name,
        fvfs=fvfs,
        _mesh_tbl=mesh_tbl,
        _mesh_cnt=mesh_cnt,
    )


def mirror_mesh_x(mesh: DecodedMesh) -> DecodedMesh:
    """Mirror a mesh across X=0 while preserving outward triangle winding."""
    pos = mesh.positions.copy()
    pos[:, 0] = -pos[:, 0]
    norm = mesh.normals.copy()
    norm[:, 0] = -norm[:, 0]
    idx = mesh.indices.copy().reshape(-1, 3)
    idx = idx[:, [0, 2, 1]].reshape(-1)
    return DecodedMesh(
        mesh_idx=mesh.mesh_idx,
        positions=pos,
        normals=norm,
        uvs=mesh.uvs,
        indices=idx,
        bbox_min=(-mesh.bbox_max[0], mesh.bbox_min[1], mesh.bbox_min[2]),
        bbox_max=(-mesh.bbox_min[0], mesh.bbox_max[1], mesh.bbox_max[2]),
    )


def offset_mesh(mesh: DecodedMesh, dx: float, dy: float, dz: float) -> DecodedMesh:
    pos = mesh.positions.copy()
    pos[:, 0] += dx
    pos[:, 1] += dy
    pos[:, 2] += dz
    return DecodedMesh(
        mesh_idx=mesh.mesh_idx,
        positions=pos,
        normals=mesh.normals,
        uvs=mesh.uvs,
        indices=mesh.indices,
        bbox_min=(mesh.bbox_min[0] + dx, mesh.bbox_min[1] + dy, mesh.bbox_min[2] + dz),
        bbox_max=(mesh.bbox_max[0] + dx, mesh.bbox_max[1] + dy, mesh.bbox_max[2] + dz),
    )


def offset_mesh_along_normals(mesh: DecodedMesh, distance: float) -> DecodedMesh:
    positions = mesh.positions + mesh.normals * distance
    return replace(
        mesh, positions=positions,
        bbox_min=tuple(float(x) for x in positions.min(axis=0)),
        bbox_max=tuple(float(x) for x in positions.max(axis=0)),
    )


def _extract_submesh(mesh: DecodedMesh, tris: np.ndarray, tri_mask: np.ndarray) -> Optional[DecodedMesh]:
    if not tri_mask.any():
        return None
    sub_tris = tris[tri_mask]
    uniq_verts, inv = np.unique(sub_tris.reshape(-1), return_inverse=True)
    sub_pos = mesh.positions[uniq_verts].astype(np.float32, copy=True)
    sub_norm = mesh.normals[uniq_verts].astype(np.float32, copy=True)
    sub_uv = mesh.uvs[uniq_verts].astype(np.float32, copy=True)
    sub_idx = inv.astype(np.uint32)
    return DecodedMesh(
        mesh_idx=mesh.mesh_idx,
        positions=sub_pos,
        normals=sub_norm,
        uvs=sub_uv,
        indices=sub_idx,
        bbox_min=tuple(float(x) for x in sub_pos.min(axis=0)),
        bbox_max=tuple(float(x) for x in sub_pos.max(axis=0)),
    )


def split_mesh_by_x(mesh: DecodedMesh) -> Tuple[Optional[DecodedMesh], Optional[DecodedMesh]]:
    """Split a symmetric mesh along X=0 into compacted (left_neg_x, right_pos_x) meshes."""
    tris = mesh.indices.reshape(-1, 3)
    cx = mesh.positions[tris, 0].mean(axis=1)
    return _extract_submesh(mesh, tris, cx < 0.0), _extract_submesh(mesh, tris, cx >= 0.0)


def split_mesh_by_region(
    mesh: DecodedMesh, pred_fn: Any
) -> Tuple[Optional[DecodedMesh], Optional[DecodedMesh], Optional[DecodedMesh]]:
    """Partition triangles matching pred_fn(cx, cy, cz) into (left_matched, right_matched, remaining)."""
    tris = mesh.indices.reshape(-1, 3)
    c = mesh.positions[tris].mean(axis=1)
    hit = np.asarray(pred_fn(c[:, 0], c[:, 1], c[:, 2]), dtype=bool)
    return (
        _extract_submesh(mesh, tris, hit & (c[:, 0] < 0.0)),
        _extract_submesh(mesh, tris, hit & (c[:, 0] >= 0.0)),
        _extract_submesh(mesh, tris, ~hit),
    )


def split_mesh_connected_components(mesh: DecodedMesh) -> List[DecodedMesh]:
    """Partition mesh triangles into vertex-connected components, sorted largest-first."""
    n_verts = len(mesh.positions)
    tris = mesh.indices.reshape(-1, 3)
    if n_verts == 0 or len(tris) == 0:
        return []
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        if rb != ra:
            parent[rb] = ra
        if rc != ra:
            parent[rc] = ra

    tri_roots = np.array([find(int(v)) for v in tris[:, 0]], dtype=np.int32)
    comps: List[DecodedMesh] = []
    for root_id in np.unique(tri_roots):
        sub = _extract_submesh(mesh, tris, tri_roots == root_id)
        if sub is not None:
            comps.append(sub)
    comps.sort(key=lambda m: len(m.positions), reverse=True)
    return comps


@dataclass(frozen=True)
class PaintFinish:
    color: Tuple[float, float, float, float]
    metallic: float
    roughness: float
    clearcoat: float


class GlbBuilder:
    """Minimal, standard-compliant glTF 2.0 binary (.glb) builder."""

    def __init__(self, paint: Optional[PaintFinish] = None) -> None:
        self.paint = paint
        self.bin_buf = bytearray()
        self.buffer_views: List[Dict[str, Any]] = []
        self.accessors: List[Dict[str, Any]] = []
        self.images: List[Dict[str, Any]] = []
        self.textures: List[Dict[str, Any]] = []
        self.samplers: List[Dict[str, Any]] = [
            {
                'magFilter': 9729,
                'minFilter': 9987,
                'wrapS': 10497,
                'wrapT': 10497,
            }
        ]
        self.materials: List[Dict[str, Any]] = []
        self.meshes: List[Dict[str, Any]] = []
        self.nodes: List[Dict[str, Any]] = []
        self.root_nodes: List[int] = []
        self.animations: List[Dict[str, Any]] = []
        self.extensions_used: Set[str] = set()
        self._tex_cache: Dict[Tuple[Any, ...], int] = {}
        self._mat_cache: Dict[Tuple[Any, ...], int] = {}
        self.total_triangles = 0

    def _append_bytes(self, raw: bytes, target: Optional[int] = None) -> int:
        while len(self.bin_buf) % 4 != 0:
            self.bin_buf.append(0)
        offset = len(self.bin_buf)
        self.bin_buf.extend(raw)
        bv: Dict[str, Any] = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(raw)}
        if target is not None:
            bv['target'] = target
        bv_idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return bv_idx

    def add_image_pil(
        self,
        cache_key: Tuple[Any, ...],
        img: Image.Image,
        max_dim: int = 1024,
        keep_alpha: bool = False,
        lossless: bool = False,
        clamp_edges: bool = False,
    ) -> int:
        eff_key = cache_key + (max_dim, keep_alpha, lossless, clamp_edges)
        if eff_key in self._tex_cache:
            return self._tex_cache[eff_key]

        if max(img.width, img.height) > max_dim:
            scale = max_dim / max(img.width, img.height)
            img = img.resize(
                (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                Image.Resampling.LANCZOS,
            )

        has_alpha = False
        if keep_alpha and img.mode == 'RGBA':
            extrema = img.getextrema()
            has_alpha = extrema[3][0] < 250

        bio = io.BytesIO()
        if has_alpha:
            img.save(bio, format='PNG', optimize=True)
            mime = 'image/png'
        elif lossless or max(img.width, img.height) <= 64:
            img.convert('RGB').save(bio, format='PNG', optimize=True)
            mime = 'image/png'
        else:
            img.convert('RGB').save(bio, format='JPEG', quality=90, optimize=True)
            mime = 'image/jpeg'

        bv_idx = self._append_bytes(bio.getvalue())
        img_idx = len(self.images)
        self.images.append({'bufferView': bv_idx, 'mimeType': mime})
        sampler = 1 if clamp_edges else 0
        if sampler == len(self.samplers):
            self.samplers.append(dict(self.samplers[0], wrapS=33071, wrapT=33071))  # CLAMP_TO_EDGE
        tex_idx = len(self.textures)
        self.textures.append({'sampler': sampler, 'source': img_idx})
        self._tex_cache[eff_key] = tex_idx
        return tex_idx

    def get_or_create_material(
        self,
        part_tag: str,
        mat_info: MaterialInfo,
        mdl: MDL4Model,
        light_override: Optional[str] = None,
        allow_alpha: bool = False,
        is_glass_override: Optional[bool] = None,
        glass_tint: Optional[Tuple[float, float, float, float]] = None,
        base_color_override: Optional[Tuple[float, float, float, float]] = None,
        metallic_override: Optional[float] = None,
        roughness_override: Optional[float] = None,
        custom_base_img: Optional[Image.Image] = None,
        custom_emissive_img: Optional[Image.Image] = None,
        custom_normal_img: Optional[Image.Image] = None,
        normal_scale: Optional[float] = None,
        max_tex_dim: int = 1024,
        custom_base_alpha: bool = False,
        skip_base_tex: bool = False,
        alpha_mode_override: Optional[str] = None,
        texture_layout: Optional[str] = None,
        clamp_texture: bool = False,
    ) -> int:
        light_ch = light_override if light_override is not None else mat_info.light_channel
        is_glass_eff = is_glass_override if is_glass_override is not None else mat_info.is_glass
        # Gauge backgrounds extend past the printed atlas. Repeating the atlas
        # there can spill markings from an unrelated dial onto those faces.
        clamp_edges = clamp_texture or (
            part_tag == 'interior' and light_ch == mat_info.light_channel == 'dash'
            and mat_info.base_tex_idx is not None and mat_info.emissive_tex_idx is not None
        )
        key = (
            part_tag,
            mat_info.index,
            light_ch or '',
            allow_alpha,
            is_glass_eff,
            glass_tint,
            base_color_override,
            metallic_override,
            roughness_override,
            custom_base_img is not None,
            custom_emissive_img is not None,
            custom_normal_img is not None,
            normal_scale,
            custom_base_alpha,
            skip_base_tex,
            max_tex_dim,
            alpha_mode_override,
            texture_layout,
            clamp_edges,
        )
        if key in self._mat_cache:
            return self._mat_cache[key]

        if is_glass_eff:
            tint = glass_tint or (0.05, 0.07, 0.09, 0.36)
            pbr: Dict[str, Any] = {
                'baseColorFactor': [round(float(x), 4) for x in tint],
                'metallicFactor': 0.0,
                'roughnessFactor': 0.085,
            }
            alpha_mode = 'BLEND'
        else:
            bc = base_color_override if base_color_override is not None else mat_info.base_color
            eff_metallic = metallic_override if metallic_override is not None else mat_info.metallic
            eff_roughness = roughness_override if roughness_override is not None else mat_info.roughness
            if mat_info.is_paint and self.paint is not None:
                bc = self.paint.color
                eff_metallic = self.paint.metallic
                eff_roughness = self.paint.roughness
            pbr = {
                'baseColorFactor': [round(float(x), 4) for x in bc],
                'metallicFactor': round(float(eff_metallic), 3),
                'roughnessFactor': round(float(eff_roughness), 3),
            }
            alpha_mode = 'OPAQUE'
            if custom_base_img is not None:
                is_lamp = light_ch in ('taillight', 'brake', 'blinker', 'headlight', 'dash', 'dash_blinker', 'dash_needle')
                tex_idx = self.add_image_pil(
                    (part_tag, mat_info.index, 'custom_base', light_ch or '', texture_layout),
                    custom_base_img,
                    max_dim=max_tex_dim,
                    keep_alpha=custom_base_alpha,
                    lossless=(custom_base_alpha or is_lamp),
                    clamp_edges=clamp_edges,
                )
                pbr['baseColorTexture'] = {'index': tex_idx}
                pbr['baseColorFactor'] = [1.0, 1.0, 1.0, 1.0]
                if custom_base_alpha and custom_base_img.mode == 'RGBA':
                    alpha_mode = alpha_mode_override or 'BLEND'
            elif not skip_base_tex and mat_info.base_tex_idx is not None:
                img = mdl.txs3.decode_texture(mat_info.base_tex_idx, mdl.sepdat, mdl.img_sep)
                if img is not None:
                    is_lamp = light_ch in ('taillight', 'brake', 'blinker', 'headlight', 'dash', 'dash_blinker', 'dash_needle')
                    tex_idx = self.add_image_pil(
                        (part_tag, mat_info.base_tex_idx, allow_alpha),
                        img,
                        max_dim=max_tex_dim,
                        keep_alpha=allow_alpha,
                        lossless=is_lamp or texture_layout == 'factory-livery-decal',
                        clamp_edges=clamp_edges,
                    )
                    pbr['baseColorTexture'] = {'index': tex_idx}
                    pbr['baseColorFactor'] = [1.0, 1.0, 1.0, 1.0]
                    if allow_alpha and img.mode == 'RGBA':
                        a_min, a_max = img.getextrema()[3]
                        if a_min < 15 and a_max > 240:
                            alpha_mode = 'BLEND'

        mat_def: Dict[str, Any] = {
            'name': f'{part_tag}_mat_{mat_info.index}',
            'pbrMetallicRoughness': pbr,
            'alphaMode': alpha_mode,
            'doubleSided': True,
            'extras': {
                'isPaint': mat_info.is_paint,
                'isGlass': is_glass_eff,
                'isInterior': part_tag == 'interior',
                'lightChannel': light_ch,
            },
        }
        if (mat_info.is_paint or mat_info.authored_paint) and not is_glass_eff:
            extension = 'KHR_materials_clearcoat'
            mat_def['extensions'] = {extension: {
                'clearcoatFactor': self.paint.clearcoat if self.paint is not None and mat_info.is_paint else 1.0,
                'clearcoatRoughnessFactor': 0.075,
            }}
            self.extensions_used.add(extension)
        if is_glass_eff:
            extension = 'KHR_materials_ior'
            mat_def['extensions'] = {extension: {'ior': 1.48}}
            self.extensions_used.add(extension)
        if alpha_mode == 'MASK':
            mat_def['alphaCutoff'] = 0.45
        if texture_layout is not None:
            mat_def['extras']['textureLayout'] = texture_layout
        if not is_glass_eff and custom_emissive_img is not None:
            em_tex_idx = self.add_image_pil(
                (part_tag, mat_info.index, 'custom_emissive', light_ch or ''),
                custom_emissive_img,
                max_dim=max_tex_dim,
                keep_alpha=False,
                lossless=True,
                clamp_edges=clamp_edges,
            )
            mat_def['emissiveTexture'] = {'index': em_tex_idx}
            mat_def['emissiveFactor'] = [0.0, 0.0, 0.0]
        elif not is_glass_eff and mat_info.emissive_tex_idx is not None:
            em_img = mdl.txs3.decode_texture(mat_info.emissive_tex_idx, mdl.sepdat, mdl.img_sep)
            if em_img is not None:
                em_tex_idx = self.add_image_pil(
                    (part_tag, mat_info.emissive_tex_idx, False), em_img,
                    keep_alpha=False, lossless=True, clamp_edges=clamp_edges,
                )
                mat_def['emissiveTexture'] = {'index': em_tex_idx}
                mat_def['emissiveFactor'] = [0.0, 0.0, 0.0]
        eff_norm_scale = normal_scale if normal_scale is not None else (0.35 if part_tag == 'interior' else 0.75)
        if not is_glass_eff and custom_normal_img is not None:
            nm_tex_idx = self.add_image_pil(
                (part_tag, mat_info.index, 'custom_normal', light_ch or '', texture_layout),
                custom_normal_img,
                max_dim=max_tex_dim,
                keep_alpha=False,
                lossless=True,
            )
            mat_def['normalTexture'] = {'index': nm_tex_idx, 'scale': eff_norm_scale}
        elif not is_glass_eff and mat_info.normal_tex_idx is not None:
            raw_nm = mdl.txs3.decode_texture(mat_info.normal_tex_idx, mdl.sepdat, mdl.img_sep)
            if raw_nm is not None:
                nm_img, _nm_rgh = reconstruct_normal_map(raw_nm)
                nm_tex_idx = self.add_image_pil(
                    (part_tag, mat_info.normal_tex_idx, 'normal'),
                    nm_img,
                    max_dim=max_tex_dim,
                    keep_alpha=False,
                    lossless=True,
                )
                mat_def['normalTexture'] = {'index': nm_tex_idx, 'scale': eff_norm_scale}
                # Preserve variation from the existing interior smoothness rule
                # when the normal is opaque BC7 and blue carries a usable signal.
                desc = mdl.txs3.descs[mat_info.normal_tex_idx]
                if (
                    part_tag == 'interior' and light_ch is None and alpha_mode == 'OPAQUE'
                    and roughness_override is None and raw_nm.mode == 'RGBA'
                    and desc.dfmt == gt7_txs3.DFMT_BC7 and raw_nm.getextrema()[3][0] >= 248
                ):
                    blue = np.asarray(raw_nm.getchannel('B'), dtype=np.float32)
                    low, high = np.percentile(blue, [5, 95])
                    if high - low >= 16 and 64 <= high <= 224:
                        roughness = np.clip(1.0 - blue / 255.0, 0.42, 0.88)
                        packed = np.full((*blue.shape, 3), 255, dtype=np.uint8)
                        packed[:, :, 1] = np.rint(roughness * 255.0).astype(np.uint8)
                        rough_idx = self.add_image_pil(
                            (part_tag, mat_info.normal_tex_idx, 'roughness'),
                            Image.fromarray(packed), max_dim=max_tex_dim, lossless=True,
                        )
                        pbr['roughnessFactor'] = 1.0
                        pbr['metallicRoughnessTexture'] = {'index': rough_idx}
                        mat_def['extras']['roughnessSource'] = 'estimated-interior-normal-blue'
        m_idx = len(self.materials)
        self.materials.append(mat_def)
        self._mat_cache[key] = m_idx
        return m_idx

    def add_mesh(self, name: str, primitives: List[Tuple[DecodedMesh, int]]) -> int:
        prim_defs: List[Dict[str, Any]] = []
        for dm, mat_idx in primitives:
            if len(dm.indices) < 3 or len(dm.positions) == 0:
                continue
            self.total_triangles += len(dm.indices) // 3

            pos_bv = self._append_bytes(dm.positions.astype('<f4').tobytes(), 34962)
            pos_acc = len(self.accessors)
            self.accessors.append(
                {
                    'bufferView': pos_bv,
                    'componentType': 5126,
                    'count': len(dm.positions),
                    'type': 'VEC3',
                    'min': [float(x) for x in dm.positions.min(axis=0)],
                    'max': [float(x) for x in dm.positions.max(axis=0)],
                }
            )

            norm_bv = self._append_bytes(dm.normals.astype('<f4').tobytes(), 34962)
            norm_acc = len(self.accessors)
            self.accessors.append(
                {
                    'bufferView': norm_bv,
                    'componentType': 5126,
                    'count': len(dm.normals),
                    'type': 'VEC3',
                }
            )

            uv_bv = self._append_bytes(dm.uvs.astype('<f4').tobytes(), 34962)
            uv_acc = len(self.accessors)
            self.accessors.append(
                {
                    'bufferView': uv_bv,
                    'componentType': 5126,
                    'count': len(dm.uvs),
                    'type': 'VEC2',
                }
            )

            use_u32 = int(dm.indices.max()) >= 65535
            idx_bytes = dm.indices.astype('<u4' if use_u32 else '<u2').tobytes()
            idx_bv = self._append_bytes(idx_bytes, 34963)
            idx_acc = len(self.accessors)
            self.accessors.append(
                {
                    'bufferView': idx_bv,
                    'componentType': 5125 if use_u32 else 5123,
                    'count': len(dm.indices),
                    'type': 'SCALAR',
                }
            )

            prim_defs.append(
                {
                    'attributes': {
                        'POSITION': pos_acc,
                        'NORMAL': norm_acc,
                        'TEXCOORD_0': uv_acc,
                    },
                    'indices': idx_acc,
                    'material': mat_idx,
                    'mode': 4,
                }
            )

        mesh_idx = len(self.meshes)
        self.meshes.append({'name': name, 'primitives': prim_defs})
        return mesh_idx

    def add_node(
        self,
        name: str,
        mesh_idx: Optional[int] = None,
        translation: Optional[Tuple[float, float, float]] = None,
        children: Optional[List[int]] = None,
        parent: Optional[int] = None,
    ) -> int:
        node: Dict[str, Any] = {'name': name}
        if mesh_idx is not None:
            node['mesh'] = mesh_idx
        if translation is not None:
            node['translation'] = [float(x) for x in translation]
        if children:
            node['children'] = list(children)
        n_idx = len(self.nodes)
        self.nodes.append(node)
        if parent is not None:
            self.nodes[parent].setdefault('children', []).append(n_idx)
        return n_idx

    def add_rotation_animation(
        self, name: str, times: np.ndarray, tracks: Dict[int, np.ndarray],
    ) -> None:
        self.add_transform_animation(name, times, tracks, {})

    def add_transform_animation(
        self, name: str, times: np.ndarray,
        rotations: Dict[int, np.ndarray], translations: Dict[int, np.ndarray],
    ) -> None:
        inputs = len(self.accessors)
        self.accessors.append({
            'bufferView': self._append_bytes(times.astype('<f4').tobytes()),
            'componentType': 5126, 'count': len(times), 'type': 'SCALAR',
            'min': [float(times[0])], 'max': [float(times[-1])],
        })
        channels = []
        samplers = []
        for path, value_type, tracks in (('rotation', 'VEC4', rotations), ('translation', 'VEC3', translations)):
            for node, values in tracks.items():
                output = len(self.accessors)
                self.accessors.append({
                    'bufferView': self._append_bytes(values.astype('<f4').tobytes()),
                    'componentType': 5126, 'count': len(times), 'type': value_type,
                })
                channels.append({'sampler': len(samplers), 'target': {'node': node, 'path': path}})
                samplers.append({'input': inputs, 'output': output, 'interpolation': 'LINEAR'})
        self.animations.append({'name': name, 'channels': channels, 'samplers': samplers})

    def to_bytes(self) -> bytes:
        while len(self.bin_buf) % 4 != 0:
            self.bin_buf.append(0)

        gltf = {
            'asset': {'version': '2.0', 'generator': 'GT7-Museum MDL4->glTF Exporter'},
            'scene': 0,
            'scenes': [{'nodes': self.root_nodes}],
            'nodes': self.nodes,
            'meshes': self.meshes,
            'materials': self.materials,
            'textures': self.textures,
            'images': self.images,
            'samplers': self.samplers,
            'accessors': self.accessors,
            'bufferViews': self.buffer_views,
            'buffers': [{'byteLength': len(self.bin_buf)}],
        }
        if self.animations:
            gltf['animations'] = self.animations
        if self.extensions_used:
            gltf['extensionsUsed'] = sorted(self.extensions_used)
        json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
        while len(json_bytes) % 4 != 0:
            json_bytes += b' '

        total_len = 12 + 8 + len(json_bytes) + 8 + len(self.bin_buf)
        out = bytearray()
        out += struct.pack('<III', 0x46546C67, 2, total_len)
        out += struct.pack('<II', len(json_bytes), 0x4E4F534A)
        out += json_bytes
        out += struct.pack('<II', len(self.bin_buf), 0x004E4942)
        out += self.bin_buf
        return bytes(out)
