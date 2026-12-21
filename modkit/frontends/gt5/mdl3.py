#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT5 PS3 MDL3 (3LDM) 3D model parser & self-contained glTF 2.0 (.glb) exporter.

Supports:
- Standard uncompressed RSX meshes (vtx_cnt > 0, e.g. wheels and non-SPU parts).
- Polyphony PS3 SPU bit-packed meshes (vtx_cnt == 0, off_b != 0):
  - Multi-chunk sub_ptr arrays
  - Quantized positions via IEEE-754 mantissa scaling (p_fmt 0x34 and 0x10)
  - Uncompressed SPU positions (p_fmt == 0, position at offset vsz - 12 in s0)
  - Compressed 2-bit-edge + N-bit-index streams with manifold-exact winding reconstruction
- Embedded TXS3 texture decoding and material metadata extraction.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modkit.frontends.gt5.txs3_ps3 import decode_txs3_entry, parse_txs3_entries

EXCLUDED_GROUP_SUBSTRINGS = (
    'GTBE_SHADOW_BOX',
    'GTBE_SHADOW_PLANE',
    'GTBE_SS_BODY',
    'GTBE_SS_SHADOW_BOX',
    'GTBE_PROJECTION',
    'GTBE_LIGHT_MASK',
    'GTBE_ILLUMINATION',
    'hi_low_brend_model',
    'ClassicShadowPlane',
)


@dataclass
class Mdl3Attr:
    name: str
    offset: int
    count: int
    dtype: int


@dataclass
class Mdl3Fvf:
    index: int
    stride: int
    attrs: List[Mdl3Attr]

    def get_attr(self, names: Tuple[str, ...]) -> Optional[Mdl3Attr]:
        for n in names:
            for a in self.attrs:
                if a.name == n:
                    return a
        return None


@dataclass
class DecodedMesh:
    mesh_idx: int
    name: str
    mat_idx: int
    fvf_idx: int
    positions: np.ndarray  # (N, 3) float32
    normals: np.ndarray    # (N, 3) float32
    uvs: np.ndarray        # (N, 2) float32
    indices: np.ndarray    # (M*3,) uint32
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]


def _cstr(data: bytes, off: int) -> str:
    if off <= 0 or off >= len(data):
        return ''
    end = data.find(b'\x00', off)
    if end == -1:
        end = len(data)
    return data[off:end].decode('ascii', 'replace')


def _compute_smooth_normals(pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
    norms = np.zeros_like(pos, dtype=np.float32)
    tris = idx.reshape(-1, 3)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(norms, tris[:, 0], fn)
    np.add.at(norms, tris[:, 1], fn)
    np.add.at(norms, tris[:, 2], fn)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    safe = lens[:, 0] > 1e-6
    norms[safe] /= lens[safe]
    norms[~safe] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return norms


def _decode_uvs_from_bytes(buf: np.ndarray, offset: int, count: int, dtype: int) -> Optional[np.ndarray]:
    if offset < 0 or buf.shape[1] < offset + 2:
        return None
    if dtype == 1 and count >= 2 and offset + 4 <= buf.shape[1]:  # BE float16 x 2
        raw = np.ascontiguousarray(buf[:, offset : offset + 4]).view('>f2').astype(np.float32)
        return raw[:, :2]
    if dtype == 2 and count >= 2 and offset + 8 <= buf.shape[1]:  # BE float32 x 2
        raw = np.ascontiguousarray(buf[:, offset : offset + 8]).view('>f4').astype(np.float32)
        return raw[:, :2]
    if dtype == 3 and count >= 2 and offset + 4 <= buf.shape[1]:  # BE int16 normalized
        raw = np.ascontiguousarray(buf[:, offset : offset + 4]).view('>i2').astype(np.float32) / 32767.0
        return raw[:, :2]
    if dtype == 4 and count >= 2 and offset + 2 <= buf.shape[1]:  # uint8 normalized
        raw = buf[:, offset : offset + 2].astype(np.float32) / 255.0
        return raw[:, :2]
    return None


def _source_width(attr):
    if not attr:
        return 0
    return {1: 2, 2: 4, 3: 2, 4: 1, 6: 4}.get(attr.dtype, 0) * attr.count


def _source_uv(buf, attr, off):
    # SPU streams store colour before map12, including the half4 colour variant.
    if attr.dtype not in (1, 3):
        return _decode_uvs_from_bytes(buf, off, attr.count, attr.dtype)
    if attr.count < 2 or off+4 > buf.shape[1]:
        return None
    pair = np.ascontiguousarray(buf[:, off:off+4])
    if attr.dtype == 3:
        return pair.view('>f2').astype(np.float32)
    return pair.view('>i2').astype(np.float32) / 32768.


def _source_normals(buf, attr, off):
    if not attr or attr.dtype != 6 or attr.count != 1 or off+4 > buf.shape[1]:
        return None
    words = np.ascontiguousarray(buf[:, off:off+4]).view('>u4').ravel()
    return _decode_dec3n_normals(words)


def _authored_normals(smooth, source):
    # Reject layouts inconsistent with triangle winding. Avoid losing hard edges
    # to smoothing across a surface with authored split vertex normals.
    if source is None or len(source) != len(smooth):
        return smooth
    dot = np.einsum('ij,ij->i', smooth, source)
    if not np.isfinite(dot).all() or np.median(dot) < .8:
        return smooth
    return np.where((dot > 0)[:,None], source, smooth)


def _decode_dec3n_normals(u32_arr: np.ndarray) -> np.ndarray:
    """Decode PS3 DEC3N / 11-11-10 or 10-11-11 packed normal (fallback normalized later)."""
    x = (u32_arr & 0x7FF).astype(np.int32)
    x = np.where(x >= 1024, x - 2048, x).astype(np.float32) / 1023.0
    y = ((u32_arr >> 11) & 0x7FF).astype(np.int32)
    y = np.where(y >= 1024, y - 2048, y).astype(np.float32) / 1023.0
    z = ((u32_arr >> 22) & 0x3FF).astype(np.int32)
    z = np.where(z >= 512, z - 1024, z).astype(np.float32) / 511.0
    n = np.stack([x, y, z], axis=-1)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    ok = lens[:, 0] > 1e-4
    out = np.zeros_like(n)
    out[ok] = n[ok] / lens[ok]
    return out


def wheel_switch(tokens):
    import re
    if any(re.fullmatch(r'GT_WHEEL_BLUR[0-9]*', t) for t in tokens):
        for token in tokens:
            if re.fullmatch(r'(MODEL|BLUR)[0-9]*', token):
                return 'blur' if token.startswith('BLUR') else 'model'
    return None


def _spu_vertex_count(data, offset, levels):
    """The most detailed level stores (shared prefix, added vertices)."""
    shared, added = struct.unpack_from('>HH', data, offset)
    if shared and (levels < 2 or shared != sum(struct.unpack_from('>HH', data, offset + 8))):
        raise ValueError(f'Invalid SPU vertex prefix at {offset:#x}')
    return shared + added


def _decode_compressed_indices(data: bytes, p_idx: int, ntri: int, nv: int) -> np.ndarray:
    """Decode GT5 PS3 compressed 2-bit-code + N-bit vertex index buffer."""
    bits, n1, _n2, _ = struct.unpack_from('>4H', data, p_idx)
    if n1 == 0 or ntri == 0:
        return np.zeros(0, dtype=np.uint32)

    ibytes = (n1 * bits + 7) // 8
    raw_i = data[p_idx + 8 : p_idx + 8 + ibytes]
    val_i = int.from_bytes(raw_i, 'big')
    tb_i = len(raw_i) * 8
    mask_i = (1 << bits) - 1
    idxs = [(val_i >> (tb_i - (k + 1) * bits)) & mask_i for k in range(n1)]

    ib2 = (ibytes + 1) & ~1
    tbytes = (ntri * 2 + 7) // 8
    raw_t = data[p_idx + 8 + ib2 : p_idx + 8 + ib2 + tbytes]
    val_t = int.from_bytes(raw_t, 'big')
    tb_t = len(raw_t) * 8
    codes = [(val_t >> (tb_t - (k + 1) * 2)) & 3 for k in range(ntri)]

    expected_n1 = sum(3 if c == 3 else 1 for c in codes)
    if expected_n1 != n1:
        raise ValueError(f'Compressed index mismatch at 0x{p_idx:X}: expected {expected_n1}, got {n1}')

    tris: List[int] = []
    ip = 0
    a = b_i = c_i = 0
    for code in codes:
        if code == 3:
            a, b_i, c_i = idxs[ip], idxs[ip + 1], idxs[ip + 2]
            ip += 3
        elif code == 0:
            d = idxs[ip]
            ip += 1
            a, b_i, c_i = a, c_i, d
        elif code == 1:
            d = idxs[ip]
            ip += 1
            a, b_i, c_i = c_i, b_i, d
        else:  # code == 2
            d = idxs[ip]
            ip += 1
            a, b_i, c_i = b_i, a, d
        if a != b_i and b_i != c_i and c_i != a and a < nv and b_i < nv and c_i < nv:
            tris.extend((a, b_i, c_i))
    return np.array(tris, dtype=np.uint32)


def _decode_tri_indices(raw_u16: np.ndarray, nv: int) -> np.ndarray:
    """Decode RSX uint16 triangle indices (triangle list, or strip if 0xFFFF restarts present)."""
    arr = raw_u16.astype(np.uint32)
    if (arr == 0xFFFF).any():
        tris: List[int] = []
        strip: List[int] = []
        for idx in arr.tolist():
            if idx == 0xFFFF:
                strip.clear()
                continue
            strip.append(idx)
            if len(strip) >= 3:
                a, b_i, c_i = strip[-3], strip[-2], strip[-1]
                if len(strip) % 2 == 0:
                    b_i, c_i = c_i, b_i
                if a != b_i and b_i != c_i and c_i != a and a < nv and b_i < nv and c_i < nv:
                    tris.extend((a, b_i, c_i))
        return np.array(tris, dtype=np.uint32)

    tri_len = (len(arr) // 3) * 3
    tris_arr = arr[:tri_len].reshape(-1, 3)
    ok = (
        (tris_arr[:, 0] != tris_arr[:, 1])
        & (tris_arr[:, 1] != tris_arr[:, 2])
        & (tris_arr[:, 2] != tris_arr[:, 0])
        & (tris_arr[:, 0] < nv)
        & (tris_arr[:, 1] < nv)
        & (tris_arr[:, 2] < nv)
    )
    return tris_arr[ok].reshape(-1).astype(np.uint32)


class Mdl3ModelSet:
    """Parser and glTF exporter for PS3 MDL3 files."""

    def __init__(self, data: bytes, *, textured: bool = False) -> None:
        self.data = data
        self.textured = textured
        if len(data) < 0x100 or data[:4] != b'MDL3':
            raise ValueError(f'Not an MDL3 file (magic={data[:4]!r})')

        self.model_cnt, _, self.mesh_cnt, _, self.fvf_cnt, _ = struct.unpack_from('>6H', data, 0x10)
        self.p_models = struct.unpack_from('>I', data, 0x30)[0]
        self.p_mnames = struct.unpack_from('>I', data, 0x34)[0]
        self.p_meshes = struct.unpack_from('>I', data, 0x38)[0]
        self.p_shape_names = struct.unpack_from('>I', data, 0x3C)[0]
        self.p_fvf = struct.unpack_from('>I', data, 0x40)[0]
        self.p_mats_hdr = struct.unpack_from('>I', data, 0x44)[0]
        self.p_txs3 = struct.unpack_from('>I', data, 0x48)[0]

        self.mesh_names: Dict[int, str] = {}
        if self.p_shape_names and self.p_shape_names + self.mesh_cnt * 8 <= len(data):
            for i in range(self.mesh_cnt):
                noff, midx = struct.unpack_from('>II', data, self.p_shape_names + i * 8)
                self.mesh_names[midx] = _cstr(data, noff)

        self.fvfs = self._parse_fvfs()
        self.global_quant_floats = self._find_global_quant_floats()
        self.materials = self._parse_materials_summary()

    def _parse_fvfs(self) -> List[Mdl3Fvf]:
        out: List[Mdl3Fvf] = []
        for i in range(self.fvf_cnt):
            e = self.p_fvf + i * 0x78
            if e + 0x20 > len(self.data):
                break
            p_attr = struct.unpack_from('>I', self.data, e + 8)[0]
            acnt = self.data[e + 24]
            vsz = self.data[e + 25]
            attrs: List[Mdl3Attr] = []
            for ai in range(acnt):
                pn, ob, count, dtype, _ = struct.unpack_from('>IBBBB', self.data, p_attr + ai * 8)
                attrs.append(Mdl3Attr(name=_cstr(self.data, pn), offset=ob, count=count, dtype=dtype))
            out.append(Mdl3Fvf(index=i, stride=vsz, attrs=attrs))
        return out

    def _find_global_quant_floats(self) -> Optional[Tuple[float, ...]]:
        for i in range(self.mesh_cnt):
            mv = struct.unpack_from('>12I', self.data, self.p_meshes + i * 0x30)
            if mv[2] > 0 or mv[11] == 0:
                continue
            tp = struct.unpack_from('>I', self.data, mv[11] + 0x30)[0]
            if tp == 0 or tp + 0x2C > len(self.data):
                continue
            sp_cnt = struct.unpack_from('>H', self.data, tp + 0x26)[0]
            p_sp_arr = struct.unpack_from('>I', self.data, tp + 0x28)[0]
            if p_sp_arr == 0 or p_sp_arr + sp_cnt * 4 > len(self.data):
                continue
            for sp in struct.unpack_from(f'>{sp_cnt}I', self.data, p_sp_arr):
                p_fmt = struct.unpack_from('>I', self.data, sp + 0x28)[0]
                if p_fmt and struct.unpack_from('>H', self.data, p_fmt)[0] >= 0x34:
                    return struct.unpack_from('>6f', self.data, p_fmt + 16)
        return None

    def _parse_materials_summary(self, *, all_shapes=False) -> List[Dict[str, Any]]:
        mats: List[Dict[str, Any]] = []
        if not self.p_mats_hdr or self.p_mats_hdr + 24 > len(self.data):
            return mats
        w0, w1, p0, p1, p2, p3 = struct.unpack_from('>II4I', self.data, self.p_mats_hdr)
        cnt_p0 = w0 & 0xFFFF
        cnt_p1 = w1 & 0xFFFF
        if all_shapes:
            # The first u16 counts 0x34-byte material records. The fourth
            # counts samplers. Neither is the count of p1 color records.
            cnt_p0 = w0 >> 16
            if p0 + cnt_p0 * 0x34 > p1:
                raise ValueError('MDL3 shader table overlaps the next section')
        # Parse material shader list at p0 (0x34 stride)
        p0_by_slot: Dict[int, Dict[str, Any]] = {}
        for i in range(cnt_p0):
            off = p0 + i * 0x34
            if off + 0x34 > len(self.data):
                break
            name = _cstr(self.data, struct.unpack_from('>I', self.data, off)[0])
            w_slot = struct.unpack_from('>I', self.data, off + 4)[0]
            scnt = struct.unpack_from('>I', self.data, off + 8)[0] & 0xFFFF
            p_samp = struct.unpack_from('>I', self.data, off + 12)[0]
            samplers: Dict[str, int] = {}
            if 0 < p_samp < len(self.data) - scnt * 8 and scnt <= 32:
                for si in range(scnt):
                    sn_off, sid = struct.unpack_from('>II', self.data, p_samp + si * 8)
                    sname = _cstr(self.data, sn_off)
                    if sname:
                        samplers[sname] = sid
            p0_by_slot[i] = {'index': i, 'name': name, 'slot_word': w_slot, 'samplers': samplers}
            # The shader references a sampler, not a TXS3 image. Each 0x44-byte
            # sampler record in p3 carries the actual texture index at +0x3a.
            sid = samplers.get('diffuseMapSampler')
            if self.textured and sid is not None and sid < cnt_p1 and p3:
                end = p3 + (sid + 1) * 0x44
                if end <= min(self.p_txs3, len(self.data)):
                    p0_by_slot[i]['diffuse_texture'] = struct.unpack_from('>H', self.data, end - 10)[0]

        if all_shapes:
            # Do not index the unrelated p1 table with a shape's shader index.
            # A neutral glTF preview leaves the source binding in extras.
            return [{'mat_index': i, 'base_color': [0.6, 0.6, 0.6, 1.0], 'shader_ref': shader}
                    for i, shader in p0_by_slot.items()]
        for i in range(cnt_p1):
            off = p1 + i * 0x28
            if off + 0x28 > len(self.data):
                break
            ws = struct.unpack_from('>10I', self.data, off)
            # ws[3] points to RGBA color vec4
            rgba = [0.6, 0.6, 0.6, 1.0]
            if 0 < ws[3] <= len(self.data) - 16:
                c = struct.unpack_from('>4f', self.data, ws[3])
                if all(np.isfinite(x) and 0.0 <= x <= 2.0 for x in c):
                    rgba = [round(min(1.0, max(0.0, float(x))), 4) for x in c[:3]] + [1.0]
            mats.append(
                {
                    'mat_index': i,
                    'p1_sub_idx': ws[1],
                    'base_color': rgba,
                    'shader_ref': p0_by_slot.get(i),
                }
            )
        return mats

    def is_primary_mesh(self, mesh_idx: int) -> bool:
        name = self.mesh_names.get(mesh_idx, '')
        if not name:
            return True
        return not any(excl in name for excl in EXCLUDED_GROUP_SUBSTRINGS)

    def decode_mesh(self, mesh_idx: int) -> Optional[DecodedMesh]:
        mv = struct.unpack_from('>12I', self.data, self.p_meshes + mesh_idx * 0x30)
        v0, v1, vtx_cnt, vtx_off, _, idx_cnt, idx_off, _, _, _tri_cnt, bbox_off, off_b = mv
        fvf_idx = v0 & 0xFFFF
        mat_idx = (v1 >> 16) & 0xFFFF
        fvf = self.fvfs[fvf_idx] if fvf_idx < len(self.fvfs) else Mdl3Fvf(0, 20, [])
        name = self.mesh_names.get(mesh_idx, f'mesh_{mesh_idx}')

        if vtx_cnt > 0 and idx_cnt > 0:
            dec = self._decode_rsx_mesh(mesh_idx, name, mat_idx, fvf, vtx_cnt, vtx_off, idx_cnt, idx_off)
        elif off_b != 0:
            dec = self._decode_spu_packed_mesh(mesh_idx, name, mat_idx, fvf, off_b)
        else:
            return None

        if dec is None or len(dec.positions) == 0 or len(dec.indices) < 3:
            return None
        if not np.isfinite(dec.positions).all():
            return None
        return dec

    def _decode_rsx_mesh(
        self,
        mesh_idx: int,
        name: str,
        mat_idx: int,
        fvf: Mdl3Fvf,
        nv: int,
        vtx_off: int,
        idx_cnt: int,
        idx_off: int,
    ) -> Optional[DecodedMesh]:
        vsz = fvf.stride
        if vsz <= 0 or vtx_off + nv * vsz > len(self.data) or idx_off + idx_cnt * 2 > len(self.data):
            return None
        vbuf = np.frombuffer(self.data[vtx_off : vtx_off + nv * vsz], dtype=np.uint8).reshape(nv, vsz)
        pos_attr = fvf.get_attr(('position',))
        pos_off = pos_attr.offset if pos_attr else 0
        if pos_attr and pos_attr.dtype == 1 and pos_attr.count == 3 and vsz == 6 and pos_off == 0:
            # Packed RSX shadow positions, signed big-endian steps of 1/65536 m.
            positions = vbuf.view('>i2').astype(np.float32) / 65536.0
        elif pos_off + 12 <= vsz:
            positions = np.ascontiguousarray(vbuf[:, pos_off : pos_off + 12]).view('>f4').astype(np.float32)
        else:
            raise ValueError(f'Unsupported RSX position layout: {fvf}')

        raw_idx = np.frombuffer(self.data[idx_off : idx_off + idx_cnt * 2], dtype='>u2')
        indices = _decode_tri_indices(raw_idx, nv)
        if len(indices) < 3:
            return None

        uv_attr = fvf.get_attr(('map12', 'map1', 'map2'))
        uvs = None
        if uv_attr and getattr(self, 'source_uv', False):
            uvs = _source_uv(vbuf, uv_attr, uv_attr.offset)
        elif uv_attr:
            uvs = _decode_uvs_from_bytes(vbuf, uv_attr.offset, uv_attr.count, uv_attr.dtype)
        if uvs is None or not np.isfinite(uvs).all():
            uvs = np.zeros((nv, 2), dtype=np.float32)

        normals = _compute_smooth_normals(positions, indices)
        bmin = tuple(float(x) for x in positions.min(axis=0))
        bmax = tuple(float(x) for x in positions.max(axis=0))
        attr = fvf.get_attr(('normal',))
        if attr and getattr(self, 'source_uv', False):
            normals = _authored_normals(normals, _source_normals(vbuf, attr, attr.offset))
        return DecodedMesh(mesh_idx, name, mat_idx, fvf.index, positions, normals, uvs, indices, bmin, bmax)

    def _decode_spu_packed_mesh(
        self,
        mesh_idx: int,
        name: str,
        mat_idx: int,
        fvf: Mdl3Fvf,
        off_b: int,
    ) -> Optional[DecodedMesh]:
        tp = struct.unpack_from('>I', self.data, off_b + 0x30)[0]
        if tp == 0 or tp + 0x2C > len(self.data):
            return None
        sp_cnt = struct.unpack_from('>H', self.data, tp + 0x26)[0]
        p_sp_arr = struct.unpack_from('>I', self.data, tp + 0x28)[0]
        if sp_cnt == 0 or p_sp_arr == 0:
            return None
        sps = struct.unpack_from(f'>{sp_cnt}I', self.data, p_sp_arr)

        all_pos: List[np.ndarray] = []
        all_uvs: List[np.ndarray] = []
        all_normals = []
        all_idx: List[np.ndarray] = []
        v_base = 0
        last_flts = self.global_quant_floats
        vsz = fvf.stride if fvf.stride > 0 else 20

        for sp in sps:
            p_spuv, p_cfg, _, _ = struct.unpack_from('>4I', self.data, sp)
            p_nv = struct.unpack_from('>I', self.data, sp + 0x24)[0]
            p_fmt = struct.unpack_from('>I', self.data, sp + 0x28)[0]
            nv = _spu_vertex_count(self.data, p_nv, self.data[sp + 0x22])
            ntri, _, _, _, p_idx = struct.unpack_from('>HHHHI', self.data, p_cfg)
            s0, _, s1, _ = struct.unpack_from('>4I', self.data, p_spuv)
            if nv == 0 or ntri == 0:
                continue

            if p_fmt == 0:
                pos_off = max(0, vsz - 12)
                if getattr(self,'source_uv',False):
                    # Uncompressed SPU streams store float3 before the tangent.
                    tangent = fvf.get_attr(('tangent',))
                    if tangent and tangent.dtype == 1 and tangent.count == 4 and pos_off >= 8:
                        pos_off -= 8
                pts = np.empty((nv, 3), dtype=np.float32)
                for vi in range(nv):
                    pts[vi] = struct.unpack_from('>3f', self.data, s0 + vi * vsz + pos_off)
            else:
                fsz = struct.unpack_from('>H', self.data, p_fmt)[0]
                bx, by, bz, _ = struct.unpack_from('>4B', self.data, p_fmt + 12)
                if fsz >= 0x34:
                    flts = struct.unpack_from('>6f', self.data, p_fmt + 16)
                    bases = struct.unpack_from('>3I', self.data, p_fmt + 40)
                    last_flts = flts
                else:
                    flts = last_flts
                    bases = (0, 0, 0)
                if flts is None:
                    return None
                f0, f1, f2, f3, f4, f5 = flts
                src_off = s1 if s1 != 0 else s0
                need = (nv * (bx + by + bz) + 7) // 8
                raw = self.data[src_off : src_off + need]
                val = int.from_bytes(raw, 'big')
                tb = len(raw) * 8
                bit_pos = 0
                pts = np.empty((nv, 3), dtype=np.float32)
                mx, my, mz = (1 << bx) - 1, (1 << by) - 1, (1 << bz) - 1
                b0, b1, b2 = bases
                for vi in range(nv):
                    rx = (val >> (tb - bit_pos - bx)) & mx
                    bit_pos += bx
                    ry = (val >> (tb - bit_pos - by)) & my
                    bit_pos += by
                    rz = (val >> (tb - bit_pos - bz)) & mz
                    bit_pos += bz
                    pts[vi, 0] = (1.0 + ((rx << 2) + b0) / 8388608.0) * f0 + f3
                    pts[vi, 1] = (1.0 + ((ry << 2) + b1) / 8388608.0) * f1 + f4
                    pts[vi, 2] = (1.0 + ((rz << 2) + b2) / 8388608.0) * f2 + f5

            # Extract UV best-effort from s0 when uncompressed-in-s0 non-pos attributes exist
            uvs = np.zeros((nv, 2), dtype=np.float32)
            uv_attr = fvf.get_attr(('map12', 'map1', 'map2'))
            s0_stride = vsz if p_fmt == 0 else max(0, vsz - 12)
            normal = None
            native = getattr(self, 'source_uv', False)
            if (uv_attr or native) and s0 and s0_stride >= 4 and (s1 or p_fmt == 0):
                end_s0 = s1 if s1 > s0 else p_idx
                if s0 + nv * s0_stride <= end_s0:
                    s0_buf = np.frombuffer(self.data[s0 : s0 + nv * s0_stride], dtype=np.uint8).reshape(nv, s0_stride)
                    if native:
                        off = _source_width(fvf.get_attr(('colorSet1',)))
                        cand = _source_uv(s0_buf, uv_attr, off) if uv_attr else None
                        normal = _source_normals(s0_buf, fvf.get_attr(('normal',)), off + _source_width(uv_attr))
                    elif self.textured and uv_attr.name == 'map12' and uv_attr.dtype == 1:
                        # SPU stores the first UV pair before the packed normal.
                        # Type 1 here is signed fixed point, not IEEE half.
                        cand = np.ascontiguousarray(s0_buf[:, :4]).view('>i2').astype(np.float32) / 32768.0
                    else:
                        cand = _decode_uvs_from_bytes(s0_buf, 0, uv_attr.count, uv_attr.dtype)
                    if cand is not None and np.isfinite(cand).all():
                        uvs = cand

            tris = _decode_compressed_indices(self.data, p_idx, ntri, nv)
            if len(tris) < 3:
                continue

            all_pos.append(pts)
            all_uvs.append(uvs)
            if normal is not None:
                all_normals.append(normal)
            all_idx.append(tris + v_base)
            v_base += nv

        if not all_pos:
            return None
        positions = np.vstack(all_pos)
        uvs_all = np.vstack(all_uvs)
        indices = np.concatenate(all_idx)
        normals = _compute_smooth_normals(positions, indices)
        if len(all_normals) == len(all_pos):
            normals = _authored_normals(normals, np.vstack(all_normals))
        bmin = tuple(float(x) for x in positions.min(axis=0))
        bmax = tuple(float(x) for x in positions.max(axis=0))
        return DecodedMesh(mesh_idx, name, mat_idx, fvf.index, positions, normals, uvs_all, indices, bmin, bmax)

    def extract_textures(self, tex_dir: Path) -> List[dict]:
        tex_dir.mkdir(parents=True, exist_ok=True)
        out: List[dict] = []
        if not self.p_txs3 or self.p_txs3 + 0x20 > len(self.data):
            return out
        entries = parse_txs3_entries(self.data, self.p_txs3)
        for e in entries:
            fn = f'tex_{e.index:03d}.png'
            img = decode_txs3_entry(self.data, e)
            img.save(tex_dir / fn, format='PNG')
            out.append(
                {
                    'index': e.index,
                    'file': fn,
                    'width': e.width,
                    'height': e.height,
                    'cell_gcm_fmt': f'0x{e.fmt:02X}',
                }
            )
        return out

    def export_glb(
        self,
        glb_path: Path,
        *,
        filter_primary: bool = True,
        state_scenes: bool = False,
    ) -> Dict[str, Any]:
        """Export decoded meshes to a self-contained binary glTF 2.0 (.glb) file."""
        meshes: List[DecodedMesh] = []
        materials = self._parse_materials_summary(all_shapes=True) if state_scenes else self.materials
        excluded: List[str] = []
        for i in range(self.mesh_cnt):
            if filter_primary and not self.is_primary_mesh(i):
                excluded.append(self.mesh_names.get(i, f'mesh_{i}'))
                continue
            dec = self.decode_mesh(i)
            if dec is not None:
                meshes.append(dec)

        if not meshes:
            raise ValueError(f'No valid renderable meshes decoded for {glb_path.name}')

        bin_chunks = bytearray()
        buffer_views: List[dict] = []
        accessors: List[dict] = []
        gltf_meshes: List[dict] = []
        gltf_nodes: List[dict] = []
        gltf_mats: List[dict] = []
        mat_map: Dict[int, int] = {}

        def _append_bv(raw: bytes, target: int) -> int:
            while len(bin_chunks) % 4 != 0:
                bin_chunks.append(0)
            off = len(bin_chunks)
            bin_chunks.extend(raw)
            bv_idx = len(buffer_views)
            buffer_views.append({'buffer': 0, 'byteOffset': off, 'byteLength': len(raw), 'target': target})
            return bv_idx

        for dm in meshes:
            if dm.mat_idx not in mat_map:
                rgba = [0.65, 0.65, 0.68, 1.0]
                mat_name = f'mat_{dm.mat_idx}'
                if dm.mat_idx < len(materials):
                    rgba = materials[dm.mat_idx]['base_color']
                mat_map[dm.mat_idx] = len(gltf_mats)
                gltf_mats.append(
                    {
                        'name': mat_name,
                        'pbrMetallicRoughness': {
                            'baseColorFactor': rgba,
                            'metallicFactor': 0.25,
                            'roughnessFactor': 0.35,
                        },
                    }
                )

                if self.textured and 0 <= dm.mat_idx < len(materials):
                    shader = materials[dm.mat_idx]['shader_ref'] or {}
                    if 'diffuse_texture' in shader:
                        gltf_mats[-1]['extras'] = {'gt5_diffuse': shader['diffuse_texture']}
                    if state_scenes:
                        gltf_mats[-1].setdefault('extras', {})['gt5_shader'] = shader

            pos_f32 = np.ascontiguousarray(dm.positions, dtype='<f4')
            nrm_f32 = np.ascontiguousarray(dm.normals, dtype='<f4')
            uv_f32 = np.ascontiguousarray(dm.uvs, dtype='<f4')
            use_u32 = int(dm.indices.max()) >= 65535
            idx_arr = np.ascontiguousarray(dm.indices, dtype='<u4' if use_u32 else '<u2')

            bv_pos = _append_bv(pos_f32.tobytes(), 34962)
            bv_nrm = _append_bv(nrm_f32.tobytes(), 34962)
            bv_uv = _append_bv(uv_f32.tobytes(), 34962)
            bv_idx = _append_bv(idx_arr.tobytes(), 34963)

            acc_pos = len(accessors)
            accessors.append(
                {
                    'bufferView': bv_pos,
                    'componentType': 5126,
                    'count': len(pos_f32),
                    'type': 'VEC3',
                    'min': [float(x) for x in dm.positions.min(axis=0)],
                    'max': [float(x) for x in dm.positions.max(axis=0)],
                }
            )
            acc_nrm = len(accessors)
            accessors.append(
                {
                    'bufferView': bv_nrm,
                    'componentType': 5126,
                    'count': len(nrm_f32),
                    'type': 'VEC3',
                }
            )
            acc_uv = len(accessors)
            accessors.append(
                {
                    'bufferView': bv_uv,
                    'componentType': 5126,
                    'count': len(uv_f32),
                    'type': 'VEC2',
                }
            )
            acc_idx = len(accessors)
            accessors.append(
                {
                    'bufferView': bv_idx,
                    'componentType': 5125 if use_u32 else 5123,
                    'count': len(idx_arr),
                    'type': 'SCALAR',
                }
            )

            m_idx = len(gltf_meshes)
            gltf_meshes.append(
                {
                    'name': dm.name,
                    'primitives': [
                        {
                            'attributes': {'POSITION': acc_pos, 'NORMAL': acc_nrm, 'TEXCOORD_0': acc_uv},
                            'indices': acc_idx,
                            'material': mat_map[dm.mat_idx],
                        }
                    ],
                }
            )
            gltf_nodes.append({'name': dm.name, 'mesh': m_idx})
            if state_scenes:
                gltf_nodes[-1]['extras'] = {'gt5_mesh': dm.mesh_idx, 'gt5_material': dm.mat_idx,
                                            'gt5_fvf': dm.fvf_idx}

        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)

        gltf = {
            'asset': {'version': '2.0', 'generator': 'GT7-Museum modkit GT5 MDL3 exporter'},
            'scene': 0,
            'scenes': [{'nodes': list(range(len(gltf_nodes)))}],
            'nodes': gltf_nodes,
            'meshes': gltf_meshes,
            'materials': gltf_mats,
            'buffers': [{'byteLength': len(bin_chunks)}],
            'bufferViews': buffer_views,
            'accessors': accessors,
        }
        if state_scenes:
            gltf['scenes'] = source_scenes(gltf_nodes)
        json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
        while len(json_bytes) % 4 != 0:
            json_bytes += b' '

        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        with open(glb_path, 'wb') as f:
            f.write(struct.pack('<III', 0x46546C67, 2, total_len))
            f.write(struct.pack('<II', len(json_bytes), 0x4E4F534A))
            f.write(json_bytes)
            f.write(struct.pack('<II', len(bin_chunks), 0x004E4942))
            f.write(bin_chunks)

        all_pts = np.vstack([m.positions for m in meshes])
        bmin = [round(float(x), 5) for x in all_pts.min(axis=0)]
        bmax = [round(float(x), 5) for x in all_pts.max(axis=0)]
        return {
            'glb_file': str(glb_path),
            'meshes_exported': len(meshes),
            'meshes_excluded': len(excluded),
            'vertices_total': int(sum(len(m.positions) for m in meshes)),
            'triangles_total': int(sum(len(m.indices) // 3 for m in meshes)),
            'bbox_min': bmin,
            'bbox_max': bmax,
            'dimensions_m': {
                'width_x': round(bmax[0] - bmin[0], 4),
                'height_y': round(bmax[1] - bmin[1], 4),
                'length_z': round(bmax[2] - bmin[2], 4),
            },
        }


def source_scenes(nodes):
    """Partition by source group, then intersect nested switches without guessing timing."""
    from itertools import product
    groups = {}
    for i, node in enumerate(nodes):
        tokens = [t for t in node['name'].split('|') if t]
        flags = {}
        for token, axis, value in (
            ('GT_DAY', 'light', 'day'), ('GT_DAYTIME', 'light', 'day'), ('GT_NIGHT', 'light', 'night'),
            ('GT_BRAKE_OFF', 'brake', 'released'), ('GT_BRAKE_ON', 'brake', 'braking'),
            ('LOD_H', 'lod', 'high'), ('LOD_M', 'lod', 'medium'), ('LOD_L', 'lod', 'low'),
        ):
            if token in tokens:
                flags[axis] = value
        branch = wheel_switch(tokens)
        if branch:
            flags['wheel'] = branch
        node['extras']['switches'] = flags
        groups.setdefault(tokens[0] if tokens else 'unnamed', []).append((i, flags))
    scenes = []
    for group, members in groups.items():
        axes = {}
        for _, flags in members:
            for axis, value in flags.items():
                axes.setdefault(axis, set()).add(value)
        choices = {'light': ['day', 'night'], 'brake': ['released', 'braking'],
                   'wheel': ['model', 'blur'], 'lod': ['high', 'medium', 'low']}
        for values in product(*[choices[k] if k != 'lod' else [v for v in choices[k] if v in opts]
                                for k, opts in axes.items()]):
            state = dict(zip(axes, values))
            selected = [i for i, flags in members if flags.items() <= state.items()]
            if selected:
                scenes.append({'name': '/'.join((group, *values)), 'nodes': selected, 'extras': state})
    return scenes




def describe(path: Path) -> None:
    """Print a short summary for a user-supplied GT5 MDL3 file."""
    mdl = Mdl3ModelSet(Path(path).read_bytes())
    print(f'meshes={mdl.mesh_cnt} materials={len(mdl.materials)} bytes={len(mdl.data)}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inspect a GT5 MDL3 file.')
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    describe(args.path)
