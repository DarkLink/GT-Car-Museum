#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
Standalone donor-free GT7 4LDM v0x25 (MDL4) builder for the Stage 2A profile.

Builds minimal, self-contained GT7 body (`hq/body`, `race/body`) and wheel (`hq/wheel`)
binaries directly from GT5 IR geometry (glTF 2.0 .glb):
- ZERO donor body/wheel meshes, ZERO donor bones, ZERO interior/moving parts, ZERO .sepdat
- Relocates ONLY car-agnostic PS4 GCN engine shader/FVF/material/sampler tables (2SHS/FVF/mat_set)
- Synthesizes clean procedural TXS3 BC7 ShadowPlane + GTBE_SHADOW_BOX + GTBE_SS_SHADOW_BOX +
  inline CPU-region GTBE_OCCLUSION_MAIN + GTBE_OCCLUSION + 4x wheel shadow cylinders
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import bc7 as gt7_logo_gen, mdl4 as gt7_mdl4, txs3 as gt7_txs3
from modkit.targets.gt7 import mdl4_compiler

# Minimal 0-bone p138 bytecode verified from official 0-bone 4LDM wheel binaries:
# returns cleanly for init (+0x00), callback 1 (+0x04), and callback 2 (+0x10).
ZERO_BONE_P138 = bytes.fromhex(
    '2300230020012122000200000028230020012122000000000028230000000000'
)

BODY_MODEL_NAMES_ORDERED: Tuple[str, ...] = (
    'GTBE_BODY',
    'GTBE_SHADOW_BOX',
    'GTBE_SHADOW_PLANE',
    'GTBE_ILLUMINATION',
    'GTBE_PROJECTION',
    'GTBE_SS_BODY',
    'GTBE_INTERIOR_SHARE',
    'GTBE_INTERIOR_INVERSION',
    'GTBE_SS_SHADOW_BOX',
    'GTBE_MENU_INTERIOR',
    'GTBE_OCCLUSION',
    'GTBE_MIRROR_REF_LEFT',
    'GTBE_MIRROR_REF_RIGHT',
    'GT_DRIVER_PROBE_VOLUME',
    'GTBE_OCCLUSION_MAIN',
)

WHEEL_MODEL_NAMES_ORDERED: Tuple[str, ...] = (
    'FIX1_wheel_front_left|FIX',
    'FIX2_wheel_front_right|FIX',
    'FIX3_wheel_rear_left|FIX',
    'FIX4_wheel_rear_right|FIX',
    'FIX1_wheel_shadow_front_left|FIX',
    'FIX2_wheel_shadow_front_right|FIX',
    'FIX3_wheel_shadow_rear_left|FIX',
    'FIX4_wheel_shadow_rear_right|FIX',
)

HQ_BODY_TEMPLATE_SLOTS: Dict[str, int] = {
    'paint': 136,
    'metal_chrome': 145,
    'dark_trim': 146,
    'red_accent': 147,
    'glass': 148,
    'light': 23,
}
HQ_PROXY_TEMPLATE_SLOTS: Dict[str, int] = {
    'shadow_box': 165,
    'shadow_plane': 171,
    'ss_shadow_box': 190,
    'occ_main': 191,
    'occ': 192,
}

RACE_BODY_TEMPLATE_SLOTS: Dict[str, int] = {
    'paint': 105,
    'metal_chrome': 16,
    'dark_trim': 115,
    'red_accent': 14,
    'glass': 107,
    'light': 15,
}
RACE_PROXY_TEMPLATE_SLOTS: Dict[str, int] = {
    'shadow_box': 117,
    'shadow_plane': 123,
    'ss_shadow_box': 131,
    'occ_main': 132,
    'occ': 134,
}


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def _read_cstr(buf: bytes, off: int) -> str:
    if off <= 0 or off >= len(buf):
        return ''
    end = buf.find(b'\x00', off)
    if end == -1:
        end = len(buf)
    return buf[off:end].decode('ascii', 'ignore')


class _StringPool:
    """Preserves source relative string offsets 0..len(orig) and appends new strings cleanly."""

    def __init__(self, orig_str_bytes: bytes) -> None:
        self.buf = bytearray(orig_str_bytes)
        self._map: Dict[str, int] = {}
        pos = 0
        n = len(orig_str_bytes)
        while pos < n:
            end = orig_str_bytes.find(b'\x00', pos)
            if end == -1:
                break
            s = orig_str_bytes[pos:end].decode('ascii', 'ignore')
            if s and s not in self._map:
                self._map[s] = pos
            pos = end + 1

    def get_or_add(self, s: str) -> int:
        if s in self._map:
            return self._map[s]
        off = len(self.buf)
        self.buf.extend(s.encode('ascii', 'ignore') + b'\x00')
        self._map[s] = off
        return off

    def finish(self) -> bytes:
        pad = align_up(len(self.buf), 16) - len(self.buf)
        if pad:
            self.buf.extend(b'\x00' * pad)
        return bytes(self.buf)


def extract_shader_runtime(src_mdl4: bytes) -> dict:
    """
    Extract strictly car-agnostic PS4 engine shader runtime tables from a GT7 4LDM v0x25 binary:
    string pool, FVF definitions, mat_set parameter descriptors, TXS3 samplers, 2SHS CPU/GPU shaders,
    p118 render-state descriptors, model name hashes, and slot/FVF/material metadata.
    """
    if src_mdl4[:4] != b'4LDM' or struct.unpack_from('<I', src_mdl4, 0x04)[0] != 0x25:
        raise ValueError('Source is not a 4LDM v0x25 binary')

    mdl = gt7_mdl4.parse_mdl4(src_mdl4, None)
    hdr08 = struct.unpack_from('<I', src_mdl4, 0x08)[0]
    str_off = struct.unpack_from('<Q', src_mdl4, 0xC8)[0]
    pD0 = struct.unpack_from('<Q', src_mdl4, 0xD0)[0]
    model_tbl = struct.unpack_from('<Q', src_mdl4, 0xD8)[0]
    fvf_off = struct.unpack_from('<Q', src_mdl4, 0xF8)[0]
    ms_off = struct.unpack_from('<Q', src_mdl4, 0x100)[0]
    txs_off = struct.unpack_from('<Q', src_mdl4, 0x108)[0]
    p110 = struct.unpack_from('<Q', src_mdl4, 0x110)[0]
    p118 = struct.unpack_from('<Q', src_mdl4, 0x118)[0]
    p120 = struct.unpack_from('<Q', src_mdl4, 0x120)[0]
    p160 = struct.unpack_from('<Q', src_mdl4, 0x160)[0]
    p170 = struct.unpack_from('<Q', src_mdl4, 0x170)[0]

    str_bytes = src_mdl4[str_off:pD0]
    fvf_cnt = struct.unpack_from('<I', src_mdl4, 0x3C)[0]
    fvf_bytes = src_mdl4[fvf_off:ms_off]
    ms_bytes = src_mdl4[ms_off:txs_off]
    shs_cpu = src_mdl4[p110:p118]

    # Exact 2SHS GPU shader binary + fetch-shader span [min_ta8_gpu, p170)
    ca8 = struct.unpack_from('<I', src_mdl4, p110 + 0x48)[0]
    ta8 = struct.unpack_from('<Q', src_mdl4, p110 + 0xA8)[0]
    gpu_starts = [struct.unpack_from('<Q', src_mdl4, ta8 + i * 0x50 + 0x28)[0] for i in range(ca8)]
    gpu_ends = [
        struct.unpack_from('<Q', src_mdl4, ta8 + i * 0x50 + 0x28)[0]
        + struct.unpack_from('<I', src_mdl4, ta8 + i * 0x50 + 0x08)[0]
        for i in range(ca8)
    ]
    old_gpu_code_start = min(p for p in gpu_starts if p)
    cb0 = struct.unpack_from('<I', src_mdl4, p110 + 0x4C)[0]
    tb0 = struct.unpack_from('<Q', src_mdl4, p110 + 0xB0)[0]
    b0_ptrs = [struct.unpack_from('<Q', src_mdl4, tb0 + i * 0x58 + 0x28)[0] for i in range(cb0)]
    old_gpu_code_end = p170 if p170 > old_gpu_code_start else align_up(max(gpu_ends + b0_ptrs), 256)
    shs_gpu_code = src_mdl4[old_gpu_code_start:old_gpu_code_end]

    # TXS3 samplers (+0x48, +0x50)
    samp_ptr, samp_cnt = struct.unpack_from('<QI', src_mdl4, txs_off + 0x48)
    samplers: List[Tuple[bytes, str]] = []
    if samp_ptr and samp_cnt:
        for i in range(samp_cnt):
            s_off = samp_ptr + i * 0x18
            prefix = src_mdl4[s_off : s_off + 0x10]
            name_ptr = struct.unpack_from('<Q', src_mdl4, s_off + 0x10)[0]
            samplers.append((prefix, _read_cstr(src_mdl4, name_ptr)))

    # p118 metadata + pointer map (internal pointers & external string literals)
    p118_cnt = struct.unpack_from('<I', src_mdl4, 0x50)[0]
    p118_bytes = src_mdl4[p118:p120]
    p118_int_ptrs: List[int] = []
    p118_ext_strs: List[Tuple[int, str]] = []
    for o in range(0, len(p118_bytes) - 7, 4):
        v = struct.unpack_from('<Q', p118_bytes, o)[0]
        if p118 <= v < p120:
            p118_int_ptrs.append(o)
        elif p160 <= v < hdr08:
            p118_ext_strs.append((o, _read_cstr(src_mdl4, v)))

    # Race wheels contain four NONBLUR, four BLUR and four PLATE records.
    # A dictionary keyed by the displayed name loses three corners per pass.
    model_meta = {}
    model_records = []
    keys = struct.unpack_from('<Q', src_mdl4, 0xE0)[0]
    names = {}
    for i in range(struct.unpack_from('<I', src_mdl4, 0x30)[0]):
        rel, midx = struct.unpack_from('<II', src_mdl4, keys + i * 8)
        names[midx] = _read_cstr(src_mdl4, str_off + rel)
    for midx in range(struct.unpack_from('<I', src_mdl4, 0x2C)[0]):
        mname = names[midx]
        mo = model_tbl + midx * 0x58
        u0 = struct.unpack_from('<I', src_mdl4, mo)[0]
        u28, u2c, _f30, u34, u38, u3c = struct.unpack_from('<IIfIII', src_mdl4, mo + 0x28)
        model_meta[mname] = (u0, u28, u2c, (u38, u3c))
        model_records.append((mname, model_meta[mname]))

    # Mesh template metadata per original mesh slot (flags, slot, fvf_idx, t4_tbl, rm)
    slot_meta: Dict[int, dict] = {}
    for mi in range(mdl._mesh_cnt):
        base = mdl._mesh_tbl + mi * 0x80
        flags, slot, fvf_idx = struct.unpack_from('<III', src_mdl4, base)
        t4_tbl = struct.unpack_from('<H', src_mdl4, base + 0x14)[0]
        rm, _ = mdl.resolve_mesh_material(mi)
        slot_meta[mi] = {
            'flags': flags,
            'slot': slot,
            'fvf_idx': fvf_idx,
            't4_tbl': t4_tbl,
            'rm': rm,
        }

    # Verify original shared texture table pointer of slot 136 if present (0x1f418 in 787B)
    p_mats_orig = struct.unpack_from('<Q', src_mdl4, ms_off + 0x48)[0]
    m_cnt_orig = struct.unpack_from('<I', src_mdl4, ms_off + 0x0C)[0]
    mat_tptrs_orig = [struct.unpack_from('<Q', src_mdl4, p_mats_orig + i * 0x30 + 0x10)[0] for i in range(m_cnt_orig)]

    return {
        'hdr_u20': struct.unpack_from('<I', src_mdl4, 0x20)[0],
        'str_bytes': str_bytes,
        'fvf_cnt': fvf_cnt,
        'old_fvf_off': fvf_off,
        'fvf_bytes': fvf_bytes,
        'old_ms_off': ms_off,
        'old_txs_off': txs_off,
        'ms_bytes': ms_bytes,
        'old_p110': p110,
        'old_p118': p118,
        'shs_cpu': shs_cpu,
        'old_gpu_code_start': old_gpu_code_start,
        'shs_gpu_code': shs_gpu_code,
        'samplers': samplers,
        'p118_cnt': p118_cnt,
        'p118_bytes': p118_bytes,
        'p118_int_ptrs': p118_int_ptrs,
        'p118_ext_strs': p118_ext_strs,
        'model_meta': model_meta,
        'model_records': model_records,
        'slot_meta': slot_meta,
        'fvfs': mdl.fvfs,
        'mat_tptrs_orig': mat_tptrs_orig,
    }


def _relocate_fvf_table(fvf_bytes: bytes, fvf_cnt: int, old_fvf_off: int, new_fvf_off: int) -> bytes:
    buf = bytearray(fvf_bytes)
    delta = new_fvf_off - old_fvf_off
    for i in range(fvf_cnt):
        off = i * 0x18
        attr_ptr = struct.unpack_from('<Q', buf, off)[0]
        if attr_ptr:
            struct.pack_into('<Q', buf, off, attr_ptr + delta)
    return bytes(buf)


def _relocate_mat_set(ms_bytes: bytes, old_ms_off: int, old_txs_off: int, new_ms_off: int, new_str_off: int) -> bytearray:
    buf = bytearray(ms_bytes)
    delta = new_ms_off - old_ms_off

    old_p_mats, old_p50, _old_p58, old_p_t4 = struct.unpack_from('<4Q', buf, 0x48)
    m_cnt, u4, _u5, c4 = struct.unpack_from('<4I', buf, 0x0C)

    # Header pointers +0x40..+0x70
    struct.pack_into('<Q', buf, 0x40, new_str_off)
    for ho in range(0x48, 0x78, 8):
        pv = struct.unpack_from('<Q', buf, ho)[0]
        if pv:
            struct.pack_into('<Q', buf, ho, pv + delta)

    # Material array (0x30B each): tptr (+0x10) and uptr (+0x18)
    p_mats_rel = old_p_mats - old_ms_off
    for i in range(m_cnt):
        mo = p_mats_rel + i * 0x30
        tptr = struct.unpack_from('<Q', buf, mo + 0x10)[0]
        uptr = struct.unpack_from('<Q', buf, mo + 0x18)[0]
        if tptr:
            struct.pack_into('<Q', buf, mo + 0x10, tptr + delta)
        if uptr:
            struct.pack_into('<Q', buf, mo + 0x18, uptr + delta)

    # p50 table (0x28B each): uptr (+0x18)
    if old_p50 and u4:
        p50_rel = old_p50 - old_ms_off
        for i in range(u4):
            eo = p50_rel + i * 0x28
            pv = struct.unpack_from('<Q', buf, eo + 0x18)[0]
            if pv:
                struct.pack_into('<Q', buf, eo + 0x18, pv + delta)

    # t4 variant tables (0x18B each): row data ptr (+0x10)
    if old_p_t4 and c4:
        pt4_rel = old_p_t4 - old_ms_off
        for i in range(c4):
            eo = pt4_rel + i * 0x18
            pv = struct.unpack_from('<Q', buf, eo + 0x10)[0]
            if pv:
                struct.pack_into('<Q', buf, eo + 0x10, pv + delta)

    # Verify zero stale [old_ms_off, old_txs_off) pointers remain in known slots
    assert struct.unpack_from('<Q', buf, 0x40)[0] == new_str_off
    for i in range(m_cnt):
        mo = p_mats_rel + i * 0x30
        for fo in (0x10, 0x18):
            pv = struct.unpack_from('<Q', buf, mo + fo)[0]
            if pv:
                assert new_ms_off <= pv < new_ms_off + len(buf), f'Unrelocated mat[{i}]+{fo:#x}=0x{pv:x}'
    return buf


def _relocate_2shs(
    shs_cpu: bytes,
    old_p110: int,
    old_p118: int,
    old_gpu_code_start: int,
    new_p110: int,
    new_hdr08: int,
    new_gpu_code_start: int,
) -> bytes:
    buf = bytearray(shs_cpu)
    d_cpu = new_p110 - old_p110
    d_gpu = new_gpu_code_start - old_gpu_code_start

    c70, _c78, _c80, c88, _c90, _c98, _ca0, ca8, cb0 = struct.unpack_from('<9I', buf, 0x2C)
    old_t70 = struct.unpack_from('<Q', buf, 0x70)[0]
    old_t88 = struct.unpack_from('<Q', buf, 0x88)[0]
    old_ta8 = struct.unpack_from('<Q', buf, 0xA8)[0]
    old_tb0 = struct.unpack_from('<Q', buf, 0xB0)[0]
    old_tc8 = struct.unpack_from('<Q', buf, 0xC8)[0]

    struct.pack_into('<Q', buf, 0x10, new_p110)
    struct.pack_into('<Q', buf, 0x18, new_hdr08)
    for ho in range(0x70, 0xF8, 8):
        pv = struct.unpack_from('<Q', buf, ho)[0]
        if old_p110 <= pv < old_p118:
            struct.pack_into('<Q', buf, ho, pv + d_cpu)

    if old_t70 and c70:
        t70_rel = old_t70 - old_p110
        for i in range(c70):
            eo = t70_rel + i * 24
            for fo in (0, 8, 16):
                pv = struct.unpack_from('<Q', buf, eo + fo)[0]
                if pv:
                    struct.pack_into('<Q', buf, eo + fo, pv + d_cpu)

    if old_t88 and c88:
        t88_rel = old_t88 - old_p110
        for i in range(c88):
            eo = t88_rel + i * 0x40
            pv = struct.unpack_from('<Q', buf, eo + 0x38)[0]
            if pv:
                struct.pack_into('<Q', buf, eo + 0x38, pv + d_cpu)

    if old_ta8 and ca8:
        ta8_rel = old_ta8 - old_p110
        for i in range(ca8):
            eo = ta8_rel + i * 0x50
            for fo in (0x20, 0x40):
                pv = struct.unpack_from('<Q', buf, eo + fo)[0]
                if pv:
                    struct.pack_into('<Q', buf, eo + fo, pv + d_cpu)
            gpv = struct.unpack_from('<Q', buf, eo + 0x28)[0]
            if gpv:
                struct.pack_into('<Q', buf, eo + 0x28, gpv + d_gpu)

    if old_tb0 and cb0:
        tb0_rel = old_tb0 - old_p110
        for i in range(cb0):
            eo = tb0_rel + i * 0x58
            for fo in (0x00, 0x08, 0x10, 0x18, 0x20):
                pv = struct.unpack_from('<Q', buf, eo + fo)[0]
                if pv:
                    struct.pack_into('<Q', buf, eo + fo, pv + d_cpu)
            gpv = struct.unpack_from('<Q', buf, eo + 0x28)[0]
            if gpv:
                struct.pack_into('<Q', buf, eo + 0x28, gpv + d_gpu)

    if old_tc8:
        tc8_rel = old_tc8 - old_p110
        pv = struct.unpack_from('<Q', buf, tc8_rel)[0]
        if pv:
            struct.pack_into('<Q', buf, tc8_rel, pv + d_cpu)

    return bytes(buf)


def _relocate_p118(rt: dict, new_p118: int, str_base_off: int, ext_str_rels: List[Tuple[int, int]]) -> bytes:
    buf = bytearray(rt['p118_bytes'])
    d_int = new_p118 - rt['old_p118']
    for o in rt['p118_int_ptrs']:
        pv = struct.unpack_from('<Q', buf, o)[0]
        struct.pack_into('<Q', buf, o, pv + d_int)
    for o, rel in ext_str_rels:
        struct.pack_into('<Q', buf, o, str_base_off + rel)
    return bytes(buf)


def _build_shadow_plane_bc7_128x256() -> bytes:
    """Synthesize a clean 128x256 9-mip BC7 Mode 6 1D-Thin ambient contact shadow texture (0xC000 B)."""
    w, h = 128, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx + 0.5 - w * 0.5) / (w * 0.36)
    ny = (yy + 0.5 - h * 0.5) / (h * 0.40)
    r = np.sqrt(nx * nx + ny * ny)
    # Smooth elliptical shadow: soft dark core, feathered edge -> zero at wheel/car perimeter
    t = np.clip((1.0 - r) / 0.45, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t) * 215.0).astype(np.uint8)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = 16
    rgba[:, :, 3] = alpha

    from PIL import Image
    base_im = Image.fromarray(rgba, 'RGBA')

    out = bytearray()
    cw, ch = w, h
    for _mip in range(9):
        bw, bh = max(1, (cw + 3) // 4), max(1, (ch + 3) // 4)
        pbw = max(8, align_up(bw, 8))
        pbh = max(8, align_up(bh, 8))
        im_m = base_im if (cw, ch) == (w, h) else base_im.resize((cw, ch), Image.Resampling.LANCZOS)
        lin = gt7_logo_gen.encode_bc7_mode6_linear(np.array(im_m, dtype=np.uint8))
        swiz = gt7_logo_gen.swizzle_1d_thin_elements(lin, bw, bh, 16)
        mip_sz = pbw * pbh * 16
        out.extend(swiz[:mip_sz])
        if len(swiz) < mip_sz:
            out.extend(b'\x00' * (mip_sz - len(swiz)))
        cw = max(1, cw // 2)
        ch = max(1, ch // 2)

    assert len(out) == 0xC000, f'Expected 0xC000 ShadowPlane BC7 payload, got 0x{len(out):x}'
    return bytes(out)


def _build_txs3_section(
    txs_off: int,
    hdr08: int,
    samplers: Sequence[Tuple[bytes, int]],
    str_base_off: int,
    *,
    shadow_plane_tex: Optional[Tuple[int, int]] = None,
) -> bytes:
    """
    Build a clean standalone TXS3 (3SXT v2) section with 0 or 1 embedded textures
    and preserved GPU sampler descriptors.
    `shadow_plane_tex` is `(name_rel_in_str_pool, tex_gpu_off)` when present.
    """
    tex_cnt = 1 if shadow_plane_tex is not None else 0
    mip_cnt = tex_cnt
    samp_cnt = len(samplers)

    desc_off = txs_off + 0x70
    img_off = desc_off + tex_cnt * 0x48
    samp_off = img_off + mip_cnt * 0x30
    total_sz = align_up(0x70 + tex_cnt * 0x48 + mip_cnt * 0x30 + samp_cnt * 0x18, 16)

    buf = bytearray(total_sz)
    struct.pack_into('<4sIQ', buf, 0x00, b'3SXT', 0, txs_off)
    struct.pack_into('<IHH', buf, 0x18, 2, tex_cnt, mip_cnt)
    struct.pack_into('<QQQ', buf, 0x20, desc_off, img_off, hdr08)
    if samp_cnt:
        struct.pack_into('<QI', buf, 0x48, samp_off, samp_cnt)
    else:
        struct.pack_into('<QI', buf, 0x48, img_off, 0)

    if shadow_plane_tex is not None:
        sp_name_rel, sp_gpu_off = shadow_plane_tex
        # 128x256 DFMT_BC7(41), nfmt=0, tile=13, mips=9, 0xC000B, img_idx=0
        dws = (
            0, 0x02900000, 0x703FC07F, 0x96D80FAC,
            0x000FE000, 0, 0, 0x0000C000,
            0, 0x00FFF000, 0x05000000, 0,
            0, 0, 0, 0,
            str_base_off + sp_name_rel, 0,
        )
        struct.pack_into('<18I', buf, desc_off - txs_off, *dws)
        struct.pack_into(
            '<QIIHHI6I',
            buf,
            img_off - txs_off,
            sp_gpu_off,
            0x0000C000,
            0x01090700,
            128,
            256,
            1,
            0, 0, 0, 0, 0, 0,
        )

    for si, (prefix, sname_rel) in enumerate(samplers):
        rel = (samp_off - txs_off) + si * 0x18
        buf[rel : rel + 0x10] = prefix
        struct.pack_into('<Q', buf, rel + 0x10, str_base_off + sname_rel)

    return bytes(buf)


def _pack_pos_only(pos: np.ndarray, fvf: gt7_mdl4.FvfFormat, *, black_colorset1: bool = False) -> bytes:
    """Pack position (+ optional zero RGB / 1.0 A colorSet1) for procedural shadow/occlusion meshes."""
    nv = len(pos)
    stride = fvf.stride1
    buf = np.zeros((nv, stride), dtype=np.uint8)
    for a in fvf.attrs:
        if a.name == 'position' and a.dtype == 6:
            buf[:, a.offset : a.offset + 12] = pos.astype(np.float32).view(np.uint8).reshape(nv, 12)
        elif a.name == 'position' and a.dtype == 7:
            buf[:, a.offset : a.offset + 6] = pos.astype(np.float16).view(np.uint8).reshape(nv, 6)
        elif a.name == 'colorSet1' and a.dtype == 7 and a.count == 4:
            cs = np.zeros((nv, 4), dtype=np.float16)
            cs[:, 3] = np.float16(1.0)
            if not black_colorset1:
                cs[:, :3] = np.float16(1.0)
            buf[:, a.offset : a.offset + 8] = cs.view(np.uint8).reshape(nv, 8)
    return buf.tobytes()


def _make_box_geometry(bmin: Sequence[float], bmax: Sequence[float], *, inward: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = [float(v) for v in bmin]
    x1, y1, z1 = [float(v) for v in bmax]
    pos = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    tris = [
        (0, 2, 1), (0, 3, 2),  # -Z
        (4, 5, 6), (4, 6, 7),  # +Z
        (0, 1, 5), (0, 5, 4),  # -Y
        (3, 6, 2), (3, 7, 6),  # +Y
        (0, 4, 7), (0, 7, 3),  # -X
        (1, 2, 6), (1, 6, 5),  # +X
    ]
    if inward:
        tris = [(a, c, b) for a, b, c in tris]
    return pos, np.array(tris, dtype=np.uint32).reshape(-1)


def _make_shadow_plane_geometry(
    gmin: Sequence[float], bmax: Sequence[float], xz_margin: float = 1.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx = 0.5 * (float(gmin[0]) + float(bmax[0]))
    cz = 0.5 * (float(gmin[2]) + float(bmax[2]))
    hx = 0.5 * max(0.5, float(bmax[0]) - float(gmin[0])) * xz_margin
    hz = 0.5 * max(0.5, float(bmax[2]) - float(gmin[2])) * xz_margin
    y = 0.002
    pos = np.array(
        [
            [cx - hx, y, cz - hz],
            [cx + hx, y, cz - hz],
            [cx + hx, y, cz + hz],
            [cx - hx, y, cz + hz],
        ],
        dtype=np.float32,
    )
    nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4, 1))
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 2, 1, 0, 3, 2], dtype=np.uint32)
    return pos, nrm, uv, idx


def _make_wheel_shadow_geometry(wheel_pos: np.ndarray, segments: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    x0 = float(wheel_pos[:, 0].min())
    x1 = float(wheel_pos[:, 0].max())
    if x1 - x0 < 0.05:
        xm = 0.5 * (x0 + x1)
        x0, x1 = xm - 0.08, xm + 0.08
    r = float(np.sqrt(wheel_pos[:, 1] ** 2 + wheel_pos[:, 2] ** 2).max()) * 0.96
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False, dtype=np.float32)
    ys = np.cos(angles) * r
    zs = np.sin(angles) * r
    verts = [[x0, 0.0, 0.0], [x1, 0.0, 0.0]]
    for y, z in zip(ys, zs):
        verts.append([x0, float(y), float(z)])
    for y, z in zip(ys, zs):
        verts.append([x1, float(y), float(z)])
    tris: List[Tuple[int, int, int]] = []
    for k in range(segments):
        kn = (k + 1) % segments
        a0, a1 = 2 + k, 2 + kn
        b0, b1 = 2 + segments + k, 2 + segments + kn
        tris.append((0, a1, a0))
        tris.append((1, b0, b1))
        tris.append((a0, a1, b1))
        tris.append((a0, b1, b0))
    return np.array(verts, dtype=np.float32), np.array(tris, dtype=np.uint32).reshape(-1)


def _pack_corners_96(bmin: Sequence[float], bmax: Sequence[float]) -> bytes:
    x0, y0, z0 = [float(v) for v in bmin]
    x1, y1, z1 = [float(v) for v in bmax]
    corners = [
        (x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1),
        (x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1),
    ]
    return b''.join(struct.pack('<3f', *c) for c in corners)


def _bounding_sphere(bmin: Sequence[float], bmax: Sequence[float]) -> Tuple[float, float, float, float]:
    cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    cy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    cz = 0.5 * (float(bmin[2]) + float(bmax[2]))
    dx = 0.5 * (float(bmax[0]) - float(bmin[0]))
    dy = 0.5 * (float(bmax[1]) - float(bmin[1]))
    dz = 0.5 * (float(bmax[2]) - float(bmin[2]))
    r = float(np.sqrt(dx * dx + dy * dy + dz * dz))
    return r, cx, cy, cz


def _assemble_mdl4(
    rt: dict,
    str_pool: _StringPool,
    model_names_ordered: Sequence[str],
    model_draws: Dict[str | int, List[Tuple[int, int]]],
    model_bounds: Dict[str | int, Optional[Tuple[Sequence[float], Sequence[float]]]],
    mesh_specs: Sequence[dict],
    *,
    is_body: bool,
    race_wheel: bool = False,
    race_commands: Optional[Sequence[bytes]] = None,
    shadow_plane_bc7: Optional[bytes] = None,
    shadow_plane_tex_name_rel: Optional[int] = None,
    customize_mat_set_fn=None,
) -> bytes:
    """
    Assemble a completely clean, self-contained 4LDM v0x25 binary in a single exact layout pass.
    Each entry in `mesh_specs` has:
      slot, fvf_idx, flags, t4_tbl, vb, ib, idx_cnt, vtx_cnt, isz, bbox_min, bbox_max, inline_cpu(bool)
    """
    # 1. Finalize strings
    p118_ext_rels = [(off, str_pool.get_or_add(s)) for off, s in rt['p118_ext_strs']]
    sampler_rels = [(prefix, str_pool.get_or_add(sname)) for prefix, sname in rt['samplers']]
    model_name_rels = {mn: str_pool.get_or_add(mn) for mn in model_names_ordered}
    str_bytes = str_pool.finish()

    # 2. Build model VM bytecode & 96B bboxes per model
    vm_blobs: List[bytes] = []
    bb_blobs: List[Optional[bytes]] = []
    draw_slot_cnt = 0
    model_vm_rel: List[int] = []
    model_bb_rel: List[Optional[int]] = []
    body_entries = b''
    vm_sizes: List[int] = []
    vm_cursor = 0

    for midx, mn in enumerate(model_names_ordered):
        key = midx if race_wheel else mn
        dlist = model_draws.get(key, [])
        if dlist:
            scoped = is_body and mn == 'GTBE_BODY'
            if race_commands is not None:
                vm = bytearray(race_commands[midx])
            elif race_wheel:
                vm = bytearray()
                for mi, _ in dlist:
                    vm.extend(struct.pack('<BB', 0x03, mi))
                vm.append(0)
            else:
                vm = bytearray()
                if scoped:
                    vm.append(0x46)
                for mi, dslot in dlist:
                    vm.extend(struct.pack('<BHH', 0x3B, mi, dslot))
                    draw_slot_cnt += 1
                if scoped:
                    vm.append(0x47)
                vm.append(0)
            if scoped:
                # GTBE_BODY is addressed by pass. The offsets at model+0x50
                # are relative to its VM, not to the start of the file.
                # Keep passes 1 and 3 empty (no light/part commands), 2 absent.
                aux1 = len(vm)
                vm.extend(b'\x46\x47\x00')
                aux3 = len(vm)
                vm.extend(b'\x46\x47\x00')
                body_entries = struct.pack('<4I', 0, aux1, 0xFFFFFFFF, aux3)
            vm_sizes.append(len(vm))
            pad = align_up(len(vm), 16) - len(vm)
            if pad:
                vm.extend(b'\x00' * pad)
            bmin, bmax = model_bounds[key]
            bb = _pack_corners_96(bmin, bmax)
            if scoped:
                bb += body_entries
            model_vm_rel.append(vm_cursor)
            model_bb_rel.append(vm_cursor + len(vm))
            vm_blobs.append(bytes(vm))
            bb_blobs.append(bb)
            vm_cursor += len(vm) + len(bb)
        else:
            vm = b'\x00' * 16
            model_vm_rel.append(vm_cursor)
            model_bb_rel.append(None)
            vm_sizes.append(1)
            vm_blobs.append(vm)
            bb_blobs.append(None)
            vm_cursor += 16

    # 3. Compute exact CPU section offsets
    str_off = 0x280
    pD0 = align_up(str_off + len(str_bytes), 16)
    d0_size = 0x1E0 if race_wheel else align_up(max(16, draw_slot_cnt) * 0x18, 16)
    model_tbl_off = pD0 + d0_size
    model_cnt = len(model_names_ordered)
    after_models = model_tbl_off + model_cnt * 0x58
    if race_commands is not None:
        # The race lookup table follows all 16 programs and bounds.
        vm_base_off = align_up(after_models, 16)
        model_name_tbl_off = vm_base_off + vm_cursor
        mesh_tbl_off = align_up(model_name_tbl_off + model_cnt * 8, 16)
    else:
        model_name_tbl_off = after_models
        vm_base_off = align_up(model_name_tbl_off + model_cnt * 8, 16)
        mesh_tbl_off = align_up(vm_base_off + vm_cursor, 16)
    mesh_cnt = len(mesh_specs)
    mesh_aux_off = mesh_tbl_off + mesh_cnt * 0x80
    # Per mesh aux: 96B p0 + 40B p3 + 8B pad + 16B p4 = 160 (0xA0) bytes (16B-aligned)
    inline_data_off = mesh_aux_off + mesh_cnt * 0xA0
    inline_cursor = inline_data_off
    inline_voffs: Dict[int, Tuple[int, int]] = {}
    for mi, ms in enumerate(mesh_specs):
        if ms['inline_cpu']:
            voff = align_up(inline_cursor, 16)
            ioff = align_up(voff + len(ms['vb']), 16)
            inline_voffs[mi] = (voff, ioff)
            inline_cursor = align_up(ioff + len(ms['ib']), 16)

    fvf_off = align_up(inline_cursor, 16)
    ms_off = fvf_off + len(rt['fvf_bytes'])
    txs_off = align_up(ms_off + len(rt['ms_bytes']), 16)

    txs_size = align_up(
        0x70 + (1 if shadow_plane_bc7 is not None else 0) * (0x48 + 0x30) + len(sampler_rels) * 0x18,
        16,
    )
    p110_off = align_up(txs_off + txs_size, 16)
    p118_off = align_up(p110_off + len(rt['shs_cpu']), 16)
    p120_off = align_up(p118_off + len(rt['p118_bytes']), 16)
    # 0-bone skeleton: 40 bytes (0x28), followed by 0-bone p138, empty p150 (0x30), and p160 (0x40)
    p138_off = align_up(p120_off + 0x28, 16)
    p150_off = align_up(p138_off + len(ZERO_BONE_P138), 16)
    p160_off = align_up(p150_off + 0x30, 16)
    p188_off = p160_off + 0x40
    hdr08 = align_up(p188_off + (0xA0 if is_body else 0), 256)

    # 4. Compute exact GPU section offsets (>= hdr08)
    gpu_buf = bytearray()
    mesh_gpu_offs: Dict[int, Tuple[int, int]] = {}
    shared_vb_ib_cache: Dict[int, Tuple[int, int]] = {}
    for mi, ms in enumerate(mesh_specs):
        if ms['inline_cpu']:
            mesh_gpu_offs[mi] = inline_voffs[mi]
            continue
        sk = ms.get('share_gpu_from')
        if sk is not None and sk in shared_vb_ib_cache:
            mesh_gpu_offs[mi] = shared_vb_ib_cache[sk]
            continue
        voff = hdr08 + align_up(len(gpu_buf), 16)
        pad_v = voff - (hdr08 + len(gpu_buf))
        if pad_v:
            gpu_buf.extend(b'\x00' * pad_v)
        gpu_buf.extend(ms['vb'])
        ioff = hdr08 + align_up(len(gpu_buf), 16)
        pad_i = ioff - (hdr08 + len(gpu_buf))
        if pad_i:
            gpu_buf.extend(b'\x00' * pad_i)
        gpu_buf.extend(ms['ib'])
        mesh_gpu_offs[mi] = (voff, ioff)
        shared_vb_ib_cache[mi] = (voff, ioff)

    sp_gpu_off = 0
    if shadow_plane_bc7 is not None:
        sp_gpu_off = hdr08 + align_up(len(gpu_buf), 256)
        pad_sp = sp_gpu_off - (hdr08 + len(gpu_buf))
        if pad_sp:
            gpu_buf.extend(b'\x00' * pad_sp)
        gpu_buf.extend(shadow_plane_bc7)

    new_gpu_code_start = hdr08 + align_up(len(gpu_buf), 256)
    pad_sh = new_gpu_code_start - (hdr08 + len(gpu_buf))
    if pad_sh:
        gpu_buf.extend(b'\x00' * pad_sh)
    gpu_buf.extend(rt['shs_gpu_code'])

    total_unaligned = hdr08 + len(gpu_buf)
    gpu_end_pad = align_up(total_unaligned, 256) - total_unaligned
    if gpu_end_pad:
        gpu_buf.extend(b'\x00' * gpu_end_pad)
    hdr0c = len(gpu_buf)

    # 5. Assemble CPU buffer
    cpu = bytearray(hdr08)
    struct.pack_into('<4sIII', cpu, 0x00, b'4LDM', 0x25, hdr08, hdr0c)
    struct.pack_into('<Q', cpu, 0x18, hdr08)
    struct.pack_into('<IIiIII', cpu, 0x20, rt['hdr_u20'], len(str_bytes), -d0_size, model_cnt, model_cnt, mesh_cnt)
    struct.pack_into('<IIII', cpu, 0x3C, rt['fvf_cnt'], draw_slot_cnt, 0, 0)
    struct.pack_into('<IIIII', cpu, 0x50, rt['p118_cnt'], 1, 0x1C, 4, 0x10)
    struct.pack_into('<I', cpu, 0x80, 0xFFFFFFFF)

    struct.pack_into('<QQQQ', cpu, 0xC8, str_off, pD0, model_tbl_off, model_name_tbl_off)
    struct.pack_into('<Q', cpu, 0xE8, mesh_tbl_off)
    struct.pack_into('<QQQQ', cpu, 0xF8, fvf_off, ms_off, txs_off, p110_off)
    struct.pack_into('<QQ', cpu, 0x118, p118_off, p120_off)
    struct.pack_into('<Q', cpu, 0x138, p138_off)
    struct.pack_into('<QQ', cpu, 0x150, p150_off, 0)
    struct.pack_into('<Q', cpu, 0x160, p160_off)

    # Strings
    cpu[str_off : str_off + len(str_bytes)] = str_bytes

    # The lookup table is sorted by ASCII name, independently of model order.
    for i, (mn, midx) in enumerate(sorted((name, j) for j, name in enumerate(model_names_ordered))):
        struct.pack_into('<II', cpu, model_name_tbl_off + i * 8, model_name_rels[mn], midx)

    # Models + VM + bboxes
    for midx, mn in enumerate(model_names_ordered):
        mo = model_tbl_off + midx * 0x58
        key = midx if race_wheel else mn
        u0_def, _, u2c_def, (h38, h3c) = rt['model_records'][midx][1] if race_wheel else rt['model_meta'][mn]
        dlist = model_draws.get(key, [])
        if dlist:
            bmin, bmax = model_bounds[key]
            sr, sx, sy, sz = _bounding_sphere(bmin, bmax)
            u0 = u0_def if u0_def != 0x0C0 else 0x660
            bb_abs = vm_base_off + model_bb_rel[midx]
            entries = len(body_entries) // 4 if mn == 'GTBE_BODY' else 0
            struct.pack_into('<IffffIIIII', cpu, mo, u0, sr, sx, sy, sz, 0xFFFF0000, vm_sizes[midx], 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
            struct.pack_into('<IIfIII', cpu, mo + 0x28, entries, u2c_def, float(len(dlist)), 0, h38, h3c)
            struct.pack_into('<QQQ', cpu, mo + 0x40, vm_base_off + model_vm_rel[midx], bb_abs, bb_abs + 96 if entries else 0)
        else:
            struct.pack_into('<IffffIIIII', cpu, mo, 0x0C0, 0.0, 0.0, 0.0, 0.0, 0xFFFF0000, vm_sizes[midx], 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
            struct.pack_into('<IIfIII', cpu, mo + 0x28, 0, 0, 0.0, 0, h38, h3c)
            struct.pack_into('<QQQ', cpu, mo + 0x40, vm_base_off + model_vm_rel[midx], 0, 0)

        vm = vm_blobs[midx]
        vabs = vm_base_off + model_vm_rel[midx]
        cpu[vabs : vabs + len(vm)] = vm
        bb = bb_blobs[midx]
        if bb is not None and model_bb_rel[midx] is not None:
            babs = vm_base_off + model_bb_rel[midx]
            cpu[babs : babs + len(bb)] = bb

    # Meshes & inline data
    for mi, ms in enumerate(mesh_specs):
        base = mesh_tbl_off + mi * 0x80
        aux = mesh_aux_off + mi * 0xA0
        p0_off = aux
        p3_off = aux + 96
        p4_off = aux + 144

        ni = int(ms['idx_cnt'])
        nv = int(ms['vtx_cnt'])
        vsz = len(ms['vb'])
        isz = int(ms['isz'])
        voff, ioff = mesh_gpu_offs[mi]

        struct.pack_into('<IIII', cpu, base + 0x00, ms['flags'], ms['slot'], ms['fvf_idx'], 0xFFFFFFFF)
        struct.pack_into('<II', cpu, base + 0x10, 0, 0xFFFF0000 | (ms['t4_tbl'] & 0xFFFF))
        struct.pack_into('<7I', cpu, base + 0x24, 1, 4, 0x10000, ni, 4, 0x10000, ni)
        struct.pack_into('<5Q', cpu, base + 0x58, p0_off, 0, 0, p3_off, p4_off)

        cpu[p0_off : p0_off + 96] = _pack_corners_96(ms['bbox_min'], ms['bbox_max'])
        struct.pack_into('<IIIIIIQQ', cpu, p3_off, nv, nv, ni, 0, vsz, isz, voff, ioff)
        struct.pack_into('<4I', cpu, p4_off, 0, 0, ni, 0)

        if ms['inline_cpu']:
            cpu[voff : voff + vsz] = ms['vb']
            cpu[ioff : ioff + len(ms['ib'])] = ms['ib']

    # FVF table
    fvf_reloc = _relocate_fvf_table(rt['fvf_bytes'], rt['fvf_cnt'], rt['old_fvf_off'], fvf_off)
    cpu[fvf_off : fvf_off + len(fvf_reloc)] = fvf_reloc

    # Relocated mat_set + material customization
    ms_reloc = _relocate_mat_set(rt['ms_bytes'], rt['old_ms_off'], rt['old_txs_off'], ms_off, str_off)
    if customize_mat_set_fn is not None:
        customize_mat_set_fn(ms_reloc, ms_off)
    cpu[ms_off : ms_off + len(ms_reloc)] = ms_reloc

    # TXS3
    sp_tex = (shadow_plane_tex_name_rel, sp_gpu_off) if (shadow_plane_bc7 is not None and shadow_plane_tex_name_rel is not None) else None
    txs_bytes = _build_txs3_section(txs_off, hdr08, sampler_rels, str_off, shadow_plane_tex=sp_tex)
    cpu[txs_off : txs_off + len(txs_bytes)] = txs_bytes

    # 2SHS
    shs_reloc = _relocate_2shs(
        rt['shs_cpu'],
        rt['old_p110'],
        rt['old_p118'],
        rt['old_gpu_code_start'],
        p110_off,
        hdr08,
        new_gpu_code_start,
    )
    cpu[p110_off : p110_off + len(shs_reloc)] = shs_reloc

    # p118
    p118_reloc = _relocate_p118(rt, p118_off, str_off, p118_ext_rels)
    cpu[p118_off : p118_off + len(p118_reloc)] = p118_reloc

    # 0-bone skeleton p120
    struct.pack_into('<IIII', cpu, p120_off, 0, 0, 0xFFFF0000, 0)

    # 0-bone p138 & empty p150 header (0 entries, valid non-null tail pointers)
    cpu[p138_off : p138_off + len(ZERO_BONE_P138)] = ZERO_BONE_P138
    tail = p150_off + 0x30
    struct.pack_into('<HH4xQQQQ', cpu, p150_off, 0, 0, tail, tail, 0, tail)

    # Stock bodies without a .sepdat (e.g. car/0020/0046) still have a
    # streaming manifest with one empty chunk. Wheels omit this section.
    if is_body:
        struct.pack_into('<Q', cpu, 0x188, p188_off)
        struct.pack_into('<5I', cpu, p188_off, 0, 1, 1, 1, 0)
        struct.pack_into('<3Q', cpu, p188_off + 0x20, p188_off + 0x60, p188_off + 0x70, p188_off + 0x80)
        struct.pack_into('<II', cpu, p188_off + 0x60, 0, 1)

    return bytes(cpu) + bytes(gpu_buf)


def _replace_texture_materials(
    ms: bytearray, ms_off: int, *, fallback_rm: int, keep: set[int],
) -> None:
    """Replace whole binding records without writing through potentially aliased tptrs."""
    count = struct.unpack_from('<I', ms, 0x0C)[0]
    mats, layouts = struct.unpack_from('<QQ', ms, 0x48)
    mats -= ms_off
    # FWRKR initializes even undrawn materials using the *layout's* counts.
    # The FWRKR null read in hq/body matched mat[2] and its textured p50 layout.
    src = mats + fallback_rm * 0x30
    clean = ms[src : src + 0x30]
    layout = struct.unpack_from('<H', clean, 8)[0]
    nt, ns = struct.unpack_from('<HH', ms, layouts - ms_off + layout * 0x28 + 0x0E)
    if nt or ns or any(clean[0x0E:0x18]):
        raise ValueError(f'Fallback mat[{fallback_rm}] must not require textures or samplers')
    for rm in range(count):
        mo = mats + rm * 0x30
        if rm not in keep and (ms[mo + 14] or ms[mo + 15]):
            # Include shader, counts, render state and the matching uniform pointer.
            # In race/body some original tptrs overlap a live PBR uniform's tail.
            ms[mo : mo + 0x30] = clean


def _customize_body_mat_set(
    ms_reloc: bytearray,
    ms_off: int,
    old_ms_off: int,
    slot_meta: Dict[int, dict],
    tpl_slots: Dict[str, int],
    proxy_slots: Dict[str, int],
    palette: dict,
    *,
    is_race: bool,
    shadow_plane_rm: int,
    mat_tptrs_orig: Sequence[int],
    paint_style: str,
) -> None:
    """Configure clean PBR/glass/light/shadow materials inside relocated mat_set & clear all unused tex refs."""
    delta = ms_off - old_ms_off
    p_mats = struct.unpack_from('<Q', ms_reloc, 0x48)[0] - ms_off

    shared_tptr_new = (mat_tptrs_orig[slot_meta[tpl_slots['paint']]['rm']] + delta) if not is_race else 0

    active_rms = {slot_meta[s]['rm'] for s in tpl_slots.values()} | {slot_meta[s]['rm'] for s in proxy_slots.values()}

    # Fake minimal dummy header view so existing material helpers work cleanly on ms_reloc
    def _m_off(rm: int) -> int:
        return p_mats + rm * 0x30

    for bname, s_idx in tpl_slots.items():
        rm = slot_meta[s_idx]['rm']
        rgb, metallic, rough = palette[bname]
        mo = _m_off(rm)
        dws = struct.unpack_from('<12I', ms_reloc, mo)
        u_rel = dws[6] - ms_off
        assert 0 < u_rel < len(ms_reloc), f'Invalid uptr for rm={rm}'
        if is_race:
            struct.pack_into('<I', ms_reloc, mo + 8, 0x4A)
            struct.pack_into(
                '<5f3I', ms_reloc, u_rel,
                float(rgb[0]), float(rgb[1]), float(rgb[2]), float(metallic), float(rough), 0, 0, 0,
            )
        else:
            if bname == 'glass':
                ms_reloc[u_rel : u_rel + 0x40] = b'\x00' * 0x40
                struct.pack_into(
                    '<9f', ms_reloc, u_rel + 0x40,
                    0.58 if paint_style == 'charcoal' else 0.62,
                    float(rgb[0]), float(rgb[1]), float(rgb[2]),
                    0.10, 0.12, 0.16, 1.0, 0.75,
                )
            elif bname == 'light':
                struct.pack_into('<5f', ms_reloc, u_rel, float(rgb[0]), float(rgb[1]), float(rgb[2]), float(metallic), float(rough))
            else:
                struct.pack_into('<4I', ms_reloc, mo + 8, 0x67, 0x00020000, int(shared_tptr_new), 0)
                ms_reloc[u_rel : u_rel + 0x40] = b'\x00' * 0x40
                struct.pack_into(
                    '<6f', ms_reloc, u_rel + 0x40,
                    float(rgb[0]), float(rgb[1]), float(rgb[2]), float(metallic), 0.60, float(rough),
                )

    _replace_texture_materials(ms_reloc, ms_off, fallback_rm=0, keep=active_rms)
    # The only local texture is ShadowPlane. Leave its sampler and the engine's
    # shared dirt/water map sentinels on HQ paint and glass untouched.
    mo = _m_off(shadow_plane_rm)
    nt, ns, tptr = struct.unpack_from('<BBQ', ms_reloc, mo + 14)
    t_rel = tptr - ms_off
    if (nt, ns) != (1, 1) or not 0 < t_rel <= len(ms_reloc) - 8:
        raise ValueError('Invalid ShadowPlane texture/sampler binding')
    struct.pack_into('<I', ms_reloc, t_rel, 0)


def build_standalone_body_mdl4(
    shader_source_bytes: bytes,
    exterior_glb_path: str,
    materials_json_path: str,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float = 0.30,
    paint_style: str = 'charcoal',
    *,
    is_race: bool = False,
) -> Tuple[bytes, dict]:
    """Build a 100% donor-free 11-mesh 4LDM v0x25 body model (`hq/body` or `race/body`)."""
    rt = extract_shader_runtime(shader_source_bytes)
    buckets = mdl4_compiler.load_glb_buckets(
        exterior_glb_path,
        materials_json_path,
        front_z=front_z,
        rear_z=rear_z,
        half_tread_f=half_tread_f,
        half_tread_r=half_tread_r,
        hub_y=hub_y,
    )
    palette = mdl4_compiler._PAINT_PALETTES.get(paint_style, mdl4_compiler._PAINT_PALETTES['charcoal'])
    tpl_slots = RACE_BODY_TEMPLATE_SLOTS if is_race else HQ_BODY_TEMPLATE_SLOTS
    proxy_slots = RACE_PROXY_TEMPLATE_SLOTS if is_race else HQ_PROXY_TEMPLATE_SLOTS
    slot_meta = rt['slot_meta']
    fvfs = rt['fvfs']

    all_pos, _all_nrm, _all_uv, all_idx = mdl4_compiler._merge_bucket_geometry(buckets)
    gmin = [float(x) for x in all_pos.min(axis=0).tolist()]
    gmax = [float(x) for x in all_pos.max(axis=0).tolist()]

    # Build 11 clean meshes: 0..5 body buckets, 6..10 procedural proxies
    mesh_specs: List[dict] = []
    body_draws: List[Tuple[int, int]] = []
    ss_draws: List[Tuple[int, int]] = []
    total_tris = 0
    total_verts = 0

    bucket_order = ('paint', 'metal_chrome', 'dark_trim', 'red_accent', 'glass', 'light')
    draw_slot_counter = 0

    for bname in bucket_order:
        meta = slot_meta[tpl_slots[bname]]
        fvf = fvfs[meta['fvf_idx']]
        mi = len(mesh_specs)
        if bname in buckets:
            pos, nrm, uv, idx = buckets[bname]
            vb = mdl4_compiler.pack_vertices_for_fvf(fvf, pos, nrm, uv, idx)
            use_u32 = len(pos) > 65535
            ib = idx.astype(np.uint32 if use_u32 else np.uint16).tobytes()
            isz = len(idx) * (4 if use_u32 else 2)
            bmin_m = [float(x) for x in pos.min(axis=0).tolist()]
            bmax_m = [float(x) for x in pos.max(axis=0).tolist()]
            mesh_specs.append({
                'slot': meta['slot'], 'fvf_idx': meta['fvf_idx'], 'flags': meta['flags'], 't4_tbl': meta['t4_tbl'],
                'vb': vb, 'ib': ib, 'idx_cnt': len(idx), 'vtx_cnt': len(pos), 'isz': isz,
                'bbox_min': bmin_m, 'bbox_max': bmax_m, 'inline_cpu': False,
            })
            body_draws.append((mi, draw_slot_counter))
            draw_slot_counter += 1
            if bname == 'paint':
                ss_draws.append((mi, draw_slot_counter))
                draw_slot_counter += 1
            total_tris += len(idx) // 3
            total_verts += len(pos)
        else:
            # Tiny 1-tri placeholder kept outside VM draw calls
            mesh_specs.append({
                'slot': meta['slot'], 'fvf_idx': meta['fvf_idx'], 'flags': meta['flags'], 't4_tbl': meta['t4_tbl'],
                'vb': b'\x00' * fvf.stride1 * 3, 'ib': b'\x00' * 6, 'idx_cnt': 0, 'vtx_cnt': 0, 'isz': 0,
                'bbox_min': [0.0, 0.0, 0.0], 'bbox_max': [0.0, 0.0, 0.0], 'inline_cpu': False,
            })

    # Mesh 6: GTBE_SHADOW_BOX (our car's merged exterior silhouette)
    sb_meta = slot_meta[proxy_slots['shadow_box']]
    sb_fvf = fvfs[sb_meta['fvf_idx']]
    sb_vb = _pack_pos_only(all_pos, sb_fvf)
    sb_u32 = len(all_pos) > 65535
    sb_ib = all_idx.astype(np.uint32 if sb_u32 else np.uint16).tobytes()
    mesh_specs.append({
        'slot': sb_meta['slot'], 'fvf_idx': sb_meta['fvf_idx'], 'flags': sb_meta['flags'], 't4_tbl': sb_meta['t4_tbl'],
        'vb': sb_vb, 'ib': sb_ib, 'idx_cnt': len(all_idx), 'vtx_cnt': len(all_pos), 'isz': len(sb_ib),
        'bbox_min': gmin, 'bbox_max': gmax, 'inline_cpu': False,
    })
    sbox_mi = 6
    sbox_draws = [(sbox_mi, draw_slot_counter)]
    draw_slot_counter += 1

    # Mesh 7: GTBE_SHADOW_PLANE (procedural ground quad + BC7 texture)
    sp_pos, _sp_nrm, sp_uv, sp_idx = _make_shadow_plane_geometry(gmin, gmax, xz_margin=1.10)
    sp_meta = slot_meta[proxy_slots['shadow_plane']]
    sp_fvf = fvfs[sp_meta['fvf_idx']]
    sp_vb = mdl4_compiler.pack_vertices_for_fvf(sp_fvf, sp_pos, _sp_nrm, sp_uv, sp_idx)
    sp_ib = sp_idx.astype(np.uint16).tobytes()
    sp_bmin = [float(x) for x in sp_pos.min(axis=0).tolist()]
    sp_bmax = [float(x) for x in sp_pos.max(axis=0).tolist()]
    mesh_specs.append({
        'slot': sp_meta['slot'], 'fvf_idx': sp_meta['fvf_idx'], 'flags': sp_meta['flags'], 't4_tbl': sp_meta['t4_tbl'],
        'vb': sp_vb, 'ib': sp_ib, 'idx_cnt': len(sp_idx), 'vtx_cnt': len(sp_pos), 'isz': len(sp_ib),
        'bbox_min': sp_bmin, 'bbox_max': sp_bmax, 'inline_cpu': False,
    })
    splane_mi = 7
    splane_draws = [(splane_mi, draw_slot_counter)]
    draw_slot_counter += 1

    # Inner conservative core box for SS_SHADOW_BOX, OCCLUSION_MAIN (CPU-inline!), & OCCLUSION
    core_min = [gmin[0] * 0.65, 0.12, gmin[2] * 0.65]
    core_max = [gmax[0] * 0.65, max(0.45, gmax[1] * 0.72), gmax[2] * 0.65]

    # Mesh 8: GTBE_SS_SHADOW_BOX (inward box with zero RGB colorSet1)
    ssb_pos, ssb_idx = _make_box_geometry(core_min, core_max, inward=True)
    ssb_meta = slot_meta[proxy_slots['ss_shadow_box']]
    ssb_vb = _pack_pos_only(ssb_pos, fvfs[ssb_meta['fvf_idx']], black_colorset1=True)
    ssb_ib = ssb_idx.astype(np.uint16).tobytes()
    mesh_specs.append({
        'slot': ssb_meta['slot'], 'fvf_idx': ssb_meta['fvf_idx'], 'flags': ssb_meta['flags'], 't4_tbl': ssb_meta['t4_tbl'],
        'vb': ssb_vb, 'ib': ssb_ib, 'idx_cnt': len(ssb_idx), 'vtx_cnt': len(ssb_pos), 'isz': len(ssb_ib),
        'bbox_min': core_min, 'bbox_max': core_max, 'inline_cpu': False,
    })
    ssbox_mi = 8
    ssbox_draws = [(ssbox_mi, draw_slot_counter)]
    draw_slot_counter += 1

    # Mesh 9: GTBE_OCCLUSION_MAIN (outward core box stored inline < hdr08)
    occ_pos, occ_idx = _make_box_geometry(core_min, core_max, inward=False)
    occm_meta = slot_meta[proxy_slots['occ_main']]
    occm_vb = _pack_pos_only(occ_pos, fvfs[occm_meta['fvf_idx']])
    occm_ib = occ_idx.astype(np.uint16).tobytes()
    mesh_specs.append({
        'slot': occm_meta['slot'], 'fvf_idx': occm_meta['fvf_idx'], 'flags': occm_meta['flags'], 't4_tbl': occm_meta['t4_tbl'],
        'vb': occm_vb, 'ib': occm_ib, 'idx_cnt': len(occ_idx), 'vtx_cnt': len(occ_pos), 'isz': len(occm_ib),
        'bbox_min': core_min, 'bbox_max': core_max, 'inline_cpu': True,
    })
    occm_mi = 9
    occm_draws = [(occm_mi, draw_slot_counter)]
    draw_slot_counter += 1

    # Mesh 10: GTBE_OCCLUSION
    occ_meta = slot_meta[proxy_slots['occ']]
    occ_vb = _pack_pos_only(occ_pos, fvfs[occ_meta['fvf_idx']])
    occ_ib = occ_idx.astype(np.uint16).tobytes()
    mesh_specs.append({
        'slot': occ_meta['slot'], 'fvf_idx': occ_meta['fvf_idx'], 'flags': occ_meta['flags'], 't4_tbl': occ_meta['t4_tbl'],
        'vb': occ_vb, 'ib': occ_ib, 'idx_cnt': len(occ_idx), 'vtx_cnt': len(occ_pos), 'isz': len(occ_ib),
        'bbox_min': core_min, 'bbox_max': core_max, 'inline_cpu': False,
    })
    occ_mi = 10
    occ_draws = [(occ_mi, draw_slot_counter)]
    draw_slot_counter += 1

    model_draws = {
        'GTBE_BODY': body_draws,
        'GTBE_SHADOW_BOX': sbox_draws,
        'GTBE_SHADOW_PLANE': splane_draws,
        'GTBE_SS_BODY': ss_draws,
        'GTBE_SS_SHADOW_BOX': ssbox_draws,
        'GTBE_OCCLUSION': occ_draws,
        'GTBE_OCCLUSION_MAIN': occm_draws,
    }
    model_bounds = {
        'GTBE_BODY': (gmin, gmax),
        'GTBE_SHADOW_BOX': (gmin, gmax),
        'GTBE_SHADOW_PLANE': (sp_bmin, sp_bmax),
        'GTBE_SS_BODY': (gmin, gmax),
        'GTBE_SS_SHADOW_BOX': (core_min, core_max),
        'GTBE_OCCLUSION': (core_min, core_max),
        'GTBE_OCCLUSION_MAIN': (core_min, core_max),
    }

    str_pool = _StringPool(rt['str_bytes'])
    sp_name_rel = str_pool.get_or_add('ShadowPlane_procedural.png')
    sp_bc7 = _build_shadow_plane_bc7_128x256()

    shadow_plane_rm = slot_meta[proxy_slots['shadow_plane']]['rm']

    def _custom_ms(ms_reloc: bytearray, new_ms_off: int) -> None:
        _customize_body_mat_set(
            ms_reloc,
            new_ms_off,
            rt['old_ms_off'],
            slot_meta,
            tpl_slots,
            proxy_slots,
            palette,
            is_race=is_race,
            shadow_plane_rm=shadow_plane_rm,
            mat_tptrs_orig=rt['mat_tptrs_orig'],
            paint_style=paint_style,
        )

    out_bytes = _assemble_mdl4(
        rt,
        str_pool,
        BODY_MODEL_NAMES_ORDERED,
        model_draws,
        model_bounds,
        mesh_specs,
        is_body=True,
        shadow_plane_bc7=sp_bc7,
        shadow_plane_tex_name_rel=sp_name_rel,
        customize_mat_set_fn=_custom_ms,
    )

    stats = {
        'buckets': {k: int(len(v[3]) // 3) for k, v in buckets.items()},
        'total_tris': total_tris,
        'total_verts': total_verts,
        'bbox_min': gmin,
        'bbox_max': gmax,
        'output_size': len(out_bytes),
        'paint_style': paint_style,
        'mode': 'standalone_4ldm_race' if is_race else 'standalone_4ldm_v2',
        'mesh_count': len(mesh_specs),
    }
    return out_bytes, stats


def build_standalone_hq_wheel_mdl4(
    wheel_shader_source_bytes: bytes,
    wheel_glb_path: str,
) -> Tuple[bytes, dict]:
    """Build a 100% donor-free 12-mesh 4LDM v0x25 wheel binary (`hq/wheel`) with 0 bones & 0 textures."""
    rt = extract_shader_runtime(wheel_shader_source_bytes)
    (f_pos, f_nrm, f_uv, f_idx), (r_pos, r_nrm, r_uv, r_idx) = mdl4_compiler.load_wheel_front_rear(wheel_glb_path)
    slot_meta = rt['slot_meta']
    fvfs = rt['fvfs']

    # The original outer layout requires three local combined maps. Use the
    # textureless variant of slot 15 (FVF[5], material 8) in the fixed outer slot.
    m_in = slot_meta[0]
    m_out = dict(slot_meta[1], fvf_idx=slot_meta[15]['fvf_idx'])
    m_sh = slot_meta[27]
    fvf_in = fvfs[m_in['fvf_idx']]
    fvf_out = fvfs[m_out['fvf_idx']]
    fvf_sh = fvfs[m_sh['fvf_idx']]

    f_vb_in = mdl4_compiler.pack_vertices_for_fvf(fvf_in, f_pos, f_nrm, f_uv, f_idx)
    f_vb_out = mdl4_compiler.pack_vertices_for_fvf(fvf_out, f_pos, f_nrm, f_uv, f_idx)
    f_u32 = len(f_pos) > 65535
    f_ib = f_idx.astype(np.uint32 if f_u32 else np.uint16).tobytes()
    f_bmin = [float(x) for x in f_pos.min(axis=0).tolist()]
    f_bmax = [float(x) for x in f_pos.max(axis=0).tolist()]

    r_vb_in = mdl4_compiler.pack_vertices_for_fvf(fvf_in, r_pos, r_nrm, r_uv, r_idx)
    r_vb_out = mdl4_compiler.pack_vertices_for_fvf(fvf_out, r_pos, r_nrm, r_uv, r_idx)
    r_u32 = len(r_pos) > 65535
    r_ib = r_idx.astype(np.uint32 if r_u32 else np.uint16).tobytes()
    r_bmin = [float(x) for x in r_pos.min(axis=0).tolist()]
    r_bmax = [float(x) for x in r_pos.max(axis=0).tolist()]

    f_sh_pos, f_sh_idx = _make_wheel_shadow_geometry(f_pos)
    f_sh_vb = _pack_pos_only(f_sh_pos, fvf_sh)
    f_sh_ib = f_sh_idx.astype(np.uint16).tobytes()
    f_sh_bmin = [float(x) for x in f_sh_pos.min(axis=0).tolist()]
    f_sh_bmax = [float(x) for x in f_sh_pos.max(axis=0).tolist()]

    r_sh_pos, r_sh_idx = _make_wheel_shadow_geometry(r_pos)
    r_sh_vb = _pack_pos_only(r_sh_pos, fvf_sh)
    r_sh_ib = r_sh_idx.astype(np.uint16).tobytes()
    r_sh_bmin = [float(x) for x in r_sh_pos.min(axis=0).tolist()]
    r_sh_bmax = [float(x) for x in r_sh_pos.max(axis=0).tolist()]

    mesh_specs = [
        # Front-left (0: inner, 1: outer)
        {'slot': m_in['slot'], 'fvf_idx': m_in['fvf_idx'], 'flags': m_in['flags'], 't4_tbl': m_in['t4_tbl'], 'vb': f_vb_in, 'ib': f_ib, 'idx_cnt': len(f_idx), 'vtx_cnt': len(f_pos), 'isz': len(f_ib), 'bbox_min': f_bmin, 'bbox_max': f_bmax, 'inline_cpu': False},
        {'slot': m_out['slot'], 'fvf_idx': m_out['fvf_idx'], 'flags': m_out['flags'], 't4_tbl': m_out['t4_tbl'], 'vb': f_vb_out, 'ib': f_ib, 'idx_cnt': len(f_idx), 'vtx_cnt': len(f_pos), 'isz': len(f_ib), 'bbox_min': f_bmin, 'bbox_max': f_bmax, 'inline_cpu': False},
        # Front-right (2: inner sharing 0, 3: outer sharing 1)
        {'slot': m_in['slot'], 'fvf_idx': m_in['fvf_idx'], 'flags': m_in['flags'], 't4_tbl': m_in['t4_tbl'], 'vb': f_vb_in, 'ib': f_ib, 'idx_cnt': len(f_idx), 'vtx_cnt': len(f_pos), 'isz': len(f_ib), 'bbox_min': f_bmin, 'bbox_max': f_bmax, 'inline_cpu': False, 'share_gpu_from': 0},
        {'slot': m_out['slot'], 'fvf_idx': m_out['fvf_idx'], 'flags': m_out['flags'], 't4_tbl': m_out['t4_tbl'], 'vb': f_vb_out, 'ib': f_ib, 'idx_cnt': len(f_idx), 'vtx_cnt': len(f_pos), 'isz': len(f_ib), 'bbox_min': f_bmin, 'bbox_max': f_bmax, 'inline_cpu': False, 'share_gpu_from': 1},
        # Rear-left (4: inner, 5: outer)
        {'slot': m_in['slot'], 'fvf_idx': m_in['fvf_idx'], 'flags': m_in['flags'], 't4_tbl': m_in['t4_tbl'], 'vb': r_vb_in, 'ib': r_ib, 'idx_cnt': len(r_idx), 'vtx_cnt': len(r_pos), 'isz': len(r_ib), 'bbox_min': r_bmin, 'bbox_max': r_bmax, 'inline_cpu': False},
        {'slot': m_out['slot'], 'fvf_idx': m_out['fvf_idx'], 'flags': m_out['flags'], 't4_tbl': m_out['t4_tbl'], 'vb': r_vb_out, 'ib': r_ib, 'idx_cnt': len(r_idx), 'vtx_cnt': len(r_pos), 'isz': len(r_ib), 'bbox_min': r_bmin, 'bbox_max': r_bmax, 'inline_cpu': False},
        # Rear-right (6: inner sharing 4, 7: outer sharing 5)
        {'slot': m_in['slot'], 'fvf_idx': m_in['fvf_idx'], 'flags': m_in['flags'], 't4_tbl': m_in['t4_tbl'], 'vb': r_vb_in, 'ib': r_ib, 'idx_cnt': len(r_idx), 'vtx_cnt': len(r_pos), 'isz': len(r_ib), 'bbox_min': r_bmin, 'bbox_max': r_bmax, 'inline_cpu': False, 'share_gpu_from': 4},
        {'slot': m_out['slot'], 'fvf_idx': m_out['fvf_idx'], 'flags': m_out['flags'], 't4_tbl': m_out['t4_tbl'], 'vb': r_vb_out, 'ib': r_ib, 'idx_cnt': len(r_idx), 'vtx_cnt': len(r_pos), 'isz': len(r_ib), 'bbox_min': r_bmin, 'bbox_max': r_bmax, 'inline_cpu': False, 'share_gpu_from': 5},
        # Shadows (8: FL, 9: FR sharing 8, 10: RL, 11: RR sharing 10)
        {'slot': m_sh['slot'], 'fvf_idx': m_sh['fvf_idx'], 'flags': m_sh['flags'], 't4_tbl': m_sh['t4_tbl'], 'vb': f_sh_vb, 'ib': f_sh_ib, 'idx_cnt': len(f_sh_idx), 'vtx_cnt': len(f_sh_pos), 'isz': len(f_sh_ib), 'bbox_min': f_sh_bmin, 'bbox_max': f_sh_bmax, 'inline_cpu': False},
        {'slot': m_sh['slot'], 'fvf_idx': m_sh['fvf_idx'], 'flags': m_sh['flags'], 't4_tbl': m_sh['t4_tbl'], 'vb': f_sh_vb, 'ib': f_sh_ib, 'idx_cnt': len(f_sh_idx), 'vtx_cnt': len(f_sh_pos), 'isz': len(f_sh_ib), 'bbox_min': f_sh_bmin, 'bbox_max': f_sh_bmax, 'inline_cpu': False, 'share_gpu_from': 8},
        {'slot': m_sh['slot'], 'fvf_idx': m_sh['fvf_idx'], 'flags': m_sh['flags'], 't4_tbl': m_sh['t4_tbl'], 'vb': r_sh_vb, 'ib': r_sh_ib, 'idx_cnt': len(r_sh_idx), 'vtx_cnt': len(r_sh_pos), 'isz': len(r_sh_ib), 'bbox_min': r_sh_bmin, 'bbox_max': r_sh_bmax, 'inline_cpu': False},
        {'slot': m_sh['slot'], 'fvf_idx': m_sh['fvf_idx'], 'flags': m_sh['flags'], 't4_tbl': m_sh['t4_tbl'], 'vb': r_sh_vb, 'ib': r_sh_ib, 'idx_cnt': len(r_sh_idx), 'vtx_cnt': len(r_sh_pos), 'isz': len(r_sh_ib), 'bbox_min': r_sh_bmin, 'bbox_max': r_sh_bmax, 'inline_cpu': False, 'share_gpu_from': 10},
    ]

    model_draws = {
        'FIX1_wheel_front_left|FIX': [(0, 0), (1, 1)],
        'FIX2_wheel_front_right|FIX': [(2, 2), (3, 3)],
        'FIX3_wheel_rear_left|FIX': [(4, 4), (5, 5)],
        'FIX4_wheel_rear_right|FIX': [(6, 6), (7, 7)],
        'FIX1_wheel_shadow_front_left|FIX': [(8, 8)],
        'FIX2_wheel_shadow_front_right|FIX': [(9, 9)],
        'FIX3_wheel_shadow_rear_left|FIX': [(10, 10)],
        'FIX4_wheel_shadow_rear_right|FIX': [(11, 11)],
    }
    model_bounds = {
        'FIX1_wheel_front_left|FIX': (f_bmin, f_bmax),
        'FIX2_wheel_front_right|FIX': (f_bmin, f_bmax),
        'FIX3_wheel_rear_left|FIX': (r_bmin, r_bmax),
        'FIX4_wheel_rear_right|FIX': (r_bmin, r_bmax),
        'FIX1_wheel_shadow_front_left|FIX': (f_sh_bmin, f_sh_bmax),
        'FIX2_wheel_shadow_front_right|FIX': (f_sh_bmin, f_sh_bmax),
        'FIX3_wheel_shadow_rear_left|FIX': (r_sh_bmin, r_sh_bmax),
        'FIX4_wheel_shadow_rear_right|FIX': (r_sh_bmin, r_sh_bmax),
    }

    str_pool = _StringPool(rt['str_bytes'])

    def _clear_wheel_tex(ms_reloc: bytearray, new_ms_off: int) -> None:
        _replace_texture_materials(ms_reloc, new_ms_off, fallback_rm=8, keep=set())
        # The untextured flake shader has five leading parameters before its
        # base colour. Use neutral silver for the GT5 wheels.
        mats = struct.unpack_from('<Q', ms_reloc, 0x48)[0] - new_ms_off
        outer = mats + m_out['rm'] * 0x30
        uniforms = struct.unpack_from('<Q', ms_reloc, outer + 0x18)[0] - new_ms_off
        struct.pack_into('<3f', ms_reloc, uniforms + 20, 0.42, 0.43, 0.45)

    out_bytes = _assemble_mdl4(
        rt,
        str_pool,
        WHEEL_MODEL_NAMES_ORDERED,
        model_draws,
        model_bounds,
        mesh_specs,
        is_body=False,
        shadow_plane_bc7=None,
        customize_mat_set_fn=_clear_wheel_tex,
    )

    front_tris = int(len(f_idx) // 3)
    rear_tris = int(len(r_idx) // 3)
    return out_bytes, {
        'wheel_tris': front_tris,
        'wheel_front_tris': front_tris,
        'wheel_rear_tris': rear_tris,
        'wheel_verts': int(len(f_pos)),
        'output_size': len(out_bytes),
        'mesh_count': len(mesh_specs),
    }


def _race_wheel_passes(source: bytes):
    """Read just the 16 race programs, preserving their conditions and slot IDs.

    Offsets identify draw opcodes in the supported layout. Searching for 0x03
    would also match operands, e.g. the first BLUR mesh index.
    """
    layout = (
        ((110, (64, 105, 107)),) * 4            # NONBLUR
        + ((36, (29,)),) * 4                    # wheel shadow
        + ((86, (47, 53, 63, 69, 79)),) * 2     # BLUR front
        + ((84, (47, 53, 63, 77)), (54, (29, 35, 45, 47)))  # BLUR rear
        + ((3, (0,)),) * 4                      # PLATE
    )
    table = struct.unpack_from('<Q', source, 0xD8)[0]
    programs, draws = [], {}
    for midx, (length, offsets) in enumerate(layout):
        mo = table + midx * 0x58
        size = struct.unpack_from('<I', source, mo + 24)[0]
        ptr = struct.unpack_from('<Q', source, mo + 64)[0]
        code = source[ptr:ptr + size]
        if (size != length or len(code) != length or code[-1] != 0
                or any(code[p] != 0x03 for p in offsets)):
            raise ValueError(f'Unexpected race wheel program {midx}')
        programs.append(code)
        draws[midx] = [(code[p + 1], 0) for p in offsets]
    if sorted(mi for group in draws.values() for mi, _ in group) != list(range(38)):
        raise ValueError('Expected every race wheel mesh slot exactly once')
    return programs, draws


def build_standalone_race_wheel_mdl4(
    shader_source: bytes, wheel_glb_path: str, *, native_passes: bool = False,
    state_path: Optional[str] = None,
) -> Tuple[bytes, dict]:
    """Assemble the 16 native race model entries around GT5 rim geometry.

    The GT5 suspension already contains the stationary calipers and discs in
    race/body. In v2 keep the PLATE programs with zero draw ranges, as in
    the working graft. The compact v1 layout is for crash reproduction only.
    """
    rt = extract_shader_runtime(shader_source)
    names = ('NONBLUR',) * 4 + WHEEL_MODEL_NAMES_ORDERED[4:] + ('BLUR',) * 4 + ('PLATE',) * 4
    if tuple(name for name, _ in rt['model_records']) != names:
        raise ValueError('Unexpected race wheel model order')
    rim = rt['slot_meta'][9]       # opaque untextured silver, R1 + packed normal
    shadow = rt['slot_meta'][34]   # position only
    if (rim['rm'], rim['fvf_idx'], shadow['rm'], shadow['fvf_idx']) != (10, 4, 17, 5):
        raise ValueError('Unsupported race wheel material layout')

    def spec(meta, pos, idx, vb):
        ib = idx.astype('<u4' if len(pos) > 65535 else '<u2').tobytes()
        return dict(meta, vb=vb, ib=ib, idx_cnt=len(idx), vtx_cnt=len(pos), isz=len(ib),
                    bbox_min=pos.min(axis=0).tolist(), bbox_max=pos.max(axis=0).tolist(), inline_cpu=False)

    rims, shadows, speed = [], [], []
    if state_path:
        if not native_passes:
            raise ValueError('GT5 speed states require native passes')
        states, provenance = mdl4_compiler.race_wheel_states(state_path)
        for pos, nrm, uv, idx in states['blur']:
            vb = mdl4_compiler.pack_vertices_for_fvf(rt['fvfs'][rim['fvf_idx']], pos, nrm, uv, idx)
            speed.append(spec(rim, pos, idx, vb))
    for pos, nrm, uv, idx in (states['model'] if state_path else mdl4_compiler.load_wheel_front_rear(wheel_glb_path)):
        vb = mdl4_compiler.pack_vertices_for_fvf(rt['fvfs'][rim['fvf_idx']], pos, nrm, uv, idx)
        rims.append(spec(rim, pos, idx, vb))
        sp, si = _make_wheel_shadow_geometry(pos)
        shadows.append(spec(shadow, sp, si, _pack_pos_only(sp, rt['fvfs'][shadow['fvf_idx']])))

    if native_passes:
        programs, draws = _race_wheel_passes(shader_source)
        # Keep only the two static views and one speed pass per corner.
        active = {3, 8, 9, 11, 16, 17, 20, 24, 25, 28, 32, 33}
    else:
        programs = None
        draws = {i: [(i, 0)] for i in range(12)}
        active = set(range(12))

    bounds, owners = {}, {}
    for midx, group in draws.items():
        axle = (midx % 4) // 2
        is_shadow = 4 <= midx < 8
        src = (shadows if is_shadow else speed if speed and names[midx] == 'BLUR' else rims)[axle]
        bounds[midx] = (src['bbox_min'], src['bbox_max'])
        for mi, _ in group:
            owners[mi] = (midx, is_shadow, axle)

    # Allocate in mesh order, including valid backing storage for disabled
    # draws. Sharing must never cross distinct wheel speed states.
    meshes, first = [], {}
    for mi in range(len(owners)):
        midx, is_shadow, axle = owners[mi]
        use_speed = bool(speed) and names[midx] == 'BLUR'
        item = dict((shadows if is_shadow else speed if use_speed else rims)[axle])
        shared = first.setdefault((is_shadow, use_speed, axle), mi)
        if mi != shared:
            item['share_gpu_from'] = shared
        if mi not in active:
            item.update(vtx_cnt=0, idx_cnt=0)
        if names[midx] == 'PLATE':
            item['flags'] = rt['slot_meta'][mi]['flags']
        meshes.append(item)

    def clear_textures(ms, base):
        _replace_texture_materials(ms, base, fallback_rm=rim['rm'], keep=set())

    data = _assemble_mdl4(rt, _StringPool(rt['str_bytes']), names, draws, bounds, meshes,
                          is_body=False, race_wheel=True, race_commands=programs,
                          customize_mat_set_fn=clear_textures)
    mode = 'standalone_race_wheel_v2' if native_passes else 'standalone_race_wheel'
    if state_path:
        return data, {'mode': 'gt5_wheel_states', 'mesh_count': len(meshes), 'output_size': len(data),
                      'source_meshes': provenance, 'blur_tris': [s['idx_cnt'] // 3 for s in speed],
                      'model_tris': [s['idx_cnt'] // 3 for s in rims]}
    return data, {'mode': mode, 'mesh_count': len(meshes), 'output_size': len(data),
                  'wheel_front_tris': rims[0]['idx_cnt'] // 3, 'wheel_rear_tris': rims[1]['idx_cnt'] // 3}
