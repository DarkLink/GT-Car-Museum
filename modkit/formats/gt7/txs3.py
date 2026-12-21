#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
PS4 GT7 TXS3 (3SXT) texture decoder & .sepdat streaming manifest parser.
Handles PS4 AMD GCN T# descriptors, tileMode=13 (1D-Thin 8x8 Morton micro-tiling),
tileMode=8 (linear), BC1/BC3/BC4/BC5/BC7/RGBA8 decoding via texture2ddecoder.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import texture2ddecoder
from PIL import Image

# PS4 GCN DataFormat constants
DFMT_R8 = 1
DFMT_RG8 = 3
DFMT_RGBA8 = 10
DFMT_BC1 = 35
DFMT_BC2 = 36
DFMT_BC3 = 37
DFMT_BC4 = 38
DFMT_BC5 = 39
DFMT_BC6H = 40
DFMT_BC7 = 41

BC_FORMATS = {
    DFMT_BC1: 8,
    DFMT_BC2: 16,
    DFMT_BC3: 16,
    DFMT_BC4: 8,
    DFMT_BC5: 16,
    DFMT_BC6H: 16,
    DFMT_BC7: 16,
}

# Precomputed 8x8 Morton lookup table for PS4 kTileModeThin_1dThin (tileMode = 13)
def _build_morton_8x8() -> np.ndarray:
    morton = np.zeros((8, 8), dtype=np.int32)
    for ty in range(8):
        for tx in range(8):
            m = (
                ((tx & 1) << 0)
                | ((ty & 1) << 1)
                | ((tx & 2) << 1)
                | ((ty & 2) << 2)
                | ((tx & 4) << 2)
                | ((ty & 4) << 3)
            )
            morton[ty, tx] = m
    return morton


_MORTON_8X8 = _build_morton_8x8()


def parse_sepdat_map(
    mdl4_data: bytes,
) -> Tuple[Dict[int, Tuple[int, int]], Dict[int, Tuple[int, int]]]:
    """
    Parse the MDL4 header+0x188 streaming manifest for .sepdat files.
    Returns (mesh_sep, img_sep), mapping mesh_idx/img_idx -> (abs_offset, byte_size).
    """
    mesh_sep: Dict[int, Tuple[int, int]] = {}
    img_sep: Dict[int, Tuple[int, int]] = {}
    if len(mdl4_data) < 0x190:
        return mesh_sep, img_sep

    sep_hdr = struct.unpack_from('<Q', mdl4_data, 0x188)[0]
    if sep_hdr == 0 or sep_hdr + 0x40 > len(mdl4_data):
        return mesh_sep, img_sep

    entry_cnt = struct.unpack_from('<I', mdl4_data, sep_hdr + 0x10)[0]
    ptr_chunks, ptr_entries = struct.unpack_from('<QQ', mdl4_data, sep_hdr + 0x30)
    if ptr_chunks == 0 or ptr_entries == 0 or entry_cnt == 0:
        return mesh_sep, img_sep

    pos = ptr_chunks
    while pos + 0x18 <= ptr_entries:
        sep_base_off, _s1, _s2, cnt, estart = struct.unpack_from('<QIIII', mdl4_data, pos)
        pos += 0x18
        if cnt == 0:
            continue
        for e in range(estart, min(estart + cnt, entry_cnt)):
            ep = ptr_entries + e * 16
            if ep + 16 > len(mdl4_data):
                break
            kind, idx, soff, ssz = struct.unpack_from('<4I', mdl4_data, ep)
            abs_off = sep_base_off + soff
            if kind == 0:
                mesh_sep[idx] = (abs_off, ssz)
            elif kind == 4:
                img_sep[idx] = (abs_off, ssz)
        if estart + cnt >= entry_cnt:
            break

    return mesh_sep, img_sep


def deswizzle_1d_thin_elements(
    data: bytes, ew: int, eh: int, elem_bytes: int
) -> bytes:
    """
    Deswizzle PS4 kTileModeThin_1dThin (tileMode == 13) 8x8 Morton micro-tiles.
    ew, eh are in elements (4x4 texel blocks for BCn, or pixels for uncompressed).
    """
    pbw = max(8, ((ew + 7) // 8) * 8)
    pbh = max(8, ((eh + 7) // 8) * 8)
    need = pbw * pbh * elem_bytes
    arr = np.frombuffer(data[:need], dtype=np.uint8)
    if len(arr) < need:
        arr = np.pad(arr, (0, need - len(arr)))
    ntx, nty = pbw // 8, pbh // 8
    tiles = arr.reshape(nty, ntx, 64, elem_bytes)
    out = tiles[:, :, _MORTON_8X8, :]  # (nty, ntx, 8, 8, elem_bytes)
    out = out.transpose(0, 2, 1, 3, 4).reshape(pbh, pbw, elem_bytes)
    return out[:eh, :ew, :].tobytes()


@dataclass
class TextureDesc:
    index: int
    name: str
    width: int
    height: int
    dfmt: int
    nfmt: int
    tile_mode: int
    mips: int
    img_idx: int

    @property
    def is_srgb(self) -> bool:
        return self.nfmt == 9


class TXS3TextureSet:
    def __init__(self, data: bytes, txs_off: int) -> None:
        self.data = data
        self.txs_off = txs_off
        if txs_off == 0 or data[txs_off : txs_off + 4] != b'3SXT':
            self.descs: List[TextureDesc] = []
            self.img_entries: List[Tuple[int, int, int, int, int]] = []
            return

        tex_cnt, mip_cnt = struct.unpack_from('<HH', data, txs_off + 0x1C)
        desc_off, img_tbl_off = struct.unpack_from('<QQ', data, txs_off + 0x20)

        self.descs = []
        for i in range(tex_cnt):
            dws = struct.unpack_from('<18I', data, desc_off + i * 0x48)
            dfmt = (dws[1] >> 20) & 0x3F
            nfmt = (dws[1] >> 26) & 0xF
            w = (dws[2] & 0x3FFF) + 1
            h = ((dws[2] >> 14) & 0x3FFF) + 1
            mips = ((dws[3] >> 16) & 0xF) + 1
            tile_mode = (dws[3] >> 20) & 0x1F
            img_idx = dws[13] >> 16
            name_ptr = dws[16]
            name = ''
            if 0 < name_ptr < len(data):
                end = data.find(b'\x00', name_ptr)
                if end != -1:
                    name = data[name_ptr:end].decode('ascii', 'ignore')
            self.descs.append(
                TextureDesc(i, name, w, h, dfmt, nfmt, tile_mode, mips, img_idx)
            )

        self.img_entries = []
        for i in range(mip_cnt):
            foff, bsz, flg, iw, ih = struct.unpack_from('<QIIHH', data, img_tbl_off + i * 0x30)
            self.img_entries.append((foff, bsz, flg, iw, ih))

    def decode_texture(
        self,
        tex_idx: int,
        sepdat: Optional[bytes] = None,
        img_sep: Optional[Dict[int, Tuple[int, int]]] = None,
    ) -> Optional[Image.Image]:
        if tex_idx < 0 or tex_idx >= len(self.descs):
            return None
        td = self.descs[tex_idx]
        if td.img_idx < 0 or td.img_idx >= len(self.img_entries):
            return None

        foff, bsz, _flg, iw, ih = self.img_entries[td.img_idx]
        w, h = iw or td.width, ih or td.height

        raw_bytes: Optional[bytes] = None
        if foff != 0 and foff + bsz <= len(self.data):
            raw_bytes = self.data[foff : foff + bsz]
        elif sepdat is not None and img_sep is not None and td.img_idx in img_sep:
            soff, ssz = img_sep[td.img_idx]
            if soff + ssz <= len(sepdat):
                raw_bytes = sepdat[soff : soff + ssz]

        if not raw_bytes:
            return None

        if td.dfmt in BC_FORMATS:
            bpb = BC_FORMATS[td.dfmt]
            bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
            if td.tile_mode == 13:
                lin = deswizzle_1d_thin_elements(raw_bytes, bw, bh, bpb)
            elif td.tile_mode == 8:
                lin = raw_bytes[: bw * bh * bpb]
            else:
                lin = deswizzle_1d_thin_elements(raw_bytes, bw, bh, bpb)

            if td.dfmt == DFMT_BC7:
                bgra = texture2ddecoder.decode_bc7(lin, w, h)
                arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]]
                return Image.fromarray(arr, 'RGBA')
            if td.dfmt == DFMT_BC1:
                bgra = texture2ddecoder.decode_bc1(lin, w, h)
                arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]]
                return Image.fromarray(arr, 'RGBA')
            if td.dfmt == DFMT_BC3:
                bgra = texture2ddecoder.decode_bc3(lin, w, h)
                arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]]
                return Image.fromarray(arr, 'RGBA')
            if td.dfmt == DFMT_BC5:
                bgra = texture2ddecoder.decode_bc5(lin, w, h)
                # texture2ddecoder outputs B=0, G=y, R=x, A=255 -> reconstruct tangent Z
                arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4).copy()
                nx = (arr[:, :, 2].astype(np.float32) / 127.5) - 1.0
                ny = (arr[:, :, 1].astype(np.float32) / 127.5) - 1.0
                nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
                rgb = np.stack(
                    [
                        arr[:, :, 2],
                        arr[:, :, 1],
                        np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8),
                    ],
                    axis=-1,
                )
                return Image.fromarray(rgb, 'RGB')
            if td.dfmt == DFMT_BC4:
                bgra = texture2ddecoder.decode_bc4(lin, w, h)
                arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]]
                return Image.fromarray(arr, 'RGBA')
            return None

        if td.dfmt == DFMT_RGBA8:
            if td.tile_mode == 13:
                lin = deswizzle_1d_thin_elements(raw_bytes, w, h, 4)
            else:
                lin = raw_bytes[: w * h * 4]
            arr = np.frombuffer(lin, dtype=np.uint8).reshape(h, w, 4)
            return Image.fromarray(arr, 'RGBA')

        return None
