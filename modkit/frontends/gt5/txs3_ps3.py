#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""PS3 CellGcm TXS3 (3SXT) texture decoder for GT5 standalone .img and MDL3-embedded textures."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List

import numpy as np
import texture2ddecoder
from PIL import Image

# CellGcm texture formats (masked with 0x9F to strip linear/unnormalized bits)
CELL_GCM_B8 = 0x81
CELL_GCM_A8R8G8B8 = 0x85
CELL_GCM_COMPRESSED_DXT1 = 0x86
CELL_GCM_COMPRESSED_DXT23 = 0x87
CELL_GCM_COMPRESSED_DXT45 = 0x88
CELL_GCM_G8B8 = 0x8B
CELL_GCM_R5G6B5 = 0x83
CELL_GCM_A1R5G5B5 = 0x82
CELL_GCM_A4R4G4B4 = 0x84


@dataclass
class Ps3TextureEntry:
    index: int
    data_off: int
    data_size: int
    fmt: int
    base_fmt: int
    is_linear: bool
    mip_count: int
    width: int
    height: int
    depth: int
    # Offset stored in the header before language-specific relocation. A zero
    # value marks an external/absent payload, not a pointer to the TXS3 header.
    raw_data_off: int = 0


def morton_unswizzle_2d(data: bytes, width: int, height: int, bpp: int) -> bytes:
    """Unswizzle a PS3 RSX 2D Morton-ordered texture into linear scanlines."""
    n = width * height
    need = n * bpp
    buf = np.frombuffer(data[:need], dtype=np.uint8)
    if len(buf) < need:
        buf = np.pad(buf, (0, need - len(buf)))
    arr = buf.reshape(n, bpp)

    # Interleave 2D coordinates into RSX Morton address (limited by min dimension bits first)
    log_w = (width - 1).bit_length() if width > 1 else 0
    log_h = (height - 1).bit_length() if height > 1 else 0
    min_bits = min(log_w, log_h)

    xs = np.arange(width, dtype=np.uint32)[None, :]
    ys = np.arange(height, dtype=np.uint32)[:, None]

    # Spread lower min_bits of X (even bits) and Y (odd bits), then upper bits linearly
    idx = np.zeros((height, width), dtype=np.uint32)
    for b in range(min_bits):
        idx |= ((xs >> b) & 1) << (2 * b)
        idx |= ((ys >> b) & 1) << (2 * b + 1)
    shift = 2 * min_bits
    if log_w > min_bits:
        idx |= (xs >> min_bits) << shift
    elif log_h > min_bits:
        idx |= (ys >> min_bits) << shift

    out = arr[idx]
    return out.tobytes()


def parse_txs3_entries(buf: bytes, txs_offset: int = 0) -> List[Ps3TextureEntry]:
    """Parse PS3 TXS3 header and texture entries (standalone or embedded in MDL3)."""
    if txs_offset < 0 or txs_offset + 0x20 > len(buf):
        raise ValueError(f'Invalid TXS3 offset 0x{txs_offset:X}')
    if buf[txs_offset : txs_offset + 4] != b'TXS3':
        raise ValueError(f'Expected TXS3 magic at 0x{txs_offset:X}, got {buf[txs_offset:txs_offset+4]!r}')

    img_cnt = struct.unpack_from('>H', buf, txs_offset + 0x16)[0]
    img_off = struct.unpack_from('>I', buf, txs_offset + 0x1C)[0]
    if img_off < txs_offset:
        img_off += txs_offset

    entries: List[Ps3TextureEntry] = []
    for i in range(img_cnt):
        eoff = img_off + i * 32
        if eoff + 32 > len(buf):
            break
        doff, dsz, flags, w, h, d = struct.unpack_from('>IIIHHH', buf, eoff)
        raw_doff = doff
        if txs_offset > 0 and doff < txs_offset:
            doff += txs_offset
        fmt = (flags >> 16) & 0xFF
        mip_cnt = (flags >> 8) & 0xFF
        entries.append(
            Ps3TextureEntry(
                index=i,
                data_off=doff,
                data_size=dsz,
                fmt=fmt,
                base_fmt=fmt & 0x9F,
                is_linear=bool(fmt & 0x20),
                mip_count=max(1, mip_cnt),
                width=w,
                height=h,
                depth=max(1, d),
                raw_data_off=raw_doff,
            )
        )
    return entries


def decode_txs3_entry(buf: bytes, entry: Ps3TextureEntry) -> Image.Image:
    """Decode one PS3 CellGcm TXS3 texture entry to an RGBA PIL Image."""
    w, h = entry.width, entry.height
    if w <= 0 or h <= 0:
        raise ValueError(f'Invalid texture dimensions {w}x{h}')
    raw = buf[entry.data_off : entry.data_off + entry.data_size]
    bfmt = entry.base_fmt

    if bfmt == CELL_GCM_COMPRESSED_DXT1:
        lvl0 = max(8, ((w + 3) // 4) * ((h + 3) // 4) * 8)
        bgra = texture2ddecoder.decode_bc1(raw[:lvl0], w, h)
        arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]]
        return Image.fromarray(arr, 'RGBA')

    if bfmt == CELL_GCM_COMPRESSED_DXT23:
        bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
        lvl0 = bw * bh * 16
        blk = np.frombuffer(raw[:lvl0], dtype=np.uint8).reshape(bw * bh, 16)
        # Re-pack color half (8..16) as a contiguous DXT1 stream and replace alpha from 4-bit nibbles (0..8)
        bgra = texture2ddecoder.decode_bc1(np.ascontiguousarray(blk[:, 8:16]).tobytes(), w, h)
        arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]].copy()
        a64 = blk[:, :8].reshape(bh, bw, 8)
        lo = a64 & 0x0F
        hi = (a64 >> 4) & 0x0F
        nib = np.stack([lo, hi], axis=-1).reshape(bh, bw, 4, 4)
        alpha = (nib << 4) | nib
        alpha = alpha.transpose(0, 2, 1, 3).reshape(bh * 4, bw * 4)[:h, :w]
        arr[:, :, 3] = alpha.astype(np.uint8)
        return Image.fromarray(arr, 'RGBA')

    if bfmt == CELL_GCM_COMPRESSED_DXT45:
        lvl0 = max(16, ((w + 3) // 4) * ((h + 3) // 4) * 16)
        bgra = texture2ddecoder.decode_bc3(raw[:lvl0], w, h)
        arr = np.frombuffer(bgra, dtype=np.uint8).reshape(h, w, 4)[:, :, [2, 1, 0, 3]]
        return Image.fromarray(arr, 'RGBA')

    if bfmt == CELL_GCM_A8R8G8B8:
        lvl0 = w * h * 4
        pix = raw[:lvl0] if entry.is_linear else morton_unswizzle_2d(raw[:lvl0], w, h, 4)
        arr = np.frombuffer(pix, dtype=np.uint8).reshape(h, w, 4)
        # CellGcm A8R8G8B8 -> RGBA
        rgba = arr[:, :, [1, 2, 3, 0]]
        return Image.fromarray(rgba, 'RGBA')

    if bfmt == CELL_GCM_B8:
        lvl0 = w * h
        pix = raw[:lvl0] if entry.is_linear else morton_unswizzle_2d(raw[:lvl0], w, h, 1)
        arr = np.frombuffer(pix, dtype=np.uint8).reshape(h, w)
        rgba = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
        return Image.fromarray(rgba, 'RGBA')

    if bfmt == CELL_GCM_G8B8:
        lvl0 = w * h * 2
        pix = raw[:lvl0] if entry.is_linear else morton_unswizzle_2d(raw[:lvl0], w, h, 2)
        arr = np.frombuffer(pix, dtype=np.uint8).reshape(h, w, 2)
        rgba = np.stack(
            [arr[:, :, 0], arr[:, :, 1], arr[:, :, 0], np.full((h, w), 255, dtype=np.uint8)],
            axis=-1,
        )
        return Image.fromarray(rgba, 'RGBA')

    raise NotImplementedError(f'Unsupported PS3 CellGcm format 0x{entry.fmt:02X} (base=0x{bfmt:02X})')


def decode_txs3_all(buf: bytes, txs_offset: int = 0) -> List[Image.Image]:
    """Decode all textures in a TXS3 container."""
    entries = parse_txs3_entries(buf, txs_offset=txs_offset)
    return [decode_txs3_entry(buf, e) for e in entries]
