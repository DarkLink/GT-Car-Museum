# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""BC7 Mode 6 encoder and PS4 1D-Thin swizzle helpers.

Extracted from the old PoC logo generator. Only the two format-level helpers
are retained; branding/rendering code and assets were discarded.
"""

from __future__ import annotations

import numpy as np

from modkit.formats.gt7 import txs3 as gt7_txs3

__all__ = ["encode_bc7_mode6_linear", "swizzle_1d_thin_elements"]


def encode_bc7_mode6_linear(rgba: np.ndarray) -> bytes:
    """Encode an (H, W, 4) uint8 RGBA array into linear BC7 Mode 6 blocks."""
    h, w, _ = rgba.shape
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    pw, ph = bw * 4, bh * 4
    if pw != w or ph != h:
        padded = np.zeros((ph, pw, 4), dtype=np.uint8)
        padded[:h, :w, :] = rgba
        rgba = padded

    blocks = rgba.reshape(bh, 4, bw, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * bw, 16, 4).astype(np.float32)
    ep0 = blocks.min(axis=1)
    ep1 = blocks.max(axis=1)
    diff = ep1 - ep0
    norm2 = np.sum(diff * diff, axis=1, keepdims=True)
    safe_norm2 = np.where(norm2 > 1e-3, norm2, 1.0)
    t = np.sum((blocks - ep0[:, None, :]) * diff[:, None, :], axis=2) / safe_norm2[:, None, 0]
    t = np.where(norm2 > 1e-3, np.clip(t, 0.0, 1.0), 0.0)
    idx = np.rint(t * 15.0).astype(np.int32)

    flip = idx[:, 0] >= 8
    if np.any(flip):
        tmp = ep0[flip].copy()
        ep0[flip] = ep1[flip]
        ep1[flip] = tmp
        idx[flip] = 15 - idx[flip]

    q0 = np.clip(np.rint(ep0), 0, 255).astype(np.int32)
    q1 = np.clip(np.rint(ep1), 0, 255).astype(np.int32)
    r0_7 = (q0[:, 0] >> 1).astype(object)
    r1_7 = (q1[:, 0] >> 1).astype(object)
    g0_7 = (q0[:, 1] >> 1).astype(object)
    g1_7 = (q1[:, 1] >> 1).astype(object)
    b0_7 = (q0[:, 2] >> 1).astype(object)
    b1_7 = (q1[:, 2] >> 1).astype(object)
    a0_7 = (q0[:, 3] >> 1).astype(object)
    a1_7 = (q1[:, 3] >> 1).astype(object)
    p0 = (q0[:, 0] & 1).astype(object)
    p1 = (q1[:, 0] & 1).astype(object)

    out = bytearray(bh * bw * 16)
    for bi in range(bh * bw):
        val = 0x40
        val |= int(r0_7[bi]) << 7
        val |= int(r1_7[bi]) << 14
        val |= int(g0_7[bi]) << 21
        val |= int(g1_7[bi]) << 28
        val |= int(b0_7[bi]) << 35
        val |= int(b1_7[bi]) << 42
        val |= int(a0_7[bi]) << 49
        val |= int(a1_7[bi]) << 56
        val |= int(p0[bi]) << 63
        val |= int(p1[bi]) << 64
        bit_pos = 65
        row_idx = idx[bi]
        val |= (int(row_idx[0]) & 0x7) << bit_pos
        bit_pos += 3
        for pi in range(1, 16):
            val |= (int(row_idx[pi]) & 0xF) << bit_pos
            bit_pos += 4
        out[bi * 16 : (bi + 1) * 16] = val.to_bytes(16, "little")
    return bytes(out)


def swizzle_1d_thin_elements(linear: bytes, ew: int, eh: int, elem_bytes: int) -> bytes:
    """Exact inverse of txs3.deswizzle_1d_thin_elements (PS4 tileMode == 13)."""
    pbw = max(8, ((ew + 7) // 8) * 8)
    pbh = max(8, ((eh + 7) // 8) * 8)
    src = np.frombuffer(linear[: ew * eh * elem_bytes], dtype=np.uint8).reshape(eh, ew, elem_bytes)
    padded = np.zeros((pbh, pbw, elem_bytes), dtype=np.uint8)
    padded[:eh, :ew, :] = src
    ntx, nty = pbw // 8, pbh // 8
    grid = padded.reshape(nty, 8, ntx, 8, elem_bytes).transpose(0, 2, 1, 3, 4)
    tiles = np.zeros((nty, ntx, 64, elem_bytes), dtype=np.uint8)
    tiles[:, :, gt7_txs3._MORTON_8X8, :] = grid
    return tiles.tobytes()
