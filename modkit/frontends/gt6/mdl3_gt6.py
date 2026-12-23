# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT6 PS3 MDL3 + streamed ``body_s`` decoder and glTF 2.0 (``.glb``) writer.

Uses native ``PMSH`` quantization parameters verbatim from the MDL3 container
(supports both tightly packed 6B/5B and strided 10B/9B tessellation streams
with zero bounding-box fitting).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace as dc_replace
import json
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np

from modkit.frontends.gt5.mdl3 import (
    DecodedMesh, Mdl3ModelSet, _authored_normals, _compute_smooth_normals, _decode_dec3n_normals,
)
from modkit.frontends.gt5.txs3_ps3 import decode_txs3_entry, parse_txs3_entries


def decompress_body_s(body_s_bytes: bytes) -> bytes:
    """Decompress all concatenated raw-deflate chunks at the start of GT6 ``body_s``."""
    pos = 0
    buf = bytearray()
    while pos < len(body_s_bytes):
        decomp = zlib.decompressobj(-15)
        try:
            out = decomp.decompress(body_s_bytes[pos:])
        except zlib.error:
            break
        used = len(body_s_bytes) - pos - len(decomp.unused_data)
        if used == 0:
            break
        buf.extend(out)
        pos += used
    return bytes(buf)


def decompress_body_s_packs(body_bytes: bytes, body_s_bytes: bytes) -> list[tuple[str, bytes]]:
    """Decompress all named stream packs referenced by GT6 MDL3 header ``0xDC``.

    Falls back to ``[("/", decompress_body_s(body_s_bytes))]`` when the pack table
    is absent. Handles both raw-deflate (``flag & 0x80000000``) and uncompressed chunks.
    """
    if len(body_bytes) < 0xE0:
        return [("/", decompress_body_s(body_s_bytes))]
    p_dc = struct.unpack_from(">I", body_bytes, 0xDC)[0]
    if p_dc <= 0 or p_dc + 12 > len(body_bytes):
        return [("/", decompress_body_s(body_s_bytes))]
    n_packs, _u1, p_list = struct.unpack_from(">III", body_bytes, p_dc)
    if not (0 < n_packs <= 32) or p_list <= 0 or p_list + n_packs * 12 > len(body_bytes):
        return [("/", decompress_body_s(body_s_bytes))]

    packs: list[tuple[str, bytes]] = []
    for pi in range(n_packs):
        name_off, _cnt, p_desc = struct.unpack_from(">III", body_bytes, p_list + pi * 12)
        if p_desc <= 0 or p_desc + 16 > len(body_bytes):
            break
        pack_name = ""
        if 0 < name_off < len(body_bytes):
            pack_name = body_bytes[name_off : name_off + 64].split(b"\x00", 1)[0].decode("ascii", "replace")
        _u0, bs_off, cword, p_chunks = struct.unpack_from(">IIII", body_bytes, p_desc)
        n_chunks = (cword >> 16) + (cword & 0xFFFF)
        if n_chunks <= 0 or p_chunks <= 0 or p_chunks + n_chunks * 8 > len(body_bytes):
            continue
        cur = bs_off
        out = bytearray()
        ok = True
        for ci in range(n_chunks):
            flag_len, _raw_len = struct.unpack_from(">II", body_bytes, p_chunks + ci * 8)
            clen = flag_len & 0x7FFFFFFF
            if cur < 0 or cur + clen > len(body_s_bytes):
                ok = False
                break
            chunk = body_s_bytes[cur : cur + clen]
            if flag_len & 0x80000000:
                try:
                    out.extend(zlib.decompress(chunk, -15))
                except zlib.error:
                    ok = False
                    break
            else:
                out.extend(chunk)
            cur += clen
        if ok and out:
            packs.append((pack_name, bytes(out)))
    if not packs:
        return [("/", decompress_body_s(body_s_bytes))]
    return packs


def parse_pmsh_tables(mdl_bytes: bytes) -> dict[str, Any] | None:
    """Parse all GT6 ``PMSH`` quantization, stream-1 FVF, and mesh-entry tables."""
    pmsh = mdl_bytes.find(b"PMSH")
    if pmsh < 0 or pmsh + 0x28 > len(mdl_bytes):
        return None
    hdr = struct.unpack_from(">16I", mdl_bytes, pmsh)
    n_pm = hdr[4] >> 16
    n_q = hdr[5] >> 16
    n_fvf = hdr[5] & 0xFFFF
    p_ent = hdr[6]
    p_qlist = hdr[8]
    p_fvf = hdr[9]
    if n_q <= 0 or p_qlist <= 0 or p_qlist + n_q * 8 > len(mdl_bytes):
        return None

    q_list: list[dict[str, Any]] = []
    for qi in range(n_q):
        _cnt, pb = struct.unpack_from(">II", mdl_bytes, p_qlist + qi * 8)
        if pb <= 0 or pb + 0x30 > len(mdl_bytes):
            return None
        total_bits = struct.unpack_from(">I", mdl_bytes, pb)[0]
        bx, by, bz, bw = struct.unpack_from(">4B", mdl_bytes, pb + 4)
        if bx <= 0 or by <= 0 or bz <= 0 or bx > 24 or by > 24 or bz > 24:
            return None
        f0 = np.array(struct.unpack_from(">3f", mdl_bytes, pb + 0x10), dtype=np.float32)
        f1 = np.array(struct.unpack_from(">3f", mdl_bytes, pb + 0x20), dtype=np.float32)
        if not (np.isfinite(f0).all() and np.isfinite(f1).all()):
            return None
        q_list.append(
            {
                "pmsh_off": pmsh,
                "qcnt": n_q,
                "total_bits": total_bits,
                "bx": bx,
                "by": by,
                "bz": bz,
                "bw": bw,
                "f0": f0,
                "f1": f1,
                "dims": [round(float(2.0 * a), 5) for a in f0],
                "min": [round(float(2.0 * a + b), 5) for a, b in zip(f0, f1)],
                "max": [round(float(4.0 * a + b), 5) for a, b in zip(f0, f1)],
            }
        )

    fvf_list: list[dict[str, Any]] = []
    if p_fvf > 0 and p_fvf + n_fvf * 0x10 <= len(mdl_bytes):
        for fi in range(n_fvf):
            w0, w1, pa, pn = struct.unpack_from(">4I", mdl_bytes, p_fvf + fi * 0x10)
            stride = w0 & 0xFF
            attrs: list[dict[str, Any]] = []
            if 0 < pa < pn <= len(mdl_bytes) and (pn - pa) % 4 == 0:
                total_attrs = (pn - pa) // 4
                for ai in range(total_attrs):
                    attr_id, byte_off, count, dtype = struct.unpack_from(">4B", mdl_bytes, pa + ai * 4)
                    name = ""
                    if pn + (ai + 1) * 4 <= len(mdl_bytes):
                        noff = struct.unpack_from(">I", mdl_bytes, pn + ai * 4)[0]
                        if 0 < noff < len(mdl_bytes):
                            name = mdl_bytes[noff : noff + 64].split(b"\x00", 1)[0].decode("ascii", "replace")
                    attrs.append({"id": attr_id, "name": name, "offset": byte_off, "count": count, "dtype": dtype})
            fvf_list.append({"stride": stride, "w0": w0, "w1": w1, "attrs": attrs})

    entries: list[dict[str, Any]] = []
    if p_ent > 0 and p_ent + n_pm * 0x30 <= len(mdl_bytes):
        for ei in range(n_pm):
            e = struct.unpack_from(">12I", mdl_bytes, p_ent + ei * 0x30)
            entries.append(
                {
                    "pfvf_idx": e[0] >> 16,
                    "q_idx": e[0] & 0xFFFF,
                    "p_spu": e[4],
                    "n_sub": (e[1] >> 8) & 0xFF,
                }
            )

    return {"pmsh_off": pmsh, "q_list": q_list, "fvf_list": fvf_list, "entries": entries}


def parse_pmsh_global_quant(body_bytes: bytes) -> dict[str, Any] | None:
    """Read the first native GT6 ``PMSH`` quantization block (legacy wrapper)."""
    tables = parse_pmsh_tables(body_bytes)
    if not tables or not tables["q_list"]:
        return None
    return tables["q_list"][0]


def unpack_pmsh_uvs(
    buf: bytes,
    s1: int,
    p_idx: int,
    nv: int,
    pfvf: dict[str, Any] | None,
) -> np.ndarray:
    """Decode stream-1 ``map*`` UVs using the native GT6 ``PMSH`` FVF descriptor."""
    zeros = np.zeros((nv, 2), dtype=np.float32)
    if pfvf is None or s1 <= 0 or nv <= 0:
        return zeros
    stride = int(pfvf.get("stride") or 0)
    if stride <= 0:
        return zeros
    if p_idx > s1:
        s1_bytes = p_idx - s1
        if s1_bytes < nv * stride or (s1_bytes - nv * stride) >= 32:
            return zeros
    elif s1 + nv * stride > len(buf):
        return zeros
    attr = next((a for a in pfvf.get("attrs", ()) if str(a.get("name", "")).startswith("map")), None)
    if attr is None:
        return zeros
    off = int(attr["offset"])
    dtype = int(attr["dtype"])
    arr = np.frombuffer(buf[s1 : s1 + nv * stride], dtype=np.uint8).reshape(nv, stride)
    cand = None
    if dtype == 1 and off + 4 <= stride:
        cand = np.ascontiguousarray(arr[:, off : off + 4]).view(">i2").astype(np.float32) / 32768.0
    elif dtype == 2 and off + 8 <= stride:
        cand = np.ascontiguousarray(arr[:, off : off + 8]).view(">f4").astype(np.float32)
    elif dtype == 3 and off + 4 <= stride:
        cand = np.ascontiguousarray(arr[:, off : off + 4]).view(">f2").astype(np.float32)
    elif dtype == 4 and off + 2 <= stride:
        cand = np.ascontiguousarray(arr[:, off : off + 2]).astype(np.float32) / 255.0
    if cand is not None and cand.shape == (nv, 2) and np.isfinite(cand).all():
        return cand
    return zeros


def unpack_pmsh_positions(
    buf: bytes,
    s0: int,
    nv: int,
    qinfo: dict[str, Any],
    *,
    has_extra_u32: bool = False,
) -> np.ndarray | None:
    """Decode ``nv`` MSB-first packed positions using native ``PMSH`` parameters.

    Formula: ``pos = (2.0 + 2.0 * q / (1 << bits)) * f0 + f1``.
    When ``has_extra_u32`` is True (``nv_hi & 0x0040``), each vertex carries 4 trailing
    bytes (``bw = 32``): stride is 10 B for (16, 16, 16) or 9 B for (13, 13, 14).
    """
    bx, by, bz = qinfo["bx"], qinfo["by"], qinfo["bz"]
    f0, f1 = qinfo["f0"], qinfo["f1"]
    extra_bytes = 4 if has_extra_u32 else 0

    if bx == 16 and by == 16 and bz == 16:
        stride = 6 + extra_bytes
        need_bytes = nv * stride
        if s0 < 0 or s0 + need_bytes > len(buf):
            return None
        if extra_bytes == 0:
            q = np.frombuffer(buf[s0 : s0 + need_bytes], dtype=">u2").reshape(nv, 3).astype(np.float32)
        else:
            arr = np.frombuffer(buf[s0 : s0 + need_bytes], dtype=np.uint8).reshape(nv, stride)
            q = np.ascontiguousarray(arr[:, :6]).view(">u2").reshape(nv, 3).astype(np.float32)
        return (2.0 + 2.0 * q / 65536.0) * f0[None, :] + f1[None, :]

    if bx == 13 and by == 13 and bz == 14:
        stride = 5 + extra_bytes
        need_bytes = nv * stride
        if s0 < 0 or s0 + need_bytes > len(buf):
            return None
        arr = np.frombuffer(buf[s0 : s0 + need_bytes], dtype=np.uint8).reshape(nv, stride)[:, :5].astype(np.uint64)
        word = (arr[:, 0] << 32) | (arr[:, 1] << 24) | (arr[:, 2] << 16) | (arr[:, 3] << 8) | arr[:, 4]
        qx = ((word >> 27) & 0x1FFF).astype(np.float32) / 8192.0
        qy = ((word >> 14) & 0x1FFF).astype(np.float32) / 8192.0
        qz = (word & 0x3FFF).astype(np.float32) / 16384.0
        u = np.stack([qx, qy, qz], axis=1)
        return (2.0 + 2.0 * u) * f0[None, :] + f1[None, :]

    bw = 32 if has_extra_u32 else 0
    total_bits = bx + by + bz + bw
    need_bytes = (nv * total_bits + 7) // 8
    if s0 < 0 or s0 + need_bytes > len(buf):
        return None
    raw = buf[s0 : s0 + need_bytes]
    val = int.from_bytes(raw, "big")
    tb = len(raw) * 8
    mx, my, mz = (1 << bx) - 1, (1 << by) - 1, (1 << bz) - 1
    sx, sy, sz = float(1 << bx), float(1 << by), float(1 << bz)
    pts = np.empty((nv, 3), dtype=np.float32)
    bp = 0
    for vi in range(nv):
        qx = (val >> (tb - bp - bx)) & mx
        bp += bx
        qy = (val >> (tb - bp - by)) & my
        bp += by
        qz = (val >> (tb - bp - bz)) & mz
        bp += bz
        bp += bw
        pts[vi, 0] = (2.0 + 2.0 * qx / sx) * f0[0] + f1[0]
        pts[vi, 1] = (2.0 + 2.0 * qy / sy) * f0[1] + f1[1]
        pts[vi, 2] = (2.0 + 2.0 * qz / sz) * f0[2] + f1[2]
    return pts


def decode_gt6_pfmt_spu(
    buf: bytes,
    p_idx: int,
    p_fmt: int,
    nv: int,
    qcnt: int,
    *,
    flags: int = 0,
) -> np.ndarray:
    """Decode GT6 ``p_idx`` + ``p_fmt`` triangle streams.

    Supports:
      - ``28 00 08 00``: Cell SPU ring-cache DMA bytecode (``2048`` slots for 11-bit
        streams, ``1024`` slots for 10-bit streams).
      - ``79 f8 00 00`` (and compact plain-list streams): MSB-first ``bw``-bit
        triangle list where ``bw = (flags >> 8) & 0xFF`` (defaulting to 11).
    """
    if p_idx <= 0 or nv <= 0 or qcnt <= 0:
        return np.empty(0, dtype=np.uint32)
    idx_bytes = qcnt * 16
    if p_idx + idx_bytes > len(buf):
        return np.empty(0, dtype=np.uint32)

    bw = (flags >> 8) & 0xFF
    if bw not in (8, 9, 10, 11, 12):
        bw = 11
    mask = (1 << bw) - 1

    raw_idx = buf[p_idx : p_idx + idx_bytes]
    val_i = int.from_bytes(raw_idx, "big")
    tb_i = len(raw_idx) * 8
    nw = tb_i // bw
    nt_all = nw // 3
    if nt_all <= 0:
        return np.empty(0, dtype=np.uint32)
    idxs = np.array([(val_i >> (tb_i - (k + 1) * bw)) & mask for k in range(nt_all * 3)], dtype=np.int32)
    tris_all = idxs.reshape(nt_all, 3)

    hdr = buf[p_fmt : p_fmt + 4] if (p_fmt > 0 and p_fmt + 8 <= len(buf)) else b""
    if hdr == b"\x79\xf8\x00\x00" and nv <= (1 << bw):
        # 79 f8 00 00 tessellation streams encode 4-index quads (a, b, c, d) -> (a, b, c), (a, c, d).
        nq = nw // 4
        if nq <= 0:
            return np.empty(0, dtype=np.uint32)
        quads = np.array([(val_i >> (tb_i - (k + 1) * bw)) & mask for k in range(nq * 4)], dtype=np.int32).reshape(nq, 4)
        tris_q = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        valid = (
            (tris_q[:, 0] < nv)
            & (tris_q[:, 1] < nv)
            & (tris_q[:, 2] < nv)
            & (tris_q[:, 0] != tris_q[:, 1])
            & (tris_q[:, 1] != tris_q[:, 2])
            & (tris_q[:, 2] != tris_q[:, 0])
        )
        return tris_q[valid].astype(np.uint32, copy=False).ravel()

    # Compact 0x48 headers without embedded ring-cache opcodes store plain bw-bit lists.
    if hdr[:1] == b"\x48":
        probe = "".join(f"{x:08b}" for x in buf[p_fmt : min(len(buf), p_fmt + 64)])
        has_ring_op = "0110001010" in probe or "0110011100" in probe
        if nv <= (1 << bw) and not has_ring_op:
            valid = (
                (tris_all[:, 0] < nv)
                & (tris_all[:, 1] < nv)
                & (tris_all[:, 2] < nv)
                & (tris_all[:, 0] != tris_all[:, 1])
                & (tris_all[:, 1] != tris_all[:, 2])
                & (tris_all[:, 2] != tris_all[:, 0])
            )
            return tris_all[valid].astype(np.uint32, copy=False).ravel()
        return np.empty(0, dtype=np.uint32)

    if hdr != b"\x28\x00\x08\x00":
        return np.empty(0, dtype=np.uint32)

    if bw not in (10, 11):
        # Other ring-cache bit widths with small vertex counts can decode directly.
        if nv <= (1 << bw):
            valid = (
                (tris_all[:, 0] < nv)
                & (tris_all[:, 1] < nv)
                & (tris_all[:, 2] < nv)
                & (tris_all[:, 0] != tris_all[:, 1])
                & (tris_all[:, 1] != tris_all[:, 2])
                & (tris_all[:, 2] != tris_all[:, 0])
            )
            return tris_all[valid].astype(np.uint32, copy=False).ravel()
        return np.empty(0, dtype=np.uint32)

    # Read generous slice of p_fmt (enough for even the largest 30k-vertex mesh).
    fmt_slice = buf[p_fmt : min(len(buf), p_fmt + max(512, qcnt))]
    b = "".join(f"{x:08b}" for x in fmt_slice)

    if bw == 11:
        cache_size = 2048
        bank_size = 512
        bank_bits = 2
        flag_off = 12
        cont_dst_a, cont_dst_b = 11, 21
    else:
        cache_size = 1024
        bank_size = 256
        bank_bits = 3
        flag_off = 13
        cont_dst_a, cont_dst_b = 12, 22

    cache = np.arange(cache_size, dtype=np.int32)
    p = 52
    if b[p : p + 10] not in ("0110001010", "0110011100"):
        nxt_a = b.find("0110001010", 40)
        nxt_b = b.find("0110011100", 40)
        cands = [x for x in (nxt_a, nxt_b) if x >= 0]
        if cands:
            p = min(cands)
    t_cur = 0
    cur_bank = 0
    out_tris: list[np.ndarray] = []

    while p + 10 <= len(b) and t_cur < nt_all:
        op = b[p : p + 10]
        if op == "0110011100":
            # Draw-only final batch: bits [p+39:p+50] encode (ntri // 4).
            # Fall back to remaining buffer capacity only when that field is zero
            # (e.g. compact synthetic draw-only headers).
            last_ntri = int(b[p + 39 : p + 50], 2) * 4 if p + 50 <= len(b) else 0
            end_t = min(nt_all, t_cur + last_ntri) if last_ntri > 0 else nt_all
            sl = tris_all[t_cur:end_t]
            out_tris.append(cache[sl])
            t_cur = end_t
            break
        if op != "0110001010":
            break
        if p + flag_off + 1 > len(b):
            break
        bank = int(b[p + 10 : p + 10 + bank_bits], 2) & 3
        if b[p + flag_off] == "0":
            if p + 25 > len(b):
                break
            nseg = int(b[p + flag_off : p + 25], 2)
            q0 = p + 25
            segs: list[tuple[int, int]] = []
            ok = True
            for si in range(nseg):
                if si == 0:
                    if q0 + 30 > len(b):
                        ok = False
                        break
                    s_idx = int(b[q0 : q0 + 20], 2)
                    c_m1 = int(b[q0 + 20 : q0 + 30], 2)
                    q0 += 30
                else:
                    if q0 + 26 > len(b):
                        ok = False
                        break
                    s_idx = int(b[q0 : q0 + 16], 2)
                    c_m1 = int(b[q0 + 16 : q0 + 26], 2)
                    q0 += 26
                segs.append((s_idx, c_m1 + 1))
            if not ok or q0 + 47 > len(b):
                break
            tail = b[q0 : q0 + 47]
            ntri = int(tail[35:46], 2) * 4
            if ntri > 0:
                end_t = min(nt_all, t_cur + ntri)
                out_tris.append(cache[tris_all[t_cur:end_t]])
                t_cur = end_t
            dst = bank * bank_size
            bank_end = dst + bank_size
            for s_idx, cnt in segs:
                take = min(cnt, bank_end - dst, max(0, nv - s_idx))
                if take > 0:
                    cache[dst : dst + take] = np.arange(s_idx, s_idx + take, dtype=np.int32)
                    dst += take
            cur_bank = bank
            p = q0 + 47
        else:
            nxt_a = b.find("0110001010", p + 30)
            nxt_b = b.find("0110011100", p + 30)
            cands = [x for x in (nxt_a, nxt_b) if x >= 0]
            if not cands:
                break
            nxt = min(cands)
            ln = nxt - p
            n_extra = (ln - 30) // 26
            dst_off = int(b[p + cont_dst_a : p + cont_dst_b], 2)
            # dst_off is relative to the half-cache (banks 0..1 or 2..3).
            dst = (cur_bank & 2) * bank_size + dst_off
            bank_end = (cur_bank + 1) * bank_size
            q0 = nxt - 1 - n_extra * 26
            for _ in range(n_extra):
                s_idx = int(b[q0 : q0 + 16], 2)
                c_m1 = int(b[q0 + 16 : q0 + 26], 2)
                q0 += 26
                take = min(c_m1 + 1, bank_end - dst, max(0, nv - s_idx))
                if take > 0:
                    cache[dst : dst + take] = np.arange(s_idx, s_idx + take, dtype=np.int32)
                    dst += take
            p = nxt

    if not out_tris:
        return np.empty(0, dtype=np.uint32)
    tris = np.vstack(out_tris)
    valid = (
        (tris[:, 0] < nv)
        & (tris[:, 1] < nv)
        & (tris[:, 2] < nv)
        & (tris[:, 0] != tris[:, 1])
        & (tris[:, 1] != tris[:, 2])
        & (tris[:, 2] != tris[:, 0])
    )
    return tris[valid].astype(np.uint32, copy=False).ravel()


def decode_gt6_compressed_indices(buf: bytes, p_idx: int, nv: int, *, p_end: int | None = None) -> np.ndarray:
    """Decode GT6 ``0x00000401``-prefixed 11-bit ``(op2, val9)`` triangle stream.

    Each 11-bit word encodes ``v = ((w & 0x1FF) << 2) | (w >> 9)``.
    Falls back to the legacy 2-bit-edge + N-bit-index decoder when the
    ``0x00000401`` marker is absent.
    """
    if p_idx <= 0 or p_idx + 8 > len(buf) or nv <= 0:
        return np.empty(0, dtype=np.uint32)
    end = p_end if (p_end is not None and p_end > p_idx) else len(buf)
    if buf[p_idx : p_idx + 4] == b"\x00\x00\x04\x01" and end - p_idx >= 12:
        w1 = struct.unpack_from(">I", buf, p_idx + 4)[0]
        raw = buf[p_idx + 4 : end]
        # Build MSB-first bitstream from raw[p_idx+4:end].
        # When w1 == 0x400 the stream begins immediately after w1 (bit 32);
        # otherwise it begins at the first 0b11 marker inside raw.
        bit_off = 32 if w1 == 0x400 else -1
        if bit_off < 0:
            val_all = int.from_bytes(raw[: min(64, len(raw))], "big")
            tb_all = min(64, len(raw)) * 8
            for bpos in range(0, tb_all - 1):
                if ((val_all >> (tb_all - bpos - 2)) & 3) == 3:
                    bit_off = bpos
                    break
        if bit_off < 0:
            return np.empty(0, dtype=np.uint32)
        val_b = int.from_bytes(raw, "big")
        tb_b = len(raw) * 8
        n_words = (tb_b - bit_off) // 11
        vals: list[int] = []
        for i in range(n_words):
            shift = tb_b - bit_off - (i + 1) * 11
            if shift < 0:
                break
            w = (val_b >> shift) & 0x7FF
            v = ((w & 0x1FF) << 2) | (w >> 9)
            if v >= nv:
                break
            if v == 0 and len(vals) >= 3 and vals[-1] == 0 and vals[-2] == 0:
                break
            vals.append(v)
        tris: list[int] = []
        for t in range(len(vals) // 3):
            a, b_i, c_i = vals[t * 3], vals[t * 3 + 1], vals[t * 3 + 2]
            if a != b_i and b_i != c_i and c_i != a:
                tris.extend((a, b_i, c_i))
        return np.array(tris, dtype=np.uint32)

    n1, _n2 = struct.unpack_from(">II", buf, p_idx)
    if n1 == 0 or n1 > 200000:
        return np.empty(0, dtype=np.uint32)
    bits = max(1, (nv - 1).bit_length())
    ibytes = (n1 * bits + 7) // 8
    if p_idx + 8 + ibytes > len(buf):
        return np.empty(0, dtype=np.uint32)
    raw_i = buf[p_idx + 8 : p_idx + 8 + ibytes]
    val_i = int.from_bytes(raw_i, "big")
    tb_i = len(raw_i) * 8
    mask_i = (1 << bits) - 1
    idxs = [(val_i >> (tb_i - (k + 1) * bits)) & mask_i for k in range(n1)]

    t_off = p_idx + 8 + ((ibytes + 1) & ~1)
    tris: list[int] = []
    ip = 0
    a = b_i = c_i = 0
    k = 0
    while ip < n1:
        byte_idx = t_off + (k >> 2)
        if byte_idx >= len(buf):
            break
        code = (buf[byte_idx] >> (6 - 2 * (k & 3))) & 3
        k += 1
        if code == 3:
            if ip + 3 > n1:
                break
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
        else:
            d = idxs[ip]
            ip += 1
            a, b_i, c_i = b_i, a, d
        if a != b_i and b_i != c_i and c_i != a and a < nv and b_i < nv and c_i < nv:
            tris.extend((a, b_i, c_i))
    return np.array(tris, dtype=np.uint32)


def extract_gt6_textures_from_packs(
    body_bytes: bytes,
    packs: Sequence[bytes],
    tex_dir: Path,
) -> list[dict[str, Any]]:
    """Decode GT6 ``TXS3`` textures across one or more decompressed ``body_s`` packs.

    Matches each pack's directory entry ``(tid, data_off)`` by explicit ``tid`` against
    the MDL3 TXS3 header table (never by row ordinal).
    """
    m = Mdl3ModelSet(body_bytes)
    if not m.p_txs3 or m.p_txs3 + 0x20 > len(body_bytes):
        return []
    entries = parse_txs3_entries(body_bytes, m.p_txs3)
    if not entries:
        return []
    entries_by_id = {e.index: e for e in entries}

    tex_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    decoded_ids: set[int] = set()
    for pack_idx, dec in enumerate(packs):
        if len(dec) < 0x20:
            continue
        n_tex_dir = struct.unpack_from(">H", dec, 0x16)[0]
        p_tex_tbl = struct.unpack_from(">I", dec, 0x1C)[0]
        if n_tex_dir <= 0 or p_tex_tbl <= 0 or p_tex_tbl + n_tex_dir * 16 > len(dec):
            continue
        for di in range(n_tex_dir):
            tid, data_off = struct.unpack_from(">II", dec, p_tex_tbl + di * 16)
            if tid in decoded_ids:
                continue
            e = entries_by_id.get(tid)
            if e is None:
                continue
            if data_off <= 0 or e.data_size <= 0 or data_off + e.data_size > len(dec):
                continue
            if e.width <= 0 or e.height <= 0 or e.width > 4096 or e.height > 4096:
                continue
            patched = dc_replace(e, data_off=data_off, data_size=e.data_size)
            try:
                img = decode_txs3_entry(dec, patched)
                fn = f"tex_{e.index:03d}.png"
                img.save(tex_dir / fn, format="PNG")
                decoded_ids.add(tid)
                rec: dict[str, Any] = {
                    "index": e.index,
                    "file": fn,
                    "width": e.width,
                    "height": e.height,
                    "cell_gcm_fmt": f"0x{e.fmt:02X}",
                    "body_s_off": f"0x{data_off:X}",
                }
                if pack_idx > 0:
                    rec["pack"] = pack_idx
                out.append(rec)
            except Exception:
                continue
    # Fall back to inline TXS3 payloads for entries absent from body_s packs.
    for e in entries:
        if e.index in decoded_ids:
            continue
        # parse_txs3_entries() rebases a relative offset into the MDL3 buffer.
        # A raw header offset of zero means the payload is absent/external; it
        # must not be mistaken for an inline payload at p_txs3 (the header).
        if e.raw_data_off <= 0:
            continue
        if e.data_off <= 0 or e.data_size <= 0 or e.data_off + e.data_size > len(body_bytes):
            continue
        if e.width <= 0 or e.height <= 0 or e.width > 4096 or e.height > 4096:
            continue
        try:
            img = decode_txs3_entry(body_bytes, e)
            fn = f"tex_{e.index:03d}.png"
            img.save(tex_dir / fn, format="PNG")
            decoded_ids.add(e.index)
            out.append({
                "index": e.index,
                "file": fn,
                "width": e.width,
                "height": e.height,
                "cell_gcm_fmt": f"0x{e.fmt:02X}",
                "inline_off": f"0x{e.data_off:X}",
            })
        except Exception:
            continue
    out.sort(key=lambda r: int(r["index"]))
    return out


def extract_gt6_textures(body_bytes: bytes, body_s_dec: bytes, tex_dir: Path) -> list[dict[str, Any]]:
    """Decode GT6 ``TXS3`` textures using ``hq/body`` headers + ``body_s.dec`` ID directory."""
    return extract_gt6_textures_from_packs(body_bytes, (body_s_dec,), tex_dir)


def _decode_pmsh_normals(
    buf: bytes,
    s0: int, s1: int, s2: int, p_idx: int,
    nv: int,
    qinfo: dict[str, Any],
    pfvf: dict[str, Any] | None,
    has_extra: bool,
) -> np.ndarray | None:
    """Decode authored DEC3N normals when the PMSH stream layout exposes them."""
    if pfvf is None:
        return None
    attr = next(
        (a for a in pfvf.get("attrs", ())
         if str(a.get("name", "")).lower() == "normal"
         and int(a.get("dtype", 0)) == 6 and int(a.get("count", 0)) == 1),
        None,
    )
    if attr is None:
        return None
    stride = int(pfvf.get("stride") or 0)
    off = int(attr["offset"])

    def decode(words: np.ndarray) -> np.ndarray | None:
        normals = _decode_dec3n_normals(words)
        if normals.shape != (nv, 3) or not np.isfinite(normals).all():
            return None
        return normals

    if has_extra and (int(qinfo.get("bw") or 0) == 32 or off == 12):
        base_b = 6 if (qinfo["bx"], qinfo["by"], qinfo["bz"]) == (16, 16, 16) else 5
        step = base_b + 4
        if s0 >= 0 and s0 + nv * step <= len(buf):
            arr = np.frombuffer(buf[s0 : s0 + nv * step], dtype=np.uint8).reshape(nv, step)
            normals = decode(np.ascontiguousarray(arr[:, base_b : base_b + 4]).view(">u4").ravel())
            if normals is not None:
                return normals

    for start, end in ((s1, s2 if s2 > s1 else p_idx), (s2, p_idx)):
        if start <= 0 or end <= start or stride <= 0 or off + 4 > stride:
            continue
        span = end - start
        if not (nv * stride <= span <= nv * stride + 64):
            continue
        arr = np.frombuffer(buf[start : start + nv * stride], dtype=np.uint8).reshape(nv, stride)
        normals = decode(np.ascontiguousarray(arr[:, off : off + 4]).view(">u4").ravel())
        if normals is not None:
            return normals

    if has_extra:
        base_b = 6 if (qinfo["bx"], qinfo["by"], qinfo["bz"]) == (16, 16, 16) else 5
        step = base_b + 4
        if s0 >= 0 and s0 + nv * step <= len(buf):
            arr = np.frombuffer(buf[s0 : s0 + nv * step], dtype=np.uint8).reshape(nv, step)
            normals = decode(np.ascontiguousarray(arr[:, base_b : base_b + 4]).view(">u4").ravel())
            if normals is not None:
                return normals
    return None


def _decode_pmsh_sub_list(
    buf: bytes,
    p_spu: int,
    n_sub: int,
    qinfo: dict[str, Any] | None,
    pfvf: dict[str, Any] | None,
    stats: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Decode ``n_sub`` 48-byte ``PMSH`` SPU sub-chunk records from ``buf``."""
    all_pos: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    v_base = 0
    for si in range(n_sub):
        sub_off = p_spu + si * 0x30
        if sub_off + 0x30 > len(buf):
            break
        s0, _, _, s1, s2, p_idx, p_fmt, _, nv_raw, _nv2, qcnt, flags = struct.unpack_from(">12I", buf, sub_off)
        nv = nv_raw & 0xFFFF
        if nv <= 0 or s0 <= 0 or qinfo is None:
            continue
        # Determine strided (bw=32, +4B/vert) vs packed directly from stream-0 byte
        # span when stream-1 or stream-2 follows stream-0, falling back to qinfo["bw"].
        has_extra = qinfo["bw"] == 32
        s0_end = s1 if s1 > s0 else (s2 if s2 > s0 else 0)
        if s0_end > s0:
            base_b = 6 if (qinfo["bx"], qinfo["by"], qinfo["bz"]) == (16, 16, 16) else 5
            s0_bytes = s0_end - s0
            pad_lim = 256 if s1 == 0 else 64
            if nv * (base_b + 4) <= s0_bytes < nv * (base_b + 4) + pad_lim:
                has_extra = True
            elif nv * base_b <= s0_bytes < nv * base_b + pad_lim:
                has_extra = False
        pos = unpack_pmsh_positions(buf, s0, nv, qinfo, has_extra_u32=has_extra)
        if pos is None:
            continue
        s1_end = s2 if s2 > s1 else p_idx
        uvs = unpack_pmsh_uvs(buf, s1, s1_end, nv, pfvf)
        tris = decode_gt6_pfmt_spu(buf, p_idx, p_fmt, nv, qcnt, flags=flags)
        if len(tris) < 3:
            tris = decode_gt6_compressed_indices(buf, p_idx, nv, p_end=p_fmt if p_fmt > p_idx else None)
        if len(tris) < 3 or not np.isfinite(pos).all():
            continue
        smooth = _compute_smooth_normals(pos, tris)
        source = _decode_pmsh_normals(buf, s0, s1, s2, p_idx, nv, qinfo, pfvf, has_extra)
        if source is not None:
            dot = np.einsum("ij,ij->i", smooth, source)
            if np.isfinite(dot).all() and np.median(dot) >= 0.8:
                normals = _authored_normals(smooth, source)
                stats["pmsh_normal_authored_chunks"] = stats.get("pmsh_normal_authored_chunks", 0) + 1
                stats["pmsh_normal_verts_authored"] = stats.get("pmsh_normal_verts_authored", 0) + int((dot > 0).sum())
                stats["pmsh_normal_verts_fallback"] = stats.get("pmsh_normal_verts_fallback", 0) + int((dot <= 0).sum())
            else:
                normals = smooth
                stats["pmsh_normal_fallback_smooth_chunks"] = stats.get("pmsh_normal_fallback_smooth_chunks", 0) + 1
                stats["pmsh_normal_verts_fallback"] = stats.get("pmsh_normal_verts_fallback", 0) + nv
        else:
            normals = smooth
            stats["pmsh_normal_fallback_smooth_chunks"] = stats.get("pmsh_normal_fallback_smooth_chunks", 0) + 1
            stats["pmsh_normal_verts_fallback"] = stats.get("pmsh_normal_verts_fallback", 0) + nv
        all_pos.append(pos)
        all_uvs.append(uvs)
        all_idx.append(tris + v_base)
        all_nrm.append(normals)
        v_base += nv
        stats["decoded_sub_chunks"] += 1
        if has_extra:
            stats["pmsh_strided_sub_chunks"] += 1
        else:
            stats["pmsh_packed_sub_chunks"] += 1
    if not all_pos:
        return None
    return np.vstack(all_pos), np.vstack(all_uvs), np.concatenate(all_idx), np.vstack(all_nrm)


def _scan_gt6_vm_draws(code: bytes) -> list[tuple[int, int]]:
    """Extract ``(mesh_idx, slot)`` pairs from 3-byte ``0x3B`` draw ops in a GT6 VM slice."""
    draws: list[tuple[int, int]] = []
    i = 0
    n = len(code)
    while i < n:
        op = code[i]
        if op == 0x3B and i + 2 < n:
            draws.append((code[i + 1], code[i + 2]))
            i += 3
        elif op == 0x0E and i + 1 < n:
            sub = code[i + 1]
            if sub == 0x11:
                i += 66
            elif sub == 0x12:
                i += 14
            elif sub == 0x06:
                i += 3
            else:
                i += 2
        elif op == 0x02 and i + 4 < n and code[i + 1] == 0x00 and code[i + 2] in (0x04, 0x05):
            i += 5
        elif op == 0x0A and i + 2 < n:
            i += 3
        elif op == 0x09 and i + 1 < n:
            i += 2
        elif op in (0x71, 0x72) and i + 4 < n:
            i += 5
        else:
            i += 1
    return draws


def parse_gt6_body_vm_roles(
    body_bytes: bytes,
    m: Mdl3ModelSet | None = None,
) -> dict[str, Any]:
    """Recover LOD level and semantic group roles for unnamed meshes in GT6 ``GTBE_BODY`` VM.

    Parses two exact GT6 VM structures:
      1. ``02 00 04 <u16_len> 09 <u8_skip0> <branch0> 09 <u8_skip1> <branch1>``
         LOD switches: when both branches contain draws, unnamed meshes in
         ``branch1`` are classified as lower LODs (never dropping ``branch1``
         when ``branch0`` is empty). When ``branch0`` shares a switch with—or
         immediately follows—a named ``|GT_INTERIOR|`` draw, unnamed meshes in
         ``branch0`` receive a synthetic ``|GT_INTERIOR|LOW|interior_l|`` path.
      2. ``0x3B <mesh_u8> <slot_u8>`` draws with ``slot > 0``: when a named
         ``GTM_SUSPENSION_{FL,FR,RL,RR}`` sibling shares the exact same ``slot``,
         unnamed meshes in that slot inherit the corner caliper prefix so
         suspension offsets reposition them onto the correct wheel origin.
    """
    if m is None:
        m = Mdl3ModelSet(body_bytes, textured=True)
    result: dict[str, Any] = {
        "lower_lod_meshes": set(),
        "synthetic_names": {},
        "caliper_slots": {},
    }
    vm_code = b""
    for k in range(m.model_cnt):
        p_name, idx = struct.unpack_from(">II", body_bytes, m.p_mnames + k * 8)
        if not (0 < p_name < len(body_bytes)):
            continue
        end = body_bytes.find(b"\x00", p_name)
        if end < 0:
            continue
        gname = body_bytes[p_name:end].decode("ascii", "replace")
        if gname == "GTBE_BODY":
            row = m.p_models + idx * 48
            _cnt, _box, vm_off, vm_len = struct.unpack_from(">4I", body_bytes, row + 16)
            if 0 < vm_off and vm_off + vm_len <= len(body_bytes):
                vm_code = body_bytes[vm_off : vm_off + vm_len]
            break
    if not vm_code:
        return result

    def _is_unnamed(mi: int) -> bool:
        nm = m.mesh_names.get(mi, "")
        return not nm or nm == f"mesh_{mi}"

    def _is_interior_name(nm: str) -> bool:
        return "|GT_INTERIOR|" in nm.upper()

    # Pass 1: group all draws by non-zero slot for suspension/caliper corner propagation.
    slot_draws: dict[int, list[int]] = {}
    for mi, slot in _scan_gt6_vm_draws(vm_code):
        if slot > 0:
            slot_draws.setdefault(slot, []).append(mi)
    for slot, members in sorted(slot_draws.items()):
        corner = None
        has_caliper = False
        for mi in members:
            nm = m.mesh_names.get(mi, "")
            up = nm.upper()
            for tag in ("FL", "FR", "RL", "RR"):
                if f"|GTM_SUSPENSION_{tag}|" in up:
                    corner = tag
                    break
            if "GT_CUSTOM_CALIPER_" in up:
                has_caliper = True
        if corner is not None and has_caliper:
            result["caliper_slots"][slot] = corner
            for mi in members:
                if _is_unnamed(mi):
                    result["synthetic_names"][mi] = (
                        f"|GTBE_BODY|FIX|GT_LOD|LOD_H|GT_BATCH_FIX|"
                        f"GTM_SUSPENSION_{corner}|GT_CUSTOM_CALIPER_{corner}|"
                        f"vm_mesh_{mi}|vm_mesh_{mi}Shape"
                    )

    # Pass 2: walk VM linearly to parse 02 00 04 LOD switches and preceding named draws.
    i = 0
    n = len(vm_code)
    last_named = ""
    while i < n:
        op = vm_code[i]
        if op == 0x0E and i + 1 < n:
            sub = vm_code[i + 1]
            if sub == 0x11:
                i += 66
            elif sub == 0x12:
                i += 14
            elif sub == 0x06:
                i += 3
            else:
                i += 2
            continue
        if op == 0x3B and i + 2 < n:
            mi = vm_code[i + 1]
            if not _is_unnamed(mi):
                last_named = m.mesh_names[mi]
            i += 3
            continue
        if op == 0x02 and i + 4 < n and vm_code[i + 1] == 0x00 and vm_code[i + 2] in (0x04, 0x05):
            if i + 6 < n and vm_code[i + 2] == 0x04 and vm_code[i + 5] == 0x09:
                b1_rel = struct.unpack_from(">H", vm_code, i + 3)[0]
                b0_start = i + 7
                b1_start = i + 5 + b1_rel
                if b0_start <= b1_start - 2 and b1_start <= n and vm_code[b1_start - 2] == 0x09:
                    b0_draws = _scan_gt6_vm_draws(vm_code[b0_start : b1_start - 2])
                    b1_skip = vm_code[b1_start - 1]
                    b1_end = b1_start + b1_skip
                    b1_draws = _scan_gt6_vm_draws(vm_code[b1_start:b1_end]) if (b1_skip > 0 and b1_end <= n) else []
                    if b0_draws and b1_draws:
                        for mi, _slot in b1_draws:
                            if _is_unnamed(mi):
                                result["lower_lod_meshes"].add(mi)
                        b0_has_interior = any(_is_interior_name(m.mesh_names.get(mi, "")) for mi, _ in b0_draws)
                        b0_all_unnamed = all(_is_unnamed(mi) for mi, _ in b0_draws)
                        if b0_has_interior or (b0_all_unnamed and _is_interior_name(last_named)):
                            for mi, slot in b0_draws:
                                if slot == 0 and _is_unnamed(mi) and mi not in result["synthetic_names"]:
                                    result["synthetic_names"][mi] = (
                                        f"|GTBE_BODY|FIX|GT_LOD|LOD_L|GT_INTERIOR_SHARE|"
                                        f"NON_SHARE_GROUP|GT_INTERIOR|LOW|interior_l|"
                                        f"vm_mesh_{mi}|vm_mesh_{mi}Shape"
                                    )
                    for mi, _slot in b0_draws + b1_draws:
                        if not _is_unnamed(mi):
                            last_named = m.mesh_names[mi]
                    i = b1_end if (b1_skip > 0 and b1_end <= n) else b1_start
                    continue
            i += 5
            continue
        if op == 0x0A and i + 2 < n:
            i += 3
        elif op == 0x09 and i + 1 < n:
            i += 2
        elif op in (0x71, 0x72) and i + 4 < n:
            i += 5
        else:
            i += 1
    return result


def decode_body_s_meshes(
    body_bytes: bytes,
    body_s_dec: bytes,
    *,
    exclude_proxies: bool = True,
    extra_packs: Sequence[bytes] = (),
) -> tuple[Mdl3ModelSet, list[DecodedMesh], dict[str, Any]]:
    """Decode all meshes in a GT6 ``body`` + decompressed ``body_s`` pack(s)."""
    m = Mdl3ModelSet(body_bytes, textured=True)
    all_mats = m._parse_materials_summary(all_shapes=True)
    if all_mats:
        m.materials = all_mats
    sec1_end, _total_sz, tex_sz = struct.unpack_from(">3I", body_s_dec, 4)
    n_entries, n_unk = struct.unpack_from(">HH", body_s_dec, 0x14)
    pmsh = parse_pmsh_tables(body_bytes)
    pmsh_q = pmsh["q_list"][0] if (pmsh and pmsh["q_list"]) else None
    pmsh_entries = pmsh["entries"] if pmsh else []
    pmsh_fvfs = pmsh["fvf_list"] if pmsh else []
    pmsh_qs = pmsh["q_list"] if pmsh else []

    non_explicit = [
        i for i in range(m.mesh_cnt)
        if struct.unpack_from(">12I", body_bytes, m.p_meshes + i * 0x30)[2] == 0
    ]
    pos_in_non_exp = {mi: idx for idx, mi in enumerate(non_explicit)}

    # Collect LEVEL_0 sibling prefixes per slash-separated segment so paired
    # LEVEL_1/2/3 LODs are not double-emitted into the same exterior mesh.
    from modkit.formats.gt7.lod import is_lower_lod, level0_prefixes
    zero_prefixes = level0_prefixes(m.mesh_names.values())
    vm_roles = parse_gt6_body_vm_roles(body_bytes, m)
    lower_lod_vm: set[int] = vm_roles["lower_lod_meshes"]
    synthetic_names: dict[int, str] = vm_roles["synthetic_names"]

    decoded: list[DecodedMesh] = []
    seen_meshes: set[int] = set()
    stats: dict[str, Any] = {
        "n_entries": n_entries,
        "n_unk": n_unk,
        "sec1_end": sec1_end,
        "tex_sz": tex_sz,
        "decoded_entries": 0,
        "decoded_sub_chunks": 0,
        "pmsh_packed_sub_chunks": 0,
        "pmsh_strided_sub_chunks": 0,
        "excluded_proxies": 0,
        "excluded_lower_lods": 0,
        "extra_pack_entries": 0,
        "failed_entries": 0,
    }
    if pmsh_q is not None:
        stats["pmsh_quant"] = {
            "bits": [pmsh_q["bx"], pmsh_q["by"], pmsh_q["bz"], pmsh_q["bw"]],
            "dims_m": pmsh_q["dims"],
            "min_m": pmsh_q["min"],
            "max_m": pmsh_q["max"],
            "qcnt": pmsh_q["qcnt"],
        }

    if vm_roles["lower_lod_meshes"] or vm_roles["synthetic_names"]:
        stats["vm_roles"] = {
            "lower_lod_meshes": len(vm_roles["lower_lod_meshes"]),
            "synthetic_names": len(vm_roles["synthetic_names"]),
            "caliper_slots": dict(vm_roles["caliper_slots"]),
        }

    all_packs = (body_s_dec, *extra_packs)
    for pack_idx, pack_buf in enumerate(all_packs):
        if len(pack_buf) < 0x20:
            continue
        pn_entries = struct.unpack_from(">H", pack_buf, 0x14)[0]
        pp_entries = struct.unpack_from(">I", pack_buf, 0x18)[0]
        if pn_entries <= 0 or pp_entries <= 0 or pp_entries + pn_entries * 0x20 > len(pack_buf):
            continue
        for ei in range(pn_entries):
            e_off = pp_entries + ei * 0x20
            mesh_idx, _u1, _u2, p_bbox, _p_lod, p_spu, _p_next, n_sub = struct.unpack_from(">8I", pack_buf, e_off)
            if n_sub == 0 or p_spu == 0 or mesh_idx in seen_meshes:
                continue
            raw_name = m.mesh_names.get(mesh_idx, "")
            name = raw_name if raw_name else synthetic_names.get(mesh_idx, f"mesh_{mesh_idx}")
            if exclude_proxies and not m.is_primary_mesh(mesh_idx):
                stats["excluded_proxies"] += 1
                continue
            if exclude_proxies and (mesh_idx in lower_lod_vm or is_lower_lod(name, zero_prefixes)):
                stats["excluded_lower_lods"] += 1
                continue
            if p_bbox <= 0 or p_bbox + 0x60 > len(pack_buf):
                stats["failed_entries"] += 1
                continue

            mat_idx = 0
            fvf_idx = 0
            if mesh_idx < m.mesh_cnt:
                mv = struct.unpack_from(">12I", body_bytes, m.p_meshes + mesh_idx * 0x30)
                fvf_idx = mv[0] & 0xFFFF
                mat_idx = (mv[1] >> 16) & 0xFFFF

            qinfo = pmsh_q
            pfvf = None
            pm_idx = pos_in_non_exp.get(mesh_idx, ei)
            if 0 <= pm_idx < len(pmsh_entries):
                pent = pmsh_entries[pm_idx]
                if 0 <= pent["q_idx"] < len(pmsh_qs):
                    qinfo = pmsh_qs[pent["q_idx"]]
                if 0 <= pent["pfvf_idx"] < len(pmsh_fvfs):
                    pfvf = pmsh_fvfs[pent["pfvf_idx"]]

            res = _decode_pmsh_sub_list(pack_buf, p_spu, n_sub, qinfo, pfvf, stats)
            if res is None:
                stats["failed_entries"] += 1
                continue
            positions, uvs_all, indices, normals = res
            decoded.append(
                DecodedMesh(
                    mesh_idx=mesh_idx,
                    name=name,
                    mat_idx=mat_idx,
                    fvf_idx=fvf_idx,
                    positions=positions,
                    normals=normals,
                    uvs=uvs_all,
                    indices=indices,
                    bbox_min=tuple(float(x) for x in positions.min(axis=0)),
                    bbox_max=tuple(float(x) for x in positions.max(axis=0)),
                )
            )
            seen_meshes.add(mesh_idx)
            stats["decoded_entries"] += 1
            if pack_idx > 0:
                stats["extra_pack_entries"] += 1

    return m, decoded, stats


def decode_inline_pmsh_mdl3(
    mdl_bytes: bytes,
    *,
    exclude_proxies: bool = False,
) -> tuple[Mdl3ModelSet, list[DecodedMesh], dict[str, Any]]:
    """Decode a standalone GT6 ``MDL3`` with inline ``PMSH`` data (wheels, interior)."""
    m = Mdl3ModelSet(mdl_bytes, textured=True)
    all_mats = m._parse_materials_summary(all_shapes=True)
    if all_mats:
        m.materials = all_mats
    pmsh = parse_pmsh_tables(mdl_bytes)
    stats: dict[str, Any] = {
        "decoded_entries": 0,
        "decoded_sub_chunks": 0,
        "pmsh_packed_sub_chunks": 0,
        "pmsh_strided_sub_chunks": 0,
        "explicit_entries": 0,
        "failed_entries": 0,
    }
    decoded: list[DecodedMesh] = []
    non_explicit = [
        i for i in range(m.mesh_cnt)
        if struct.unpack_from(">12I", mdl_bytes, m.p_meshes + i * 0x30)[2] == 0
    ]
    if pmsh is not None:
        p_entries = pmsh["entries"]
        p_qs = pmsh["q_list"]
        p_fvfs = pmsh["fvf_list"]
        for ei, mesh_idx in enumerate(non_explicit):
            if exclude_proxies and not m.is_primary_mesh(mesh_idx):
                continue
            if ei >= len(p_entries):
                stats["failed_entries"] += 1
                continue
            pent = p_entries[ei]
            if not pent["p_spu"] or not pent["n_sub"]:
                continue
            qinfo = p_qs[pent["q_idx"]] if 0 <= pent["q_idx"] < len(p_qs) else (p_qs[0] if p_qs else None)
            pfvf = p_fvfs[pent["pfvf_idx"]] if 0 <= pent["pfvf_idx"] < len(p_fvfs) else None
            res = _decode_pmsh_sub_list(mdl_bytes, pent["p_spu"], pent["n_sub"], qinfo, pfvf, stats)
            if res is None:
                stats["failed_entries"] += 1
                continue
            positions, uvs_all, indices, normals = res
            mv = struct.unpack_from(">12I", mdl_bytes, m.p_meshes + mesh_idx * 0x30)
            decoded.append(
                DecodedMesh(
                    mesh_idx=mesh_idx,
                    name=m.mesh_names.get(mesh_idx, f"mesh_{mesh_idx}"),
                    mat_idx=(mv[1] >> 16) & 0xFFFF,
                    fvf_idx=mv[0] & 0xFFFF,
                    positions=positions,
                    normals=normals,
                    uvs=uvs_all,
                    indices=indices,
                    bbox_min=tuple(float(x) for x in positions.min(axis=0)),
                    bbox_max=tuple(float(x) for x in positions.max(axis=0)),
                )
            )
            stats["decoded_entries"] += 1

    # Include explicit vertex/index meshes (wheel shadow proxies, interior mirrors, etc.).
    for mesh_idx in range(m.mesh_cnt):
        if mesh_idx in non_explicit:
            continue
        if exclude_proxies and not m.is_primary_mesh(mesh_idx):
            continue
        dm = m.decode_mesh(mesh_idx)
        if dm is not None:
            decoded.append(dm)
            stats["explicit_entries"] += 1

    return m, decoded, stats


def write_glb(meshes: list[DecodedMesh], materials: list[dict[str, Any]], glb_path: Path) -> dict[str, Any]:
    """Pack a ``DecodedMesh`` list into a self-contained glTF 2.0 ``.glb`` file."""
    bin_blob = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    gltf_mats: list[dict[str, Any]] = []

    def add_bv(data: bytes, target: int | None = None) -> int:
        while len(bin_blob) % 4 != 0:
            bin_blob.append(0)
        off = len(bin_blob)
        bin_blob.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    mat_map: dict[int, int] = {}
    for dm in meshes:
        if dm.mat_idx not in mat_map:
            base_color = [0.65, 0.65, 0.65, 1.0]
            mname = f"mat_{dm.mat_idx}"
            if 0 <= dm.mat_idx < len(materials):
                base_color = materials[dm.mat_idx].get("base_color", base_color)
            # Keep GT5-compatible mat_<idx> naming and extras.gt5_diffuse so mdl4_compiler resolves textures directly.
            mat_map[dm.mat_idx] = len(gltf_mats)
            mat_entry: dict[str, Any] = {
                "name": mname,
                "pbrMetallicRoughness": {
                    "baseColorFactor": base_color,
                    "metallicFactor": 0.2,
                    "roughnessFactor": 0.4,
                },
                "doubleSided": True,
            }
            if 0 <= dm.mat_idx < len(materials):
                diff_id = (materials[dm.mat_idx].get("shader_ref") or {}).get("diffuse_texture")
                if diff_id is not None:
                    mat_entry["extras"] = {"gt5_diffuse": int(diff_id)}
            gltf_mats.append(mat_entry)

    all_mins: list[list[float]] = []
    all_maxs: list[list[float]] = []
    v_total = 0
    t_total = 0
    for dm in meshes:
        pos = np.ascontiguousarray(dm.positions, dtype="<f4")
        nrm = np.ascontiguousarray(dm.normals, dtype="<f4")
        uv = np.ascontiguousarray(dm.uvs, dtype="<f4")
        idx = np.ascontiguousarray(dm.indices, dtype="<u4")

        bv_pos = add_bv(pos.tobytes(), 34962)
        bv_nrm = add_bv(nrm.tobytes(), 34962)
        bv_uv = add_bv(uv.tobytes(), 34962)
        bv_idx = add_bv(idx.tobytes(), 34963)

        pmin = [float(x) for x in pos.min(axis=0)]
        pmax = [float(x) for x in pos.max(axis=0)]
        all_mins.append(pmin)
        all_maxs.append(pmax)

        acc_pos = len(accessors)
        accessors.append(
            {"bufferView": bv_pos, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": pmin, "max": pmax}
        )
        acc_nrm = len(accessors)
        accessors.append({"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        acc_idx = len(accessors)
        accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR"})

        m_idx = len(gltf_meshes)
        gltf_meshes.append(
            {
                "name": dm.name,
                "primitives": [
                    {
                        "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
                        "indices": acc_idx,
                        "material": mat_map[dm.mat_idx],
                    }
                ],
            }
        )
        nodes.append(
            {
                "name": dm.name,
                "mesh": m_idx,
                "extras": {"gt5_mesh": dm.mesh_idx, "gt5_material": dm.mat_idx, "switches": {}},
            }
        )
        v_total += len(pos)
        t_total += len(idx) // 3

    while len(bin_blob) % 4 != 0:
        bin_blob.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "gt-car-museum-gt6"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": gltf_mats,
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    with glb_path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)

    gmin = np.array(all_mins).min(axis=0).tolist() if all_mins else [0.0, 0.0, 0.0]
    gmax = np.array(all_maxs).max(axis=0).tolist() if all_maxs else [0.0, 0.0, 0.0]
    return {
        "glb_file": str(glb_path),
        "meshes_exported": len(meshes),
        "vertices_total": v_total,
        "triangles_total": t_total,
        "bbox_min": [round(x, 4) for x in gmin],
        "bbox_max": [round(x, 4) for x in gmax],
        "dimensions_m": {
            "width_x": round(gmax[0] - gmin[0], 4),
            "height_y": round(gmax[1] - gmin[1], 4),
            "length_z": round(gmax[2] - gmin[2], 4),
        },
    }
