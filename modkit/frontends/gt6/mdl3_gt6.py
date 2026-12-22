# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT6 PS3 MDL3 + streamed ``body_s`` decoder and glTF 2.0 (``.glb``) writer.

Uses native ``PMSH`` quantization parameters verbatim from the MDL3 container
(supports both tightly packed 6B/5B and strided 10B/9B tessellation streams
with zero bounding-box fitting).
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
import json
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np

from modkit.frontends.gt5.mdl3 import DecodedMesh, Mdl3ModelSet, _compute_smooth_normals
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


def parse_pmsh_global_quant(body_bytes: bytes) -> dict[str, Any] | None:
    """Read native GT6 ``PMSH`` quantization parameters from ``hq/body`` or ``race/body``."""
    pmsh = body_bytes.find(b"PMSH")
    if pmsh < 0 or pmsh + 0x24 > len(body_bytes):
        return None
    qcnt = struct.unpack_from(">H", body_bytes, pmsh + 0x14)[0]
    p_qlist = struct.unpack_from(">I", body_bytes, pmsh + 0x20)[0]
    if qcnt <= 0 or p_qlist <= 0 or p_qlist + 8 > len(body_bytes):
        return None
    _cnt, pb = struct.unpack_from(">II", body_bytes, p_qlist)
    if pb <= 0 or pb + 0x30 > len(body_bytes):
        return None
    total_bits = struct.unpack_from(">I", body_bytes, pb)[0]
    bx, by, bz, bw = struct.unpack_from(">4B", body_bytes, pb + 4)
    if bx <= 0 or by <= 0 or bz <= 0 or bx > 24 or by > 24 or bz > 24:
        return None
    f0 = np.array(struct.unpack_from(">3f", body_bytes, pb + 0x10), dtype=np.float32)
    f1 = np.array(struct.unpack_from(">3f", body_bytes, pb + 0x20), dtype=np.float32)
    if not (np.isfinite(f0).all() and np.isfinite(f1).all()):
        return None
    return {
        "pmsh_off": pmsh,
        "qcnt": qcnt,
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

    if hdr != b"\x28\x00\x08\x00":
        return np.empty(0, dtype=np.uint32)

    if bw != 11:
        # Non-11-bit ring-cache streams with small vertex counts can decode directly.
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

    cache = np.arange(2048, dtype=np.int32)
    p = 52
    t_cur = 0
    cur_bank = 0
    out_tris: list[np.ndarray] = []

    while p + 10 <= len(b) and t_cur < nt_all:
        op = b[p : p + 10]
        if op == "0110011100":
            # Draw-only final batch (also used for entire small meshes).
            sl = tris_all[t_cur:nt_all]
            out_tris.append(cache[sl])
            t_cur = nt_all
            break
        if op != "0110001010":
            break
        if p + 13 > len(b):
            break
        bank = int(b[p + 10 : p + 12], 2)
        if b[p + 12] == "0":
            if p + 25 > len(b):
                break
            nseg = int(b[p + 12 : p + 25], 2)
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
            dst = bank * 512
            bank_end = dst + 512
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
            dst_off = int(b[p + 11 : p + 21], 2)
            # dst_off is relative to the 1024-slot half-cache (banks 0..1 or 2..3).
            dst = (cur_bank & 2) * 512 + dst_off
            bank_end = (cur_bank + 1) * 512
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


def extract_gt6_textures(body_bytes: bytes, body_s_dec: bytes, tex_dir: Path) -> list[dict[str, Any]]:
    """Decode GT6 ``TXS3`` textures using ``hq/body`` headers + ``body_s.dec+0x1C`` offset table."""
    m = Mdl3ModelSet(body_bytes)
    if not m.p_txs3 or m.p_txs3 + 0x20 > len(body_bytes):
        return []
    entries = parse_txs3_entries(body_bytes, m.p_txs3)
    if not entries:
        return []
    p_tex_tbl = struct.unpack_from(">I", body_s_dec, 0x1C)[0]
    if p_tex_tbl <= 0 or p_tex_tbl + len(entries) * 16 > len(body_s_dec):
        return []

    tex_dir.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for i, e in enumerate(entries):
        _tid, data_off = struct.unpack_from(">II", body_s_dec, p_tex_tbl + i * 16)
        if data_off <= 0 or e.data_size <= 0 or data_off + e.data_size > len(body_s_dec):
            continue
        if e.width <= 0 or e.height <= 0 or e.width > 4096 or e.height > 4096:
            continue
        patched = dc_replace(e, data_off=data_off, data_size=e.data_size)
        try:
            img = decode_txs3_entry(body_s_dec, patched)
            fn = f"tex_{e.index:03d}.png"
            img.save(tex_dir / fn, format="PNG")
            out.append(
                {
                    "index": e.index,
                    "file": fn,
                    "width": e.width,
                    "height": e.height,
                    "cell_gcm_fmt": f"0x{e.fmt:02X}",
                    "body_s_off": f"0x{data_off:X}",
                }
            )
        except Exception:
            continue
    return out


def decode_body_s_meshes(
    body_bytes: bytes,
    body_s_dec: bytes,
    *,
    exclude_proxies: bool = True,
) -> tuple[Mdl3ModelSet, list[DecodedMesh], dict[str, Any]]:
    """Decode all meshes in a GT6 ``body`` + decompressed ``body_s`` pair."""
    m = Mdl3ModelSet(body_bytes)
    sec1_end, _total_sz, tex_sz = struct.unpack_from(">3I", body_s_dec, 4)
    n_entries, n_unk = struct.unpack_from(">HH", body_s_dec, 0x14)
    p_entries = struct.unpack_from(">I", body_s_dec, 0x18)[0]
    pmsh_q = parse_pmsh_global_quant(body_bytes)

    decoded: list[DecodedMesh] = []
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

    for ei in range(n_entries):
        e_off = p_entries + ei * 0x20
        mesh_idx, _u1, _u2, p_bbox, _p_lod, p_spu, _p_next, n_sub = struct.unpack_from(">8I", body_s_dec, e_off)
        if n_sub == 0 or p_spu == 0:
            continue
        if exclude_proxies and not m.is_primary_mesh(mesh_idx):
            stats["excluded_proxies"] += 1
            continue
        if p_bbox <= 0 or p_bbox + 0x60 > len(body_s_dec):
            stats["failed_entries"] += 1
            continue

        mat_idx = 0
        fvf_idx = 0
        if mesh_idx < m.mesh_cnt:
            mv = struct.unpack_from(">12I", body_bytes, m.p_meshes + mesh_idx * 0x30)
            fvf_idx = mv[0] & 0xFFFF
            mat_idx = (mv[1] >> 16) & 0xFFFF
        name = m.mesh_names.get(mesh_idx, f"mesh_{mesh_idx}")

        all_pos: list[np.ndarray] = []
        all_uvs: list[np.ndarray] = []
        all_idx: list[np.ndarray] = []
        v_base = 0
        for si in range(n_sub):
            sub_off = p_spu + si * 0x30
            if sub_off + 0x30 > len(body_s_dec):
                break
            s0, _, _, s1, _, p_idx, _p_fmt, _, nv_raw, _nv2, _ntri, _flags = struct.unpack_from(
                ">12I", body_s_dec, sub_off
            )
            nv = nv_raw & 0xFFFF
            nv_hi = (nv_raw >> 16) & 0xFFFF
            has_extra = bool(nv_hi & 0x0040)
            if nv <= 0 or s0 <= 0 or pmsh_q is None:
                continue

            pos = unpack_pmsh_positions(body_s_dec, s0, nv, pmsh_q, has_extra_u32=has_extra)
            if pos is None:
                continue

            uvs = np.zeros((nv, 2), dtype=np.float32)
            if s1 > 0 and p_idx > s1:
                s1_bytes = p_idx - s1
                stride = s1_bytes // nv
                if stride * nv == s1_bytes and stride >= 12:
                    s1_arr = np.frombuffer(body_s_dec[s1 : s1 + s1_bytes], dtype=np.uint8).reshape(nv, stride)
                    cand = None
                    if stride >= 24:
                        cand = np.ascontiguousarray(s1_arr[:, 16:24]).view(">f4").astype(np.float32)
                    elif stride >= 16:
                        cand = np.ascontiguousarray(s1_arr[:, stride - 4 : stride]).view(">i2").astype(np.float32) / 32768.0
                    if cand is not None and np.isfinite(cand).all():
                        uvs = cand

            tris = decode_gt6_pfmt_spu(body_s_dec, p_idx, _p_fmt, nv, _ntri, flags=_flags)
            if len(tris) < 3:
                tris = decode_gt6_compressed_indices(body_s_dec, p_idx, nv, p_end=_p_fmt if _p_fmt > p_idx else None)
            if len(tris) < 3 or not np.isfinite(pos).all():
                continue

            all_pos.append(pos)
            all_uvs.append(uvs)
            all_idx.append(tris + v_base)
            v_base += nv
            stats["decoded_sub_chunks"] += 1
            if has_extra:
                stats["pmsh_strided_sub_chunks"] += 1
            else:
                stats["pmsh_packed_sub_chunks"] += 1

        if not all_pos:
            stats["failed_entries"] += 1
            continue

        positions = np.vstack(all_pos)
        uvs_all = np.vstack(all_uvs)
        indices = np.concatenate(all_idx)
        normals = _compute_smooth_normals(positions, indices)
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
        stats["decoded_entries"] += 1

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
                sr = materials[dm.mat_idx].get("shader_ref")
                if sr and sr.get("name"):
                    mname = sr["name"]
            mat_map[dm.mat_idx] = len(gltf_mats)
            gltf_mats.append(
                {
                    "name": mname,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": base_color,
                        "metallicFactor": 0.2,
                        "roughnessFactor": 0.4,
                    },
                    "doubleSided": True,
                }
            )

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
        nodes.append({"name": dm.name, "mesh": m_idx})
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
