#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
Lossless GT7 GPB4 & DMSB binary writer.
Preserves exact original headers, row schemas, string pool offsets, and col0 sort invariants.
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional, Tuple

from modkit.formats.gt7 import dmsb as gt7_dmsb


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def parse_gpb4_full(data: bytes) -> Tuple[bytes, List[Tuple[str, bytes]]]:
    """Parse a GT7 GPB4 container, returning (header16, [(full_path, raw_bytes), ...])."""
    if data[:4] != gt7_dmsb.GPB4_MAGIC:
        raise ValueError(f'Not a gpb4 archive (magic={data[:4]!r})')

    header16 = data[:0x10]
    file_cnt, ent_tbl_off, _name_tbl_off, _data_base = struct.unpack_from('<IIII', data, 0x10)
    entries: List[Tuple[str, bytes]] = []
    for i in range(file_cnt):
        noff, doff, _unk, dsz = struct.unpack_from('<QQQQ', data, ent_tbl_off + i * 0x20)
        end = data.find(b'\x00', noff)
        fname = data[noff:end].decode('ascii', errors='replace')
        entries.append((fname, data[doff : doff + dsz]))
    return header16, entries


def build_gpb4(entries: List[Tuple[str, bytes]], header16: bytes = b'4bpg \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00') -> bytes:
    """Serialize [(full_path, raw_bytes), ...] into a GT7 GPB4 archive."""
    if len(header16) != 16:
        raise ValueError(f'header16 must be 16 bytes, got {len(header16)}')

    file_cnt = len(entries)
    ent_tbl_off = 0x20
    name_tbl_off = ent_tbl_off + file_cnt * 0x20

    name_buf = bytearray()
    name_offsets: List[int] = []
    for fname, _payload in entries:
        name_offsets.append(name_tbl_off + len(name_buf))
        name_buf.extend(fname.encode('ascii') + b'\x00')

    data_base = align_up(name_tbl_off + len(name_buf), 0x80)

    out = bytearray(b'\x5e' * data_base)
    out[:0x10] = header16
    out[0x20:name_tbl_off] = b'\x00' * (name_tbl_off - 0x20)
    struct.pack_into('<IIII', out, 0x10, file_cnt, ent_tbl_off, name_tbl_off, data_base)
    out[name_tbl_off : name_tbl_off + len(name_buf)] = name_buf

    cur_off = data_base
    for idx, (_fname, payload) in enumerate(entries):
        if cur_off > len(out):
            out.extend(b'\x5e' * (cur_off - len(out)))
        out.extend(payload)
        struct.pack_into('<QQQQ', out, ent_tbl_off + idx * 0x20, name_offsets[idx], cur_off, 0, len(payload))
        cur_off = align_up(cur_off + len(payload), 0x80)

    if cur_off > len(out):
        out.extend(b'\x5e' * (cur_off - len(out)))

    return bytes(out)


class DmsbEditor:
    """Mutable editor over a GT7 .dmsb binary table."""

    def __init__(self, data: bytes, name: str = '') -> None:
        self.table = gt7_dmsb.DmsbTable(data, name)
        self.name = name
        self.header = bytearray(data[: self.table.rows_offset])
        self.row_size = self.table.row_size
        self.rows: List[bytearray] = [bytearray(self.table.row(i)) for i in range(self.table.row_count)]
        self.no_strings = getattr(self.table, 'no_strings', False)
        self.str_pool = bytearray(data[self.table.strings_offset :])

        # Build existing string -> offset cache for deduplication
        self._str_to_off: Dict[str, int] = {}
        pos = 0
        raw_pool = bytes(self.str_pool)
        while pos < len(raw_pool):
            end = raw_pool.find(b'\x00', pos)
            if end == -1:
                break
            s = raw_pool[pos:end].decode('utf-8', errors='replace')
            if s not in self._str_to_off:
                self._str_to_off[s] = pos
            pos = end + 1

        # Detect if original table was sorted by col0 (u32 at 0x00)
        c0_vals = [self.table.u32(self.table.row(i), 0) for i in range(self.table.row_count)] if self.row_size >= 4 else []
        self.sort_by_col0 = len(c0_vals) > 1 and c0_vals == sorted(c0_vals) and len(set(c0_vals)) > 1

    def add_str(self, s: str) -> int:
        if s in self._str_to_off:
            return self._str_to_off[s]
        off = len(self.str_pool)
        self.str_pool.extend(s.encode('utf-8') + b'\x00')
        self._str_to_off[s] = off
        return off

    def get_str(self, row: bytearray | bytes, off: int) -> str:
        str_off = struct.unpack_from('<Q', row, off)[0]
        if str_off >= len(self.str_pool):
            return ''
        end = self.str_pool.find(b'\x00', str_off)
        if end == -1:
            end = len(self.str_pool)
        return bytes(self.str_pool[str_off:end]).decode('utf-8', errors='replace')

    def set_str(self, row: bytearray, off: int, s: str) -> None:
        struct.pack_into('<Q', row, off, self.add_str(s))

    def u32(self, row: bytearray | bytes, off: int) -> int:
        return struct.unpack_from('<I', row, off)[0]

    def set_u32(self, row: bytearray, off: int, val: int) -> None:
        struct.pack_into('<I', row, off, val & 0xFFFFFFFF)

    def u64(self, row: bytearray | bytes, off: int) -> int:
        return struct.unpack_from('<Q', row, off)[0]

    def set_u64(self, row: bytearray, off: int, val: int) -> None:
        struct.pack_into('<Q', row, off, val & 0xFFFFFFFFFFFFFFFF)

    def f64(self, row: bytearray | bytes, off: int) -> float:
        return struct.unpack_from('<d', row, off)[0]

    def set_f64(self, row: bytearray, off: int, val: float) -> None:
        struct.pack_into('<d', row, off, float(val))

    def max_u32(self, off: int = 0) -> int:
        if not self.rows or self.row_size < off + 4:
            return 0
        return max(self.u32(r, off) for r in self.rows)

    def true_string_offsets(self) -> List[int]:
        """Return 8-byte aligned offsets that consistently point to start of null-terminated strings."""
        sample = self.rows
        out: List[int] = []
        pool_len = len(self.str_pool)
        for off in range(0, self.row_size - 7, 8):
            valid = 0
            bad = False
            for r in sample:
                q = self.u64(r, off)
                if q == 0:
                    continue
                if q >= pool_len or self.str_pool[q - 1] != 0:
                    bad = True
                    break
                valid += 1
            if not bad and valid > 0:
                out.append(off)
        return out

    def serialize(self) -> bytes:
        rows_out = list(self.rows)
        if self.sort_by_col0 and self.row_size >= 4:
            rows_out.sort(key=lambda r: struct.unpack_from('<I', r, 0)[0])

        row_cnt = len(rows_out)
        rows_off = len(self.header)
        strings_off = 0 if self.no_strings else rows_off + row_cnt * self.row_size

        hdr = bytearray(self.header)
        struct.pack_into('<QQQ', hdr, 8, row_cnt, rows_off, strings_off)
        return bytes(hdr) + b''.join(bytes(r) for r in rows_out) + (b'' if self.no_strings else bytes(self.str_pool))
