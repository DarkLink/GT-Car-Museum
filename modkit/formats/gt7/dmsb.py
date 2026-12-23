#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
GT7 gpb4 (GPB archive) and dmsb (binary database table) reader.
"""

from __future__ import annotations

import struct
from typing import Dict

GPB4_MAGIC = b'4bpg'
DMSB_MAGIC = b'dmsb'


def parse_gpb4(data: bytes) -> Dict[str, bytes]:
    """Parse a GT7 gpb4 container into {basename: raw_bytes}."""
    if data[:4] != GPB4_MAGIC:
        raise ValueError(f'Not a gpb4 archive (magic={data[:4]!r})')

    file_cnt, ent_tbl_off, _name_tbl_off, _data_base = struct.unpack_from('<IIII', data, 0x10)
    out: Dict[str, bytes] = {}
    for i in range(file_cnt):
        noff, doff, _unk, dsz = struct.unpack_from('<QQQQ', data, ent_tbl_off + i * 0x20)
        end = data.find(b'\x00', noff)
        fname = data[noff:end].decode('ascii', errors='replace')
        short = fname.rsplit('/', 1)[-1]
        out[short] = data[doff : doff + dsz]
    return out


class DmsbTable:
    """Lightweight read-only view over a GT7 .dmsb binary table."""

    def __init__(self, data: bytes, name: str = '') -> None:
        if data[:4] != DMSB_MAGIC:
            raise ValueError(f'Not a dmsb table ({name}): magic={data[:4]!r}')
        self.name = name
        self.data = data
        self.version, = struct.unpack_from('<I', data, 4)
        self.row_count, self.rows_offset, self.strings_offset = struct.unpack_from('<QQQ', data, 8)
        self.no_strings = self.strings_offset == 0
        if self.no_strings and self.row_count > 0 and self.rows_offset < len(data):
            self.row_size = (len(data) - self.rows_offset) // self.row_count
            self.strings_offset = len(data)
        else:
            self.row_size = (self.strings_offset - self.rows_offset) // self.row_count if self.row_count > 0 else 0
        self.strings_len = len(data) - self.strings_offset

    def row(self, index: int) -> bytes:
        off = self.rows_offset + index * self.row_size
        return self.data[off : off + self.row_size]

    def u32(self, row_bytes: bytes, off: int) -> int:
        return struct.unpack_from('<I', row_bytes, off)[0]

    def i32(self, row_bytes: bytes, off: int) -> int:
        return struct.unpack_from('<i', row_bytes, off)[0]

    def u64(self, row_bytes: bytes, off: int) -> int:
        return struct.unpack_from('<Q', row_bytes, off)[0]

    def f64(self, row_bytes: bytes, off: int) -> float:
        return struct.unpack_from('<d', row_bytes, off)[0]

    def str_at(self, str_off: int) -> str:
        if str_off < 0 or str_off >= self.strings_len:
            return ''
        abs_off = self.strings_offset + str_off
        end = self.data.find(b'\x00', abs_off)
        if end == -1:
            end = len(self.data)
        return self.data[abs_off:end].decode('utf-8', errors='replace')

    def str(self, row_bytes: bytes, off: int) -> str:
        return self.str_at(self.u64(row_bytes, off))
