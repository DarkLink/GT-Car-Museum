#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Big-Endian PS3 CAR5 (car/info/*) metadata parser."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any, Dict, List


def parse_car5_be(data: bytes) -> Dict[str, Any]:
    """Parse a PS3 Big-Endian CAR5 binary buffer into structured JSON-safe fields."""
    if len(data) < 0xB0 or data[:4] != b'CAR5':
        raise ValueError(f'Invalid CAR5 header: magic={data[:4]!r}, len={len(data)}')

    file_size = struct.unpack_from('>I', data, 0x08)[0]
    u32_hdr = list(struct.unpack_from('>28I', data, 0x00))

    # Extract ASCII identifiers in 0x80..0xB0 (e.g. o001, b002, ma__0001, ...)
    part_tags: List[str] = []
    for off in range(0x80, 0xB0, 4):
        chunk = data[off : off + 4]
        if all(32 <= b < 127 for b in chunk):
            part_tags.append(chunk.decode('ascii'))

    flts_70 = [round(x, 6) for x in struct.unpack_from('>4f', data, 0x70)]

    return {
        'magic': 'CAR5',
        'endian': 'big',
        'size': len(data),
        'declared_size': file_size,
        'sha256': hashlib.sha256(data).hexdigest(),
        'wheel_or_bounds_f32_0x70': flts_70,
        'part_tags_0x80': part_tags,
        'header_u32_hex': [f'0x{x:08X}' for x in u32_hdr],
    }


def parse_car5_be_file(path: Path) -> Dict[str, Any]:
    return parse_car5_be(path.read_bytes())
