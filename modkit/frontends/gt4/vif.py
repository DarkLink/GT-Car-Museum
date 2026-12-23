# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT4 shape DMA packets. Only the VIF subset observed in vehicle MDLS is accepted."""

from __future__ import annotations

import numpy as np

from .car4 import block, fields


def strip_indices(lengths, vertices):
    # The count byte is followed by three units per emitted triangle per strip.
    if not lengths or lengths[0] != len(lengths) - 1:
        raise ValueError("Invalid strip directory")
    indices = []
    base = 0
    for size in lengths[1:]:
        if not size or size % 3:
            raise ValueError("Invalid triangle strip length")
        for i in range(size // 3):
            j = base + i
            indices.extend((j + 1, j, j + 2) if i % 2 else (j, j + 1, j + 2))
        base += size // 3 + 2
    if base != vertices:
        raise ValueError("Strip vertex count mismatch")
    return np.asarray(indices, dtype="<u2")


def decode_packet(data, scale):
    """Return the primary and optional second attribute banks, and common indices."""
    cursor = 0
    mode = 0
    row = None
    count = None
    strips = None
    streams = {}
    while cursor < len(data):
        addr, num, cmd = fields(data, cursor, "HBB")
        cursor += 4
        if cmd == 0 and addr == num == 0:
            continue
        if cmd == 0x05 and addr in (0, 2):  # STMOD, normal or differential
            mode = addr
            continue
        if cmd == 0x30:  # STROW
            row = np.array(fields(data, cursor, "4i"), dtype=np.int64)
            cursor += 16
            continue
        if cmd == 0x20 and fields(data, cursor, "I")[0] == 0x3F3F3F3F:
            cursor += 4
            continue
        if addr == 0xC0C0 and cmd == 0x68 and num == 1 and count is None:
            tag, = fields(data, cursor, "Q")
            count = tag & 0x7FFF
            if not 3 <= count <= 64 or (tag >> 47) & 7 != 4:
                raise ValueError("Unsupported GIF primitive or count")
            block(data, cursor, 12)
            cursor += 12
            continue
        if addr == 0xC040 and cmd == 0x72 and strips is None:
            strips = block(data, cursor, num)
            cursor += (num + 3) & ~3
            continue
        if (count is None or cmd not in (0x64, 0x65, 0x66, 0x68, 0x69, 0x6A, 0x6E)
                or not num or (addr & 0xBF00) != 0x8000 or strips is not None):
            raise ValueError(f"Unsupported VIF command {cmd:#x} at {addr:#x}")
        width = 1 + ((cmd >> 2) & 3)
        storage = cmd & 3
        is_color = cmd == 0x6E
        dtype = np.dtype("u1" if is_color else ("<f4", "<i2", "i1")[storage])
        size = num * width * dtype.itemsize
        values = np.frombuffer(block(data, cursor, size), dtype=dtype).reshape(num, width)
        cursor += (size + 3) & ~3
        slot = (addr & 0xFF) // 64
        start = addr & 63
        if slot == 0 and width == 3:
            name = "POSITION"
        elif slot == 1 and width == 2:
            name = "TEXCOORD_0"
        elif slot in (1, 2) and width == 3:
            name = "NORMAL"
        elif slot == 2 and is_color:
            name = "COLOR_0"
        else:
            raise ValueError("Unsupported VIF attribute")
        if mode == 2:
            if row is None or storage == 0 or name not in ("POSITION", "TEXCOORD_0"):
                raise ValueError("Unsupported differential VIF data")
            values = row[:width] + values.cumsum(axis=0, dtype=np.int64)
            row[:width] = values[-1]
        values = values.astype("<f4")
        if is_color:
            values /= 255
        elif storage:
            if name == "POSITION":
                if not 0 < scale < float("inf"):
                    raise ValueError("Missing position scale")
                values *= scale
            elif name == "TEXCOORD_0":
                values /= 4096
            elif storage != 2:
                raise ValueError("Unsupported packed normal")
        if name == "NORMAL":
            length = np.linalg.norm(values, axis=1, keepdims=True)
            # A few source vertices have an authored zero. The GLB writer
            # preserves those streams as custom attributes, never unit normals.
            np.divide(values, length, out=values, where=length != 0)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite VIF attribute")
        # Some packets hold a second complete bank starting 32 words later.
        # Preserve both banks without inferring interpolation or active state.
        bank = int(count <= 32 and start >= 32)
        start -= bank * 32
        chunks = streams.setdefault((bank, name), [])
        if start != sum(len(part) for part in chunks) or start + num > count:
            raise ValueError("Discontinuous VIF attribute")
        chunks.append(values)
    if cursor != len(data) or not count or strips is None or (0, "POSITION") not in streams:
        raise ValueError("Incomplete VIF packet")
    banks = [{} for _ in range(1 + max(k[0] for k in streams))]
    for (bank, name), chunks in streams.items():
        arr = np.concatenate(chunks)
        if len(arr) != count:
            raise ValueError("VIF attribute count mismatch")
        banks[bank][name] = arr
    if banks[0].keys() != banks[-1].keys():
        raise ValueError("Incomplete secondary VIF bank")
    return banks, strip_indices(strips, count)


def decode_shape(data, shape):
    result = []
    vertices = triangles = 0
    for i in range(shape["packets"]):
        off, quads, binding = fields(data, shape["offset"] + 16 + i * 8, "IHH")
        if off < 16 + shape["packets"] * 8:
            raise ValueError("VIF packet overlaps directory")
        packet = block(data, shape["offset"] + off, quads * 16)
        banks, indices = decode_packet(packet, shape["scale"])
        vertices += len(banks[0]["POSITION"])
        triangles += len(indices) // 3
        result.append(((binding >> 9) - 1, (binding & 511) - 1, banks, indices))
    if not result or vertices != shape["vertices"] or triangles != shape["triangles"]:
        raise ValueError("MDLS shape count mismatch")
    return result
