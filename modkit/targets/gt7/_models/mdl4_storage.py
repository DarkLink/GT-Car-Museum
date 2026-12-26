# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Place CPU records in the retired inline-stream arena without sharing live spans."""
import struct


def vacant(start, end, size, occupied, *, high=False):
    """Fit an aligned block outside whole records, including zero-valued fields."""
    if size <= 0 or end < start:
        raise ValueError('Invalid retired storage request')
    gaps = []
    for a, b in sorted([*occupied, (end, end)]):
        if b <= start and a != end:
            continue
        if a > end:
            break
        lo, hi = (start + 7) & ~7, (a - size) & ~7
        if lo <= hi:
            gaps.append(hi if high else lo)
        start = max(start, b)
    if not gaps:
        raise ValueError('Insufficient retired stream storage')
    return gaps[-1] if high else gaps[0]


def allocate(raw, size, *, high=False):
    def q(off):
        return struct.unpack_from('<Q', raw, off)[0]

    def count(off):
        return struct.unpack_from('<I', raw, off)[0]

    arena, end = q(0x188), q(0x1a8)
    start = arena + 256
    if not arena or end > len(raw) or count(arena+16):
        raise ValueError('Expected retired inline stream directory')
    occupied = []
    brake = q(0x1b8)
    if start <= brake < end:
        # install_switch places its two choices and three NUL-terminated names after the table.
        occupied.append((brake, brake + 24*count(0x88) + 8 + len(BRAKE_NAMES)))
    ms = q(0x100)
    directory = q(ms + 112)
    if start <= directory < end:
        stop = directory + count(ms + 32)*8
        for entry in range(directory, stop, 8):
            name = q(ms + 64) + count(entry)
            if start <= name < end:
                stop = max(stop, raw.index(0, name, end) + 1)
        occupied.append((directory, stop))
    for i in range(count(ms + 24)):
        table = q(ms + 96) + 24*i
        ptr = q(table + 16)
        if start <= ptr < end:
            occupied.append((ptr, ptr + 4*count(table+4)*count(table+8)))
    offset = vacant(start, end, size, occupied, high=high)
    if any(raw[offset:offset+size]):
        raise ValueError('Retired stream storage still in use')
    return offset


BRAKE_NAMES = b'BRAKE\0GT_BRAKE_OFF\0GT_BRAKE_ON\0'
