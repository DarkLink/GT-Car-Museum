# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Named GT7 brake selection, preserving existing variable numbers and VM offsets."""
import struct


def install_switch(raw, hq, *, marker_var=None):
    out = bytearray(raw)
    def q(i):
        return struct.unpack_from('<Q', raw, i)[0]
    pool, old, start = q(0xc8), q(0x1b8), q(0x188)
    count, = struct.unpack_from('<I', raw, 0x88)
    var, = struct.unpack_from('<I', raw, 0x48)
    if (count, var) != ((6 if hq else 7), 76):
        raise ValueError('Unsupported native variable table')
    tab = start + 256  # retired image stream records, after the empty directory
    # The expanded exterior name directory uses the start of the same arena.
    ms = q(0x100)
    if q(ms+112) == tab:
        tab = q(0x1a8) - 256
    choices = tab + 24*(count+1)
    strings = choices + 8
    names = b'BRAKE\0GT_BRAKE_OFF\0GT_BRAKE_ON\0'
    end = strings + len(names)
    if end > start + 256 + (76 if hq else 36)*16 or any(raw[tab:end]):
        raise ValueError('Missing vacant stream records')
    out[tab+24:choices] = raw[old:old+24*count]
    out[strings:end] = names
    struct.pack_into('<IIIIQ', out, tab, strings-pool, 0, var, 2, choices)
    struct.pack_into('<II', out, choices, strings-pool+6, strings-pool+19)
    struct.pack_into('<Q', out, 0x1b8, tab)
    struct.pack_into('<I', out, 0x88, count+1)
    struct.pack_into('<I', out, 0x48, var+1)
    # Five consecutive retired draws in the fixed 787B rendering layout.
    slots = (158, 8, 159, 118, 160) if hq else (108, 20, 109, 53, 110)
    first = 19 if hq else 18
    draws = [struct.pack('<BHH', 59, slot, first+j) for j,slot in enumerate(slots)]
    program = q(q(0xd8) + 64)
    size = struct.unpack_from('<I', raw, q(0xd8) + 24)[0]
    offset = raw.index(b''.join(draws), program, program+size)
    # 0x36 uses unsigned offsets relative to the end of each table entry.
    # The fallback skips both. Case 0 draws the released surface, case 1 the lit one.
    code = (struct.pack('<BHBHH', 54, var, 2, 4, 4) + bytes([9,15,9,8])
            + draws[1] + bytes([9,6,0]) + draws[0])
    if marker_var is not None:
        if hq:
            raise ValueError('Expected race brake program')
        # Brake 1 always shows the bright card. Brake 0 enters a second
        # switch where mode 0 skips the dim marker, keeping daytime clear.
        code = (struct.pack('<BHBH',54,var,1,8)+draws[1]+bytes([9,12,0])
                +struct.pack('<BHBH',54,marker_var,1,5)+draws[0])
    if len(code) != 25:
        raise ValueError('Invalid branch size')
    out[offset:offset+25] = code
    return bytes(out), {'variable': var, 'offset': offset, 'released': slots[0], 'braking': slots[1]}


def brake_projection(raw):
    """Drive only the projected rear light from the native taillamp input."""
    def q(offset):
        return struct.unpack_from('<Q', raw, offset)[0]

    def channel(table, count, key):
        entries = struct.unpack_from('<I', raw, count)[0]
        matches = []
        for i in range(entries):
            name, width, index = struct.unpack_from('<IHH', raw, q(table)+8*i)
            at = q(0xc8)+name
            if raw[at:raw.index(0, at)] == key and width == 1:
                matches.append(index)
        result, = matches
        return result

    signal = channel(0x128, 0x44, b'taillamp')
    spot = channel(0x130, 0x4c, b'tailSpotlight')
    start = q(0x138)
    length, = struct.unpack_from('<I', raw, 0x58)
    code = raw[start:start+length]
    load = struct.pack('<BH', 0x12, 0x8000 | signal)
    if code.count(load + struct.pack('<BfB', 0x11, 1., 0x89)) != 1:
        raise ValueError('Unknown taillamp input scale')
    out = bytearray(raw)
    for curve in (7, 8, 13):
        # Preserve each native curve and destination, replacing its input only.
        expr = struct.pack('<BIBHBBH', 0x11, curve, 0x12, 11, 0xc2, 0x14, spot)
        if code.count(expr) != 1:
            raise ValueError('Unknown projected rear light program')
        pos = start + code.index(expr) + 5
        out[pos:pos+3] = load
    return bytes(out)


def wheel_plate(raw):
    """Route all four otherwise empty PLATE programs to the static GT5 rims."""
    table, = struct.unpack_from('<Q', raw, 0xd8)
    out = bytearray(raw)
    for corner in range(4):
        model = table + (12+corner)*88
        length, = struct.unpack_from('<I', raw, model+24)
        program, = struct.unpack_from('<Q', raw, model+64)
        if length != 3 or raw[program:program+3] != bytes((3, 6+8*corner, 0)):
            raise ValueError('Unexpected wheel PLATE program')
        out[program+1] = 8+8*corner
    return bytes(out)
