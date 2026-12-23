# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read GT4 CAR4 directories and embedded PS2 model set metadata (little endian)."""

from __future__ import annotations

import math
import re
import struct

SECTIONS = ("info", "collision", "body", "body_patch", "wheel", "wheel_patch",
            "wing", "tire_0", "tire_1", "driver", "texture")
TIERS = ("menu", "lod", "open")


def block(data, offset, length):
    if offset < 0 or length < 0 or offset + length > len(data):
        raise ValueError(f"Out-of-bounds span {offset}+{length} in {len(data)} bytes")
    return memoryview(data)[offset:offset + length]


def fields(data, offset, fmt):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(block(data, offset, layout.size))


def word(data, offset):
    return fields(data, offset, "I")[0]


def read_car4(data: bytes) -> dict:
    if data[:4] != b"CAR4" or word(data, 8) != len(data):
        raise ValueError("Invalid CAR4 signature or length")
    starts = dict(zip(SECTIONS, fields(data, 0x10, "11I")))
    offsets = sorted(set(starts.values()) - {0})
    if (not starts["info"] or not starts["body"] or offsets[0] < 0x40
            or offsets[-1] >= len(data) or len(offsets) != sum(bool(v) for v in starts.values())):
        raise ValueError("Invalid CAR4 section offsets")
    ends = dict(zip(offsets, offsets[1:] + [len(data)]))
    sections = {}
    for role, offset in starts.items():
        if not offset:
            continue
        size = ends[offset] - offset
        section = block(data, offset, size)
        entry = {"offset": offset, "span": size, "magic_hex": section[:4].hex()}
        if section[:4] == b"MDLS":
            length = word(section, 0x10)
            if length < 0x80 or length > size:
                raise ValueError(f"Invalid embedded MDLS length at {role}")
            entry["mdls_bytes"] = length
        elif section[:4] == b"Pat0":
            entry["patch_counts"] = fields(section, 0x10, "HH")
        elif role == "body":
            raise ValueError("Missing CAR4 body MDLS")
        sections[role] = entry

    # The pointers inside car info are CAR4-relative, including the tire label pairs.
    start = starts["info"]
    info = block(data, 0, ends[start])
    flags, driver, crew = fields(info, start, "HBB")
    controls = {}
    for i, (name, stride) in enumerate((("front_lamps", 112), ("unknown_lights", 112),
                                          ("tail_flares", 112), ("collision_particles", 16),
                                          ("exhaust", 24), ("cameras", 32))):
        count, off = fields(info, start + 0x18 + i * 8, "II")
        if count and off < start + 0x60:
            raise ValueError(f"Invalid CAR4 {name} offset")
        if count:
            block(info, off, count * stride)
        controls[name] = {"count": count, "offset": off, "stride": stride}
        if name == "cameras":
            # The seventh word can contain a non-finite sentinel.
            mounts = []
            for j in range(count):
                values = fields(info, off + j * stride, "6fII")
                mounts.append(dict(position=values[:3], rotation=values[3:6],
                                   parameter_bits=values[6], flags=values[7]))
            controls[name]["mounts"] = mounts
    lamps = {}
    for name, stride in (("front_lamps", 112), ("unknown_lights", 112), ("tail_flares", 112),
                         ("collision_particles", 16), ("exhaust", 24)):
        count, off = controls[name]["count"], controls[name]["offset"]
        if not count or count > 64:
            continue
        entries = []
        for j in range(count):
            at = off + j * stride
            if name == "collision_particles":
                entries.append(dict(position=fields(info, at, "3f"), extra=fields(info, at + 12, "f")[0]))
            elif name == "exhaust":
                entries.append(dict(position=fields(info, at, "3f"), direction=fields(info, at + 12, "3f")))
            else:
                matrix = fields(info, at, "16f")
                entries.append(dict(
                    matrix=matrix,
                    axes=[matrix[0:3], matrix[4:7], matrix[8:11]],
                    position=[matrix[12], matrix[13], matrix[14]],
                    half_sizes=fields(info, at + 0x40, "2f"),
                    point=fields(info, at + 0x48, "3f"),
                    color=fields(info, at + 0x54, "3f"),
                    power=word(info, at + 0x60),
                    flags=fields(info, at + 0x64, "HH"),
                    phase=fields(info, at + 0x68, "f")[0],
                ))
        lamps[name] = entries
    detail, labels = fields(info, start + 0x50, "II")
    detail_data = None
    if detail and detail >= start and detail + 0xE4 <= len(data):
        values = fields(data, detail, "57f")
        if all(math.isfinite(v) for v in values[:52]):
            detail_data = dict(offset=detail, pose=list(values[:26]), controls=list(values[26:49]),
                               second_seat=list(values[49:52]), extra=list(values[52:]))
    tires = []
    if labels:
        if labels < start + 0x60:
            raise ValueError("Invalid CAR4 tire directory")
        count = word(info, labels)
        block(info, labels + 4, count * 16)
        for j in range(count):
            pair = fields(info, labels + 4 + 16 * j, "8s8s")
            if not all(re.fullmatch(rb"[A-Za-z0-9_]{8}", name) for name in pair):
                raise ValueError("Invalid tire label")
            tires.append([name.decode("ascii") for name in pair])
    return dict(sections=sections, flags=flags, driver_type=driver, crew=crew, controls=controls,
                detail_offset=detail, detail=detail_data, lamps=lamps,
                tire_pairs=tires, tire_parameters_raw=fields(info, start + 0x58, "ff"))


def read_mdls(data) -> dict:
    if data[:4] != b"MDLS" or word(data, 0x10) != len(data) or len(data) < 0x80:
        raise ValueError("Invalid MDLS signature or length")
    models, shapes, materials, sets, colors = fields(data, 0x16, "5H")
    model_at, shape_at, mat_at, tex_at = fields(data, 0x38, "4I")
    for count, pos, size in ((models, model_at, 40), (shapes, shape_at, 4),
                             (materials, mat_at, 80), (colors, tex_at, 4)):
        if count and pos < 0x80:
            raise ValueError("Missing MDLS table")
        block(data, pos, size * count)
    draws = []
    for i in range(models):
        pos = model_at + 40 * i
        commands = word(data, pos + 24)
        if commands:
            block(data, commands, 1)
        draws.append(dict(origin=fields(data, pos + 12, "3f"), commands=commands,
                          vm_offsets=fields(data, pos + 28, "3i")))
    entries = []
    for i in range(shapes):
        at = word(data, shape_at + 4 * i)
        if at < 0x80:
            raise ValueError("Invalid MDLS shape pointer")
        scale, kind, flags, packets, vertices, triangles = fields(data, at + 4, "fBBHHH")
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("Invalid MDLS scale")
        block(data, at + 16, packets * 8)
        entries.append(dict(offset=at, scale=scale, kind=kind, flags=flags, packets=packets,
                            vertices=vertices, triangles=triangles))
    texture_sets = []
    if sets * colors > len(data) // 4:
        raise ValueError("Invalid MDLS texture table size")
    for color in range(colors):
        table = word(data, tex_at + color * 4)
        for level in range(sets):
            off = word(data, table + level * 4)
            if block(data, off, 4) != b"Tex1":
                raise ValueError("Missing MDLS Tex1")
            size = word(data, off + 12)
            count = fields(data, off + 20, "H")[0]
            if count and size < 0x30:
                raise ValueError("Invalid Tex1 length")
            block(data, off, size)
            texture_sets.append(dict(color=color, slot=level, offset=off, size=size, count=count))
    return dict(models=draws, shapes=entries, texture_sets=texture_sets,
                materials=[fields(data, mat_at + i * 80, "17fI2f") for i in range(materials)])
