# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Shared big-endian GT5/GT6 CAR5 rear light anchors."""
import hashlib
import json
import math
import struct


def parse(raw):
    if len(raw) < 20 or raw[:4] != b'CAR5' or struct.unpack_from('>I', raw, 8)[0] != len(raw):
        raise ValueError('Invalid source CAR5 header')
    main, = struct.unpack_from('>I', raw, 16)
    if not 0 < main <= len(raw)-48:
        raise ValueError('Invalid CAR5 lamp directory')
    groups = {}
    for role, off in (('tail', 32), ('brake', 40)):
        count, ptr = struct.unpack_from('>II', raw, main+off)
        if count and (not ptr or ptr + 128*count > len(raw)):
            raise ValueError('Invalid CAR5 rear lamp table')
        group = []
        for i in range(count):
            base = ptr + 128*i
            pos = struct.unpack_from('>3f', raw, base+48)
            point = struct.unpack_from('>3f', raw, base+84)
            if not all(math.isfinite(v) for v in (*pos, *point)):
                raise ValueError('Non-finite CAR5 light')
            group.append(dict(position=list(pos), point=list(point)))
        groups[role] = group
    return groups


def verified_source(root):
    folder = root / 'source/car/info'
    paths = list(folder.iterdir() if folder.is_dir() else (root / 'source').glob('car__*__info'))
    if not paths:
        return None
    path, = paths
    raw = path.read_bytes()
    meta = json.loads((root/'car_info.json').read_text(encoding='utf8'))
    if hashlib.sha256(raw).hexdigest() != meta['sha256']:
        raise ValueError('Source CAR5 changed')
    return raw


def read(root):
    raw = verified_source(root)
    return parse(raw) if raw is not None else None


def outer_pair(records):
    """A centre stop lamp is not a pair. Do not mirror a single sided source."""
    points = [r for r in records if r['position'][2] > 0 and r['point'][2] > 0]
    if len(points) < 2:
        return []
    points.sort(key=lambda r: r['position'][0])
    left, right = points[0], points[-1]
    if (left['position'][0] < 0 < right['position'][0]
            and left['point'][0] < 0 < right['point'][0]):
        return [left, right]
    return []
