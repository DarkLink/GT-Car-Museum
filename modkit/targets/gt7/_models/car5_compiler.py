# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Build CAR5 information, driving views, part boxes and cockpit poses."""
from __future__ import annotations

import hashlib
import json
import struct
from typing import Optional, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4


def _write_part_box(buf, name, low, high):
    ref = buf.index(struct.pack('<Q', buf.index(name + bytes(1))))
    if struct.unpack_from('<I', buf, ref+8)[0] != 8:
        raise ValueError('Unexpected CAR5 part box')
    for i in range(8):
        corner = (high[0] if i & 1 else low[0],
                  high[1] if i in (2, 3, 4, 5) else low[1],
                  high[2] if i < 4 else low[2])
        struct.pack_into('<3f', buf, ref+12+12*i, *corner)


def source_tail_boxes(info, body, switch):
    """Derive CAR5 rear light bounds from the compiled GT5 brake surfaces."""
    mdl = gt7_mdl4.parse_mdl4(body, None)
    points = mdl.decode_mesh(switch['braking']).positions
    if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
        raise ValueError('Invalid rear brake geometry')
    out = bytearray(info)
    for name, group in ((b'L_TAILLIGHT', points[points[:, 0] < 0]),
                        (b'R_TAILLIGHT', points[points[:, 0] > 0]), (b'TAIL_BB', points)):
        if len(group) < 3:
            raise ValueError('Expected bilateral brake lamps')
        low, high = group.min(axis=0), group.max(axis=0)
        # Enclose planar additive cards in a nonzero box at millimetre precision.
        _write_part_box(out, name, np.floor(low*1000-0.5)/1000, np.ceil(high*1000+0.5)/1000)
    return bytes(out)


def _driving_cameras(raw, buf, main):
    """CAR5 camera translations are already in view space in both generations."""
    count, src = struct.unpack_from('>II', raw, 0x58)
    size, dst = struct.unpack_from('<I4xQ', buf, main+0x78)
    if (count != 30 or size != 34 or not 0 < src <= len(raw)-count*32
            or not 0 < dst <= len(buf)-size*32):
        raise ValueError('Unknown CAR5 camera table')
    # GT7 keeps a second array of the same camera transforms, stride 40.
    count2, mirror = struct.unpack_from('<I4xQ', buf, main+0x1a8)
    if count2 or mirror:
        if count2 != size or not 0 < mirror <= len(buf)-40*size:
            raise ValueError('Unknown CAR5 extended camera table')
        if any(buf[dst+32*i:dst+32*i+28] != buf[mirror+40*i:mirror+40*i+28]
               for i in (26,27,33)):
            raise ValueError('Inconsistent native eye transforms')
    for index in (3,4,14,15,16,17,18,19,26,27,28,29,33):
        row = struct.unpack_from('>7f', raw, src+32*(26 if index == 33 else index))
        if not np.isfinite(row).all() or not 0 < row[6] < 10:
            if index not in (26,33):
                continue
            raise ValueError('Invalid GT5 camera')
        # The extra GT7 driving view has its own lens, sharing the eye position.
        values = row[:6] if index == 33 else row
        struct.pack_into('<%df' % len(values), buf, dst+32*index, *values)
        if mirror:
            buf[mirror+40*index:mirror+40*index+28] = buf[dst+32*index:dst+32*index+28]
    if mirror:
        # The lateral observation offset points toward the other seat.
        side = mirror+40*33+32
        x, = struct.unpack_from('<f',buf,dst+26*32)
        base, = struct.unpack_from('<f',buf,side)
        if abs(abs(base)-.35) < 1e-5 and abs(x) > .001:
            struct.pack_into('<f',buf,side,float(np.copysign(abs(base),x)))


def _source_driver(buf, main, source_dir, bbox_min, bbox_max):
    """Translate the shared CAR5 pose prefix and re-anchor GT7 camera/seat records."""
    import hashlib
    import json
    gt5_info_dir = source_dir / 'source/car/info'
    if gt5_info_dir.is_dir():
        path, = gt5_info_dir.iterdir()
        has_interior = any((source_dir / 'source/car/interior').glob('????????'))
    else:
        path, = (source_dir / 'source').glob('*__info')
        has_interior = any((source_dir / 'source').glob('*__interior'))
    raw = path.read_bytes()
    meta = json.loads((source_dir / 'car_info.json').read_text('utf8'))
    if (raw[:4] != b'CAR5' or buf[:4] != b'CAR5' or hashlib.sha256(raw).hexdigest() != meta['sha256']
            or struct.unpack_from('>I', raw, 8)[0] != len(raw)):
        raise ValueError('Unexpected CAR5 source')
    src, = struct.unpack_from('>I', raw, 0x68)
    dst, = struct.unpack_from('<Q', buf, main+0x98)
    if not (0 < src <= len(raw)-104 and 0 < dst <= len(buf)-312):
        raise ValueError('Missing CAR5 driver')
    pose = np.array(struct.unpack_from('>26f', raw, src))
    hip = pose[13:16]
    if (not np.isfinite(pose).all() or np.any(hip < bbox_min) or np.any(hip > bbox_max)
            or abs(np.linalg.norm(pose[3:6])-1) > .01 or not .08 < pose[6] < .3):
        raise ValueError('Unsupported driver pose')
    old_hip = np.array(struct.unpack_from('<3f', buf, dst+0x34))
    delta = hip - old_hip
    # Wheel, pedals, hip, back angle and shift controls share the same layout.
    struct.pack_into('<26f', buf, dst, *pose)
    if has_interior:
        _driving_cameras(raw, buf, main)
        # The common block extends through secondary controls and mirror positions.
        controls = struct.unpack_from('>23f', raw, src+104)
        if not np.isfinite(controls).all() or max(map(abs, controls)) > 10:
            raise ValueError('Unexpected CAR5 controls')
        struct.pack_into('<23f', buf, dst+104, *controls)
        # The second seat reference uses the opposite lateral convention.
        struct.pack_into('<3f', buf, dst+196, -hip[0], hip[1], hip[2])
        axis = pose[3:6]
        radius = pose[6]
        extent = radius * np.sqrt(np.maximum(0., 1.-axis**2))
        _write_part_box(buf, b'STEERING_BB', pose[:3]-extent, pose[:3]+extent)

    def translate(offset):
        xyz = struct.unpack_from('<3f', buf, offset)
        struct.pack_into('<3f', buf, offset, *(xyz+delta))

    def record(name):
        at = buf.index(name + bytes(1))
        return buf.index(struct.pack('<Q', at))

    for offset in (0x120, 0x12c):
        translate(dst+offset)
    seat = record(b'SEAT_BB')
    if struct.unpack_from('<I', buf, seat+8)[0] != 8:
        raise ValueError('Unexpected CAR5 seat box')
    for i in range(8):
        translate(seat+12+12*i)
    from modkit.targets.gt7 import car5_cameras
    car5_cameras.retarget_car5_boxes_and_cameras(
        buf,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        donor_hip=old_hip,
        source_hip=hip,
    )


def compile_car5_info(
    template_car5_bytes: bytes,
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    front_axle_z: float,
    rear_axle_z: float,
    tire_diameter: Optional[float] = None,
    driver_pos: Optional[Tuple[float, float, float]] = None,
    seat_dy: float = 0.0,
    driver_blk_dy: float = 0.0,
    source_dir=None,
) -> bytes:
    """Update GT7 CAR5 info bounds, axle Z coordinates, tire diameter, and track/replay driver poses."""
    buf = bytearray(template_car5_bytes)
    off_main = struct.unpack_from('<Q', buf, 0x10)[0]
    off_bbox_n = struct.unpack_from('<Q', buf, 0x28)[0]

    struct.pack_into('<6f', buf, off_bbox_n, *bbox_min[:3], *bbox_max[:3])

    cnt_axles = struct.unpack_from('<I', buf, off_main + 0x58)[0]
    off_axles = struct.unpack_from('<Q', buf, off_main + 0x60)[0]
    if off_axles != 0 and 0 < cnt_axles <= 8:
        for i in range(cnt_axles):
            ax, ay, az = struct.unpack_from('<3f', buf, off_axles + i * 16)
            if az < 0.0:
                struct.pack_into('<f', buf, off_axles + i * 16 + 8, float(front_axle_z))
            else:
                struct.pack_into('<f', buf, off_axles + i * 16 + 8, float(rear_axle_z))

    if tire_diameter is not None and 0.40 <= tire_diameter <= 1.00:
        struct.pack_into('<f', buf, off_main + 0xA8, float(tire_diameter))

    if source_dir is not None:
        _source_driver(buf, off_main, source_dir, bbox_min, bbox_max)
        return bytes(buf)

    if driver_blk_dy != 0.0:
        p_drv = struct.unpack_from('<Q', buf, off_main + 0x98)[0]
        if p_drv != 0 and p_drv + 0x138 <= len(buf):
            for rel in (0x004, 0x020, 0x02C, 0x038, 0x050, 0x124, 0x130):
                cur_y = struct.unpack_from('<f', buf, p_drv + rel)[0]
                struct.pack_into('<f', buf, p_drv + rel, max(0.02, cur_y + float(driver_blk_dy)))

    if driver_pos is not None:
        s_drv = buf.find(b'interior_driver\x00')
        if s_drv != -1:
            ref_drv = buf.find(struct.pack('<Q', s_drv))
            if ref_drv != -1 and ref_drv + 0x1C <= len(buf):
                struct.pack_into('<3f', buf, ref_drv + 0x10, *[float(v) for v in driver_pos])

    if seat_dy != 0.0:
        s_seat = buf.find(b'SEAT_BB\x00')
        if s_seat != -1:
            ref_seat = buf.find(struct.pack('<Q', s_seat))
            if ref_seat != -1 and ref_seat + 0x0C + 8 * 12 <= len(buf):
                for i in range(8):
                    off_c = ref_seat + 0x0C + i * 12
                    cur_y = struct.unpack_from('<f', buf, off_c + 4)[0]
                    struct.pack_into('<f', buf, off_c + 4, max(0.01, cur_y + float(seat_dy)))

    return bytes(buf)
