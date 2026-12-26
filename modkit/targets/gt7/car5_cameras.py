# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Donor-agnostic CAR5 exterior bounding boxes and interior/showcase camera retargeting.

Replaces stale donor coordinates (such as 787B's 0.96 m roof height or RHD
interior cameras) with values derived from the target car's bounds, optional
surface point cloud, and driver hip position, with cabin clearance clamping.
"""

from __future__ import annotations

import math
import struct

import numpy as np


END_BOXES = (
    b"FRONT_END_ALL", b"REAR_END_ALL",
    b"FRONT_L_FENDER", b"FRONT_R_FENDER",
    b"REAR_L_FENDER", b"REAR_R_FENDER",
    b"FRONT_NUMBER_PLATE", b"REAR_NUMBER_PLATE",
)


ALL_PART_BOXES = (
    b"BODY_BB",
    b"ROOF",
    b"BONNET",
    b"FRONT_BANNER",
    b"Front_EMBLEM",
    b"Rear_EMBLEM",
    b"L_SIDEMIRROR",
    b"R_SIDEMIRROR",
    b"REAR_WING",
    b"REAR_WING_ALL",
    b"SEAT_BB",
    b"STEERING_BB",
    b"HEAD_BB",
    b"L_HEADLIGHT",
    b"R_HEADLIGHT",
    b"TAIL_BB",
    b"L_TAILLIGHT",
    b"R_TAILLIGHT",
) + END_BOXES


def _find_record(buf: bytearray | bytes, name: bytes) -> int | None:
    needle = name + b"\x00"
    pos = 0
    while True:
        at = buf.find(needle, pos)
        if at < 0:
            return None
        # Ensure we match the exact start of a C-string.
        if at > 0 and buf[at - 1] != 0:
            pos = at + 1
            continue
        ref = buf.find(struct.pack("<Q", at))
        if ref >= 0:
            return ref
        pos = at + 1


def write_car5_box(buf: bytearray, name: bytes, low, high) -> bool:
    """Write an 8-corner AABB into CAR5 if present; return False when absent."""
    ref = _find_record(buf, name)
    if ref is None or ref + 12 + 8 * 12 > len(buf):
        return False
    if struct.unpack_from("<I", buf, ref + 8)[0] != 8:
        return False
    for i in range(8):
        corner = (
            float(high[0]) if i & 1 else float(low[0]),
            float(high[1]) if i in (2, 3, 4, 5) else float(low[1]),
            float(high[2]) if i < 4 else float(low[2]),
        )
        struct.pack_into("<3f", buf, ref + 12 + 12 * i, *corner)
    return True


def read_car5_boxes(data: bytes | bytearray) -> dict[str, tuple[list[float], list[float]]]:
    """Read all recognized 8-corner AABBs present in a CAR5 buffer."""
    out: dict[str, tuple[list[float], list[float]]] = {}
    for name in ALL_PART_BOXES:
        ref = _find_record(data, name)
        if ref is None or ref + 12 + 8 * 12 > len(data):
            continue
        if struct.unpack_from("<I", data, ref + 8)[0] != 8:
            continue
        pts = [struct.unpack_from("<3f", data, ref + 12 + 12 * i) for i in range(8)]
        mn = [float(min(p[k] for p in pts)) for k in range(3)]
        mx = [float(max(p[k] for p in pts)) for k in range(3)]
        out[name.decode("ascii")] = (mn, mx)
    return out


def _read_cstr(data: bytes | bytearray, off: int) -> str:
    if not (0 < off < len(data)):
        return ""
    end = data.find(b"\x00", off)
    if end < 0:
        end = len(data)
    return bytes(data[off:end]).decode("ascii", errors="replace")


def _interior_cam_table(buf: bytes | bytearray) -> tuple[int, int]:
    if buf[:4] != b"CAR5" or len(buf) < 0x30:
        return 0, 0
    main = struct.unpack_from("<Q", buf, 0x10)[0]
    if not (0 < main <= len(buf) - 0x198):
        return 0, 0
    count, off = struct.unpack_from("<I4xQ", buf, main + 0x188)
    if count <= 0 or off <= 0 or off + count * 64 > len(buf):
        return 0, 0
    return int(count), int(off)


def read_car5_interior_cameras(data: bytes | bytearray) -> list[dict]:
    """Read all entries from the CAR5 interior/showcase camera table (main+0x188/+0x190)."""
    count, off = _interior_cam_table(data)
    cams = []
    for i in range(count):
        b = off + i * 64
        p0, p1 = struct.unpack_from("<QQ", data, b)
        pos = [float(x) for x in struct.unpack_from("<3f", data, b + 16)]
        rot = [float(x) for x in struct.unpack_from("<3f", data, b + 28)]
        scale = [float(x) for x in struct.unpack_from("<3f", data, b + 40)]
        cams.append({
            "index": i,
            "offset": b,
            "group": _read_cstr(data, p0),
            "name": _read_cstr(data, p1),
            "pos": pos,
            "rot": rot,
            "scale": scale,
        })
    return cams


def _fit_points_box(pts: np.ndarray, fallback_lo, fallback_hi):
    if pts is not None and len(pts) >= 4:
        return [float(x) for x in pts.min(axis=0)], [float(x) for x in pts.max(axis=0)]
    return [float(x) for x in fallback_lo], [float(x) for x in fallback_hi]


def _fit_end_boxes(buf, lo, hi):
    """Keep optional framing regions in the same fractions of the new body."""
    boxes = read_car5_boxes(buf)
    if not any(k.decode() in boxes for k in END_BOXES):
        return {}
    old_lo, old_hi = np.asarray(boxes['BODY_BB'])
    span = old_hi - old_lo
    if not np.isfinite(span).all() or (span <= 0).any():
        raise ValueError('Invalid donor BODY_BB for exterior framing')
    fitted = {}
    for key in END_BOXES:
        box = boxes.get(key.decode())
        if box is not None:
            fractions = np.clip((np.asarray(box) - old_lo) / span, 0, 1)
            fitted[key] = lo + fractions * (np.asarray(hi) - lo)
    return fitted


def _bench_views(cameras, hip, steering, eye_y, lo, hi, mirrored):
    """Frame the controls from above the open bench, preserving the demo sweep."""
    demos = [c for c in cameras if c['group'] == 'interior_demo']
    if not demos:
        raise ValueError('Missing open-bench demo cameras')
    offsets = np.asarray([c['pos'] for c in demos], dtype=float)
    offsets -= offsets.mean(axis=0)
    if mirrored:
        offsets[:, 0] *= -1
    # Every interpolated position clears the complete body, including the
    # mast. Keep the target in front of the eye even on a short wheelbase.
    anchor = np.array(hip, dtype=float)
    anchor[1] = max(eye_y, hi[1] + 0.10 - offsets[:, 1].min())
    anchor[2] = max(anchor[2], steering[2] + 0.30 - offsets[:, 2].min())
    result = {}
    for cam, delta in zip(demos, offsets):
        pos = anchor + delta
        dx, dy, dz = np.asarray(steering) - pos
        if (not np.isfinite([*pos, dx, dy, dz]).all() or not lo[0] < pos[0] < hi[0]
                or pos[2] >= hi[2] or pos[1] > hi[1] + 0.45 or dz >= 0 or dy >= 0):
            raise ValueError('Invalid open-bench sightline')
        rot = [math.degrees(math.atan2(-dy, math.hypot(dx, dz))),
               math.degrees(math.atan2(dx, -dz)), 0.0]
        result[cam['index']] = pos, rot
    return result


def retarget_car5_boxes_and_cameras(
    buf: bytearray,
    *,
    bbox_min,
    bbox_max,
    donor_hip,
    source_hip,
    body_points=None,
    is_open_top: bool = False,
    bench_view=None,
) -> dict:
    """Re-derive all present CAR5 exterior boxes and re-anchor/clamp all interior cameras."""
    lo = [float(x) for x in bbox_min[:3]]
    hi = [float(x) for x in bbox_max[:3]]
    w = max(0.2, hi[0] - lo[0])
    h = max(0.2, hi[1] - lo[1])
    length = max(0.4, hi[2] - lo[2])
    cx = (lo[0] + hi[0]) * 0.5

    pts = None
    if body_points is not None:
        arr = np.asarray(body_points, dtype=float).reshape(-1, 3)
        arr = arr[np.isfinite(arr).all(axis=1)]
        if len(arr):
            pts = arr

    def _subset(mask_fn):
        if pts is None:
            return None
        sub = pts[mask_fn(pts)]
        return sub if len(sub) >= 4 else None

    roof_lo, roof_hi = _fit_points_box(
        _subset(lambda p: (p[:, 1] >= lo[1] + 0.85 * h) & (np.abs(p[:, 0] - cx) <= 0.40 * w)),
        (cx - 0.30 * w, lo[1] + 0.88 * h, lo[2] + 0.30 * length),
        (cx + 0.30 * w, hi[1], lo[2] + 0.68 * length),
    )
    bonnet_lo, bonnet_hi = _fit_points_box(
        _subset(lambda p: (p[:, 2] >= lo[2] + 0.04 * length) & (p[:, 2] <= lo[2] + 0.36 * length) & (p[:, 1] >= lo[1] + 0.25 * h)),
        (cx - 0.42 * w, lo[1] + 0.35 * h, lo[2] + 0.04 * length),
        (cx + 0.42 * w, lo[1] + 0.70 * h, lo[2] + 0.36 * length),
    )
    boxes_plan = {
        b"BODY_BB": (lo, hi),
        b"ROOF": (roof_lo, roof_hi),
        b"BONNET": (bonnet_lo, bonnet_hi),
        b"FRONT_BANNER": (
            (cx - 0.32 * w, lo[1] + 0.80 * h, lo[2] + 0.32 * length),
            (cx + 0.32 * w, lo[1] + 0.96 * h, lo[2] + 0.44 * length),
        ),
        b"Front_EMBLEM": (
            (cx - 0.12, lo[1] + 0.35 * h, lo[2] - 0.02),
            (cx + 0.12, lo[1] + 0.48 * h, lo[2] + 0.06),
        ),
        b"Rear_EMBLEM": (
            (cx - 0.12, lo[1] + 0.45 * h, hi[2] - 0.06),
            (cx + 0.12, lo[1] + 0.58 * h, hi[2] + 0.02),
        ),
        b"L_SIDEMIRROR": (
            (lo[0] - 0.02, lo[1] + 0.62 * h, lo[2] + 0.30 * length),
            (lo[0] + 0.16, lo[1] + 0.78 * h, lo[2] + 0.42 * length),
        ),
        b"R_SIDEMIRROR": (
            (hi[0] - 0.16, lo[1] + 0.62 * h, lo[2] + 0.30 * length),
            (hi[0] + 0.02, lo[1] + 0.78 * h, lo[2] + 0.42 * length),
        ),
        b"REAR_WING": (
            (cx - 0.45 * w, lo[1] + 0.65 * h, hi[2] - 0.14 * length),
            (cx + 0.45 * w, lo[1] + 0.92 * h, hi[2]),
        ),
        b"REAR_WING_ALL": (
            (cx - 0.45 * w, lo[1] + 0.65 * h, hi[2] - 0.14 * length),
            (cx + 0.45 * w, lo[1] + 0.92 * h, hi[2]),
        ),
    }

    if bench_view is not None:
        boxes_plan.update(_fit_end_boxes(buf, lo, hi))
    updated_boxes = []
    for name, (b_lo, b_hi) in boxes_plan.items():
        if write_car5_box(buf, name, b_lo, b_hi):
            updated_boxes.append(name.decode("ascii"))

    d_hip = np.asarray(donor_hip, dtype=float)
    s_hip = np.asarray(source_hip, dtype=float)
    mirror_x = bool(abs(d_hip[0]) > 0.05 and abs(s_hip[0]) > 0.05 and (d_hip[0] * s_hip[0] < 0.0))

    cams = read_car5_interior_cameras(buf)
    high_carriage = bool(is_open_top and float(s_hip[1]) >= 0.75)
    demos = {}
    if bench_view is not None:
        steering, eye_y = bench_view
        demos = _bench_views(cams, s_hip, steering, eye_y, lo, hi, mirror_x)
    x_lim = max(0.15, w * 0.5 - (0.14 if high_carriage else 0.12))
    if high_carriage:
        # High-seat open carriages (1886 Daimler/Benz): keep cameras in open air
        # clearly above the wooden bench cushion and clear of the vertical mast.
        y_lo = float(s_hip[1]) + 0.20
        y_hi = hi[1] + 0.38
        z_lo = max(lo[2] + 0.28, float(s_hip[2]) - 0.35)
    else:
        y_lo = max(lo[1] + 0.15, float(s_hip[1]) - 0.12)
        y_hi = (hi[1] + 0.25) if is_open_top else (hi[1] - 0.08)
        z_lo = lo[2] + 0.22
    if y_hi < y_lo + 0.05:
        y_hi = y_lo + 0.05
    z_hi = hi[2] - 0.18
    if z_hi < z_lo + 0.10:
        z_hi = z_lo + 0.10

    clamped_count = 0
    for cam in cams:
        rel = np.asarray(cam["pos"], dtype=float) - d_hip
        rot = list(cam["rot"])
        if mirror_x:
            rel[0] = -rel[0]
            rot[1] = -rot[1]
            rot[2] = -rot[2]
        new_pos = s_hip + rel
        if cam["index"] in demos:
            new_pos, rot = demos[cam["index"]]
        elif cam["group"] != "interior_driver":
            clamped = np.array([
                min(max(float(new_pos[0]), cx - x_lim), cx + x_lim),
                min(max(float(new_pos[1]), y_lo), y_hi),
                min(max(float(new_pos[2]), z_lo), z_hi),
            ], dtype=float)
            if not np.allclose(clamped, new_pos, atol=1e-6):
                clamped_count += 1
            new_pos = clamped
        elif high_carriage:
            min_drv_y = (float(s_hip[1]) + 0.12) if "dolly_out" in cam["name"] else y_lo
            if new_pos[1] < min_drv_y:
                new_pos = new_pos.copy()
                new_pos[1] = min_drv_y
                clamped_count += 1
            if new_pos[2] < z_lo:
                new_pos = new_pos.copy()
                new_pos[2] = z_lo
                clamped_count += 1
        struct.pack_into("<3f", buf, cam["offset"] + 16, float(new_pos[0]), float(new_pos[1]), float(new_pos[2]))
        struct.pack_into("<3f", buf, cam["offset"] + 28, float(rot[0]), float(rot[1]), float(rot[2]))

    return {
        "updated_boxes": updated_boxes,
        "interior_cameras": len(cams),
        "mirrored_x": mirror_x,
        "clamped_cameras": clamped_count,
        "is_open_top": bool(is_open_top),
    }


def verify_car5_cameras(info_bytes: bytes | bytearray, *, is_open_top: bool = False,
                        bench_view: bool = False) -> dict:
    """Validate CAR5 exterior boxes and interior/showcase cameras against BODY_BB clearance."""
    boxes = read_car5_boxes(info_bytes)
    issues = []
    body = boxes.get("BODY_BB")
    if body is None:
        return {"ok": False, "issues": ["missing BODY_BB"], "boxes": 0, "cameras": 0}
    lo, hi = body
    for name, (b_lo, b_hi) in boxes.items():
        if not all(math.isfinite(x) for x in (*b_lo, *b_hi)):
            issues.append(f"{name}: non-finite")
        elif any(b_lo[k] > b_hi[k] + 1e-5 for k in range(3)):
            issues.append(f"{name}: inverted bounds")
    if "ROOF" in boxes:
        r_lo, r_hi = boxes["ROOF"]
        if abs(r_hi[1] - hi[1]) > 0.15:
            issues.append(f"ROOF max_y={r_hi[1]:.3f} disagrees with BODY_BB max_y={hi[1]:.3f}")
    if is_open_top and "SEAT_BB" in boxes:
        s_lo, s_hi = boxes["SEAT_BB"]
        if any(s_lo[k] < lo[k] - 0.02 or s_hi[k] > hi[k] + 0.02 for k in range(3)):
            issues.append(f"SEAT_BB {s_lo}..{s_hi} escapes BODY_BB {lo}..{hi}")
    if is_open_top:
        for lname in ("HEAD_BB", "TAIL_BB"):
            if lname in boxes:
                l_lo, l_hi = boxes[lname]
                if max(l_hi[k] - l_lo[k] for k in range(3)) <= 0.01:
                    issues.append(f"{lname} is degenerate: {l_lo}..{l_hi}")
    cams = read_car5_interior_cameras(info_bytes)
    if bench_view:
        for key in (*END_BOXES, b"STEERING_BB", b"SEAT_BB"):
            name = key.decode()
            if name not in boxes:
                if key not in END_BOXES:
                    issues.append(f"missing {name}")
                continue
            a, b = boxes[name]
            if any(b[k] - a[k] < 1e-4 for k in range(3)):
                issues.append(f"{name}: flat framing volume")
            if any(a[k] < lo[k] - 0.001 or b[k] > hi[k] + 0.001 for k in range(3)):
                issues.append(f"{name}: framing outside BODY_BB")
        demos = [c for c in cams if c["group"] == "interior_demo"]
        if not demos or len({tuple(c["pos"]) for c in demos}) != len(demos):
            issues.append("missing or duplicate bench views")
        for c in demos:
            if c["pos"][1] < hi[1] + 0.099:
                issues.append(f"{c['name']}: insufficient overhead clearance")
            if "STEERING_BB" in boxes:
                a, b = boxes["STEERING_BB"]
                center = (np.array(a) + b) / 2
                dx, dy, dz = center - c["pos"]
                pitch, yaw, _ = np.radians(c["rot"])
                if (dz >= 0 or abs(math.atan2(dx, -dz) - yaw) > 0.01
                        or abs(math.atan2(-dy, math.hypot(dx, dz)) - pitch) > 0.01):
                    issues.append(f"{c['name']}: misses steering target")
    cx = (lo[0] + hi[0]) * 0.5
    x_lim = max(0.15, (hi[0] - lo[0]) * 0.5)
    y_max_allowed = hi[1] + (0.45 if is_open_top else 0.0)
    for cam in cams:
        if not all(math.isfinite(x) for x in (*cam["pos"], *cam["rot"])):
            issues.append(f"cam[{cam['index']}] {cam['group']}/{cam['name']}: non-finite")
            continue
        if cam["group"] == "interior_driver":
            continue
        px, py, pz = cam["pos"]
        if abs(px - cx) > x_lim + 0.05:
            issues.append(f"cam[{cam['index']}] {cam['name']}: X={px:.3f} outside body width")
        if py < lo[1] - 0.05 or py > y_max_allowed + 0.05:
            issues.append(f"cam[{cam['index']}] {cam['name']}: Y={py:.3f} outside vertical clearance")
        if pz < lo[2] - 0.05 or pz > hi[2] + 0.05:
            issues.append(f"cam[{cam['index']}] {cam['name']}: Z={pz:.3f} outside body length")
    return {"ok": not issues, "issues": issues, "boxes": len(boxes), "cameras": len(cams)}
