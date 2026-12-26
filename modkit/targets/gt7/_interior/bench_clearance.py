# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Seat clearance and active mount checks for high, open GT4 layouts."""
from __future__ import annotations

import math
import struct

import numpy as np


def tiller_frame(pose, low, high):
    """Frame the usable control assembly, including the upright column down to the seat."""
    center, axis = np.asarray(pose[:6], float).reshape(2, 3)
    radius = pose[6]
    hip = np.asarray(pose[13:16], float)
    if (not np.isfinite([*center, *axis, *hip, radius]).all()
            or not .02 < radius < .5 or abs(np.linalg.norm(axis) - 1) > .01
            or axis[1] < .9 or center[1] <= hip[1] or center[2] >= hip[2]):
        raise ValueError("Invalid upright steering control")
    # Include the grip sweep and the driver's approach to the handle. The
    # original disc alone has effectively zero height when seen edge-on.
    reach = hip[2] - center[2]
    spread = max(radius, abs(hip[0] - center[0]) + radius)
    a = np.maximum(low, center - [spread, center[1] - hip[1] + radius, radius])
    b = np.minimum(high, center + [spread, radius, reach])
    if np.any(b - a < radius) or np.any(center < a) or np.any(center > b):
        raise ValueError("Steering control outside body")
    return a, b


def _steering_transform(pose):
    pivot, axis = np.asarray(pose[:6], float).reshape(2, 3)
    if not np.isfinite(pivot).all() or not abs(np.linalg.norm(axis) - 1.) < .01 or axis[1] < .9:
        raise ValueError("Expected an upright steering column")
    x, y, z = axis / np.linalg.norm(axis)
    q = np.array([0., -z, y, 1. + x])
    return (*map(float, q / np.linalg.norm(q)), *map(float, pivot))


def bind_tiller(data, pose):
    """Keep the native skeleton index and its consumers, replace only the root-local pose."""
    from modkit.formats.gt7 import mdl4
    from .cockpit import _bone_pose_offset
    model = mdl4.parse_mdl4(data)
    bone = model.bones_by_name.get("steering")
    if bone is None or bone.parent != 0:
        raise ValueError("Missing root-local steering bone")
    out = bytearray(data)
    struct.pack_into("<7f", out, _bone_pose_offset(model, "steering"), *_steering_transform(pose))
    return bytes(out)


def verify_tiller(raw, model):
    from .car5_cameras import read_car5_boxes
    driver, = struct.unpack_from("<Q", raw, struct.unpack_from("<Q", raw, 16)[0] + 0x98)
    pose = struct.unpack_from("<26f", raw, driver)
    bone = model.bones_by_name.get("steering")
    boxes = read_car5_boxes(raw)
    expected = tiller_frame(pose, *boxes["BODY_BB"])
    if (bone is None or bone.parent != 0
            or not np.allclose((*bone.quat, *bone.pivot), _steering_transform(pose), atol=1e-6, rtol=0)
            or not np.allclose(boxes["STEERING_BB"], expected, atol=1e-5, rtol=0)):
        raise ValueError("Body pivot or steering framing disagrees with CAR5")


def support_samples(triangles, hip):
    """Intersect three vertical strips of the driver's back with the first rear surface."""
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    if not np.isfinite(triangles).all() or not np.isfinite(hip).all():
        raise ValueError("Non-finite bench geometry")
    a, b, c = (triangles - hip).transpose(1, 0, 2)
    e1, e2 = b-a, c-a
    det = e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]
    valid = np.abs(det) > 1e-9
    den = np.where(valid, det, 1.)
    for h in np.arange(.12, .341, .01):
        hits = []
        for dx in (-.06, 0., .06):
            x, y = a[:, 0]-dx, a[:, 1]-h
            v = (y*e2[:, 0]-x*e2[:, 1])/den
            w = (x*e1[:, 1]-y*e1[:, 0])/den
            z = a[:, 2]+v*e1[:, 2]+w*e2[:, 2]
            inside = valid & (v >= -1e-6) & (w >= -1e-6) & (v+w <= 1.000001) & (z > 0) & (z < .45)
            if inside.any():
                hits.append(float(z[inside].min()))
        # Exclude narrow posts, distant seats and isolated hardware.
        if len(hits) == 3 and max(hits)-min(hits) < .045:
            yield float(h), min(hits)


def fit(triangles, pose):
    """Clear a shared seated-torso envelope while preserving controls and pitch.

    The open GT7 reference seat has ~0.25 m clearance at 0.12 m above
    the hip and ~0.30 m at 0.30 m. Allow for the lumbar slope and lean.
    """
    pitch = float(pose[16])
    if not math.isfinite(pitch) or not 0 <= pitch < math.pi/4:
        raise ValueError("Unsupported bench lean")
    samples = list(support_samples(triangles, pose[13:16]))
    if len(samples) < 3:
        return {"status": "unresolved", "reason": "no continuous rear support", "shift": 0.}
    shift = max(.21 + (.25 + math.tan(pitch))*h - z for h, z in samples)
    shift = max(0., shift)
    if shift > .16 or pose[15]-shift <= pose[2] or pose[15]-shift <= max(pose[9], pose[12]):
        raise ValueError("Cannot clear backrest without overcorrecting the driving pose")
    return dict(status="measured", shift=shift, min_distance=min(z for _, z in samples),
                samples=len(samples))


def mount_tables(raw):
    main, = struct.unpack_from("<Q", raw, 16)
    tables = []
    for field, stride in ((0x78, 32), (0x1a8, 40)):
        count, offset = struct.unpack_from("<I4xQ", raw, main+field)
        if field == 0x1a8 and not (count or offset):
            continue
        if count != 34 or not 0 < offset <= len(raw) - count*stride:
            raise ValueError("Invalid CAR5 camera table")
        tables.append((offset, stride))
    return tables


def write_mounts(buf, rows):
    """Use the original GT7 view if a missing source mount would empty a flagged row."""
    tables = mount_tables(buf)
    restored = []
    for index, row in rows.items():
        original = [struct.unpack_from("<7fI", buf, start+stride*index) for start, stride in tables]
        if not any(row) and any(rec[7] for rec in original):
            if any(rec != original[0] for rec in original) or not original[0][6] > 0:
                raise ValueError(f"Missing active CAR5 mount {index}")
            row = original[0][:7]
            restored.append(index)
        for start, stride in tables:
            struct.pack_into("<7f", buf, start+stride*index, *row)
    verify_mounts(buf)
    return restored


def verify_mounts(raw):
    tables = mount_tables(raw)
    for i in range(34):
        records = [raw[start+stride*i:start+stride*i+32] for start, stride in tables]
        row = struct.unpack("<7fI", records[0])
        if (records[0] != records[-1] or not np.isfinite(row[:7]).all()
                or (row[7] and row[6] <= 0)):
            raise ValueError(f"Invalid or inconsistent CAR5 mount {i}")


def near_hits(camera, triangles, distance=.20):
    """Count intersections inside a 9 by 5 forward cone, including its centre ray."""
    origin = np.asarray(camera['pos'], dtype=float)
    pitch, yaw, roll = np.deg2rad(camera['rot'])
    if not np.isfinite([*origin, pitch, yaw, roll]).all():
        raise ValueError('Invalid camera transform')
    # Drop faces which cannot meet a short ray before broadcasting all 45 samples.
    aabb = (triangles.min(axis=1) <= origin+distance) & (triangles.max(axis=1) >= origin-distance)
    faces = triangles[aabb.all(axis=1)]
    if not len(faces):
        return 0
    right = np.array([math.cos(yaw), 0., math.sin(yaw)])
    look = np.array([math.cos(pitch)*math.sin(yaw), -math.sin(pitch), -math.cos(pitch)*math.cos(yaw)])
    up = np.cross(right, look)
    x, y = np.mgrid[-.48:.48:9j, -.27:.27:5j].reshape(2, -1, 1)
    rays = look + right*(x*math.cos(roll)-y*math.sin(roll)) + up*(y*math.cos(roll)+x*math.sin(roll))
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True))[:, None, :]
    a, b, c = faces.transpose(1, 0, 2)
    h = np.cross(rays, c-a)
    q = np.cross(origin-a, b-a)
    det = ((b-a)*h).sum(axis=2)
    valid = np.abs(det) > 1e-10
    den = np.where(valid, det, 1.)
    u = ((origin-a)*h).sum(axis=2)/den
    v = (rays*q).sum(axis=2)/den
    t = ((c-a)*q).sum(axis=1)/den
    hits = valid & (u >= 0) & (v >= 0) & (u+v <= 1) & (t > .0001) & (t < distance)
    return int(hits.any(axis=1).sum())


def clear_sweep(buf, triangles, top, groups):
    """Lift a blocked sweep as a group, including any alternate copies."""
    from modkit.targets.gt7.car5_cameras import read_car5_interior_cameras

    cameras = [c for c in read_car5_interior_cameras(buf) if c['group'] in groups]
    hits = [near_hits(c, triangles) for c in cameras]
    if not any(hits):
        return dict(blocked=0, lift=0.)
    lift = max(0., top + .10 - min(c['pos'][1] for c in cameras))
    for c in cameras:
        if c['pos'][1]+lift > top+.45:
            raise ValueError('Cannot clear camera sweep within the open body limits')
        struct.pack_into('<f', buf, c['offset']+20, c['pos'][1]+lift)
    return dict(blocked=sum(hits), lift=lift)


def verify_pose(raw, model):
    """Recompute the clearance from actual visible body indices, independent of the GLB."""
    from modkit.targets.gt7.car5_cameras import read_car5_interior_cameras

    main, = struct.unpack_from("<Q", raw, 16)
    driver, = struct.unpack_from("<Q", raw, main+0x98)
    pose = struct.unpack_from("<26f", raw, driver)
    triangles = [mesh.positions[mesh.indices.reshape(-1, 3)]
                 for cmd in model.walk_model_vm("GTBE_BODY")
                 if (mesh := model.decode_mesh(cmd.mesh_idx)) is not None]
    if not triangles:
        raise ValueError("Missing open body geometry")
    faces = np.concatenate(triangles)
    after = fit(faces, pose)
    if after["status"] != "measured" or after["shift"] > .001:
        raise ValueError("Driver backrest clearance failed readback")
    for camera in read_car5_interior_cameras(raw):
        if near_hits(camera, faces):
            raise ValueError(f"Blocked bench camera {camera['group']}/{camera['name']}")
    return after
