# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Geometric check of wheel placement from the nominal GT7 driver's eye.

No renderer or camera pitch is assumed. Record predicted occlusion as a
diagnostic, not a pass criterion: a racing yoke need not have a round rim.
"""
import struct

import numpy as np

from modkit.targets.gt7.mdl4_compiler import gt7_mdl4


def blocked(eye, targets, triangles):
    """Two-sided ray/triangle intersections strictly between eye and rim."""
    a, b, c = triangles.transpose(1, 0, 2).astype(float)
    e, f, h = b-a, c-a, eye-a
    s = np.cross(h, e)
    dot = lambda x, y: np.einsum('ij,ij->i', x, y)
    hits = []
    for ray in targets-eye:
        p = np.cross(ray, f)
        det = dot(e, p)
        valid = np.abs(det) > 1e-12
        inv = np.divide(1., det, where=valid, out=np.zeros_like(det))
        u, v, t = dot(h, p)*inv, np.einsum('ij,j->i', s, ray)*inv, dot(f, s)*inv
        hits.append(bool(np.any(valid & (u >= 0) & (v >= 0) & (u+v <= 1) &
                                (t > .001) & (t < .99))))
    return sum(hits)


def sightline(info, cabin, body):
    main, = struct.unpack_from('<Q', info, 16)
    driver, = struct.unpack_from('<Q', info, main+0x98)
    cameras, = struct.unpack_from('<Q', info, main+0x80)
    eye = -np.frombuffer(info, '<f4', 3, cameras+26*32)
    pose = np.frombuffer(info, '<f4', 7, driver)
    rim = cabin.decode_mesh(48).positions
    axis = pose[3:6]
    up = np.array([0., axis[2], -axis[1]])
    up /= np.linalg.norm(up)
    side = np.cross(up, axis)
    angle = np.deg2rad(np.arange(15, 166, 15)[:, None])
    arc = pose[:3]+(np.sin(angle)*up + np.cos(angle)*side)*pose[6]
    samples = rim[np.argmin(((rim[None,:,:]-arc[:,None,:])**2).sum(2), axis=1)]
    src, dst = (mdl.bones_by_name['steering'] for mdl in (cabin, body))
    axes = gt7_mdl4.quat_to_axes
    points = (samples-src.pivot) @ np.array(axes(src.quat)).T @ np.array(axes(dst.quat))+dst.pivot
    fixed = [cabin.decode_mesh(i) for i in {d.mesh_idx for d in cabin.walk_model_vm('GTBE_INTERIOR')
                                           if d.bone_slot == -1}]
    triangles = np.vstack([m.positions[m.indices.reshape(-1,3)] for m in fixed if m is not None])
    return dict(samples=len(points), blocked=blocked(eye, points, triangles),
                pivot_delta_mm=round(float(np.linalg.norm(np.subtract(src.pivot, dst.pivot))*1000), 3))
