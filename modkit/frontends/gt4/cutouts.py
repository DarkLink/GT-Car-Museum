# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Conservative geometric opacity masks for static, non-repeating textured cards."""

import numpy as np


def rectangles(mask):
    """Cover nonzero texels exactly. Join identical horizontal runs vertically."""
    height, width = mask.shape
    active = {}
    for y in range(height + 1):
        row = mask[y] if y < height else np.zeros(width, bool)
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        runs = {tuple(pair) for pair in edges.reshape(-1, 2)}
        for start, stop in sorted(active.keys() - runs):
            yield start / width, stop / width, active.pop((start, stop)) / height, y / height
        for run in runs:
            active.setdefault(run, y)


def _clip(weights, coords, bound, keep_greater):
    """Sutherland-Hodgman with barycentric coordinates in original vertex order."""
    if not weights:
        return []
    result = []
    prev = weights[-1]
    before = prev @ coords - bound
    for point in weights:
        after = point @ coords - bound
        if (before < 0 < after) or (after < 0 < before):
            result.append(prev + before / (before - after) * (point - prev))
        if (after >= 0 if keep_greater else after <= 0):
            result.append(point)
        prev, before = point, after
    return result


def is_card(uv, idx):
    """Select independent quads only. Never cut strips, tiling or singular UVs."""
    if not len(uv) or len(uv) % 4 or len(idx) != 6 * (len(uv) // 4) or uv.min() < 0 or uv.max() > 1:
        return False
    for i, quad in enumerate(idx.reshape(-1, 6)):
        if set(quad) != set(range(4 * i, 4 * i + 4)) or len(set(quad[:3]) & set(quad[3:])) != 2:
            return False
    tri = uv[idx.reshape(-1, 3)]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return bool(np.all(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-8))


def clip_cards(streams, indices, mask):
    """Keep every nonzero alpha, including partially transparent edge texels.

    Use only in the static approximation. The source shape table remains intact.
    """
    uv = streams["TEXCOORD_0"]
    if not is_card(uv, indices) or not mask.any() or mask.all():
        return streams, indices
    spans = list(rectangles(mask.astype(bool)))
    parts = {k: [] for k in streams}
    tris = []
    base = 0
    for tri in indices.reshape(-1, 3):
        u, v = uv[tri].T.astype(float)
        for x0, x1, y0, y1 in spans:
            if u.min() >= x1 or u.max() <= x0 or v.min() >= y1 or v.max() <= y0:
                continue
            poly = list(np.eye(3))
            for axis, value, greater in ((u, x0, True), (u, x1, False), (v, y0, True), (v, y1, False)):
                poly = _clip(poly, axis, value, greater)
            if len(poly) < 3:
                continue
            weights = np.array(poly)
            for j in range(1, len(weights) - 1):
                if np.linalg.det(weights[[0, j, j + 1]]) > 1e-10:
                    tris.extend((base, base + j, base + j + 1))
            for key, values in streams.items():
                parts[key].append(weights @ values[tri])
            base += len(weights)
    if not tris:
        return streams, indices
    if base > 65535:
        raise ValueError("Static cutout exceeds one GLB primitive")
    used, remap = np.unique(tris, return_inverse=True)
    attrs = {k: np.concatenate(v)[used].astype("<f4") for k, v in parts.items()}
    if "NORMAL" in attrs:
        normal = attrs["NORMAL"]
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        np.divide(normal, length, out=normal, where=length != 0)
    return attrs, remap.astype("<u2")
