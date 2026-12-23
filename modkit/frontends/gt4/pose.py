# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Resolve one explicit, static branch of a PS2 render program. No VM execution."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def translation(x, y, z):
    result = np.eye(4)
    result[:3, 3] = (x, y, z)
    return result


def scale(x, y, z):
    return np.diag([x, y, z, 1.0])


def _rotation(axis, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    row, col = (axis + 1) % 3, (axis + 2) % 3
    matrix = np.eye(4)
    matrix[row, row] = matrix[col, col] = c
    matrix[row, col], matrix[col, row] = -s, s
    return matrix


@dataclass
class Draw:
    shape: int
    offset: int
    matrix: np.ndarray
    texture: str
    slot: int
    alpha_test: bool | None
    alpha_function: tuple | None


def static_path(model, initial, report, *, hubs=None):
    """Use branch 0, including LOD zero, on the recorded forward-only graph.

    The wheel callbacks change the matrix for local brake/axle shapes. Their
    nested draw callbacks capture that same matrix for the actual wheel set.
    """
    instructions = {cmd["offset"]: cmd for cmd in model["program"]}
    matrix = np.array(initial, dtype=float)
    stack, shapes, wheels = [], [], {}
    texture, slot = "unresolved", -1
    alpha_test, alpha_function = None, None
    pc = model["commands"]
    report.update(branches=[], deferred_vm=[], wheel_calls=[])
    while pc in instructions:
        cmd = instructions[pc]
        op, args = cmd["opcode"], cmd["operands"]
        edges = cmd["successors"]
        if not op:
            if stack:
                raise ValueError("Unbalanced model matrix stack")
            return shapes, wheels
        if op in (4, 5, 53):
            shapes.append(Draw(args[0], pc, matrix.copy(), texture, slot, alpha_test, alpha_function))
        elif op in (26, 27):
            alpha_test = op == 26
        elif op == 28:
            alpha_function = tuple(args)
        elif op in (6, 7, 77):
            if not args[-1]:
                raise ValueError("Empty GT4 model branch")
            report["branches"].append(dict(offset=pc, opcode=op, parameter=args[0] if op != 7 else None,
                                           choice=0, alternatives=args[-1]))
            if op == 6 and 11 <= args[0] <= 14:
                if hubs is None:
                    raise ValueError("Missing hub transforms")
                matrix = matrix @ hubs[args[0] - 11]
        elif op == 12:
            stack.append(matrix.copy())
        elif op == 13:
            if not stack:
                raise ValueError("Model matrix stack underflow")
            matrix = stack.pop()
        elif op in (15, 16):
            operand = np.array(args, dtype=float).reshape(4, 4).T
            matrix = operand if op == 15 else matrix @ operand
        elif op == 17:
            matrix = matrix @ translation(*args)
        elif op == 18:
            matrix = matrix @ scale(*args)
        elif op in (20, 21, 22):
            matrix = matrix @ _rotation(op - 20, args[0])
        elif op in (43, 44, 80, 81):
            texture, slot = ("local" if op < 80 else "external"), args[0]
        elif op in (89, 90):
            index = args[0] - 36
            if hubs is None or index not in range(4) or index in wheels:
                raise ValueError(f"Unresolved wheel callback {args[0]}")
            wheels[index] = matrix.copy()
            report["wheel_calls"].append(dict(offset=pc, index=index, matrix=matrix.tolist()))
        elif op in (67, 68, 69, 70, 72, 73, 74, 75, 76):
            # A neutral snapshot retains the static parent matrix. Log every
            # VM-dependent transform rather than supplying register values.
            report["deferred_vm"].append(dict(offset=pc, opcode=op, operands=list(args)))
        elif op not in (8, 9, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 45, 46, 88):
            raise ValueError(f"Unsupported static render opcode {op}")
        if not edges or edges[0] <= pc:
            raise ValueError("Invalid static render edge")
        pc = edges[0]
    raise ValueError("Incomplete static render path")


def transform(matrix, streams, indices):
    """Bake a column-major transform and keep handedness and normal directions."""
    linear = matrix[:3, :3]
    det = np.linalg.det(linear)
    if (not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1])
            or abs(det) < 1e-12):
        raise ValueError("Invalid static transform")
    out = dict(streams)
    out["POSITION"] = (streams["POSITION"] @ linear.T + matrix[:3, 3]).astype("<f4")
    if "NORMAL" in streams:
        n = streams["NORMAL"] @ np.linalg.inv(linear)
        lengths = np.linalg.norm(n, axis=1, keepdims=True)
        np.divide(n, lengths, out=n, where=lengths != 0)
        out["NORMAL"] = n.astype("<f4")
    if det < 0:
        indices = indices.reshape(-1, 3)[:, [0, 2, 1]].ravel()
    return out, indices


def tire_profile(streams, inner, outer, rim, tread):
    """Map the shared cross section onto the bead and tread radii, in metres.

    The section is common to different rim diameters. A uniform scale would
    put the bead inside the spokes when the target sidewall is shallow.
    """
    if not 0 < inner < outer or not 0 < rim < tread:
        raise ValueError("Invalid tire section radii")
    out = dict(streams)
    pos = streams["POSITION"].astype(float)
    length = np.linalg.norm(pos[:, 1:], axis=1, keepdims=True)
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError("Invalid tire radial coordinates")
    unit = pos[:, 1:] / length
    slope = (tread - rim) / (outer - inner)
    radius = rim + slope * (length - inner)
    pos[:, 1:] = unit * radius
    out["POSITION"] = pos.astype("<f4")
    if "NORMAL" in streams:
        n = streams["NORMAL"].astype(float)
        # Inverse transpose in the local radial and tangential basis.
        radial = (n[:, 1:] * unit).sum(axis=1, keepdims=True) * unit
        n[:, 1:] = radial / slope + (n[:, 1:] - radial) * (length / radius)
        out["NORMAL"] = n.astype("<f4")
    return out


def axle_dimensions(physics, flags):
    """Return a documented inspection pose, without changing chassis or tire rows."""
    ch = physics["chassis"]
    raw = physics["gt4_raw"]
    suspension = raw["parts"]["SUSPENSION"]
    wb = ch["wheelbase_mm"] / 1000
    if wb <= 0 or ch["topology"] not in ("four_wheels", "single_front"):
        raise ValueError("Unsupported GT4 axle layout")
    axles = []
    for front, kind in ((True, "FRONTTIRE"), (False, "REARTIRE")):
        tire = raw["tires"][kind]["tiresize"]
        width = tire["width"] * .005
        sidewall = width * tire["flatness"] / 20
        code = tire["diameter"]
        if 90 <= code <= 255:
            inches = code / 10
            units = "tenths_of_inch"
        elif 0 < code < 50 and flags & 12 == 12 and raw["car"]["NoChangeWheel"]:
            # Short codes on fixed-wheel models are a working hypothesis.
            # Keep the interpretation outside normalized production physics.
            inches = code
            units = "whole_inch_hypothesis"
        else:
            raise ValueError(f"Unresolved rim unit for diameter {code}")
        radius = inches * .0254 / 2
        track = ch["tread_front_mm" if front else "tread_rear_mm"] / 1000
        ride = suspension["rideheightDFF" if front else "rideheightMDFR"] / 1000
        if (width <= 0 or sidewall <= 0 or ride <= 0 or track < 0
                or (track == 0) != (front and ch["topology"] == "single_front")):
            raise ValueError("Inconsistent GT4 axle measurements")
        axles.append(dict(z=(-wb if front else wb) / 2, track=track, ride=ride, width=width,
                          diameter_code=code, units=units, rim_radius=radius, radius=radius + sidewall))
    if axles[0]["ride"] != axles[1]["ride"]:
        raise ValueError("Unequal static ride heights require a verified pitch transform")
    hubs = [translation(side * a["track"] / 2, a["radius"] - a["ride"], a["z"])
            for a in axles for side in (-1, 1)]
    return axles, hubs
