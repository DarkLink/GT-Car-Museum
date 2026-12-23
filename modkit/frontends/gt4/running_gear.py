# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Provisional numeric samples for offline target layout tests."""


def samples(physics, axles):
    engine = physics["gt4_raw"]["parts"]["ENGINE"]
    points = physics["engine"]["torque_points_raw"]
    if (engine["torquevol"] != 100 or not 2 <= len(points) <= 24
            or any(x <= 0 or y < 0 for x, y in points)
            or any(a[0] >= b[0] for a, b in zip(points, points[1:]))):
        raise ValueError("Unresolved torque scaling or sample order")
    gear = physics["gear"]
    if gear["gearflag_raw"] != 0 or not gear["ratios"]:
        raise ValueError("Unresolved shift mode")
    curve = [dict(rpm=x * 100, torque_kgfm=y / 100) for x, y in points]
    sizes = []
    for axle, key in zip(axles, ("FRONTTIRE", "REARTIRE"), strict=True):
        tire = physics["gt4_raw"]["tires"][key]["tiresize"]
        rim = round(axle["rim_radius"] * 2000 / 25.4, 1)
        aspect, width = tire["flatness"] * 5, tire["width"] * 5
        diameter = round(axle["radius"] * 2000, 2)
        if diameter != round(rim * 25.4 + .02 * aspect * width, 2):
            raise ValueError("Tire profile and assembly disagree")
        sizes.append((rim, aspect, width, diameter))
    return physics["chassis"], dict(gear, auto_set=False), curve, sizes
