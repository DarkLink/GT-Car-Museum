# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Donor-agnostic MDL4 +0x178 dynamic spotlight, flare, and corona retargeter.

Safely handles donors with:
- absent +0x178 blocks (e.g. open-wheel formula cars),
- empty directional-flare (p60) or point-corona (p68) arrays (karts / vintage),
- varying spotlight channel numbering (e.g. reverse/tail/low/high vs tail/low/high).
"""

from __future__ import annotations

import math
import struct

import numpy as np


def _norm3(vec, fallback=(0.0, 0.0, -1.0)) -> tuple[float, float, float]:
    arr = np.asarray(vec, dtype=float)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-5:
        return tuple(float(v) for v in fallback)
    return tuple(float(v / n) for v in arr)


def _ortho_up(direction) -> tuple[float, float, float]:
    d = np.asarray(direction, dtype=float)
    up = np.array([0.0, 1.0, 0.0], dtype=float)
    if abs(float(np.dot(d, up))) > 0.95:
        up = np.array([0.0, 0.0, 1.0], dtype=float)
    proj = up - float(np.dot(d, up)) * d
    return _norm3(proj, fallback=(0.0, 1.0, 0.0))


def _lamp_dir(lamp: dict, fallback=(0.0, 0.0, -1.0)) -> tuple[float, float, float]:
    pos = np.asarray(lamp.get("position", (0.0, 0.0, 0.0)), dtype=float)
    pt = np.asarray(lamp.get("point", pos), dtype=float)
    diff = pt - pos
    if float(np.linalg.norm(diff)) > 1e-4:
        return _norm3(diff, fallback=fallback)
    axes = lamp.get("axes")
    if axes and len(axes) >= 3:
        return _norm3((-axes[2][0], -axes[2][1], -axes[2][2]), fallback=fallback)
    return fallback


def _car4_lamp_groups(lamps: dict | None) -> tuple[list[dict], list[dict], list[dict]]:
    if not lamps:
        return [], [], []
    front = list(lamps.get("front_lamps") or [])
    rear = list(lamps.get("tail_flares") or []) or list(lamps.get("unknown_lights") or [])
    reverse = list(lamps.get("reverse_lamps") or [])
    return front, rear, reverse


def _boxes_to_lamp_groups(boxes: dict | None) -> tuple[list[dict], list[dict], list[dict]]:
    if not boxes:
        return [], [], []

    def _entry(key: str, default_dir):
        val = boxes.get(key)
        if not val:
            return None
        lo, hi = val
        ctr = [(float(lo[k]) + float(hi[k])) * 0.5 for k in range(3)]
        pt = [ctr[k] + default_dir[k] * 0.02 for k in range(3)]
        axis_z = (-default_dir[0], -default_dir[1], -default_dir[2])
        return {
            "position": ctr,
            "point": pt,
            "axes": [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), axis_z],
        }

    front = [e for k in ("head_left", "head_right") if (e := _entry(k, (0.0, 0.0, -1.0))) is not None]
    rear = [e for k in ("tail_left", "tail_right") if (e := _entry(k, (0.0, 0.0, 1.0))) is not None]
    reverse = [e for k in ("reverse_left", "reverse_right") if (e := _entry(k, (0.0, 0.0, 1.0))) is not None]
    return front, rear, reverse


def _parse_p178_tables(buf: bytearray | bytes):
    """Return ``(p178, sp_start, n_sp, arr60, n60, p68, n68)`` safely across donors."""
    if buf[:4] != b"4LDM" or len(buf) < 0x180:
        raise ValueError("Invalid body 4LDM for light patching")
    p178 = struct.unpack_from("<Q", buf, 0x178)[0]
    if p178 == 0:
        return 0, 0, 0, 0, 0, 0, 0
    if not (0 < p178 <= len(buf) - 0x90):
        raise ValueError(f"MDL4 +0x178 light block out of bounds: {p178:#x}")

    sp_start = struct.unpack_from("<Q", buf, p178 + 0x30)[0]
    sp_end = struct.unpack_from("<Q", buf, p178 + 0x40)[0]
    if sp_start == 0 or sp_end <= sp_start:
        n_sp = 0
        sp_start = 0
    else:
        if not (p178 < sp_start <= sp_end <= len(buf)) or (sp_end - sp_start) % 0x50 != 0:
            raise ValueError(f"Unexpected MDL4 spotlight range: {sp_start:#x}..{sp_end:#x}")
        n_sp = (sp_end - sp_start) // 0x50

    p60 = struct.unpack_from("<Q", buf, p178 + 0x60)[0]
    if p60 == 0:
        arr60, n60 = 0, 0
    else:
        if not (0 < p60 <= len(buf) - 0x18):
            raise ValueError(f"MDL4 +0x178/+0x60 flare header out of bounds: {p60:#x}")
        n60, str60 = struct.unpack_from("<II", buf, p60)
        arr60 = struct.unpack_from("<Q", buf, p60 + 0x10)[0]
        if n60 == 0 or arr60 == 0:
            arr60, n60 = 0, 0
        elif str60 != 0x60 or not (0 < arr60 <= len(buf) - n60 * str60):
            raise ValueError(f"Unexpected MDL4 flare array: count={n60}, stride={str60:#x}, arr={arr60:#x}")

    p68 = struct.unpack_from("<Q", buf, p178 + 0x68)[0]
    p80 = struct.unpack_from("<Q", buf, p178 + 0x80)[0]
    if p68 == 0 or p80 <= p68:
        p68, n68 = 0, 0
    else:
        if not (p178 < p68 <= p80 <= len(buf)):
            raise ValueError(f"Unexpected MDL4 point-flare range: {p68:#x}..{p80:#x}")
        n68, rem = divmod(p80 - p68, 0x4C)
        if rem != 0 and not (p80 % 16 == 0 and rem < 16 and n68 >= 1):
            raise ValueError(f"Unexpected MDL4 point-flare range: {p68:#x}..{p80:#x}")

    return p178, sp_start, n_sp, arr60, n60, p68, n68


def _read_p178_vm_bindings(buf: bytearray | bytes, p178: int, n_sp: int, n60: int) -> tuple[dict[int, str], dict[int, str]]:
    """Decode exact MDL4 +0x178 VM-output-to-(spotlight, flare) bindings when present."""
    if p178 == 0 or len(buf) < 0x138 or p178 + 0xD0 > len(buf):
        return {}, {}
    pool = struct.unpack_from("<Q", buf, 0xC8)[0]
    n_out = struct.unpack_from("<I", buf, 0x4C)[0]
    p_out = struct.unpack_from("<Q", buf, 0x130)[0]
    if not (pool and p_out and p_out + 8 * n_out <= len(buf)):
        return {}, {}
    outs: dict[int, str] = {}
    for i in range(n_out):
        off, w_r = struct.unpack_from("<II", buf, p_out + 8 * i)
        pos = pool + off
        if 0 < pos < len(buf):
            end = buf.find(b"\x00", pos)
            if end > pos:
                outs[int(w_r >> 16)] = bytes(buf[pos:end]).decode("ascii", "replace")
    _n_b1, n_b2, _n_b3 = struct.unpack_from("<HHH", buf, p178 + 0xB0)
    pb1 = struct.unpack_from("<Q", buf, p178 + 0xB8)[0]
    if not (pb1 and n_b2 == n_sp + n60 and pb1 + n_b2 * 8 <= len(buf)):
        return {}, {}
    sp_names: dict[int, str] = {}
    fl_names: dict[int, str] = {}
    for idx in range(n_b2):
        reg, _flg = struct.unpack_from("<II", buf, pb1 + idx * 8)
        nm = outs.get(int(reg), "")
        if idx < n_sp:
            sp_names[idx] = nm
        else:
            fl_names[idx - n_sp] = nm
    return sp_names, fl_names


def _classify_spotlights(buf: bytearray | bytes, sp_start: int, n_sp: int,
                         sp_names: dict[int, str] | None = None) -> list[dict]:
    """Classify donor spotlights semantically before zeroing them."""
    sp_names = sp_names or {}
    entries = []
    front_ch_lum: dict[int, list[float]] = {}
    for i in range(n_sp):
        b = sp_start + i * 0x50
        pos = struct.unpack_from("<3f", buf, b + 0x00)
        rng = float(struct.unpack_from("<f", buf, b + 0x0C)[0])
        rgb = struct.unpack_from("<3f", buf, b + 0x30)
        ch = int(struct.unpack_from("<I", buf, b + 0x3C)[0])
        lum = float(rgb[0] + rgb[1] + rgb[2])
        entries.append({"idx": i, "pos": pos, "slot_x": float(pos[0]), "rng": rng, "rgb": rgb, "ch": ch, "lum": lum})
        if pos[2] < 0 and (lum > 0.0 or rng > 0.0):
            front_ch_lum.setdefault(ch, []).append(lum)

    low_chs: set[int] = set()
    high_chs: set[int] = set()
    if front_ch_lum:
        ordered = sorted(front_ch_lum.items(), key=lambda kv: sum(kv[1]) / max(1, len(kv[1])))
        if len(ordered) == 1:
            low_chs.add(ordered[0][0])
        else:
            mid = len(ordered) // 2
            low_chs.update(ch for ch, _ in ordered[:mid])
            high_chs.update(ch for ch, _ in ordered[mid:])

    for e in entries:
        nm = sp_names.get(e["idx"], "").lower()
        pos, rgb, ch = e["pos"], e["rgb"], e["ch"]
        if nm:
            if "reverse" in nm:
                e["role"] = "reverse"
                continue
            if "tail" in nm or "brake" in nm:
                e["role"] = "tail"
                continue
            if "spotlight_hi" in nm:
                e["role"] = "head_high"
                continue
            if "spotlight_low" in nm or nm == "lhspotlight":
                e["role"] = "head_low"
                continue
        if e["lum"] <= 0.0 and e["rng"] <= 0.0:
            e["role"] = "inactive"
        elif pos[2] < 0:
            e["role"] = "head_high" if ch in high_chs else "head_low"
        elif rgb[0] > 2.2 * max(rgb[2], 1e-4) and rgb[0] > 2.2 * max(rgb[1], 1e-4):
            e["role"] = "tail"
        else:
            e["role"] = "reverse"
    return entries


def patch_mdl4_lights(data: bytes, lamps: dict | None = None, *,
                      hq: bool, is_carriage: bool = False,
                      boxes: dict | None = None) -> tuple[bytes, dict]:
    """Zero donor MDL4 +0x178 dynamic lights/flares and retarget to source lamps or boxes."""
    buf = bytearray(data)
    p178, sp_start, n_sp, arr60, n60, p68, n68 = _parse_p178_tables(buf)
    if p178 == 0:
        return bytes(buf), {
            "mode": "none",
            "spotlights_total": 0,
            "spotlights_active": 0,
            "flares_total": 0,
            "flares_active": 0,
            "coronas_total": 0,
            "coronas_active": 0,
            "reverse_active": 0,
            "reverse_flares_active": 0,
        }

    sp_names, fl_names = _read_p178_vm_bindings(buf, p178, n_sp, n60)
    sp_meta = _classify_spotlights(buf, sp_start, n_sp, sp_names=sp_names) if n_sp else []
    # Capture original flare metadata before zeroing (for clean placement across donors).
    flare_meta = []
    for i in range(n60):
        b = arr60 + i * 0x60
        pos = struct.unpack_from("<3f", buf, b + 0x00)
        d1 = struct.unpack_from("<3f", buf, b + 0x10)
        rgb = struct.unpack_from("<3f", buf, b + 0x30)
        ch = struct.unpack_from("<I", buf, b + 0x3C)[0]
        flare_meta.append((i, pos, d1, rgb, ch))

    rear_from_vm = False
    if fl_names:
        # Exact VM-output-driven selection: never mistake license plate lights
        # (positionLight pointing straight down) or headlights (FL[9]/FL[10] on m4_14).
        reverse_flare_slots = [i for i in range(n60) if "reverse" in fl_names.get(i, "").lower()]
        tail_vm = [i for i in range(n60) if "taillight" in fl_names.get(i, "").lower()]
        brake_vm = [i for i in range(n60) if "brakelight" in fl_names.get(i, "").lower()]
        rear_pos_vm = [
            i for i, pos, d1, _rgb, _ch in flare_meta
            if "positionlight" in fl_names.get(i, "").lower() and pos[2] > 0.5 and d1[1] > -0.5
        ]
        rear_flare_slots = tail_vm or brake_vm or rear_pos_vm
        if rear_flare_slots:
            rear_from_vm = True
        head_low_vm = [i for i in range(n60) if fl_names.get(i, "").lower() in ("headlightlow", "headlight")]
        head_high_vm = [i for i in range(n60) if fl_names.get(i, "").lower() == "headlighthigh"]
        front_flare_slots = (head_low_vm or head_high_vm)[:4]
    else:
        rear_flare_slots = [
            i for i, pos, d1, rgb, _ch in flare_meta
            if pos[2] > 0.5 and d1[1] > -0.5 and rgb[0] > 2.2 * max(rgb[2], 1e-4) and rgb[0] > 2.2 * max(rgb[1], 1e-4) and rgb[0] > 0.5
        ]
        if not rear_flare_slots and n60 > 10:
            rear_flare_slots = [9, 10]
        elif not rear_flare_slots and n60 >= 6:
            rear_flare_slots = [n60 - 2, n60 - 1]
        rear_set = set(rear_flare_slots)
        reverse_flare_slots = [
            i for i, pos, d1, rgb, ch in flare_meta
            if i not in rear_set and ch == 0 and pos[2] > 0.5 and d1[1] > -0.5
            and any(c > 0.0 for c in rgb)
            and max(rgb) <= 2.0 * max(min(rgb), 1e-4)
        ]
        front_flare_slots = [
            i for i, pos, _d1, rgb, _ch in flare_meta
            if any(c > 0.0 for c in rgb) and pos[2] < 0.0 and i not in reverse_flare_slots
        ][:4]
        if not front_flare_slots:
            front_flare_slots = [i for i in range(n60) if i not in reverse_flare_slots][:4]

    # Zero every donor spotlight, directional flare, and point corona first.
    for i in range(n_sp):
        b = sp_start + i * 0x50
        struct.pack_into("<f", buf, b + 0x0C, 0.0)
        struct.pack_into("<3f", buf, b + 0x30, 0.0, 0.0, 0.0)
    for i in range(n60):
        b = arr60 + i * 0x60
        struct.pack_into("<3f", buf, b + 0x30, 0.0, 0.0, 0.0)
    for i in range(n68):
        b = p68 + i * 0x4C
        struct.pack_into("<f", buf, b + 0x1C, 0.0)
        struct.pack_into("<3f", buf, b + 0x20, 0.0, 0.0, 0.0)

    if lamps is not None:
        front, rear, reverse = _car4_lamp_groups(lamps)
    else:
        front, rear, reverse = _boxes_to_lamp_groups(boxes)

    if not front and not rear and not reverse:
        return bytes(buf), {
            "mode": "disabled",
            "spotlights_total": n_sp,
            "spotlights_active": 0,
            "flares_total": n60,
            "flares_active": 0,
            "coronas_total": n68,
            "coronas_active": 0,
            "reverse_active": 0,
            "reverse_flares_active": 0,
        }

    sp_active = 0
    fl_active = 0
    co_active = 0
    rev_active = 0
    mode = "carriage" if is_carriage else "road"

    def _side_targets(items, *, forward: bool):
        left = [l for l in items if float(l["position"][0]) < 0]
        right = [l for l in items if float(l["position"][0]) > 0]
        key = "position" if forward else "point"
        if hq:
            pts = []
            for group in (left, right):
                if group:
                    arr = np.asarray([g[key] for g in group], dtype=float)
                    pts.append(tuple(float(v) for v in arr.mean(axis=0)))
            return pts
        arr = np.asarray([g[key] for g in items], dtype=float)
        return [tuple(float(v) for v in arr.mean(axis=0))]

    def _write_sp(idx, pos, rng, direction, rgb):
        nonlocal sp_active
        b = sp_start + idx * 0x50
        d = _norm3(direction)
        up = _ortho_up(d)
        struct.pack_into("<4f", buf, b + 0x00, pos[0], pos[1], pos[2], float(rng))
        struct.pack_into("<3f", buf, b + 0x10, d[0], d[1], d[2])
        struct.pack_into("<3f", buf, b + 0x20, up[0], up[1], up[2])
        struct.pack_into("<3f", buf, b + 0x30, float(rgb[0]), float(rgb[1]), float(rgb[2]))
        sp_active += 1

    if front and n_sp:
        fwd_front = [l for l in front if float(l.get("axes", ((0, 0, 0),) * 3)[2][2]) > 0.5]
        if not fwd_front:
            fwd_front = list(front)
        fwd_front.sort(key=lambda l: float(l["position"][0]))
        f_pts = _side_targets(fwd_front, forward=True)
        _seen_beam = set()
        for e in sp_meta:
            role = e["role"]
            if role not in ("head_low", "head_high") or not f_pts:
                continue
            _beam_key = (role, (-1 if e["slot_x"] < 0 else 1) if hq else 0)
            if _beam_key in _seen_beam:
                continue
            _seen_beam.add(_beam_key)
            pos = (f_pts[0] if e["slot_x"] < 0 else f_pts[1]) if (hq and len(f_pts) == 2) else f_pts[0]
            if is_carriage:
                z_pos = pos[2] - 0.015
                aim_x = (-0.08 if pos[0] < 0 else 0.08) if hq else 0.0
                direction = (aim_x, -0.22, -0.97)
                if role == "head_low":
                    rng, rgb = 35.0, ((28.0, 17.5, 5.5) if hq else (56.0, 35.0, 11.0))
                else:
                    rng, rgb = 55.0, ((52.0, 32.0, 10.0) if hq else (104.0, 64.0, 20.0))
                _write_sp(e["idx"], (pos[0], pos[1], z_pos), rng, direction, rgb)
            else:
                aim_x = (-0.12 if pos[0] < 0 else 0.12) if hq else 0.0
                direction = (aim_x, -0.25, -0.96)
                if role == "head_low":
                    rgb = (73.5, 67.6, 57.3) if hq else (384.5, 353.7, 299.9)
                else:
                    rgb = (168.7, 155.2, 131.6) if hq else (2173.6, 1999.7, 1695.4)
                _write_sp(e["idx"], pos, 200.0, direction, rgb)

    if front and n60 and front_flare_slots:
        fl_rgb = (22.0, 13.5, 4.2) if is_carriage else (75.0, 64.0, 48.0)
        for i, lamp in zip(front_flare_slots, front):
            b = arr60 + i * 0x60
            pt = tuple(float(v) for v in lamp.get("point", lamp["position"]))
            d = _lamp_dir(lamp, fallback=(0.0, 0.0, -1.0))
            up = _ortho_up(d)
            struct.pack_into("<3f", buf, b + 0x00, pt[0], pt[1], pt[2])
            struct.pack_into("<3f", buf, b + 0x10, d[0], d[1], d[2])
            struct.pack_into("<3f", buf, b + 0x20, up[0], up[1], up[2])
            struct.pack_into("<3f", buf, b + 0x30, *fl_rgb)
            fl_active += 1

    if front and n68:
        fwd_front = [l for l in front if float(l.get("axes", ((0, 0, 0),) * 3)[2][2]) > 0.5] or list(front)
        fwd_front.sort(key=lambda l: float(l["position"][0]))
        co_rgb = (3.5, 2.2, 0.7) if is_carriage else (6.0, 5.2, 3.8)
        for i, lamp in enumerate(fwd_front[:n68]):
            b = p68 + i * 0x4C
            pt = tuple(float(v) for v in lamp.get("point", lamp["position"]))
            struct.pack_into("<4f", buf, b + 0x10, pt[0], pt[1], pt[2], 0.018)
            struct.pack_into("<3f", buf, b + 0x20, *co_rgb)
            co_active += 1

    if rear:
        rear_sorted = sorted(rear, key=lambda l: float(l["position"][0]))
        r_pts = _side_targets(rear_sorted, forward=False)
        _seen_tail = set()
        for e in sp_meta:
            if e["role"] != "tail" or not r_pts:
                continue
            _tail_key = (-1 if e["slot_x"] < 0 else 1) if hq else 0
            if _tail_key in _seen_tail:
                continue
            _seen_tail.add(_tail_key)
            pos = (r_pts[0] if e["slot_x"] < 0 else r_pts[1]) if (hq and len(r_pts) == 2) else r_pts[0]
            if is_carriage:
                aim_x = (-0.15 if pos[0] < 0 else 0.15) if hq else 0.0
                direction = (aim_x, -0.10, 0.98)
                rng, rgb = 5.0, ((2.2, 0.25, 0.08) if hq else (4.0, 0.45, 0.14))
            else:
                aim_x = (-0.34 if pos[0] < 0 else 0.34) if hq else 0.0
                direction = (aim_x, 0.0, 0.94)
                rng, rgb = 10.0, ((4.05, 0.55, 0.17) if hq else (8.29, 1.24, 0.39))
            _write_sp(e["idx"], pos, rng, direction, rgb)

        if n60:
            r_fl_rgb = (6.0, 0.7, 0.2) if is_carriage else (15.0, 2.5, 1.2)
            flare_lamps = rear_sorted
            if (lamps and lamps.get('brake_flares') and rear_flare_slots
                    and all(fl_names.get(i) == 'brakeLight' for i in rear_flare_slots)):
                flare_lamps = lamps['brake_flares']
            for slot_idx, lamp in zip(rear_flare_slots, flare_lamps):
                if slot_idx >= n60 or (not rear_from_vm and slot_idx < min(4, n60)):
                    continue
                b = arr60 + slot_idx * 0x60
                pt = tuple(float(v) for v in lamp.get("point", lamp["position"]))
                struct.pack_into("<3f", buf, b + 0x00, pt[0], pt[1], pt[2])
                struct.pack_into("<3f", buf, b + 0x10, 0.0, 0.0, 1.0)
                struct.pack_into("<3f", buf, b + 0x20, 0.0, 1.0, 0.0)
                struct.pack_into("<3f", buf, b + 0x30, *r_fl_rgb)
                fl_active += 1

    rev_fl_active = 0
    if reverse and n_sp:
        rev_sorted = sorted(reverse, key=lambda l: float(l["position"][0]))
        rv_pts = _side_targets(rev_sorted, forward=False)
        _seen_rev = set()
        for e in sp_meta:
            if e["role"] != "reverse" or not rv_pts:
                continue
            _rev_key = (-1 if e["slot_x"] < 0 else 1) if hq else 0
            if _rev_key in _seen_rev:
                continue
            _seen_rev.add(_rev_key)
            pos = (rv_pts[0] if e["slot_x"] < 0 else rv_pts[1]) if (hq and len(rv_pts) == 2) else rv_pts[0]
            aim_x = (-0.10 if pos[0] < 0 else 0.10) if hq else 0.0
            direction = (aim_x, -0.15, 0.98)
            rgb = (5.0, 4.2, 2.8) if hq else (9.0, 7.5, 5.0)
            _write_sp(e["idx"], pos, 12.0, direction, rgb)
            rev_active += 1

        if n60 and reverse_flare_slots:
            rev_fl_rgb = (60.0, 54.0, 44.0) if hq else (90.0, 82.0, 68.0)
            for i, lamp in zip(reverse_flare_slots, rev_sorted):
                b = arr60 + i * 0x60
                pt = tuple(float(v) for v in lamp.get("point", lamp["position"]))
                d = _lamp_dir(lamp, fallback=(0.0, 0.0, 1.0))
                if d[2] <= 0.5:
                    d = (0.0, 0.0, 1.0)
                up = _ortho_up(d)
                struct.pack_into("<3f", buf, b + 0x00, pt[0], pt[1], pt[2])
                struct.pack_into("<3f", buf, b + 0x10, d[0], d[1], d[2])
                struct.pack_into("<3f", buf, b + 0x20, up[0], up[1], up[2])
                struct.pack_into("<3f", buf, b + 0x30, *rev_fl_rgb)
                fl_active += 1
                rev_fl_active += 1

    return bytes(buf), {
        "mode": mode,
        "spotlights_total": n_sp,
        "spotlights_active": sp_active,
        "flares_total": n60,
        "flares_active": fl_active,
        "coronas_total": n68,
        "coronas_active": co_active,
        "reverse_active": rev_active,
        "reverse_flares_active": rev_fl_active,
    }


def read_active_mdl4_lights(data: bytes) -> dict:
    """Read back active spotlights, flares, and coronas from a body 4LDM."""
    p178, sp_start, n_sp, arr60, n60, p68, n68 = _parse_p178_tables(data)
    if p178 == 0:
        return {"has_p178": False, "spotlights_active": [], "flares_active": [], "coronas_active": []}
    sps = []
    for i in range(n_sp):
        b = sp_start + i * 0x50
        pos = struct.unpack_from("<3f", data, b)
        rng = struct.unpack_from("<f", data, b + 0x0C)[0]
        rgb = struct.unpack_from("<3f", data, b + 0x30)
        ch = struct.unpack_from("<I", data, b + 0x3C)[0]
        if rng > 0.0 or any(c > 0.0 for c in rgb):
            sps.append({"i": i, "ch": ch, "pos": [round(x, 3) for x in pos], "rng": round(rng, 2), "rgb": [round(x, 2) for x in rgb]})
    fls = []
    for i in range(n60):
        b = arr60 + i * 0x60
        pos = struct.unpack_from("<3f", data, b)
        rgb = struct.unpack_from("<3f", data, b + 0x30)
        if any(c > 0.0 for c in rgb):
            fls.append({"i": i, "pos": [round(x, 3) for x in pos], "rgb": [round(x, 2) for x in rgb]})
    cos = []
    for i in range(n68):
        b = p68 + i * 0x4C
        pos = struct.unpack_from("<3f", data, b + 0x10)
        rad = struct.unpack_from("<f", data, b + 0x1C)[0]
        rgb = struct.unpack_from("<3f", data, b + 0x20)
        if rad > 0.0 or any(c > 0.0 for c in rgb):
            cos.append({"i": i, "pos": [round(x, 3) for x in pos], "rad": round(rad, 4), "rgb": [round(x, 2) for x in rgb]})
    return {"has_p178": True, "spotlights_active": sps, "flares_active": fls, "coronas_active": cos}
