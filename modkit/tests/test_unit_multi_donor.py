# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for multi-donor routing, donor-agnostic MDL4 lights, CAR5 cameras/boxes, and TXS3 img_idx/sRGB handling."""

from __future__ import annotations

import struct
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from modkit.formats.gt7 import txs3
from modkit.targets.gt7 import body_textures, car5_cameras, donor_profiles, mdl4_lights, source_lights, surface_audit


def _build_mock_p178_mdl4(
    spotlights: list[tuple[tuple[float, float, float], float, tuple[float, float, float], int]] | None,
    *,
    flare_count: int = 0,
    rear_flare_indices: tuple[int, ...] = (),
    corona_count: int = 0,
) -> tuple[bytes, dict]:
    buf = bytearray(0x1400)
    buf[:4] = b"4LDM"
    if spotlights is None:
        return bytes(buf), {"p178": 0}
    p178 = 0x180
    sp0 = 0x220
    struct.pack_into("<Q", buf, 0x178, p178)
    struct.pack_into("<Q", buf, p178 + 0x30, sp0 if spotlights else 0)
    struct.pack_into("<Q", buf, p178 + 0x40, (sp0 + len(spotlights) * 0x50) if spotlights else 0)
    for i, (pos, rng, rgb, ch) in enumerate(spotlights):
        b = sp0 + i * 0x50
        struct.pack_into("<4f", buf, b, pos[0], pos[1], pos[2], rng)
        struct.pack_into("<3f", buf, b + 0x10, 0.0, 0.0, -1.0 if pos[2] < 0 else 1.0)
        struct.pack_into("<3f", buf, b + 0x20, 0.0, 1.0, 0.0)
        struct.pack_into("<3fI", buf, b + 0x30, rgb[0], rgb[1], rgb[2], ch)

    p60 = 0x620
    arr60 = 0x640
    if flare_count > 0:
        struct.pack_into("<Q", buf, p178 + 0x60, p60)
        struct.pack_into("<II8xQ", buf, p60, flare_count, 0x60, arr60)
        for i in range(flare_count):
            b = arr60 + i * 0x60
            is_rear = i in rear_flare_indices
            struct.pack_into("<3f", buf, b, -0.5 if i % 2 == 0 else 0.5, 0.6, 1.8 if is_rear else -1.8)
            rgb = (8.0, 0.8, 0.2) if is_rear else (80.0, 65.0, 45.0)
            struct.pack_into("<3f", buf, b + 0x30, *rgb)
    else:
        struct.pack_into("<Q", buf, p178 + 0x60, p60)
        struct.pack_into("<II8xQ", buf, p60, 0, 0x60, 0)

    p68 = 0xE00
    if corona_count > 0:
        struct.pack_into("<Q", buf, p178 + 0x68, p68)
        struct.pack_into("<Q", buf, p178 + 0x80, p68 + corona_count * 0x4C)
        for i in range(corona_count):
            b = p68 + i * 0x4C
            struct.pack_into("<4f", buf, b + 0x10, -0.5 if i % 2 == 0 else 0.5, 0.6, -1.8, 0.02)
            struct.pack_into("<3f", buf, b + 0x20, 6.0, 5.0, 3.0)
    return bytes(buf), {"p178": p178, "sp0": sp0, "arr60": arr60, "p68": p68}


def _build_mock_car5(
    box_names: tuple[bytes, ...],
    cameras: list[tuple[str, str, tuple[float, float, float], tuple[float, float, float]]],
) -> bytes:
    buf = bytearray(0x2800)
    buf[:4] = b"CAR5"
    main = 0x60
    struct.pack_into("<Q", buf, 0x10, main)
    str_pos = 0x1A00

    def _put_str(s: bytes) -> int:
        nonlocal str_pos
        at = str_pos
        buf[at:at + len(s) + 1] = s + b"\x00"
        str_pos += len(s) + 1
        return at

    cam_off = 0x400
    struct.pack_into("<I4xQ", buf, main + 0x188, len(cameras), cam_off if cameras else 0)
    for i, (group, name, pos, rot) in enumerate(cameras):
        b = cam_off + i * 64
        struct.pack_into("<QQ", buf, b, _put_str(group.encode("ascii")), _put_str(name.encode("ascii")))
        struct.pack_into("<3f", buf, b + 16, *pos)
        struct.pack_into("<3f", buf, b + 28, *rot)
        struct.pack_into("<3f", buf, b + 40, 1.0, 1.0, 1.0)

    rec_pos = 0x900
    for name in box_names:
        s_at = _put_str(name)
        struct.pack_into("<QI", buf, rec_pos, s_at, 8)
        for corner in range(8):
            struct.pack_into("<3f", buf, rec_pos + 12 + 12 * corner, 0.0, 0.0, 0.0)
        rec_pos += 12 + 8 * 12
    return bytes(buf)


class TestReverseEmitters(unittest.TestCase):
    @staticmethod
    def _direct_back(*, target):
        """Three scalar RGB writes, with different source and target pointer layouts."""
        raw = bytearray(0x640)
        raw[0x500:0x505] = b"back\0"
        raw[0x510:0x51e] = b"emissionColor\0"
        for i in range(3):
            struct.pack_into("<BHBBH", raw, 0x250 + i*7, 0x12, 0x8005, 0x3c, 0x14, 9+i)
            components = [0xffff] * 4
            components[i] = 0
            struct.pack_into(("<" if target else ">") + "8H", raw, 0x390+i*16, 0, 0, 0, 0, *components)
        if target:
            struct.pack_into("<I", raw, 0x44, 1)
            struct.pack_into("<I", raw, 0x58, 21)
            struct.pack_into("<Q", raw, 0xc8, 0x4f0)
            struct.pack_into("<Q", raw, 0x128, 0x200)
            struct.pack_into("<Q", raw, 0x138, 0x250)
            struct.pack_into("<Q", raw, 0x150, 0x300)
            struct.pack_into("<IHH", raw, 0x200, 16, 1, 5)
            struct.pack_into("<HH4xQQ", raw, 0x300, 3, 1, 0x320, 0x400)
            for i in range(3):
                struct.pack_into("<QHHIQ", raw, 0x320+i*32, 0, 9+i, 1, 0, 0x390+i*16)
            struct.pack_into("<HH4xQ", raw, 0x400, 1, 2, 0x410)
            struct.pack_into("<4f", raw, 0x410, 0, 0, 1, 2)
        else:
            raw[:4] = b"MDL3"
            struct.pack_into(">H", raw, 0x1e, 1)
            struct.pack_into(">I", raw, 0x58, 0x200)
            struct.pack_into(">II", raw, 0x60, 21, 0x250)
            struct.pack_into(">I", raw, 0xb8, 0x300)
            struct.pack_into(">H", raw, 0x102, 1)
            struct.pack_into(">I", raw, 0x10c, 0x180)
            struct.pack_into(">HII", raw, 0x18a, 1, 0, 0x1b0)
            struct.pack_into(">II", raw, 0x1b0, 0x510, 0)
            struct.pack_into(">IHH", raw, 0x200, 0x500, 1, 5)
            struct.pack_into(">HHII", raw, 0x300, 3, 1, 0x320, 0x400)
            for i in range(3):
                struct.pack_into(">IHHII", raw, 0x320+i*16, 0, 9+i, 1, 0x390+i*16, 0)
            struct.pack_into(">HHI", raw, 0x400, 1, 2, 0x410)
            struct.pack_into(">4f", raw, 0x410, 0, 0, 1, 2)
        return raw

    def test_source_requires_emission_and_three_direct_components(self):
        from modkit.frontends.gt5.lamp_controls import reverse_emission_slots
        def read(raw):
            return reverse_emission_slots(SimpleNamespace(data=bytes(raw), p_mats_hdr=0x100))

        raw = self._direct_back(target=False)
        self.assertEqual(read(raw), {0: [9, 10, 11]})
        for addr in (0x500, 0x510):
            bad = raw.copy()
            bad[addr] = ord("x")
            self.assertEqual(read(bad), {})
        raw[0x251] = 6
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            read(raw)

    def test_target_requires_back_and_rgb_and_valid_endpoints(self):
        from modkit.targets.gt7.reverse_lights import _direct_rgb
        raw = self._direct_back(target=True)
        self.assertEqual(_direct_rgb(raw), {0: [9, 10, 11]})
        for addr in (0x500, 0x251, 0x328):
            bad = raw.copy()
            bad[addr] = 0
            self.assertEqual(_direct_rgb(bad), {})
        for target in (False, True):
            from modkit.frontends.gt5.lamp_controls import reverse_emission_slots
            bad = self._direct_back(target=target)
            struct.pack_into("<f" if target else ">f", bad, 0x41c, 0.0)
            with self.assertRaisesRegex(ValueError, "endpoints"):
                if target:
                    _direct_rgb(bad)
                else:
                    reverse_emission_slots(SimpleNamespace(data=bad, p_mats_hdr=0x100))

    def test_reverse_boxes_exclude_unpaired_and_forward_surfaces(self):
        from modkit.targets.gt7.reverse_lights import _boxes
        side = np.array([[.3, .5, 1.2], [.4, .5, 1.2], [.3, .6, 1.21]])
        pair = np.vstack((side, side * [-1, 1, 1]))
        self.assertEqual(set(_boxes(pair)), {"reverse_left", "reverse_right"})
        for bad in (side, -pair):
            with self.assertRaises(ValueError):
                _boxes(bad)


class TestMultiDonorLights(unittest.TestCase):
    def test_787b_channel_layout(self):
        raw, _ = _build_mock_p178_mdl4(
            [
                ((0.0, 0.4, 1.8), 10.0, (4.0, 0.5, 0.2), 0),
                ((0.0, 0.5, -1.8), 150.0, (70.0, 60.0, 45.0), 1),
                ((0.0, 0.5, -1.8), 200.0, (170.0, 150.0, 120.0), 2),
            ],
            flare_count=11,
            rear_flare_indices=(9, 10),
            corona_count=2,
        )
        lamps = {
            "front_lamps": [
                {"position": [-0.55, 0.62, -1.95], "point": [-0.55, 0.62, -2.0], "axes": [(1, 0, 0), (0, 1, 0), (0, 0, 1)]},
                {"position": [0.55, 0.62, -1.95], "point": [0.55, 0.62, -2.0], "axes": [(1, 0, 0), (0, 1, 0), (0, 0, 1)]},
            ],
            "tail_flares": [
                {"position": [-0.52, 0.72, 1.92], "point": [-0.52, 0.72, 1.95], "axes": [(1, 0, 0), (0, 1, 0), (0, 0, -1)]},
                {"position": [0.52, 0.72, 1.92], "point": [0.52, 0.72, 1.95], "axes": [(1, 0, 0), (0, 1, 0), (0, 0, -1)]},
            ],
        }
        out, stats = mdl4_lights.patch_mdl4_lights(raw, lamps, hq=False)
        self.assertEqual((stats["spotlights_active"], stats["flares_active"], stats["coronas_active"]), (3, 4, 2))
        self.assertEqual(stats["reverse_active"], 0)
        active = mdl4_lights.read_active_mdl4_lights(out)
        self.assertTrue(active["has_p178"])
        self.assertEqual(len(active["spotlights_active"]), 3)
        by_ch = {sp["ch"]: sp for sp in active["spotlights_active"]}
        self.assertAlmostEqual(by_ch[0]["pos"][2], 1.95, places=2)
        self.assertAlmostEqual(by_ch[1]["pos"][2], -1.95, places=2)
        self.assertAlmostEqual(by_ch[2]["pos"][2], -1.95, places=2)

    def test_m4_channel_layout_and_reverse_box_mode(self):
        # M4 donor uses ch=0 warm-white reverse (R>2.2*B but R<2.2*G), ch=1 red tail, ch=2 low, ch=3 high
        raw, _ = _build_mock_p178_mdl4(
            [
                ((-0.45, 0.72, 2.0), 10.0, (4.459, 3.308, 1.367), 0),
                ((0.45, 0.72, 2.0), 10.0, (4.459, 3.308, 1.367), 0),
                ((-0.65, 0.78, 2.0), 10.0, (4.047, 0.601, 0.189), 1),
                ((0.65, 0.78, 2.0), 10.0, (4.038, 0.490, 0.155), 1),
                ((-0.65, 0.65, -2.0), 150.0, (70.0, 62.0, 52.0), 2),
                ((0.65, 0.65, -2.0), 150.0, (70.0, 62.0, 52.0), 2),
                ((-0.60, 0.65, -2.0), 200.0, (170.0, 150.0, 125.0), 3),
                ((0.60, 0.65, -2.0), 200.0, (170.0, 150.0, 125.0), 3),
            ],
            flare_count=12,
            rear_flare_indices=(8, 9),
            corona_count=2,
        )
        boxes = {
            "head_left": ([-0.62, 0.55, -1.90], [-0.48, 0.67, -1.80]),
            "head_right": ([0.48, 0.55, -1.90], [0.62, 0.67, -1.80]),
            "tail_left": ([-0.60, 0.66, 1.80], [-0.46, 0.76, 1.90]),
            "tail_right": ([0.46, 0.66, 1.80], [0.60, 0.76, 1.90]),
            "reverse_left": ([-0.36, 0.66, 1.82], [-0.26, 0.74, 1.88]),
            "reverse_right": ([0.26, 0.66, 1.82], [0.36, 0.74, 1.88]),
        }
        out, stats = mdl4_lights.patch_mdl4_lights(raw, None, hq=True, boxes=boxes)
        self.assertEqual(stats["spotlights_active"], 8)
        self.assertEqual(stats["reverse_active"], 2)
        self.assertEqual(stats["flares_active"], 4)
        self.assertEqual(stats["coronas_active"], 2)
        active = mdl4_lights.read_active_mdl4_lights(out)
        rev = [s for s in active["spotlights_active"] if s["ch"] == 0]
        tail = [s for s in active["spotlights_active"] if s["ch"] == 1]
        self.assertEqual(len(rev), 2)
        self.assertEqual(len(tail), 2)
        self.assertAlmostEqual(sorted(s["pos"][0] for s in rev)[0], -0.31, places=2)
        self.assertAlmostEqual(sorted(s["pos"][0] for s in rev)[1], 0.31, places=2)
        self.assertAlmostEqual(sorted(s["pos"][0] for s in tail)[0], -0.53, places=2)

        # Disabled mode zeroes everything cleanly
        off_bytes, off_stats = mdl4_lights.patch_mdl4_lights(raw, None, hq=True, boxes={})
        self.assertEqual(off_stats["mode"], "disabled")
        self.assertEqual(mdl4_lights.read_active_mdl4_lights(off_bytes)["spotlights_active"], [])

    def test_reverse_flares_use_native_channel_zero_slots(self):
        raw, meta = _build_mock_p178_mdl4(
            [
                ((-0.45, 0.72, 2.0), 10.0, (4.0, 3.2, 1.4), 0),
                ((0.45, 0.72, 2.0), 10.0, (4.0, 3.2, 1.4), 0),
                ((-0.65, 0.78, 2.0), 10.0, (4.0, 0.6, 0.2), 1),
                ((0.65, 0.78, 2.0), 10.0, (4.0, 0.5, 0.2), 1),
                ((-0.65, 0.65, -2.0), 150.0, (70.0, 62.0, 52.0), 2),
                ((0.65, 0.65, -2.0), 150.0, (70.0, 62.0, 52.0), 2),
            ],
            flare_count=6,
            rear_flare_indices=(4, 5),
            corona_count=0,
        )
        buf = bytearray(raw)
        arr60 = meta["arr60"]
        # slot 0/1: native channel-0 reverse flares at the rear.
        for i in (0, 1):
            b = arr60 + i * 0x60
            struct.pack_into("<3f", buf, b, -0.3 if i == 0 else 0.3, 0.7, 2.0)
            struct.pack_into("<3f", buf, b + 0x30, 0.2, 0.2, 0.2)
            struct.pack_into("<I", buf, b + 0x3C, 0)
        for i in (2, 3):
            b = arr60 + i * 0x60
            struct.pack_into("<3f", buf, b, -0.5 if i == 2 else 0.5, 0.5, -2.0)
            struct.pack_into("<3f", buf, b + 0x30, 80.0, 65.0, 45.0)
            struct.pack_into("<I", buf, b + 0x3C, 0xFFFFFFFF)
        for i in (4, 5):
            b = arr60 + i * 0x60
            struct.pack_into("<3f", buf, b, -0.5 if i == 4 else 0.5, 0.7, 2.0)
            struct.pack_into("<3f", buf, b + 0x30, 8.0, 0.8, 0.2)
            struct.pack_into("<I", buf, b + 0x3C, 0xFFFFFFFF)
        boxes = {
            "head_left": ([-0.62, 0.55, -1.90], [-0.48, 0.67, -1.80]),
            "head_right": ([0.48, 0.55, -1.90], [0.62, 0.67, -1.80]),
            "tail_left": ([-0.60, 0.66, 1.80], [-0.46, 0.76, 1.90]),
            "tail_right": ([0.46, 0.66, 1.80], [0.60, 0.76, 1.90]),
            "reverse_left": ([-0.36, 0.66, 1.82], [-0.26, 0.74, 1.88]),
            "reverse_right": ([0.26, 0.66, 1.82], [0.36, 0.74, 1.88]),
        }
        out, stats = mdl4_lights.patch_mdl4_lights(bytes(buf), None, hq=True, boxes=boxes)
        self.assertEqual(stats["reverse_flares_active"], 2)
        self.assertEqual(stats["flares_active"], 6)
        self.assertEqual(stats["reverse_active"], 2)
        outb = out if isinstance(out, bytearray) else bytearray(out)
        def ch(i):
            return struct.unpack_from("<I", outb, arr60 + i * 0x60 + 0x3C)[0]
        self.assertEqual([ch(0), ch(1)], [0, 0])
        self.assertEqual([ch(2), ch(3)], [0xFFFFFFFF, 0xFFFFFFFF])
        self.assertEqual([ch(4), ch(5)], [0xFFFFFFFF, 0xFFFFFFFF])
        # Front flares must not occupy the reverse channel-0 slots; reverse flares are bright for daylight visibility.
        self.assertGreater(struct.unpack_from("<f", outb, arr60 + 2 * 0x60 + 0x30)[0], 30.0)
        self.assertGreaterEqual(struct.unpack_from("<f", outb, arr60 + 0 * 0x60 + 0x30)[0], 50.0)

    def test_willys_kart_formula_layouts(self):
        # Willys: p68 == 0 (no coronas)
        willys, _ = _build_mock_p178_mdl4(
            [
                ((-0.5, 0.8, -1.5), 100.0, (60.0, 50.0, 40.0), 1),
                ((0.5, 0.8, -1.5), 100.0, (60.0, 50.0, 40.0), 1),
                ((0.0, 0.7, 1.5), 10.0, (4.0, 0.5, 0.2), 0),
            ],
            flare_count=8,
            rear_flare_indices=(6, 7),
            corona_count=0,
        )
        _, ws = mdl4_lights.patch_mdl4_lights(
            willys,
            {"front_lamps": [{"position": [-0.4, 0.7, -1.3], "point": [-0.4, 0.7, -1.35], "axes": [(1, 0, 0), (0, 1, 0), (0, 0, 1)]}]},
            hq=True,
        )
        self.assertEqual((ws["coronas_total"], ws["coronas_active"]), (0, 0))
        self.assertEqual(ws["spotlights_active"], 2)

        # Kart: n60 == 0 (no flares) and 16-byte aligned p80 padding (1*0x4C+4 = 0x50)
        kart_raw, kart_offs = _build_mock_p178_mdl4(
            [((0.0, 0.4, 0.8), 10.0, (4.0, 0.5, 0.2), 0)],
            flare_count=0,
            corona_count=1,
        )
        kart_buf = bytearray(kart_raw)
        struct.pack_into("<Q", kart_buf, kart_offs["p178"] + 0x80, kart_offs["p68"] + 0x50)
        _, ks = mdl4_lights.patch_mdl4_lights(bytes(kart_buf), {}, hq=False)
        self.assertEqual((ks["flares_total"], ks["coronas_total"], ks["spotlights_active"]), (0, 1, 0))

        # Formula: p178 == 0 (no dynamic light block)
        formula, _ = _build_mock_p178_mdl4(None)
        out_f, fs = mdl4_lights.patch_mdl4_lights(formula, {}, hq=True)
        self.assertEqual(fs["mode"], "none")
        self.assertEqual(out_f, formula)
        self.assertFalse(mdl4_lights.read_active_mdl4_lights(out_f)["has_p178"])


class TestMultiDonorCamerasAndBoxes(unittest.TestCase):
    def test_open_bench_reframes_sweep_and_optional_end_boxes(self):
        raw = bytearray(_build_mock_car5(
            (b"BODY_BB", b"SEAT_BB", b"STEERING_BB", b"REAR_END_ALL"),
            [("interior_demo", f"Demo_{i}", (i*.1, .40 + .05*i, i*.08), (0, 0, 0))
             for i in range(3)],
        ))
        for name, lo, hi in (
            (b"BODY_BB", (-1., 0., -2.), (1., 2., 2.)),
            (b"SEAT_BB", (-.4, .72, .0), (.4, 1.25, .5)),
            (b"STEERING_BB", (-.1, 1., -.5), (.1, 1.1, -.3)),
            (b"REAR_END_ALL", (-1., .2, 1.8), (1., 1.7, 2.1)),
        ):
            self.assertTrue(car5_cameras.write_car5_box(raw, name, lo, hi))
        car5_cameras.retarget_car5_boxes_and_cameras(
            raw, bbox_min=(-.7, .0, -1.), bbox_max=(.7, 1.35, 1.4),
            donor_hip=(.3, .62, .4), source_hip=(-.2, .92, .2),
            is_open_top=True, bench_view=((0., 1.05, -.4), 1.45))
        def valid(data):
            return car5_cameras.verify_car5_cameras(data, is_open_top=True, bench_view=True)["ok"]
        self.assertTrue(valid(raw))
        cams = car5_cameras.read_car5_interior_cameras(raw)
        self.assertEqual(len(set(c["pos"][1] for c in cams)), 3)
        self.assertGreater(cams[0]["pos"][0], cams[-1]["pos"][0])
        self.assertAlmostEqual(car5_cameras.read_car5_boxes(raw)["REAR_END_ALL"][1][2], 1.4)
        for offset in (20, 28, 32):
            bad = raw.copy()
            struct.pack_into("<f", bad, cams[1]["offset"]+offset, 0.)
            self.assertFalse(valid(bad))
        car5_cameras.write_car5_box(raw, b"STEERING_BB", (-.1, 1., -.5), (.1, 1., -.3))
        self.assertFalse(valid(raw))

    def test_all_18_boxes_and_lhd_rhd_mirror_and_clamp(self):
        cams = [
            ("interior_driver", "eye", (0.35, 0.90, 0.20), (0.05, 0.12, -0.04)),
            ("interior_demo", "roof_clip", (0.40, 1.45, 0.30), (0.0, 0.20, 0.05)),
            ("interior_replay", "floor_clip", (-0.80, -0.20, -2.50), (-0.10, -0.15, 0.02)),
            ("music_replay", "rear_clip", (0.20, 0.85, 2.80), (0.0, 0.05, -0.02)),
        ]
        raw = _build_mock_car5(car5_cameras.ALL_PART_BOXES, cams)
        buf = bytearray(raw)
        pts = np.array([
            [-0.85, 0.10, -2.05], [0.85, 0.10, -2.05],
            [-0.85, 0.10, 2.05], [0.85, 0.10, 2.05],
            [-0.55, 1.25, -0.50], [0.55, 1.25, -0.50],
            [-0.55, 1.25, 0.50], [0.55, 1.25, 0.50],
        ], dtype=float)
        res = car5_cameras.retarget_car5_boxes_and_cameras(
            buf,
            bbox_min=(-0.90, 0.10, -2.10),
            bbox_max=(0.90, 1.25, 2.10),
            donor_hip=(0.35, 0.45, 0.25),   # RHD donor
            source_hip=(-0.34, 0.50, 0.10), # LHD target
            body_points=pts,
            is_open_top=False,
        )
        self.assertEqual(res["interior_cameras"], 4)
        self.assertTrue(res["mirrored_x"])
        self.assertGreaterEqual(res["clamped_cameras"], 2)
        self.assertEqual(len(res["updated_boxes"]), 10)  # all 10 exterior boxes
        boxes = car5_cameras.read_car5_boxes(buf)
        self.assertEqual(len(boxes), len(car5_cameras.ALL_PART_BOXES))
        self.assertAlmostEqual(boxes["ROOF"][1][1], 1.25, places=3)

        got_cams = {c["name"]: c for c in car5_cameras.read_car5_interior_cameras(buf)}
        # Driver camera mirrored from +0.35 to -0.34, yaw/roll flipped
        self.assertAlmostEqual(got_cams["eye"]["pos"][0], -0.34, places=3)
        self.assertAlmostEqual(got_cams["eye"]["rot"][1], -0.12, places=3)
        self.assertAlmostEqual(got_cams["eye"]["rot"][2], 0.04, places=3)
        # Closed-roof clearance check passes
        chk = car5_cameras.verify_car5_cameras(buf, is_open_top=False)
        self.assertTrue(chk["ok"], chk["issues"])
        self.assertLessEqual(got_cams["roof_clip"]["pos"][1], 1.25 - 0.08 + 1e-4)

    def test_missing_boxes_skipped_and_open_top_allows_headroom(self):
        cams = [("interior_demo", "open_eye", (0.0, 1.15, 0.25), (0.0, 0.0, 0.0))]
        raw = _build_mock_car5((b"BODY_BB", b"ROOF"), cams)
        buf = bytearray(raw)
        res = car5_cameras.retarget_car5_boxes_and_cameras(
            buf,
            bbox_min=(-0.70, 0.25, -1.20),
            bbox_max=(0.70, 1.00, 1.20),
            donor_hip=(0.0, 0.50, 0.20),
            source_hip=(0.0, 0.55, 0.20),
            is_open_top=True,
        )
        self.assertEqual(res["updated_boxes"], ["BODY_BB", "ROOF"])
        self.assertFalse(res["mirrored_x"])
        chk = car5_cameras.verify_car5_cameras(buf, is_open_top=True)
        self.assertTrue(chk["ok"], chk["issues"])
        got = car5_cameras.read_car5_interior_cameras(buf)[0]
        self.assertAlmostEqual(got["pos"][1], 1.20, places=3)


class TestDonorRoutingAndTextures(unittest.TestCase):
    def test_select_donor_routes_all_archetypes_and_fallbacks(self):
        self.assertEqual(donor_profiles.select_donor({"label": "m3_e46_04"}), "street_universal")
        self.assertEqual(donor_profiles.select_donor({"label": "gt3_rsr_19", "phys": {"is_race": True}}), "race_general")
        self.assertEqual(donor_profiles.select_donor({"label": "mx5_roadster_15"}), "open_roadster")
        self.assertEqual(donor_profiles.select_donor({"label": "motor_carriage_886", "phys": {"chassis": {"topology": "single_front"}}}), "open_vintage")
        self.assertEqual(donor_profiles.select_donor({"label": "gran_turismo_kart_125"}), "open_kart")
        self.assertEqual(donor_profiles.select_donor({"label": "formula_gran_turismo_04"}), "open_formula")
        self.assertEqual(donor_profiles.select_donor({"label": "m3_e46_04"}, override="legacy_787b"), "legacy_787b")
        # v1 pack fallback
        self.assertEqual(donor_profiles.select_donor({"label": "m3_e46_04"}, available={"legacy_787b"}), "legacy_787b")
        self.assertEqual(donor_profiles.select_donor({"label": "formula_04"}, available={"legacy_787b"}), "legacy_787b")

    def test_donor_uses_category_and_topology_before_name_hints(self):
        route = donor_profiles.select_donor
        self.assertEqual(route({"label": "unknown", "phys": {"category": "race"}}), "race_general")
        self.assertEqual(route({"phys": {"category": "GT3"}}), "race_general")
        self.assertEqual(route({"label": "gt3_test", "phys": {"is_race": False}}), "street_universal")
        self.assertEqual(route({"label": "roadster_test", "phys": {"open_top": False}}), "street_universal")
        self.assertEqual(route({"label": "test", "phys": {"chassis": {"ride_height_front_mm": 260}}}),
                         "open_vintage")
        with self.assertRaisesRegex(ValueError, "No compatible"):
            route({"phys": {"category": "kart"}}, available={"street_universal"})

    def test_select_body_donor_requires_audited_template(self):
        # The default remains the verified legacy template; explicit audited
        # role-based templates (street_universal/race_general, V16) are allowed
        # while unaudited archetypes must fail closed.
        spec = {"label": "m3_e46_04"}
        self.assertEqual(donor_profiles.select_body_donor(spec), "legacy_787b")
        self.assertEqual(
            donor_profiles.select_body_donor(spec, available={"legacy_787b", "street_universal"}),
            "legacy_787b",
        )
        self.assertEqual(donor_profiles.select_body_donor(spec, override="legacy_787b"), "legacy_787b")
        self.assertEqual(
            donor_profiles.select_body_donor(spec, override="street_universal"), "street_universal"
        )
        self.assertEqual(
            donor_profiles.select_body_donor(spec, override="race_general"), "race_general"
        )
        with self.assertRaises(ValueError):
            donor_profiles.select_body_donor(spec, override="open_vintage")
        with self.assertRaises(ValueError):
            donor_profiles.select_body_donor(spec, available={"street_universal", "open_vintage"})

    def test_append_bc7_img_idx_and_force_srgb_and_surface_audit(self):
        # Construct minimal MDL4+TXS3 with tid=3 -> img_idx=7 (different indices!) and linear BC7 nfmt=0
        buf = bytearray(0x400)
        buf[:4] = b"4LDM"
        txs_off = 0x180
        descs_off = 0x1C0
        imgs_off = 0x300
        name_off = 0x3C0
        struct.pack_into("<Q", buf, 0x108, txs_off)
        struct.pack_into("<QQ", buf, txs_off + 32, descs_off, imgs_off)

        tid, img_idx = 3, 7
        orig_name = b"ct_" + b"0" * 48 + b"\x00"
        buf[name_off:name_off + len(orig_name)] = orig_name
        # Ensure buffer is large enough for desc[3] and img[7]
        buf.extend(bytes(max(0, imgs_off + (img_idx + 1) * 48 - len(buf))))
        d = descs_off + tid * 72
        dw1_linear = 0  # nfmt=0 (linear)
        struct.pack_into("<I", buf, d + 4, dw1_linear)
        struct.pack_into("<Q", buf, d + 64, name_off)
        # Ensure img entry has non-zero start
        struct.pack_into("<QI", buf, imgs_off + img_idx * 48, 0x100, 16)

        descs = [SimpleNamespace(dfmt=0, is_srgb=False, img_idx=i, name="") for i in range(4)]
        descs[tid] = SimpleNamespace(dfmt=txs3.DFMT_BC7, is_srgb=False, img_idx=img_idx, name=orig_name[:-1].decode("ascii"))
        img_entries = [(0, 0)] * 8
        img_entries[img_idx] = (0x100, 16)
        mdl = SimpleNamespace(txs3=SimpleNamespace(descs=descs, img_entries=img_entries))

        im = Image.new("RGBA", (4, 4), (200, 100, 50, 255))
        digest = body_textures._append_bc7(buf, mdl, tid, im, srgb=True, force_srgb=True)
        dw1_after = struct.unpack_from("<I", buf, d + 4)[0]
        self.assertEqual((dw1_after >> 26) & 0xF, 9)  # sRGB nfmt set
        img_start, img_size = struct.unpack_from("<QI", buf, imgs_off + img_idx * 48)
        self.assertGreater(img_size, 0)
        new_name = bytes(buf[name_off:name_off + 51]).decode("ascii")
        self.assertEqual(new_name, "ct_" + digest[:48])

        # Verify surface_audit._texture follows desc.img_idx and confirms sRGB
        descs[tid] = SimpleNamespace(dfmt=txs3.DFMT_BC7, is_srgb=True, img_idx=img_idx, name=new_name)
        img_entries[img_idx] = (img_start, img_size)
        model_view = SimpleNamespace(data=bytes(buf), txs3=SimpleNamespace(descs=descs, img_entries=img_entries))
        surface_audit._texture(model_view, tid, digest, True)

    def test_source_lights_classify_extended(self):
        rear_pos = np.array([[-0.5, 0.7, 1.8], [0.5, 0.7, 1.8]], dtype=float)
        self.assertEqual(
            source_lights.classify_extended("body|BACK_LIGHT", {"lamp_controls": []}, rear_pos),
            "reverse",
        )
        self.assertEqual(
            source_lights.classify_extended("body|rear_lamp", {"lamp_controls": [{"channel": "reverseLight"}]}, rear_pos),
            "reverse",
        )
        self.assertEqual(
            source_lights.classify_extended("body|LEFT_WINKER", {"lamp_controls": []}, rear_pos),
            "blinker",
        )
        self.assertIsNone(
            source_lights.classify_extended("body|bumper", {"lamp_controls": []}, rear_pos),
        )


class TestMultiDonorGt5Subsystems(unittest.TestCase):
    def test_wheel_shadow_distance_header(self):
        from modkit.formats.gt7 import mdl4
        model = object.__new__(mdl4.MDL4Model)
        name = "FIX3_wheel_shadow_rear_left|FIX"
        model.models, model.materials = {name: 0}, []
        model.data = b"\x55\x01\x00\x0a" + bytes(19) + struct.pack("<BHHB", 0x3b, 9, 2, 0x47)
        model.model_vm_ranges = {0: (0, len(model.data))}
        self.assertEqual([c.mesh_idx for c in model.walk_model_vm(name, require_end=True)], [9])
        model.data = model.data[:9]
        with self.assertRaises(ValueError):
            model.walk_model_vm(name, require_end=True)

    def test_0x55_multi_flag_lod_header_walking(self):
        from modkit.formats.gt7 import mdl4
        # Build minimal MDL4 with a GTBE_BODY program containing 0x55 with flag 0x1b (step=17+1+2+3=23)
        # followed by 0x3b draw (mesh 7, cmd 3) and 0x47 end.
        vm = bytearray(b"\x46\x55\x01\x00")
        vm.append(0x1B)
        vm.extend(bytes(22))  # 23 total bytes for flag 0x1b entry
        vm.extend(struct.pack("<BHH", 0x3B, 7, 3))
        vm.append(0x47)
        m = object.__new__(mdl4.MDL4Model)
        m.data = bytes(vm)
        m.models = {"GTBE_BODY": 0}
        m.model_vm_ranges = {0: (0, len(vm))}
        m.materials = []
        calls = m.walk_model_vm("GTBE_BODY", require_end=True)
        self.assertEqual([(c.mesh_idx, c.mat_idx) for c in calls], [(7, 3)])

    def test_stock_states_install_switch_non_legacy_reuse_and_append(self):
        from modkit.targets.gt7 import stock_states
        # Native BRAKE reuse (m4_14 style)
        buf = bytearray(0x600)
        buf[:4] = b"4LDM"
        struct.pack_into("<I", buf, 0x48, 82)
        struct.pack_into("<I", buf, 0x88, 1)
        struct.pack_into("<Q", buf, 0xC8, 0x200)
        struct.pack_into("<Q", buf, 0x188, 0x300)
        struct.pack_into("<Q", buf, 0x1A8, 0x500)
        struct.pack_into("<Q", buf, 0x1B8, 0x280)
        prof_reuse = {"name": "street_universal", "race": {"lights": {"brake_var": 64}}}
        out1, st1 = stock_states.install_switch(
            bytes(buf), False, donor_profile=prof_reuse, released_slot=10, braking_slot=11, marker_var=49,
        )
        self.assertEqual(st1["variable"], 64)
        self.assertTrue(st1["reused_native"])
        self.assertEqual(st1["marker_var"], 49)
        self.assertEqual(struct.unpack_from("<I", out1, 0x48)[0], 82)  # unchanged!

        # Dynamic BRAKE allocation (huracan_gt3_15 style)
        prof_alloc = {"name": "race_general", "race": {"lights": {"brake_var": None}}}
        out2, st2 = stock_states.install_switch(
            bytes(buf), False, donor_profile=prof_alloc, released_slot=20, braking_slot=21,
        )
        self.assertEqual(st2["variable"], 82)
        self.assertFalse(st2["reused_native"])
        self.assertEqual(struct.unpack_from("<I", out2, 0x48)[0], 83)
        self.assertEqual(struct.unpack_from("<I", out2, 0x88)[0], 2)

    def test_retire_body_streams_clears_arena_and_uses_img_idx(self):
        from unittest import mock
        from modkit.targets.gt7 import mdl4_compiler, stock_states

        # Build minimal synthetic non-legacy MDL4 with:
        # - tid=2 -> img_idx=1 (inline, NOT in img_sep)
        # - tid=3 -> img_idx=2 (IN img_sep, unused by visible mesh)
        # - non-zero garbage in 0x188..0x1a8 stream arena
        name3 = b"ct_" + b"3" * 48
        descs = [
            SimpleNamespace(name="", dfmt=0, tile_mode=0, img_idx=0),
            SimpleNamespace(name="", dfmt=0, tile_mode=0, img_idx=0),
            SimpleNamespace(name="ct_" + "2" * 48, dfmt=txs3.DFMT_BC7, tile_mode=13, img_idx=1),
            SimpleNamespace(name=name3.decode("ascii"), dfmt=txs3.DFMT_BC7, tile_mode=13, img_idx=2),
        ]
        fake_mesh = SimpleNamespace(positions=np.array([[0.0, 0.5, 0.0], [1.0, 0.5, 0.0], [0.0, 1.5, 0.0]]))
        fake_mdl = SimpleNamespace(
            mesh_sep={},
            img_sep={2: (0, 1024)},
            _mesh_cnt=1,
            decode_mesh=lambda mi: fake_mesh if mi == 0 else None,
            resolve_mesh_material=lambda mi: (0, 0),
            materials=[SimpleNamespace(tex_ids=[2])],  # tid=2 -> img_idx=1 (NOT in img_sep!)
            txs3=SimpleNamespace(descs=descs),
        )
        prof = {"name": "race_general", "race": {"lights": {"brake_var": None}}}
        buf2 = bytearray(0x800)
        buf2[:4] = b"4LDM"
        cpu2 = 0x700
        struct.pack_into("<I", buf2, 8, cpu2)
        struct.pack_into("<I", buf2, 12, len(buf2) - cpu2)
        struct.pack_into("<I", buf2, 0x48, 82)
        struct.pack_into("<I", buf2, 0x88, 1)
        struct.pack_into("<Q", buf2, 0xC8, 0x200)
        struct.pack_into("<Q", buf2, 0x108, 0x240)
        struct.pack_into("<QQ", buf2, 0x240 + 32, 0x280, 0x380)
        struct.pack_into("<Q", buf2, 0x188, 0x400)
        struct.pack_into("<Q", buf2, 0x1A8, 0x700)
        struct.pack_into("<Q", buf2, 0x1B8, 0x210)
        buf2[0x400:0x700] = b"\xBB" * 0x300
        buf2[0x1C0:0x1C0 + 51] = name3
        struct.pack_into("<Q", buf2, 0x280 + 3 * 72 + 64, 0x1C0)
        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4", return_value=fake_mdl):
            out2, info2 = mdl4_compiler.retire_body_streams(bytes(buf2), "test/race/body", hq=False, donor_profile=prof)
        self.assertEqual(info2["retired_images"], [3])
        self.assertTrue(all(b == 0 for b in out2[0x400 + 256:0x700]))
        out3, st = stock_states.install_switch(
            out2, False, donor_profile=prof, released_slot=20, braking_slot=21,
        )
        self.assertEqual(st["variable"], 82)
        self.assertFalse(st["reused_native"])
        self.assertEqual(struct.unpack_from("<I", out3, 0x48)[0], 83)


class TestMultiDonorAuxProxies(unittest.TestCase):
    def _aux_raw(self):
        # Eight synthetic mesh slots with a shared mesh table / p3 / p4 layout.
        raw = bytearray(0x8000)
        mesh_tbl = 0x100
        fvfs = [SimpleNamespace(stride1=12), SimpleNamespace(stride1=20)]
        specs = {
            0: (0, -1, 1000, 600, 0, (0, 0, 300, 0)),          # smaller static shadow
            1: (0, 5, 9999, 600, 0, (0, 0, 300, 0)),           # bone-driven
            2: (0, -1, 2000, 600, 0, (0x20000, 0, 300, 2)),    # subdivision
            3: (0, -1, 1500, 600, 0, (0, 0, 300, 0)),          # largest static shadow
            4: (1, -1, 1920, 948, 0, (0, 0, 474, 0)),          # stride-20 SS shadow
            5: (0, -1, 852, 576, 0, (0, 0, 288, 0)),           # smaller occlusion
            6: (0, -1, 400, 300, 0, (0, 0, 150, 0)),           # extra occlusion
            7: (0, -1, 6432, 6204, 0, (0, 0, 3102, 0)),        # occlusion main
        }
        for mi, (fvf, bone, vs, size, _, rng) in specs.items():
            base = mesh_tbl + 128 * mi
            p3 = 0x600 + 0x40 * mi
            p4 = 0xA00 + 0x10 * mi
            struct.pack_into("<I", raw, base + 8, fvf)
            struct.pack_into("<QQ", raw, base + 112, p3, p4)
            ni = rng[2]
            struct.pack_into("<6IQQ", raw, p3, 62, 62, ni, 0, vs, size, 0x2000, 0x4000)
            struct.pack_into("<4I", raw, p4, *rng)
        calls = {
            "GTBE_SHADOW_BOX": [SimpleNamespace(mesh_idx=i, bone_slot=specs[i][1]) for i in (0, 1, 2, 3)],
            "GTBE_SS_SHADOW_BOX": [SimpleNamespace(mesh_idx=4, bone_slot=-1)],
            "GTBE_OCCLUSION": [SimpleNamespace(mesh_idx=i, bone_slot=-1) for i in (5, 6)],
            "GTBE_OCCLUSION_MAIN": [SimpleNamespace(mesh_idx=7, bone_slot=-1)],
        }
        mdl = SimpleNamespace(
            models={k: i for i, k in enumerate(calls)},
            _mesh_cnt=8, _mesh_tbl=mesh_tbl, fvfs=fvfs,
            walk_model_vm=lambda name: calls[name],
        )
        return raw, mdl

    def test_discover_aux_proxies_by_program(self):
        from modkit.targets.gt7 import donor_profiles

        raw, mdl = self._aux_raw()
        roles = donor_profiles._discover_aux_proxies(bytes(raw), mdl)
        self.assertEqual(roles["shadow_box"]["slot"], 3)
        self.assertEqual(roles["ss_shadow_box"]["slot"], 4)
        self.assertEqual(roles["occlusion"]["slot"], 5)
        self.assertEqual(roles["occlusion_main"]["slot"], 7)
        for role in roles:
            self.assertEqual(roles[role]["bone"], -1)

    def _fake_model(self, lengths):
        calls = {g: [SimpleNamespace(mesh_idx=i)] for i, g in enumerate((
            "GTBE_SS_SHADOW_BOX", "GTBE_OCCLUSION", "GTBE_OCCLUSION_MAIN", "GTBE_SHADOW_BOX",
        ))}
        meshes = {}
        for i, g in enumerate(calls):
            size = lengths.get(g, (1.2, 0.6, 2.0))
            if size is None:
                continue
            p = np.array([[-size[0] * 0.5, 0.1, -size[2] * 0.5], [size[0] * 0.5, 0.1, -size[2] * 0.5],
                          [0.0, 0.1 + size[1], size[2] * 0.5]], dtype=float)
            meshes[i] = SimpleNamespace(positions=p, indices=np.zeros(360, dtype=np.uint32))
        return SimpleNamespace(
            models={g: i for i, g in enumerate(calls)},
            walk_model_vm=lambda g: calls.get(g, []),
            decode_mesh=lambda mi: meshes.get(mi),
        )

    def test_opaque_caster_welds_and_rejects_degenerates(self):
        from modkit.targets.gt7.static_models import _opaque_caster
        tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        pts, idx = _opaque_caster([tri, tri[::-1], tri*0])
        self.assertEqual((len(pts), len(idx)), (3, 6))
        np.testing.assert_array_equal(pts[idx[:3]], tri)
        for bad in ([], [tri*0], [np.full((3, 3), np.nan)]):
            with self.assertRaises(ValueError):
                _opaque_caster(bad)

    def test_hq_caster_checks_geometry_independently_of_occlusion(self):
        from unittest import mock
        from modkit.targets.gt7 import mdl4_compiler as mc
        model = self._fake_model({k: (.04, .02, .04) for k in (
            "GTBE_SS_SHADOW_BOX", "GTBE_OCCLUSION", "GTBE_OCCLUSION_MAIN")})
        mesh = model.decode_mesh(3)
        args = dict(hq=True, bbox_min=(-.7, 0., -1.2), bbox_max=(.7, 1., 1.2),
                    proxy_box=([-.03, .09, -.03], [.03, .14, .03]),
                    caster_digest=mc._caster_digest(mesh.positions, mesh.indices))
        with mock.patch.object(mc.gt7_mdl4, "parse_mdl4", return_value=model):
            mc.verify_aux_passes(b"", **args)
            mesh.indices[0] = 1
            with self.assertRaisesRegex(ValueError, "changed HQ caster"):
                mc.verify_aux_passes(b"", **args)
            mesh.indices[0] = 0
            model.decode_mesh(1).positions[0, 0] = -.5
            with self.assertRaisesRegex(ValueError, "escapes proxy_box"):
                mc.verify_aux_passes(b"", **args)

    def test_verify_aux_passes_fails_closed(self):
        from unittest import mock
        from modkit.targets.gt7 import mdl4_compiler

        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4",
                               return_value=self._fake_model({})):
            rep = mdl4_compiler.verify_aux_passes(
                b"4LDM", hq=True, bbox_min=(-1, 0, -2), bbox_max=(1, 1.2, 2), label="t",
            )
        self.assertEqual(rep["GTBE_SHADOW_BOX"]["live"], [3])
        self.assertGreater(min(rep["GTBE_OCCLUSION"]["bbox_fraction"]), 0.35)

        # Empty required pass must fail.
        empty = self._fake_model({"GTBE_OCCLUSION": None})
        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4", return_value=empty):
            with self.assertRaises(ValueError):
                mdl4_compiler.verify_aux_passes(b"4LDM", hq=False, label="t")

        # A tiny proxy relative to the car bbox must fail.
        tiny = self._fake_model({"GTBE_OCCLUSION_MAIN": (0.05, 0.001, 0.05)})
        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4", return_value=tiny):
            with self.assertRaises(ValueError):
                mdl4_compiler.verify_aux_passes(
                    b"4LDM", hq=False, bbox_min=(-1, 0, -2), bbox_max=(1, 1.2, 2), label="t",
                )

        # A proxy protruding outside body bbox must fail.
        tall = self._fake_model({"GTBE_OCCLUSION_MAIN": (1.2, 1.35, 2.0)})
        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4", return_value=tall):
            with self.assertRaises(ValueError):
                mdl4_compiler.verify_aux_passes(
                    b"4LDM", hq=True, bbox_min=(-1, 0, -2), bbox_max=(1, 0.88, 2), label="t",
                )

        # An occlusion proxy above cabin_floor must fail.
        high_occ = self._fake_model({"GTBE_OCCLUSION": (1.2, 0.6, 2.0)})
        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4", return_value=high_occ):
            with self.assertRaises(ValueError):
                mdl4_compiler.verify_aux_passes(
                    b"4LDM", hq=True, bbox_min=(-1, 0, -2), bbox_max=(1, 1.2, 2),
                    cabin_floor=0.30, label="t",
                )

    def test_write_aux_slot_in_place_and_append(self):
        from unittest import mock
        from modkit.targets.gt7 import mdl4_auxiliary as mdl4_compiler

        pos_attr = SimpleNamespace(name="position", offset=0, dtype=6, stream=0, count=3)
        col_attr = SimpleNamespace(name="colorSet1", offset=12, dtype=7, stream=0, count=4)
        fmt12 = SimpleNamespace(stride1=12, attrs=[pos_attr])
        fmt20 = SimpleNamespace(stride1=20, attrs=[pos_attr, col_attr])
        pts = np.arange(62 * 3, dtype="<f4").reshape(62, 3)
        idx = np.arange(360, dtype="<u2")

        def make_raw(stride, vs, size, vb, ib, total=0x1000):
            raw = bytearray(total)
            mesh_tbl = 0x100
            fvf_idx = 0 if stride == 12 else 1
            struct.pack_into("<I", raw, mesh_tbl + 8, fvf_idx)
            struct.pack_into("<QQ", raw, mesh_tbl + 112, 0x180, 0x1C0)
            struct.pack_into("<6IQQ", raw, 0x180, 62, 62, 360, 0, vs, size, vb, ib)
            return raw

        mdl = SimpleNamespace(_mesh_tbl=0x100, fvfs=[fmt12, fmt20])
        with mock.patch.object(mdl4_compiler, "_patch_mesh_entry_with_buffers") as patch:
            raw = make_raw(12, 800, 800, 0x800, 0xC00)
            appended = mdl4_compiler._write_aux_slot(raw, mdl, 0, pts, idx)
            self.assertFalse(appended)
            self.assertTrue(np.array_equal(
                np.frombuffer(raw, "<f4", count=3, offset=0x800).reshape(3), pts[0]))
            self.assertEqual(bytes(raw[0xC00:0xC00 + 720]), idx.tobytes())
            args, kw = patch.call_args
            self.assertEqual(kw["existing_vb_ib"], (0x800, 0xC00, 744, 720))

        with mock.patch.object(mdl4_compiler, "_patch_mesh_entry_with_buffers") as patch:
            raw = make_raw(12, 12, 12, 0x400, 0x440, total=0x500)
            appended = mdl4_compiler._write_aux_slot(raw, mdl, 0, pts, idx)
            self.assertTrue(appended)
            args, kw = patch.call_args
            vb, ib, vs, size = kw["existing_vb_ib"]
            self.assertGreaterEqual(vb, 0x500)
            self.assertEqual((vs, size), (744, 720))
            self.assertTrue(np.array_equal(
                np.frombuffer(raw, "<f4", count=3, offset=vb).reshape(3), pts[0]))

        # Stride-20 colorSet1 alpha ramp is written at offset 12+6.
        with mock.patch.object(mdl4_compiler, "_patch_mesh_entry_with_buffers"):
            raw = make_raw(20, 2000, 1000, 0x800, 0x1000, total=0x1800)
            mdl20 = SimpleNamespace(_mesh_tbl=0x100, fvfs=[fmt12, fmt20])
            appended = mdl4_compiler._write_aux_slot(raw, mdl20, 0, pts, idx)
            self.assertFalse(appended)
            self.assertTrue(np.array_equal(
                np.frombuffer(raw, "<f4", count=3, offset=0x800).reshape(3), pts[0]))
            colors = np.ndarray((62, 4), "<f2", raw, 0x800 + 12, (20, 2))
            self.assertTrue(np.all(colors[:, 3] >= 0) and np.all(colors[:, 3] <= 1))
            self.assertAlmostEqual(float(colors[0, 3]), 1.0, places=3)

    def test_verify_aux_passes_with_proxy_box(self):
        from unittest import mock
        from modkit.targets.gt7 import mdl4_compiler

        tiny = self._fake_model({
            "GTBE_SHADOW_BOX": (0.04, 0.02, 0.04),
            "GTBE_OCCLUSION": (0.04, 0.02, 0.04),
            "GTBE_OCCLUSION_MAIN": (0.04, 0.02, 0.04),
            "GTBE_SS_SHADOW_BOX": (0.04, 0.02, 0.04),
        })
        pbox = ([-0.05, 0.05, -0.05], [0.05, 0.15, 0.05])
        with mock.patch.object(mdl4_compiler.gt7_mdl4, "parse_mdl4", return_value=tiny):
            rep = mdl4_compiler.verify_aux_passes(
                b"4LDM", hq=True, bbox_min=(-0.7, 0.0, -1.2), bbox_max=(0.7, 1.3, 1.4),
                proxy_box=pbox, label="carriage",
            )
            self.assertEqual(rep["GTBE_SHADOW_BOX"]["live"], [3])
            with self.assertRaises(ValueError):
                mdl4_compiler.verify_aux_passes(
                    b"4LDM", hq=True, bbox_min=(-0.7, 0.0, -1.2), bbox_max=(0.7, 1.3, 1.4),
                    proxy_box=([-0.01, 0.05, -0.01], [0.01, 0.09, 0.01]), label="carriage",
                )

    def test_high_carriage_cameras_stay_above_seat(self):
        raw = bytearray(_build_mock_car5(
            (b"BODY_BB", b"SEAT_BB", b"HEAD_BB", b"TAIL_BB"),
            [
                ("interior_replay", "L_Replay_01", (-0.3, 0.50, 0.0), (1.0, 0.0, 0.0)),
                ("interior_demo", "L_Demo_01", (0.2, 0.48, -0.1), (0.0, 0.0, 0.0)),
                ("interior_driver", "L_Driver_01", (-0.2, 0.40, -0.2), (0.0, 0.0, 0.0)),
                ("interior_driver", "G_Driver_dolly_out", (0.2, 0.65, 0.5), (0.0, 0.0, 0.0)),
            ],
        ))
        car5_cameras.write_car5_box(raw, b"SEAT_BB", (-0.35, 0.78, -0.05), (0.35, 1.25, 0.45))
        car5_cameras.write_car5_box(raw, b"HEAD_BB", (-0.18, 0.50, -1.10), (0.18, 0.78, -0.94))
        car5_cameras.write_car5_box(raw, b"TAIL_BB", (-0.28, 0.52, 1.20), (0.28, 0.88, 1.44))
        car5_cameras.retarget_car5_boxes_and_cameras(
            raw,
            bbox_min=(-0.70, 0.0, -1.10),
            bbox_max=(0.70, 1.32, 1.42),
            donor_hip=(-0.34, 0.61, 0.37),
            source_hip=(-0.24, 0.93, 0.21),
            is_open_top=True,
        )
        ver = car5_cameras.verify_car5_cameras(raw, is_open_top=True)
        self.assertTrue(ver["ok"], ver["issues"])
        for cam in car5_cameras.read_car5_interior_cameras(raw):
            if cam["group"] != "interior_driver":
                self.assertGreaterEqual(cam["pos"][1], 0.93 + 0.19)
            elif "dolly_out" not in cam["name"]:
                self.assertGreaterEqual(cam["pos"][1], 0.93 + 0.19)

    def test_align_steering_bone_index_preserves_topology(self):
        from unittest import mock
        from modkit.targets.gt7 import cockpit

        bc = 5
        skel_off = 0x200
        p_bones = 0x240
        p_names = p_bones + bc * 0x80
        p128 = p_names + bc * 8
        str_tbl = 0x800
        buf = bytearray(0xA00)
        buf[:4] = b"4LDM"
        struct.pack_into("<I", buf, 8, 0xA00)
        struct.pack_into("<Q", buf, 0xC8, str_tbl)
        struct.pack_into("<Q", buf, 0x120, skel_off)
        struct.pack_into("<Q", buf, 0x128, p128)
        struct.pack_into("<IIIIQQQ", buf, skel_off, 0, 0, bc, bc, p_bones, p_names, p_names)
        names = [b"bone_0", b"wiper_L", b"wiper_L2", b"steering", b"steering_TIP"]
        links = [(-1, 1, -1), (0, 2, 3), (1, -1, -1), (0, 4, -1), (3, -1, -1)]
        s_off = 0
        for i, (nm, (par, fc, ns)) in enumerate(zip(names, links)):
            bo = p_bones + i * 0x80
            struct.pack_into("<Ihhh", buf, bo, 0, par, fc, ns)
            struct.pack_into("<h", buf, bo + 10, i + 10)
            struct.pack_into("<h", buf, bo + 0x6A, i + 10)
            buf[str_tbl + s_off:str_tbl + s_off + len(nm) + 1] = nm + b"\x00"
            struct.pack_into("<II", buf, p_names + i * 8, s_off, i)
            s_off += len(nm) + 1

        def _fake_parse(data, _tex=None):
            bones = []
            by_name = {}
            n_map = {}
            for k in range(bc):
                no, bi = struct.unpack_from("<II", data, p_names + k * 8)
                end = data.find(b"\x00", str_tbl + no)
                n_map[bi] = data[str_tbl + no:end].decode("ascii")
            for i in range(bc):
                bo = p_bones + i * 0x80
                par = struct.unpack_from("<h", data, bo + 4)[0]
                ds = struct.unpack_from("<h", data, bo + 10)[0]
                sb = SimpleNamespace(index=i, name=n_map[i], parent=par, draw_slot=ds)
                bones.append(sb)
                by_name[n_map[i]] = sb
            return SimpleNamespace(bones=bones, bones_by_name=by_name)

        with mock.patch.object(cockpit.compiler.gt7_mdl4, "parse_mdl4", side_effect=_fake_parse):
            info = cockpit._align_steering_bone_index(buf, 1)
        self.assertEqual(info, {"from": 3, "to": 1})
        after = _fake_parse(bytes(buf))
        self.assertEqual([b.name for b in after.bones], ["bone_0", "steering", "wiper_L", "wiper_L2", "steering_TIP"])
        self.assertTrue(all(b.parent < b.index for b in after.bones))
        # steering_TIP's parent must follow steering to index 1, wiper_L2 to index 2.
        self.assertEqual(after.bones_by_name["steering_TIP"].parent, 1)
        self.assertEqual(after.bones_by_name["wiper_L2"].parent, 2)
        self.assertEqual(after.bones_by_name["steering"].draw_slot, 13)


if __name__ == "__main__":
    unittest.main()
