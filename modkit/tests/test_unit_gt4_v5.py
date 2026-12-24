# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for GT4 V5 wheel slot deduplication, A-pillar multipass filter, tire_shape=0, and single-front stabilization."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from modkit.frontends.gt4.assembly import Assembly
from modkit.frontends.gt4.pose import Draw
from modkit.targets.gt7 import compile_gt7, gt4_vehicle, performance, stock_import
from modkit.tests.test_unit_admission import _table


def _make_mock_assembly(tmp: Path, packets, *, role: str = "body"):
    asm = object.__new__(Assembly)
    asm.root = tmp
    asm.tier = "menu"
    asm.programs = {"body": {"role": role}}
    asm.counts = {}
    asm.deferred = []
    from collections import Counter
    asm.counts = Counter()
    from modkit.frontends.gt4.geometry import ShapeScene
    asm.scene = ShapeScene()
    return asm


class TestGt4V5Fixes(unittest.TestCase):
    def test_wheel_slot_map_omits_chrome_slots(self):
        hq_4 = set(gt4_vehicle.wheel_slot_map({0, 1, 2, 3}, race=False))
        race_4 = set(gt4_vehicle.wheel_slot_map({0, 1, 2, 3}, race=True))
        hq_3 = set(gt4_vehicle.wheel_slot_map({0, 2, 3}, race=False))
        race_3 = set(gt4_vehicle.wheel_slot_map({0, 2, 3}, race=True))
        self.assertTrue(hq_4.isdisjoint({0, 6, 12, 17}))
        self.assertTrue(hq_3.isdisjoint({0, 6, 12, 17}))
        self.assertTrue(race_4.isdisjoint({9, 17, 25, 33}))
        self.assertTrue(race_3.isdisjoint({9, 17, 25, 33}))
        self.assertEqual(len(hq_4), 8)
        self.assertEqual(len(hq_3), 6)
        self.assertEqual(len(race_4), 8)
        self.assertEqual(len(race_3), 6)

    def test_assembly_filters_unclipped_black_alpha_and_duplicate_multipass(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            texdir = tmp / "textures/menu/body/color0_set0"
            texdir.mkdir(parents=True)
            # Tex 0: opaque dark glass
            Image.new("RGBA", (8, 8), (20, 30, 30, 240)).save(texdir / "0.png")
            # Tex 1: pure-black alpha cutout mask (>=40% alpha==0, rgb<=8)
            mask = np.zeros((8, 8, 4), dtype=np.uint8)
            mask[:2, :, 3] = 255
            Image.fromarray(mask, "RGBA").save(texdir / "1.png")
            # Tex 2: semi-transparent overlay glass
            Image.new("RGBA", (8, 8), (40, 50, 50, 120)).save(texdir / "2.png")

            pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
            nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
            # Non-unit UV so is_card() returns False (simulating unclipped mesh).
            uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
            idx = np.array([0, 1, 2], dtype=np.uint32)
            streams = {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv}
            mat = np.eye(4)
            packets = [
                (Draw(8, 10, mat, "local", 0, True, (6, 0)), 0, 5, 1, streams, idx),
                (Draw(24, 20, mat, "local", 0, False, (6, 0)), 0, 5, 0, streams, idx),
                (Draw(26, 30, mat, "local", 0, False, (6, 0)), 0, -1, 2, streams, idx),
            ]
            asm = _make_mock_assembly(tmp, packets)
            asm.emit("body", packets)
            self.assertEqual(asm.counts["packets"], 1)
            self.assertEqual(asm.counts["unclipped_black_alpha_masks"], 1)
            self.assertEqual(asm.counts["duplicate_multipass_packets"], 1)
            reasons = {d["shape"]: d["reason"] for d in asm.deferred}
            self.assertEqual(reasons, {8: "unclipped_black_alpha_mask", 26: "duplicate_multipass"})

    def test_make_wheel_sets_tire_shape_zero_only_for_gt4(self):
        ed = _table("NormalWHEEL", 616, [{0: 1, 8: "dummy"}])
        axles = [(14.0, 70.0, 165.0, 586.6), (14.0, 70.0, 165.0, 586.6)]
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            (tmp / "physics.json").write_text(json.dumps({"gt4_raw": {}}), encoding="utf-8")
            spec_gt4 = {"ir_dir": str(tmp)}
            with mock.patch.object(stock_import, "wheel_specs", return_value=axles):
                row_gt4 = stock_import.make_wheel(ed, spec_gt4, {165.0: 5.5})
            self.assertEqual(struct.unpack_from("<2I", row_gt4, 0x68), (0, 0))
            self.assertEqual(spec_gt4["tire_shape_ids"], [0, 0])

            (tmp / "physics.json").write_text(json.dumps({"gt6_raw": {}}), encoding="utf-8")
            spec_gt6 = {"ir_dir": str(tmp)}
            with mock.patch.object(stock_import, "wheel_specs", return_value=axles):
                row_gt6 = stock_import.make_wheel(ed, spec_gt6, {165.0: 5.5})
            self.assertEqual(struct.unpack_from("<2I", row_gt6, 0x68), (24, 24))
            self.assertEqual(spec_gt6["tire_shape_ids"], [24, 24])

    def test_effective_tread_front_and_single_front_calibration(self):
        ch_single = {
            "topology": "single_front", "length_mm": 2700, "height_mm": 1450,
            "wheelbase_mm": 1450, "mass_kg": 265, "tread_front_mm": 0,
            "tread_rear_mm": 1190, "width_mm": 1400, "front_weight_pct": 40.0,
        }
        self.assertEqual(stock_import.effective_tread_front_mm(ch_single), 120.0)
        ch_ed = _table("CHASSIS", 464, [{0: 1, 8: "ch_x_a"}])
        compile_gt7.write_chassis_dimensions(ch_ed, ch_ed.rows[0], ch_single)
        self.assertEqual(ch_ed.f64(ch_ed.rows[0], 0x0E0), 120.0)
        self.assertEqual(ch_ed.f64(ch_ed.rows[0], 0x0E8), 1190.0)
        # Four-wheel car stays unmodified
        ch_4 = dict(ch_single, topology="four_wheels", tread_front_mm=1160)
        self.assertEqual(stock_import.effective_tread_front_mm(ch_4), 1160.0)

        # Single-front lightweight carriage unsprung cap (15%) and bumpstop alignment
        labels = [f"ref_{i}" for i in range(62)]
        ch_rows = [{0: i, 8: f"ch_{l}_a", 16: l} for i, l in enumerate(labels)] + [
            {0: 99, 8: "ch_sf_a", 16: "single_front"}
        ]
        dt_rows = [{0: i, 8: f"dt_{l}_a", 16: l, 32: 3} for i, l in enumerate(labels)] + [
            {0: 99, 8: "dt_sf_a", 16: "single_front", 32: 3}
        ]
        su_rows = [{0: i, 8: f"su_{l}_a", 16: l, 24: 9000} for i, l in enumerate(labels)] + [
            {0: 99, 8: "su_sf_a", 16: "single_front", 24: 9000}
        ]
        ch = _table("CHASSIS", 464, ch_rows)
        dt = _table("DRIVETRAIN", 152, dt_rows)
        su = _table("SUSPENSION", 1000, su_rows)
        for r in ch.rows[:-1]:
            ch.set_f64(r, 56, 1000.0)
        ch.set_f64(ch.rows[-1], 56, 265.0)
        for r in su.rows:
            su.set_f64(r, 0xA8, 370.0)
            su.set_f64(r, 0xE0, 73.0)
            su.set_f64(r, 0xF0, 120.0)
            su.set_f64(r, 0x2C8, 35.0)
            su.set_f64(r, 0x2D0, 35.0)
            su.set_f64(r, 0x2D8, 1.0)
            su.set_f64(r, 0x2F8, 1.0)
            su.set_f64(r, 0x2E0, 0.0)
            su.set_f64(r, 0x2E8, 0.0)
            su.set_f64(r, 0x300, 0.0)
            su.set_f64(r, 0x308, 0.0)
        rows = {l: (ch.rows[i], None, dt.rows[i], None, su.rows[i]) for i, l in enumerate(labels)}
        rows["single_front"] = (ch.rows[-1], None, dt.rows[-1], None, su.rows[-1])
        features = {l: [0.1] * 4 for l in rows}
        phys = {
            "chassis": {"topology": "single_front", "front_weight_pct": 40.0},
            "suspension": {
                "front_motion_ratio": 0.9, "rear_motion_ratio": 0.9,
                "front_spring_kgf_per_mm": [1.5, 1.5, 1.5],
                "rear_spring_kgf_per_mm": [1.5, 1.5, 1.5],
                "front_anti_roll_bar": {"levels": 1, "bands": [{"min_raw": 0, "max_raw": 0, "setting": 1}]},
                "rear_anti_roll_bar": {"levels": 1, "bands": [{"min_raw": 0, "max_raw": 0, "setting": 1}]},
                "damper_adjusters": [{"levels": 1, "bands": [{"setting": 1}]} for _ in range(4)],
            },
        }
        res = performance._calibrate("single_front", phys, rows, labels, features)
        self.assertAlmostEqual(su.f64(su.rows[-1], 0x2C8), round(265.0 * 0.40 / 2 * 0.15, 3), places=3)
        self.assertAlmostEqual(su.f64(su.rows[-1], 0x2D0), round(265.0 * 0.60 / 2 * 0.15, 3), places=3)
        self.assertEqual(su.f64(su.rows[-1], 0xE0), 80.0)
        self.assertEqual(su.f64(su.rows[-1], 0xF0), 112.0)
        self.assertIn("bumpstop_adjusted", res["front"])


if __name__ == "__main__":
    unittest.main()
