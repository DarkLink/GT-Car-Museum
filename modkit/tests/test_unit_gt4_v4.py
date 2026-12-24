# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for GT4 V4 geometry, wheel diameter, proxy box, shadow plane, and zero anti-roll bars."""

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from modkit.targets.gt7 import mdl4_compiler, performance, stock_import
from modkit.tests.test_unit_admission import _table


class TestGt4V4Fixes(unittest.TestCase):
    def test_make_wheel_clamps_oversized_rim_with_explicit_diameter(self):
        ed = _table("NormalWHEEL", 616, [{0: 1, 8: "dummy"}])
        spec = {"ir_dir": "dummy"}
        axles = [(34.0, 20.0, 50.0, 883.6), (45.0, 30.0, 50.0, 1173.0)]
        with mock.patch.object(stock_import, "wheel_specs", return_value=axles):
            row = stock_import.make_wheel(ed, spec, {})
        # Explicit outer diameter flags & values
        self.assertEqual(struct.unpack_from("<2I", row, 0x34), (1, 1))
        d_f, d_r = struct.unpack_from("<2f", row, 0x3C)
        self.assertAlmostEqual(d_f, 883.6, places=2)
        self.assertAlmostEqual(d_r, 1173.0, places=2)
        # Stored rim is clamped to the native 25 in maximum; the collapsed
        # TIRE_MATERIAL profile keeps the procedural ring thin.
        self.assertEqual(struct.unpack_from("<3f", row, 0x1C), (25.0, 0.0, 50.0))
        self.assertEqual(struct.unpack_from("<3f", row, 0x28), (25.0, 0.0, 50.0))
        self.assertEqual(struct.unpack_from("<4I", row, 0x44), (25, 25, 25, 25))
        # Fitment diameter keeps true source outer diameter
        self.assertAlmostEqual(struct.unpack_from("<f", row, 0x200)[0], 883.6, places=2)
        self.assertAlmostEqual(struct.unpack_from("<f", row, 0x204)[0], 1173.0, places=2)
        # Spec retains source dimensions and audit trail
        self.assertEqual(spec["stock_axles"], axles)
        self.assertEqual(len(spec["wheel_rim_clamps"]), 2)
        self.assertEqual(spec["wheel_rim_clamps"][0]["source_rim_in"], 34.0)
        self.assertEqual(spec["wheel_rim_clamps"][0]["written_rim_in"], 25.0)
        self.assertEqual(spec["wheel_rim_clamps"][0]["procedural_tire"], "collapsed_profile")

    def test_make_wheel_leaves_standard_rims_untouched(self):
        ed = _table("NormalWHEEL", 616, [{0: 1, 8: "dummy"}])
        spec = {"ir_dir": "dummy"}
        axles = [(14.0, 70.0, 165.0, 586.6), (14.0, 70.0, 165.0, 586.6)]
        with mock.patch.object(stock_import, "wheel_specs", return_value=axles):
            row = stock_import.make_wheel(ed, spec, {165.0: 5.5})
        self.assertEqual(struct.unpack_from("<2I", row, 0x34), (0, 0))
        self.assertEqual(struct.unpack_from("<2f", row, 0x3C), (0.0, 0.0))
        self.assertEqual(struct.unpack_from("<3f", row, 0x1C), (14.0, 70.0, 165.0))
        self.assertNotIn("wheel_rim_clamps", spec)

    def test_zero_anti_roll_bar_preserved_for_fixed_suspension(self):
        labels = [f"ref_{i}" for i in range(62)]
        ch_rows = [{0: i, 8: f"ch_{l}_a", 16: l} for i, l in enumerate(labels)] + [
            {0: 99, 8: "ch_target_a", 16: "target"}
        ]
        dt_rows = [{0: i, 8: f"dt_{l}_a", 16: l, 32: 3} for i, l in enumerate(labels)] + [
            {0: 99, 8: "dt_target_a", 16: "target", 32: 3}
        ]
        su_rows = [{0: i, 8: f"su_{l}_a", 16: l, 24: 9000} for i, l in enumerate(labels)] + [
            {0: 99, 8: "su_target_a", 16: "target", 24: 9000}
        ]
        ch = _table("CHASSIS", 464, ch_rows)
        dt = _table("DRIVETRAIN", 152, dt_rows)
        su = _table("SUSPENSION", 1000, su_rows)
        en = _table("ENGINE", 648, [])
        br = _table("BRAKE", 88, [])
        for r in ch.rows:
            ch.set_f64(r, 56, 1000.0)
        for r in su.rows:
            su.set_f64(r, 0x2D8, 1.0)
            su.set_f64(r, 0x2F8, 1.0)
            su.set_f64(r, 0x2E0, 972.0)
            su.set_f64(r, 0x2E8, 972.0)
            su.set_f64(r, 0x300, 341.0)
            su.set_f64(r, 0x308, 341.0)
        rows = {
            l: (ch.rows[i], None, dt.rows[i], None, su.rows[i])
            for i, l in enumerate(labels)
        }
        rows["target"] = (ch.rows[-1], None, dt.rows[-1], None, su.rows[-1])
        features = {l: [0.1] * 4 for l in rows}
        phys = {
            "chassis": {"front_weight_pct": 40.0},
            "suspension": {
                "front_motion_ratio": 0.9,
                "rear_motion_ratio": 0.9,
                "front_spring_kgf_per_mm": [1.5, 1.5, 1.5],
                "rear_spring_kgf_per_mm": [1.5, 1.5, 1.5],
                "front_anti_roll_bar": {"levels": 1, "bands": [{"min_raw": 0, "max_raw": 0, "setting": 1}]},
                "rear_anti_roll_bar": {"levels": 1, "bands": [{"min_raw": 0, "max_raw": 0, "setting": 1}]},
                "damper_adjusters": [{"levels": 1, "bands": [{"setting": 1}]} for _ in range(4)],
            },
        }
        res = performance._calibrate("target", phys, rows, labels, features)
        self.assertEqual(struct.unpack_from("<2d", su.rows[-1], 0x2E0), (972.0, 972.0))
        self.assertEqual(struct.unpack_from("<2d", su.rows[-1], 0x300), (341.0, 341.0))
        self.assertEqual(res["front"]["bar_zero_replaced_by_regression"], [972.0, 972.0])
        self.assertEqual(res["rear"]["bar_zero_replaced_by_regression"], [341.0, 341.0])
        self.assertEqual(phys["gt4_arb_zero_replaced"], {"front": [972.0, 972.0], "rear": [341.0, 341.0]})


if __name__ == "__main__":
    unittest.main()
