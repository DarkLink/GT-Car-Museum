# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic GT4 target-import helper tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from modkit.frontends.gt4.vehicle import _rgb_from_word, _variants
from modkit.targets.gt7.gt4_vehicle import wheel_slot_map
from modkit.targets.gt7.stock_import import wheel_specs
from modkit.targets.gt7.vehicle_input import chassis_offsets


class TestGt4TargetVehicle(unittest.TestCase):
    def test_color_words_are_little_endian_rgb(self):
        self.assertEqual(_rgb_from_word(0x013F2E11), "#112E3F")
        self.assertEqual(_rgb_from_word(0x000000D5), "#D50000")

    def test_variation_rows_become_target_swatches(self):
        rows = [
            dict(RowId=10, Label="m0", ModelCode="test0001", VarOrder=2, Name="Red",
                 ColorChip0=0x01000067, ColorChip1=0, ColorChip2=0, ColorChip3=0),
            dict(RowId=10, Label="m0", ModelCode="test0001", VarOrder=1, Name="Blue",
                 ColorChip0=0x013F2E11, ColorChip1=0, ColorChip2=0, ColorChip3=0),
        ]
        record = dict(variants={"american": rows,
                                "japanese": [dict(VarOrder=1, Name="青"),
                                             dict(VarOrder=2, Name="赤")]},
                      variation_links={})
        result = _variants(record)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["default_var_index"], 1)
        first, second = result["items"]
        self.assertEqual((first["var_index"], first["name_en"], first["name_ja"]),
                         (1, "Blue", "青"))
        self.assertEqual(first["rgb_hex"], "#112E3F")
        self.assertEqual(first["color_chip_int"], 0x013F2E11)
        self.assertTrue(first["is_default"])
        self.assertEqual(second["rgb_hex"], "#670000")

    def test_gt4_wheel_sizes_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tire = dict(Label="sz172", flatness=14, diameter=140, width=33)
            phys = dict(gt4_raw=dict(car=dict(GeneralFlags=0, NoChangeWheel=0),
                                     tires={"FRONTTIRE": {"tiresize": tire},
                                            "REARTIRE": {"tiresize": tire}}))
            (root / "physics.json").write_text(json.dumps(phys), encoding="utf-8")
            self.assertEqual(wheel_specs(root),
                             [(14.0, 70.0, 165.0, 586.6), (14.0, 70.0, 165.0, 586.6)])
            bad = json.loads(json.dumps(phys))
            bad["gt4_raw"]["tires"]["REARTIRE"]["tiresize"].update(diameter=160, width=100, flatness=50)
            (root / "physics.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                wheel_specs(root)

    def test_fixed_wheel_short_diameters_and_single_front_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front = dict(Label="sz306", flatness=16, diameter=26, width=10)
            rear = dict(Label="sz307", flatness=16, diameter=41, width=10)
            phys = dict(gt4_raw=dict(
                car=dict(GeneralFlags=5, NoChangeWheel=1),
                tires={"FRONTTIRE": {"tiresize": front},
                       "REARTIRE": {"tiresize": rear}}),
                chassis=dict(wheelbase_mm=1450, tread_front_mm=0, tread_rear_mm=1190,
                             wheel_layout_raw=2, topology="single_front"))
            (root / "physics.json").write_text(json.dumps(phys), encoding="utf-8")
            self.assertEqual(wheel_specs(root),
                             [(26.0, 80.0, 50.0, 740.4), (41.0, 80.0, 50.0, 1121.4)])
            self.assertEqual(chassis_offsets(phys), (-0.725, 0.725, 0.0, 0.595))
            bad = json.loads(json.dumps(phys))
            bad["chassis"].update(topology="four_wheels", wheel_layout_raw=0)
            with self.assertRaisesRegex(ValueError, "track"):
                chassis_offsets(bad)

    def test_wheel_slot_map_for_single_front(self):
        hq_single = wheel_slot_map({0, 2, 3}, race=False)
        race_single = wheel_slot_map({0, 2, 3}, race=True)
        self.assertEqual(sorted(hq_single), [0, 1, 12, 13, 17, 18, 27, 29, 30])
        self.assertEqual(sorted(race_single), [3, 8, 9, 20, 24, 25, 28, 32, 33])
        self.assertEqual(len(wheel_slot_map({0, 1, 2, 3}, race=False)), 12)
        with self.assertRaises(ValueError):
            wheel_slot_map({0, 1}, race=False)
