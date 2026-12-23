# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic GT4 target-import helper tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from modkit.frontends.gt4.vehicle import _rgb_from_word, _variants
from modkit.targets.gt7.stock_import import wheel_specs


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
