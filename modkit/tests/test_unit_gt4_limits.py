# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic GT4 limit conversion and cross-generation isolation."""
import unittest

from modkit.targets.gt7.stock_import import suspension_row
from modkit.tests.test_unit_admission import _table


class TestLimits(unittest.TestCase):
    def setUp(self):
        self.ed = _table("SUSPENSION", 1000, [
            {0: i, 8: "su_sample_a", 16: "sample", 24: 9000} for i in range(22)
        ] + [{0: 25, 8: "su_import_a", 16: "sample__gt6", 24: 9000},
             {0: 26, 8: "su_other_a", 16: "sample", 24: 9004}])
        for i, r in enumerate(self.ed.rows[:22]):
            self.ed.set_f64(r, 256, 14 + i)
            self.ed.set_f64(r, 264, 48 - i)
        self.raw = dict(limrF=0, limrR=0, ActiveSuspensionType=0)
        self.phys = dict(suspension={}, gt4_raw=dict(parts=dict(SUSPENSION=self.raw)))

    def values(self, phys):
        r = suspension_row(self.ed, phys)
        return [self.ed.f64(r, off) for off in (256, 264)]

    def test_passive_zero_pair(self):
        self.assertEqual(self.values(self.phys), [24.5, 37.5])
        self.assertEqual(self.phys["gt4_limr"]["source"], [0, 0])
        self.assertEqual(self.phys["gt4_limr"]["policy"], "experimental_native_median")
        self.assertEqual(self.raw["limrF"], 0)
        self.assertEqual(self.phys["gt4_limr"]["samples"], 22)

    def test_positive_and_other_generations(self):
        self.assertEqual(self.values(dict(suspension={}, gt6_raw=self.raw)), [0, 0])
        self.raw.update(limrF=9, limrR=37)
        self.assertEqual(self.values(self.phys), [9, 37])

    def test_unknown_source_forms(self):
        for key, val in (("limrF", 1), ("limrR", None), ("limrF", -1),
                         ("limrF", 256), ("ActiveSuspensionType", 1)):
            raw = dict(self.raw, **{key: val})
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "limr"):
                self.values(dict(suspension={}, gt4_raw=dict(parts=dict(SUSPENSION=raw))))
        self.phys["suspension"]["damper_adjusters"] = [{"levels": 10}]
        with self.assertRaisesRegex(ValueError, "limr"):
            self.values(self.phys)

    def test_invalid_factory_evidence(self):
        for value in (0, float("nan"), float("inf")):
            self.ed.set_f64(self.ed.rows[0], 256, value)
            with self.assertRaisesRegex(ValueError, "bounds"):
                self.values(self.phys)
