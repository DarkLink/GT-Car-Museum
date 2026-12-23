# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic multi-variation palette tests for GT6-shaped variation data."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

from modkit.targets.gt7 import dealer_paint


class _Table:
    def __init__(self, row_size: int, rows: list[bytes] | None = None) -> None:
        self.row_size = row_size
        self.rows = [bytearray(row) for row in (rows or [])]
        self._strings: dict[tuple[int, int], str] = {}

    def u32(self, row, off):
        return struct.unpack_from("<I", row, off)[0]

    def max_u32(self, _off=0):
        return max((self.u32(row, 0) for row in self.rows), default=100)

    def set_u32(self, row, off, value):
        struct.pack_into("<I", row, off, value)

    def set_str(self, row, off, value):
        self._strings[(id(row), off)] = value

    def get_str(self, row, off):
        return self._strings.get((id(row), off), "")


class TestGt6Palette(unittest.TestCase):
    def test_swatch_words_preserve_secondary_chips_and_flags(self) -> None:
        item = {
            "color_chip_int": 0x405200, "color_chip1_int": 0,
            "color_chip2_int": 0, "color_chip3_int": 0x14D121D,
        }
        self.assertEqual(dealer_paint.swatch_words(item), (0x405200, 0, 0, 0x14D121D))
        for key, value in (("color_chip_int", 0x02000000), ("color_chip1_int", 0x02000000)):
            bad = dict(item)
            bad[key] = value
            with self.assertRaises(ValueError):
                dealer_paint.swatch_words(bad)

    def test_multi_variation_gt6_palette_registers_all_slots(self) -> None:
        items = [
            {"var_index": 1, "name_en": "", "name_ja": "", "color_chip_int": 0x75300B, "color_chip_hex": "#0B3075", "is_default": True},
            {"var_index": 2, "name_en": "", "name_ja": "", "color_chip_int": 0x373737, "color_chip_hex": "#373737", "is_default": False},
            {"var_index": 3, "name_en": "", "name_ja": "", "color_chip_int": 0xE5D5C3, "color_chip_hex": "#C3D5E5", "is_default": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "variations.json").write_text(
                json.dumps({"count": len(items), "items": items}), encoding="utf-8"
            )
            variations = _Table(0x30, [bytes(0x30)])
            struct.pack_into("<I", variations.rows[0], 0, 100)
            listings = _Table(0x2A8)
            spec = {
                "ir_dir": str(root),
                "car_id": 19002,
                "label": "sample_gt6__gt6",
                "model_code": "96000001",
                "paint_index": 1,
                "dealer_colors": True,
                "lock_palette": False,
            }
            report = dealer_paint.register(variations, listings, spec)

        self.assertEqual(report["source_index"], 1)
        self.assertEqual(report["variation_id"], 101)
        self.assertEqual(report["indices"], [1, 2, 3])
        self.assertEqual(report["inactive_source_indices"], [])
        self.assertEqual([variations.u32(row, 0) for row in variations.rows], [100, 101, 102, 103])
        for index, row in zip((1, 2, 3), variations.rows[1:]):
            self.assertEqual([variations.u32(row, 0x10 + 4 * i) for i in range(4)],
                             [items[index - 1]["color_chip_int"], 0, 0, 0])
            self.assertEqual(variations.get_str(row, 8), "")
        self.assertEqual(len(listings.rows), 1)
        listing = listings.rows[0]
        self.assertEqual(struct.unpack_from("<I", listing, 0)[0], 19002)
        self.assertEqual(listings.get_str(listing, 0x10), "96000001")
        self.assertEqual(struct.unpack_from("<I", listing, 0x18)[0], 1)
        self.assertEqual([struct.unpack_from("<I", listing, 0x1C + 4 * i)[0] for i in range(3)],
                         [101, 102, 103])
        self.assertEqual([listing[0x21C + i] for i in range(3)], [1, 1, 1])

    def test_missing_default_color_is_not_silently_selected(self) -> None:
        items = [
            {"var_index": 1, "name_en": "", "name_ja": "", "color_chip_int": 1, "color_chip_hex": "#010000", "is_default": False},
            {"var_index": 2, "name_en": "", "name_ja": "", "color_chip_int": 2, "color_chip_hex": "#020000", "is_default": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "variations.json").write_text(
                json.dumps({"count": 2, "items": items}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Ambiguous default paint"):
                dealer_paint.register(_Table(0x30, [bytes(0x30)]), _Table(0x2A8), {
                    "ir_dir": str(root), "car_id": 1, "label": "sample__gt6",
                    "model_code": "96000001", "dealer_colors": True, "lock_palette": False,
                })


if __name__ == "__main__":
    unittest.main()
