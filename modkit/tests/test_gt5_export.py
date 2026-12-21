# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic unit checks split from the old GT5 export suite."""

from __future__ import annotations

import struct
import unittest


class TestGt5ExportUnit(unittest.TestCase):
    def test_spu_lod_counts(self):
        from modkit.frontends.gt5.mdl3 import _spu_vertex_count
        self.assertEqual(_spu_vertex_count(struct.pack('>I', 145), 0, 1), 145)
        data = struct.pack('>HHIHH', 214, 468, 4, 52, 162)
        self.assertEqual(_spu_vertex_count(data, 0, 4), 682)
        with self.assertRaises(ValueError):
            _spu_vertex_count(data, 0, 1)
        with self.assertRaises(ValueError):
            _spu_vertex_count(data[:-1] + bytes([161]), 0, 4)

    def test_fixed_point_wheel_shadow(self):
        import numpy as np
        from modkit.frontends.gt5.mdl3 import Mdl3ModelSet, Mdl3Fvf, Mdl3Attr
        model = object.__new__(Mdl3ModelSet)
        model.data = struct.pack('>9h3H', 0, 0, 0, 16384, 0, 0, 0, -8192, 0, 0, 1, 2)
        fmt = Mdl3Fvf(0, 6, [Mdl3Attr('position', 0, 3, 1)])
        mesh = model._decode_rsx_mesh(0, 'shadow', 0, fmt, 3, 0, 3, 18)
        np.testing.assert_array_equal(mesh.positions, [[0, 0, 0], [.25, 0, 0], [0, -.125, 0]])

    def test_packed_factory_swatches(self):
        from modkit.targets.gt7.dealer_paint import swatch_words
        def item(words):
            raw = struct.pack('>11I', 1, 2, 0, 0, 0, *words, 0, 0)
            return dict(raw_hex=raw.hex(), bgr_int=words[0], var_index=2)
        for words in ((0x07123456, 0, 0, 0), (0x123456, 0, 0, 0x01010203)):
            self.assertEqual(swatch_words(item(words)), words)
        with self.assertRaises(ValueError):
            swatch_words(item((0, 0, 0x02000000, 0)))

    def test_default_variation(self):
        from modkit.frontends.gt5.variation import default_variation, thumbnail
        def item(index, flags):
            return {'var_index': index, 'raw_hex': '00' * 16 + f'{flags:08x}' + '00' * 24}
        self.assertEqual(default_variation([item(1, 0)]), 1)
        index = default_variation([item(2, 3), item(1, 2)])
        self.assertEqual(thumbnail('example', index), 'car/thumbnail_M/example_01')
        for flags in (0, 1):
            with self.assertRaises(ValueError):
                default_variation([item(1, flags), item(2, flags)])


if __name__ == '__main__':
    unittest.main()
