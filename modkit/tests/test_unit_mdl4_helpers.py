# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic unit checks for MDL4 helper routines."""

from __future__ import annotations

import unittest

import numpy as np


class TestMdl4Helpers(unittest.TestCase):
    def test_short_draws(self):
        from modkit.targets.gt7.mdl4_compiler import _short_draws
        pos = np.arange(150003, dtype=np.uint32)
        idx = np.concatenate([pos[::-1], pos[:303]])
        parts = list(_short_draws(pos, pos + 1, pos + 2, idx))
        self.assertEqual(len(parts), 3)
        for xyz, normal, uv, faces in parts:
            self.assertLessEqual(len(xyz), 65535)
            self.assertEqual(len(faces) % 3, 0)
            np.testing.assert_array_equal(normal, xyz + 1)
            np.testing.assert_array_equal(uv, xyz + 2)
        np.testing.assert_array_equal(np.concatenate([p[i] for p, _, _, i in parts]), idx)


if __name__ == '__main__':
    unittest.main()
