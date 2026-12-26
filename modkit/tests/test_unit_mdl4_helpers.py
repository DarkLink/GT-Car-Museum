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

    def test_sanitize_single_stream_clears_stale_secondary_descriptor(self):
        import struct
        from types import SimpleNamespace
        from modkit.targets.gt7.mdl4_compiler import _sanitize_single_stream_descriptors
        buf = bytearray(0x500)
        fvf_tbl, mesh_tbl = 0x100, 0x200
        struct.pack_into('<Q', buf, 0xF8, fvf_tbl)
        # FVF 0 is single-stream (second-stream count 0); FVF 1 has count 1.
        struct.pack_into('<H', buf, fvf_tbl + 0 * 0x18 + 0x0A, 0)
        struct.pack_into('<H', buf, fvf_tbl + 1 * 0x18 + 0x0A, 1)
        for i, (fvf, p3) in enumerate(((0, 0x300), (1, 0x380))):
            base = mesh_tbl + i * 128
            struct.pack_into('<I', buf, base + 8, fvf)
            struct.pack_into('<QQ', buf, base + 0x70, p3, p3 + 0x40)
            struct.pack_into('<Q', buf, base + 0x68, 0xAAAA)
            struct.pack_into('<Q', buf, p3 + 0x38, 0xBBBB)
        mdl = SimpleNamespace(_mesh_tbl=mesh_tbl, _mesh_cnt=2, fvfs=[object(), object()])
        cleared = _sanitize_single_stream_descriptors(buf, mdl)
        self.assertEqual(cleared, 1)
        self.assertEqual(struct.unpack_from('<Q', buf, 0x300 + 0x38)[0], 0)
        self.assertEqual(struct.unpack_from('<Q', buf, mesh_tbl + 0x68)[0], 0)
        # Multi-stream FVF keeps its descriptor so FWRKR can divide by count=1.
        self.assertEqual(struct.unpack_from('<Q', buf, 0x380 + 0x38)[0], 0xBBBB)
        self.assertEqual(struct.unpack_from('<Q', buf, mesh_tbl + 128 + 0x68)[0], 0xAAAA)


if __name__ == '__main__':
    unittest.main()
