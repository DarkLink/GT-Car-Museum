# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic checks on disabled wheel patches and CAR5 views."""

import struct
import unittest

from modkit.targets.gt7 import admission, gt4_vehicle, mdl4_compiler


class TestPreviewResources(unittest.TestCase):
    def test_retired_wheel(self):
        data = bytearray(0x300)
        struct.pack_into("<4s4xI", data, 0, b"4LDM", len(data))
        struct.pack_into("<I", data, 0x34, 1)
        struct.pack_into("<Q", data, 0xE8, 0x100)
        struct.pack_into("<HH", data, 0x138, 1, 2)
        struct.pack_into("<QQ", data, 0x170, 0x190, 0x200)
        struct.pack_into("<4I", data, 0x210, 0x20000, 0, 0, 1)
        for race in (False, True):
            with self.assertRaisesRegex(ValueError, "Retired wheel"):
                admission.verify_retired_wheel_ranges(data, race=race)
        struct.pack_into("<4I", data, 0x210, 0x20000, 0, 0, 0)
        admission.verify_retired_wheel_ranges(data, race=True)
        with self.assertRaisesRegex(ValueError, "Retired wheel"):
            admission.verify_retired_wheel_ranges(data, race=False)
        data[0x200:0x231] = b"\x01" * 49
        mdl4_compiler._collapse_mesh_ranges(data, 0x100, 0, clear_patches=True)
        self.assertEqual(data[0x200:0x231], bytes(48) + b"\x01")
        admission.verify_retired_wheel_ranges(data, race=False)
        struct.pack_into("<Q", data, 0x178, 0x2F0)
        with self.assertRaisesRegex(ValueError, "Invalid wheel range"):
            admission.verify_retired_wheel_ranges(data, race=False)

    def test_camera_placeholder(self):
        mount = dict(position=[0.0] * 3, rotation=[0.0] * 3, parameter_bits=0x7F800000)
        self.assertEqual(gt4_vehicle._camera_row(mount, 18), (0.0,) * 7)
        with self.assertRaises(ValueError):
            gt4_vehicle._camera_row(mount, 0)
        for key, value in (("position", [1., 0., 0.]), ("parameter_bits", 0x7FC00000)):
            with self.assertRaises(ValueError):
                gt4_vehicle._camera_row({**mount, key: value}, 18)
        mount["parameter_bits"] = 0x3F800000
        self.assertEqual(gt4_vehicle._camera_row(mount, 18)[6], 1.)

    def test_both_camera_tables(self):
        data = bytearray(0x1000)
        struct.pack_into('<4s12xQ', data, 0, b'CAR5', 0x40)
        struct.pack_into('<I4xQ', data, 0x40+0x78, 34, 0x200)
        struct.pack_into('<I4xQ', data, 0x40+0x1A8, 34, 0x800)
        admission.verify_camera_tables(data)
        for start, stride in ((0x200, 32), (0x800, 40)):
            at = start + 33 * stride + 24
            struct.pack_into('<f', data, at, float('inf'))
            with self.assertRaisesRegex(ValueError, 'Non-finite CAR5 camera 33'):
                admission.verify_camera_tables(data)
            struct.pack_into('<f', data, at, 0.0)
