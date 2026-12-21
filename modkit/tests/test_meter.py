# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
import math
import struct
import unittest

from PIL import Image
from modkit.targets.gt7 import batch, analog_meter, meter


class MeterTest(unittest.TestCase):
    def test_native_tables(self):
        tracks = [dict(input=name, step=2., pivot=(5., 6.), frames=3)
                  for name in ('RPM', 'MPH')]
        data, stats = analog_meter._timeline((32, 32), [Image.new('RGBA', (32, 32))]*3, tracks)
        self.assertEqual(stats['inputs'], ['RPM', 'MPH'])
        self.assertEqual(struct.unpack_from('<4sIQ', data), (b'STRB', 2, len(data)))
        tx, table, count = struct.unpack_from('<3Q', data, 56)
        self.assertEqual(count, 3)
        self.assertEqual(data[tx:tx+4], b'3SXT')
        self.assertEqual(struct.unpack_from('<HH', data, tx+28), (3, 3))
        for i in (1, 2):
            layer, = struct.unpack_from('<Q', data, table+72*i)
            keys, n = struct.unpack_from('<QQ', data, layer+32)
            self.assertEqual(n, 3)
            name, = struct.unpack_from('<Q', data, layer+48)
            self.assertEqual(name-keys,112)
            for frame in range(3):
                angle, *rest = struct.unpack_from('<6f', data, keys+36*frame)
                self.assertAlmostEqual(angle, math.radians(2*frame))
                self.assertEqual(rest,[0.,1.,1.,0.,0.])
            broken = bytearray(data)
            struct.pack_into('<Q',broken,layer+48,keys+40*n)
            with self.assertRaisesRegex(ValueError,'key layout'):
                meter.validate_tracks(broken)
            self.assertEqual(struct.unpack_from('<Ii', data, table+72*i+64), (3, -1))

    def test_two_frame_track_has_no_interframe_padding(self):
        tracks = [dict(input=name, step=5., pivot=(8., 9.), frames=2)
                  for name in ('RPM', 'MPH')]
        data, _ = analog_meter._timeline((32,32), [Image.new('RGBA',(32,32))]*3, tracks)
        table, = struct.unpack_from('<Q',data,64)
        layer, = struct.unpack_from('<Q',data,table+72)
        keys, n, name = struct.unpack_from('<3Q',data,layer+32)
        self.assertEqual((n,name-keys),(2,72))
        self.assertAlmostEqual(struct.unpack_from('<f',data,keys+36)[0],math.radians(5))
        self.assertEqual(struct.unpack_from('<I',data,keys+60)[0],0x80808080)

    def test_unknown_layout(self):
        with self.assertRaises(ValueError):
            meter.convert(bytes(208))
        raw = bytearray(208)
        struct.pack_into('<4sII', raw, 0, b'STRB', 0, 208)
        struct.pack_into('<I', raw, 68, 1)
        with self.assertRaisesRegex(ValueError, 'section'):
            meter.convert(raw)
        self.assertEqual(analog_meter._motions(bytes(208)), {})
