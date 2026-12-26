# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic positive and negative cases for source-driven CAR5 and MDL4 conversion."""
import struct
import unittest

import numpy as np

from modkit.frontends.gt5 import car5_lamps, signal_surfaces
from modkit.targets.gt7 import (
    bench_clearance as bench, donor_profiles, light_projection, mdl4_storage, signal_lights, source_lights,
    stock_states, vehicle_plan,
)
from modkit.tests.test_unit_multi_donor import _build_mock_p178_mdl4


class TestVehiclePlan(unittest.TestCase):
    def choose(self, generation, phys, **kwargs):
        return vehicle_plan.choose(generation, phys, donor_profiles.DONOR_ARCHETYPES, **kwargs)

    def test_separate_info_and_audited_body(self):
        source = {'chassis': {'topology': 'four_wheels'}}
        low = self.choose('gt4', source)
        high = self.choose('gt4', source, high_open=True)
        self.assertEqual(low['info'], 'street_universal')
        self.assertEqual(high['info'], 'open_vintage')
        self.assertEqual(high['body'], low['body'])
        single = self.choose('gt4', {'chassis': {'topology': 'single_front'}})
        self.assertEqual(single, high)

    def test_evidence_wins_over_name_and_donor_order(self):
        p = {'orig_label': 'race_formula', 'chassis': {
            'front_downforce': [0, 0, 0], 'rear_downforce': [.1, .4, .2]}}
        self.assertEqual(self.choose('gt5', p)['body'], 'street_universal')
        p['chassis']['front_downforce'] = [.1, .3, .2]
        self.assertEqual(self.choose('gt5', p)['body'], 'race_general')
        p['is_race'] = False
        self.assertEqual(self.choose('gt5', p)['body'], 'street_universal')
        self.assertEqual(vehicle_plan.choose('gt5', p, ['race_general', 'street_universal']),
                         self.choose('gt5', p))

    def test_centered_seating_and_prebuilt_body(self):
        p = self.choose('gt6', {'is_race': True}, centered=True)
        self.assertTrue(p['prebuilt'])
        self.assertEqual(p['info'], 'open_formula')
        self.assertEqual(p['body'], 'legacy_787b')

    def test_missing_evidence_and_unsupported_templates_fail(self):
        for gen, spec in [('other', {}), ('gt4', {}), ('gt5', {}), ('gt6', {'is_race': 'unknown'}),
                          ('gt5', {'chassis': {'front_downforce': [0, 1, 2], 'rear_downforce': [1]}})]:
            with self.assertRaises(ValueError):
                self.choose(gen, spec)
        with self.assertRaises(ValueError):
            vehicle_plan.choose('gt5', {'is_race': True}, {'street_universal', 'open_vintage'})

    def test_each_tier_checks_its_own_roles(self):
        prof = dict(combined0={'source_mesh': 1}, material_roles=dict(solid_pbr=True, glass=True, lens=True),
                    aux_proxies=dict(occlusion=True, occlusion_main=True, ss_shadow_box=True))
        self.assertEqual(vehicle_plan.required_roles(prof, hq=False), [])
        self.assertEqual(set(vehicle_plan.required_roles(prof, hq=True)), {'cabin', 'cabin_slots', 'shadow_box'})
        prof['material_roles']['lens'] = None
        self.assertEqual(vehicle_plan.required_roles(prof, hq=False), ['lens'])


class TestOpenBench(unittest.TestCase):
    def test_cone_excludes_distant_and_behind_faces(self):
        cam = dict(pos=[0., .18, 0.], rot=[0., 0., 0.])
        self.assertEqual(bench.near_hits(cam, self.wall(-.1)), 45)
        self.assertEqual(bench.near_hits(cam, self.wall(.1)), 0)
        self.assertEqual(bench.near_hits(cam, self.wall(-.3)), 0)
        cam['rot'] = [0., 180., 10.]
        self.assertEqual(bench.near_hits(cam, self.wall(.1)), 45)

    @staticmethod
    def wall(z, width=.2):
        pts = np.array([[-width, 0, z], [width, 0, z], [-width, .36, z], [width, .36, z]])
        return pts[[[0, 1, 2], [2, 1, 3]]]

    def test_pose_and_clearance(self):
        pose = np.zeros(26)
        pose[[2, 9, 12]] = -.5
        result = bench.fit(self.wall(.23), pose)
        self.assertEqual(result['status'], 'measured')
        self.assertGreater(result['shift'], 0)
        pose[15] -= result['shift']
        self.assertAlmostEqual(bench.fit(self.wall(.23), pose)['shift'], 0.)
        self.assertEqual(bench.fit(self.wall(.36), pose)['shift'], 0.)
        self.assertEqual(bench.fit(self.wall(.18, .01), pose)['status'], 'unresolved')
        with self.assertRaises(ValueError):
            bench.fit(self.wall(.01), pose)
        with self.assertRaises(ValueError):
            bench.fit(self.wall(float('nan')), pose)

    @staticmethod
    def mounts():
        buf = bytearray(0xe00)
        struct.pack_into('<Q', buf, 16, 0x40)
        for field, start, stride in ((0x78, 0x300, 32), (0x1a8, 0x800, 40)):
            struct.pack_into('<I4xQ', buf, 0x40+field, 34, start)
            struct.pack_into('<7fI', buf, start+stride*18, 2, -1, 4, 6, 20, 0, 1.7, 3)
        return buf

    def test_active_mount_restored_in_both_copies_only(self):
        buf = self.mounts()
        original = bytes(buf)
        self.assertEqual(bench.write_mounts(buf, {18: (0.,)*7, 19: (0.,)*7}), [18])
        self.assertEqual(buf, original)
        row = (1., 2., 3., 4., 5., 6., 7.)
        self.assertEqual(bench.write_mounts(buf, {18: row}), [])
        for start, stride in bench.mount_tables(buf):
            self.assertEqual(struct.unpack_from('<7fI', buf, start + 18*stride), (*row, 3))

    def test_conflicting_lens_and_invalid_table(self):
        buf = self.mounts()
        struct.pack_into('<f', buf, 0x800+18*40+24, 0)
        with self.assertRaises(ValueError):
            bench.write_mounts(buf, {18: (0.,)*7})
        with self.assertRaises(ValueError):
            bench.verify_mounts(buf)
        with self.assertRaises(ValueError):
            bench.verify_mounts(self.mounts()[:0x900])


class TestSourceSignals(unittest.TestCase):
    def test_separate_surfaces_only(self):
        def classify(path, textures=(), *, back=False, emission=False, tail=False):
            return signal_surfaces.classify('|GTBE_BODY|FIX|GT_LOD|' + path, textures,
                                            has_back=back, has_emission=emission, tail=tail)
        self.assertEqual(classify('Winker|lamp'), 'turn')
        self.assertEqual(classify('RAYTRACES|lens', ['front_winker_normal.dds']), 'turn')
        self.assertIsNone(classify('Winker|lamp', ['rear_brake_winker.dds']))
        self.assertIsNone(classify('Winker|lamp', tail=True))
        self.assertIsNone(classify('cover', ['front_winker_normal.dds']))
        self.assertIsNone(classify('back_light', emission=True))
        self.assertIsNone(classify('back_light', back=True))
        self.assertEqual(classify('back_light', back=True, emission=True), 'reverse')
        self.assertIsNone(signal_surfaces.classify('|GTBE_LIGHT_MASK|GT_LOD|back_light', [],
                                                   has_back=True, has_emission=True, tail=False))

    def test_half_space_pair(self):
        p = np.array([[-1, 0, 1]]*3 + [[1, 0, 1]]*3)
        self.assertTrue(signal_surfaces.paired(p, np.arange(6)))
        for idx in ([0, 1, 2], [0, 3, 4], [0, 2, 5, 3, 1, 4], [0, 1, 6], [1, 2]):
            self.assertFalse(signal_surfaces.paired(p, np.array(idx)))

    @staticmethod
    def car5():
        buf = bytearray(640)
        buf[:4] = b'CAR5'
        struct.pack_into('>I4xI', buf, 8, len(buf), 32)
        struct.pack_into('>4I', buf, 64, 2, 128, 1, 384)
        for i, x in enumerate((1., -1., 0.)):
            for offset in (48, 84):
                struct.pack_into('>3f', buf, 128 + 128*i + offset, x, .5, 2.)
        return buf

    def test_rear_and_center_stop_are_distinct(self):
        groups = car5_lamps.parse(self.car5())
        pair = car5_lamps.outer_pair(groups['tail'])
        self.assertEqual([p['position'][0] for p in pair], [-1., 1.])
        self.assertFalse(car5_lamps.outer_pair(groups['brake']))
        self.assertFalse(car5_lamps.outer_pair([pair[0], pair[0]]))
        self.assertEqual(light_projection._rear(groups, {})[0], pair)
        boxes = {key: (r['point'], r['point']) for key, r in zip(('tail_left', 'tail_right'), pair)}
        self.assertEqual(light_projection._rear(groups, boxes)[1], 'box-verified-tail-unpaired-stop')
        self.assertEqual(light_projection._rear({'tail': [], 'brake': pair}, {}), (pair, 'source-brake'))

    def test_corrupt_lamp_directory(self):
        for off, fmt, value in ((8, '>I', 0), (16, '>I', 1000), (68, '>I', 512), (176, '>f', float('inf'))):
            raw = self.car5()
            struct.pack_into(fmt, raw, off, value)
            with self.assertRaises(ValueError):
                car5_lamps.parse(raw)

    def test_no_synthetic_reverse_even_with_donor_slots(self):
        raw, meta = _build_mock_p178_mdl4([((0., 0., 2.), 10., (1., 1., 1.), 0)])
        stats = {}
        data = light_projection.finalize(raw, stats, hq=True, root=None,
                                         boxes={'reverse_left': ([-1, 0, 2], [-.5, 1, 2])})
        self.assertEqual(stats['mdl4_lights']['reverse_active'], 0)
        bad = bytearray(data)
        bad[struct.unpack_from('<Q', data, meta['p178']+0x30)[0]] ^= 1
        with self.assertRaises(ValueError):
            light_projection.verify(bad, stats, hq=True)

    @staticmethod
    def target():
        buf = bytearray(0x600)
        struct.pack_into('<I', buf, 0x44, 2)
        for ptr, start in ((0x128, 0x200), (0xc8, 0x220), (0x138, 0x280), (0x150, 0x300)):
            struct.pack_into('<Q', buf, ptr, start)
        struct.pack_into('<IHHIHH', buf, 0x200, 0, 1, 1, 16, 1, 2)
        struct.pack_into('7s9x11s', buf, 0x220, b'hazard', b'turnSignal')
        struct.pack_into('<I', buf, 0x58, 12)
        struct.pack_into('<BHBHBHBH', buf, 0x280, 18, 0x8001, 18, 0x8002, 20, 4, 20, 5)
        struct.pack_into('<HH4xQQ', buf, 0x300, 2, 1, 0x340, 0x400)
        for i, name in enumerate((b'leftBlinker', b'rightBlinker')):
            struct.pack_into('16s', buf, 0x450+i*16, name)
            struct.pack_into('<QHH4xQ', buf, 0x340+i*32, 0x450+i*16, 4+i, 1, 0x390+i*16)
            struct.pack_into('<8H', buf, 0x390+i*16, 7, 12*i, 0, 0, 0, 0, 0, 65535)
        struct.pack_into('<HH4xQ', buf, 0x400, 1, 3, 0x410)
        struct.pack_into('<6f', buf, 0x410, 0, 0, .5, 1, 1, 0)
        return buf

    def test_paired_pulse_and_two_independent_vm_variables(self):
        raw = self.target()
        self.assertEqual(signal_lights._blinkers(raw), {7: [4, 5]})
        for address in (0x220, 0x283, 0x289, 0x3a2, 0x450):
            bad = bytearray(raw)
            bad[address] = 0
            self.assertEqual(signal_lights._blinkers(bad), {})
        struct.pack_into('<f', raw, 0x424, 1)
        with self.assertRaises(ValueError):
            signal_lights._blinkers(raw)


class TestSharedStorage(unittest.TestCase):
    def test_holes_and_alignment(self):
        used = [(0x120, 0x141), (0x1a0, 0x200)]
        self.assertEqual(mdl4_storage.vacant(0x100, 0x200, 48, used), 0x148)
        self.assertEqual(mdl4_storage.vacant(0x100, 0x200, 48, used, high=True), 0x170)
        with self.assertRaises(ValueError):
            mdl4_storage.vacant(0x100, 0x200, 96, used)

    def test_brake_table_survives_another_writer(self):
        raw = bytearray(0x1000)
        for field, ptr in ((0x100, 0x300), (0xc8, 0x200), (0x188, 0x600), (0x1a8, 0x900)):
            struct.pack_into('<Q', raw, field, ptr)
        struct.pack_into('<I', raw, 0x48, 8)
        prof = {'name': 'test', 'race': {'lights': {}}}
        out, report = stock_states.install_switch(raw, False, donor_profile=prof, released_slot=2, braking_slot=3)
        table, = struct.unpack_from('<Q', out, 0x1b8)
        at = mdl4_storage.allocate(out, 128)
        self.assertGreaterEqual(at, table+32+len(mdl4_storage.BRAKE_NAMES))
        buf = bytearray(out)
        buf[at:at+128] = b'x'*128
        source_lights._verify_brake_input(buf, report['variable'])
        buf[table:table+24] = bytes(24)
        with self.assertRaises(ValueError):
            source_lights._verify_brake_input(buf, report['variable'])
