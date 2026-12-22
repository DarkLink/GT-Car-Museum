# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
import struct
from types import SimpleNamespace
import unittest

import numpy as np

from modkit.formats.gt7.mdl4 import MDL4Model
from modkit.frontends.gt5 import lamp_controls
from modkit.targets.gt7 import source_lights as lamps, surface_audit, surface_routes


class TestSourceLights(unittest.TestCase):
    def test_shared_geometry_is_not_necessarily_a_cabin(self):
        path = '|GTBE_INTERIOR_SHARE|FIX|GT_LOD|LOD_L|GT_INTERIOR_SHARE|SHARE_GROUP|'
        self.assertFalse(surface_routes.cabin_surface(path+'Body|door|bodyShape'))
        self.assertFalse(surface_routes.cabin_surface(path+'Light|Light_in|Denkyu'))
        self.assertTrue(surface_routes.cabin_surface(path+'inte|seatShape'))
        self.assertTrue(surface_routes.cabin_surface('|GTBE_BODY|FIX|L_Interior1|Room|'))

    def test_only_optics_and_front_states(self):
        front = np.array([[-1.,.5,-2.],[1.,.5,-2.]])
        shader = {'samplers':{'emissionMapSampler':0}}
        self.assertEqual(lamps.classify('|GT_NIGHT|decal',shader,front),'lit')
        self.assertEqual(lamps.classify('|GT_NIGHT|shell',{},front),'night')
        self.assertEqual(lamps.classify('|GT_DAYTIME|lid',{},front),'day')
        self.assertEqual(lamps.classify('|GT_LOD|light:projectorShape',{},front),'projector')
        self.assertIsNone(lamps.classify('|projector|lampHousing',{},front))
        self.assertIsNone(lamps.classify('|GT_NIGHT|tail',shader,-front))
        self.assertIsNone(lamps.classify('|GT_NIGHT|GT_BRAKE_ON|card',shader,front))
        self.assertIsNone(lamps.classify('|GT_NIGHT|glow',dict(shader,name='CAdd'),front))

    def test_rejects_control_points_even_with_plain_triangle_ranges(self):
        data = bytearray(256)
        struct.pack_into('<Q',data,112,128)
        lamps.check_inline(data,0)
        for at in (32,140):
            with self.subTest(at=at):
                struct.pack_into('<I',data,at,14)
                with self.assertRaises(ValueError):
                    lamps.check_inline(data,0)
                struct.pack_into('<I',data,at,0)
        for hq in (False,True):
            pairs = lamps.schedule(hq)
            self.assertEqual(pairs[2],(26,99))
            self.assertTrue({k for k,_ in pairs[:3]}.isdisjoint({27,28,29}))

    def test_cover_keeps_opaque_trim_and_samples_unflipped_uv(self):
        from PIL import Image
        image = Image.new('RGBA',(2,2))
        image.putalpha(Image.fromarray(np.array([[68,255],[255,255]],np.uint8)))
        uv = np.array([[0,0],[.4,0],[0,.4],[1,1],[.8,1],[1,.8]])
        mask = lamps.cover_faces(image,uv,np.arange(6))
        self.assertEqual(mask.tolist(),[True,False])

    def test_native_bulb_pairs_have_opposite_side_order(self):
        x = np.array([-.6,.6])
        self.assertEqual(lamps.bulb_sides(x,True).tolist(),[1,0])
        self.assertEqual(lamps.bulb_sides(x,False).tolist(),[2,3])

    def test_control_targets_use_shader_slots(self):
        raw = bytearray(2048)
        raw[:4] = b'MDL3'
        struct.pack_into('>I', raw, 0xb8, 256)
        struct.pack_into('>HHII', raw, 256, 3, 2, 288, 512)
        struct.pack_into('>H', raw, 1026, 5)
        struct.pack_into('>I', raw, 1036, 1088)
        raw[1408:1422] = b'emissionColor\0'
        raw[1440:1467] = b'fixedEnvMapReflectionColor\0'
        for j, name in enumerate((b'basicLight', b'basicLight2', b'basicTail')):
            at = 640 + 32*j
            raw[at:at+len(name)] = name
            struct.pack_into('>IHHII', raw, 288 + 16*j, at, (0, 1, 3)[j], 1 if j < 2 else 2,
                             352 + 16*j, 0)
        for j, slot in enumerate((3, 1, 4, 2)):
            curve = int(j == 3)
            struct.pack_into('>8H', raw, 352 + 16*j, slot, 0, j, 0, curve, curve, curve, 65535)
            struct.pack_into('>HII', raw, 1088 + 40*slot + 10, 1, 0, 1312 + 8*slot)
            struct.pack_into('>II', raw, 1312 + 8*slot, 1440 if j == 0 else 1408, 0)
        for k in (0, 1):
            struct.pack_into('>HHI', raw, 512 + 8*k, 1, 3, 544 + k*24)
            struct.pack_into('>6f', raw, 544 + k*24, 0., 0., .5, 0. if k else 1., 1., 2.)
        # A plausible but unrelated pointer outside the directory is ignored.
        struct.pack_into('>IHHII', raw, 800, 704, 3, 1, 352, 0)
        self.assertEqual(lamps.source_targets(raw, b'basicTail'), {2, 4})
        self.assertEqual(lamps.source_targets(raw, b'basicLight'), {3})
        self.assertEqual(lamps.source_targets(raw, b'basicLight2'), {1})
        model = SimpleNamespace(data=raw, p_mats_hdr=1024)
        targets = lamp_controls.read_controls(model)
        self.assertEqual(targets[3][0]['parameter'], 'fixedEnvMapReflectionColor')
        self.assertEqual(targets[1][0]['modes'], [False, True, True, True])
        self.assertTrue(targets[2][0]['brake_only'])
        self.assertFalse(targets[4][0]['brake_only'])
        raw[415] = 0
        with self.assertRaisesRegex(ValueError, 'components'):
            lamp_controls.read_controls(model)

    def test_authored_front_emission_precedes_name_and_side_heuristics(self):
        left = np.array([[-1., .5, -2.], [-.7, .5, -2.]])
        front = np.vstack((left, -left * [1, -1, -1]))
        for channel in ('basicLight', 'basicLight2'):
            binding = dict(channel=channel, parameter='emissionColor',
                           modes=[False, False, channel == 'basicLight2', True])
            shader = dict(lamp_controls=[binding])
            self.assertEqual(lamps.classify('|bulb', shader, left), channel)
            self.assertIsNone(lamps.classify('|plate', shader, -front))
            self.assertIsNone(lamps.classify('|mask', dict(shader, samplers={'alphaMapSampler': 1}), front))
            binding['parameter'] = 'fixedEnvMapReflectionColor'
            self.assertIsNone(lamps.classify('|projector', shader, front))
        self.assertIsNone(lamps.classify('|projector', dict(lamp_controls=[
            dict(channel='flashlight', parameter='emissionColor')]), front))
        self.assertEqual(lamps.classify('|projector', dict(lamp_controls=[]), front), 'projector_lens')
        diffuse = dict(lamp_controls=[], samplers={'diffuseMapSampler': 1})
        self.assertIsNone(lamps.classify('|projector', diffuse, front))
        diffuse['samplers']['emissionMapSampler'] = 2
        self.assertEqual(lamps.classify('|projector', diffuse, front), 'projector')

    def test_night_emitter_cannot_use_high_beam_only(self):
        stats = dict(light_states=dict(draws={'lit': 26}, low_pair=False))
        with self.assertRaisesRegex(ValueError, 'dipped beam'):
            surface_audit.lamps(None, stats, race=True)

    def test_curve_decides_dipped_or_full_beam(self):
        pos = np.array([[-1., .5, -2.]])
        for channel in lamps.BEAMS:
            binding = dict(channel=channel, parameter='emissionColor')
            shader = dict(lamp_controls=[binding])
            self.assertIsNone(lamps.classify('|bulb', shader, pos))
            for modes, expected in (
                ([False, False, True, True], 'basicLight2'),
                ([False, False, False, True], 'basicLight'),
                ([True, True, True, True], None),
                ([False, True, False, False], None),
            ):
                binding['modes'] = modes
                self.assertEqual(lamps.classify('|bulb', shader, pos), expected)

    def test_paired_brake_maps_keep_separate_uvs(self):
        from PIL import Image
        images = [Image.new('RGBA', (4, 2), color) for color in ('red', 'white')]
        pos = np.eye(3)
        uv = np.array([[.1, .1], [.9, .1], [.1, .9]])
        states = {i: (pos, pos, uv, np.arange(3)) for i in (0, 1)}
        image, cards = lamps.paired_tail_sheet(images, states)
        self.assertEqual(image.size, (4, 4))
        for i in (0, 1):
            np.testing.assert_allclose(cards[i][2], (uv + [0, i]) / [1, 2])
            self.assertEqual(image.getpixel((0, 2*i)), images[i].getpixel((0, 0)))
        states[1] = (pos, pos, uv + 1, np.arange(3))
        with self.assertRaisesRegex(ValueError, 'Wrapped'):
            lamps.paired_tail_sheet(images, states)
        states[1] = (pos + 1, pos, uv, np.arange(3))
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            lamps.paired_tail_sheet(images, states)

    def test_native_tail_requires_connected_vm_output_and_marker_curve(self):
        raw = bytearray(1024)
        for field, address in ((0xc8, 512), (0x130, 544), (0x138, 560), (0x150, 576)):
            struct.pack_into('<Q', raw, field, address)
        struct.pack_into('<I', raw, 0x4c, 1)
        struct.pack_into('<I', raw, 0x58, 7)
        raw[512:522] = b'tailLight\0'
        struct.pack_into('<IHH', raw, 544, 0, 1, 5)
        struct.pack_into('<BHBBH', raw, 560, 0x12, 7, 0xc2, 0x14, 5)
        struct.pack_into('<HH4xQQ', raw, 576, 1, 1, 608, 640)
        struct.pack_into('<QHHIQ', raw, 608, 704, 7, 1, 0, 672)
        struct.pack_into('<HH4xQ', raw, 640, 1, 3, 736)
        struct.pack_into('<8H', raw, 672, 3, 0, 0, 0, 0, 0, 0, 65535)
        raw[704:714] = b'basicTail\0'
        struct.pack_into('<6f', raw, 736, 0., 0., .5, .25, 1., 1.)
        lamps._verify_driver(raw, 'basicTail', 3)
        with self.assertRaisesRegex(ValueError, 'driver'):
            lamps._verify_driver(raw, 'basicTail', 4)
        raw[561] = 8
        with self.assertRaisesRegex(ValueError, 'VM output'):
            lamps._verify_driver(raw, 'basicTail', 3)
        raw[561] = 7
        struct.pack_into('<f', raw, 748, 0.)
        with self.assertRaisesRegex(ValueError, 'curve'):
            lamps._verify_driver(raw, 'basicTail', 3)

    def test_trace_both_distance_choices_from_body_entry(self):
        header = struct.pack('<BBH', 0x46, 0x55, 2)
        header += struct.pack('<B4fB', 8, 0, 0, 0, 1, 30)
        header += struct.pack('<B4fHB', 10, 0, 0, 0, 1, 256, 10)
        branch = struct.pack('<BHBHH', 0x56, 1, 2, 2, 7)
        branch += lamps.commands([(7, 1)]) + bytes([0x5d, 7])
        branch += lamps.commands([(9, 2)]) + bytes([0x5d, 0])
        code = header + branch + lamps.commands([(3, 3)]) + bytes([0x47, 0])
        model = SimpleNamespace(data=code, models={'GTBE_BODY': 0}, model_vm_ranges={0: (0, len(code))})
        model.walk_model_vm = MDL4Model.walk_model_vm.__get__(model)
        for lod in (0, 1):
            calls = model.walk_model_vm('GTBE_BODY', {1: 1-lod}, lod_map={1: lod}, require_end=True)
            self.assertEqual([d.mesh_idx for d in calls], [(7, 9)[lod], 3])
        lamps._verify_paths(model, {}, dict(draws=[7, 9], draw=9), None)
        with self.assertRaisesRegex(ValueError, 'distance branch'):
            lamps._verify_paths(model, {}, dict(draw=9), None)
        model.data = code.replace(lamps.commands([(7, 1)]), lamps.commands([(8, 1)]))
        with self.assertRaisesRegex(ValueError, 'tail draw'):
            lamps._verify_paths(model, {}, dict(draws=[7, 9], draw=9), None)
        # A byte search still finds the bulb behind a jump.
        model.data = header + branch + bytes([9, 5]) + code[-7:]
        model.model_vm_ranges[0] = (0, len(model.data))
        with self.assertRaisesRegex(ValueError, 'headlight draw'):
            lamps._verify_paths(model, dict(variable=3, fixed=True, draws={'lit': 3}), {}, None)

    def test_switch_has_no_fallthrough(self):
        for hq in (False,True):
            pairs = lamps.schedule(hq)
            for roles in ({0,1},{0,2},{0,1,2}):
                block = lamps.program(pairs,roles,40)
                self.assertEqual(len(block),len(lamps.commands(pairs)))
                self.assertEqual(lamps.selected(block,{40:0}),[pairs[0][0]])
                for mode in (1,2,3):
                    self.assertEqual(lamps.selected(block,{40:mode}),
                                     [pairs[k][0] for k in sorted(roles-{0})])
        with self.assertRaises(ValueError):
            lamps.selected(bytes([9,10]),{})
        with self.assertRaises(ValueError):
            lamps.selected(bytes([0]),{})

    def test_marker_does_not_cover_braking_or_day(self):
        # Real integration checks the assembled 25-byte program and both draws.
        from modkit.targets.gt7 import stock_states
        raw = bytearray(4096)
        struct.pack_into('<I',raw,0x48,76)
        struct.pack_into('<I',raw,0x88,7)
        for pos,value in [(0xc8,512),(0x1b8,768),(0x188,1536),(0x100,1040),
                          (0xd8,1152),(1152+64,1408)]:
            struct.pack_into('<Q',raw,pos,value)
        struct.pack_into('<I',raw,1152+24,25)
        raw[1408:1433] = lamps.commands([(108,18),(20,19),(109,20),(53,21),(110,22)])
        out,stats = stock_states.install_switch(bytes(raw),False,marker_var=40)
        lamps._verify_brake_input(out, 76)
        with self.assertRaisesRegex(ValueError, 'brake switch'):
            lamps._verify_brake_input(out, 75)
        block = out[stats['offset']:stats['offset']+25]
        for mode in range(4):
            self.assertEqual(lamps.selected(block,{40:mode,76:0}),[108] if mode else [])
            self.assertEqual(lamps.selected(block,{40:mode,76:1}),[20])

    def test_corners_are_reordered_by_axis(self):
        names = (b'HEAD_BB',b'L_HEADLIGHT',b'R_HEADLIGHT',b'TAIL_BB',b'L_TAILLIGHT',b'R_TAILLIGHT')
        source = bytearray(2048)
        target = bytearray(2048)
        for k,name in enumerate(names):
            at = 1280+40*k
            source[at:at+len(name)] = target[at:at+len(name)] = name
            base = 128+128*k
            struct.pack_into('>II',source,base,at,8)
            struct.pack_into('<QI',target,base,at,8)
            pts = np.array([[x,y,z] for x in (1,2) for y in (3,5) for z in (4,7)],'>f4')
            source[base+8:base+104] = pts.tobytes()
        result = lamps.bind_source_boxes(bytes(target),bytes(source))
        self.assertEqual(struct.unpack_from('<3f',result,140),(1,3,7))
        self.assertEqual(struct.unpack_from('<3f',result,140+36),(2,5,7))
        source[136:148] = source[148:160]
        with self.assertRaises(ValueError):
            lamps.bind_source_boxes(bytes(target),bytes(source))
