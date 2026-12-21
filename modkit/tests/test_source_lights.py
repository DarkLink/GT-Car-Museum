# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
import struct
import unittest

import numpy as np

from modkit.targets.gt7 import source_lights as lamps, surface_routes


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
        raw = bytearray(128)
        raw[100:110] = b'basicTail'+bytes(1)
        struct.pack_into('>IHHII',raw,16,100,3,2,48,0)
        for i,slot in enumerate((26,32)):
            struct.pack_into('>8H',raw,48+16*i,slot,5,i,3,18,19,20,65535)
        self.assertEqual(lamps.source_targets(raw,b'basicTail'),{26,32})
        self.assertEqual(lamps.source_targets(raw,b'basicLight'),set())
        raw[79] = 0
        self.assertFalse(lamps.source_targets(raw,b'basicTail'))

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
