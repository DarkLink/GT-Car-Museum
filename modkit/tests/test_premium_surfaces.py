# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
import struct
import unittest
from types import SimpleNamespace

import numpy as np

from modkit.targets.gt7 import mdl4_compiler as compiler


class PremiumSurfaces(unittest.TestCase):
    def test_instanced_wheel(self):
        front = '|FIX1|FIX|SPOKE'
        rear = '|FIX3|FIX9|SPOKE'
        a, b = [(np.array([r]), None, None, np.arange(3)) for r in (1, 2)]
        pieces = [(front, a), (front, b), (rear, b)]
        self.assertEqual(compiler._wheel_groups(pieces)[1][0], '|FIX3|FIX|SPOKE')
        self.assertEqual(compiler._wheel_groups(pieces[:2])[1][0], front)
        pieces.append(('|FIX1|FIX8|SPOKE', b))
        self.assertEqual(compiler._wheel_groups(pieces)[1][0], front)

    def test_panes(self):
        for path in ('|GRASS|REAR|', '|BODY|FRONT_GLASS|GLASS|', '|SIDE_GRASS2|'):
            self.assertTrue(compiler._window_surface(path))
        for path in ('|FRONT_GLASS|WAIPER|', '|LIGHT|GLASS|', '|FRONT_GLASS|DECAL|'):
            self.assertFalse(compiler._window_surface(path))

    def test_atlas_edges(self):
        uv = np.array([[0., .5], [.5, 0.], [-.00390625, .5078125]])
        np.testing.assert_equal(compiler._atlas_uv(uv), [[0, 1], [1, 0], [0, 1]])
        uv = np.array([[-.01, .5], [1.01, 0.]])
        np.testing.assert_equal(compiler._atlas_uv(uv), [[0, .5], [1, 0]])
        np.testing.assert_equal(compiler._atlas_uv(np.array([[-.25, 2.25]])), [[.75, .25]])

    def test_sticker_bleed(self):
        uv = np.array([[-1/128, .125], [.5078125, .25]])
        np.testing.assert_equal(compiler._decal_uv(uv), [[0, .25], [1, .5]])
        uv = np.array([[.125, .5], [.25, .75]])
        np.testing.assert_equal(compiler._decal_uv(uv), uv)

    def test_steering_axis(self):
        from modkit.targets.gt7.cockpit import _axis_quaternion
        for axis in ([0., 0., 1.], [.084, .259, .962], [0., .263, .965]):
            x, y, z, w = _axis_quaternion(axis)
            actual = [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
            np.testing.assert_allclose(actual, axis / np.linalg.norm(axis), atol=1e-7)
        with self.assertRaises(ValueError):
            _axis_quaternion([0, 0, 0])

    def test_body_bind_pose_keeps_local_slots(self):
        from unittest.mock import patch
        from modkit.targets.gt7 import cockpit
        raw = bytearray(1536)
        struct.pack_into('<I', raw, 8, len(raw))
        struct.pack_into('<Q', raw, 0x120, 512)
        struct.pack_into('<Q', raw, 512+16, 768)
        row = 768+128
        for k in (10,106):
            struct.pack_into('<h', raw, row+k, 26)
        struct.pack_into('<7f', raw, row+64, 0,0,0,1,1,2,3)
        # Another copy of the old XYZ must not be mistaken for the bone.
        struct.pack_into('<3f', raw, 600, 1,2,3)

        def model(data):
            bone = SimpleNamespace(index=1, parent=0, draw_slot=26, kind=0,
                                   pivot=struct.unpack_from('<3f',data,row+80),
                                   quat=struct.unpack_from('<4f',data,row+64))
            return SimpleNamespace(data=data, bones_by_name={'steering':bone})

        cabin = model(raw)
        steer = cabin.bones_by_name['steering']
        steer.pivot = (.25,.5,-.125)
        steer.quat = (0.,-1.,0.,0.)
        steer.draw_slot = 22
        with self.assertRaises(ValueError):
            cockpit.validate_body_pose(model(raw), cabin)
        with patch.object(compiler.gt7_mdl4, 'parse_mdl4', side_effect=model):
            result, report = cockpit.bind_body_pose(bytes(raw), cabin)
            self.assertEqual(report['steering']['slot'],26)
            self.assertEqual(result[:row+64],raw[:row+64])
            self.assertEqual(result[row+92:],raw[row+92:])
            self.assertEqual(result, cockpit.bind_body_pose(result, cabin)[0])
            for k in (10,106):
                bad = bytearray(raw)
                struct.pack_into('<h',bad,row+k,22)
                with self.assertRaises(ValueError):
                    cockpit.bind_body_pose(bytes(bad), cabin)
        steer.parent = -1
        with self.assertRaises(ValueError):
            cockpit.validate_body_pose(model(result), cabin)

    def test_pose_mismatch_reports_shared_bones(self):
        from modkit.targets.gt7.cockpit import pose_mismatch
        bone = lambda pivot, quat: SimpleNamespace(pivot=pivot, quat=quat)
        cabin = SimpleNamespace(bones_by_name={
            'steering': bone((.25, .5, -.125), (0., -1., 0., 0.)),
            'PELVIS': bone((.2, .17, .07), (0., 0., 0., 1.)),
        })
        body = SimpleNamespace(bones_by_name={
            'steering': bone((.25, .5, -.125), (0., -1., 0., 0.)),
            'PELVIS': bone((.2, .17, .07), (0., 0., 0., 1.)),
        })
        self.assertEqual(pose_mismatch(body, cabin), {})
        body.bones_by_name['steering'] = bone((.15, .46, -.83), (-.08, -.67, .1, .73))
        bad = pose_mismatch(body, cabin)
        self.assertEqual(set(bad), {'steering'})
        self.assertGreater(bad['steering']['pivot_delta_mm'], 500)

    def test_sightline_rejects_hits_behind_either_endpoint(self):
        from modkit.targets.gt7.cockpit_sight import blocked
        eye = np.zeros(3)
        tri = np.array([[[-1,-1,-1], [1,-1,-1], [0,1,-1]]])
        rays = np.array([[0,0,-2], [4,0,-2], [0,0,1], [0,0,-.5], [0,0,-1]])
        self.assertEqual(blocked(eye,rays,tri),1)
        self.assertEqual(blocked(eye,rays,tri[:,::-1]),1)

    def test_mirror_vm_selector_and_translation(self):
        from modkit.targets.gt7.cockpit import _mirror_program
        prog = bytes((14,18))+struct.pack('>3f',.5,.25,-1)+bytes((14,6,68,59,42,9,15,15,0))
        self.assertIsNone(_mirror_program(bytes(1),68))
        slot, offset = _mirror_program(prog,68)
        self.assertEqual(slot,42)
        np.testing.assert_equal(offset,[.5,.25,-1])
        for bad, sel in ((prog,69),(prog[:-1],68),(prog[:2]+struct.pack('>f',float('nan'))+prog[6:],68)):
            with self.assertRaises(ValueError):
                _mirror_program(bad,sel)

    def test_cockpit_program_balances_steering_and_drops_dead_draws(self):
        from modkit.targets.gt7.cockpit import _draw_stream, _live_programs
        def draw(i, n, bone=-1):
            return SimpleNamespace(mesh_idx=i, mat_idx=n, bone_slot=bone)
        group = 'GTBE_INTERIOR'
        draws = [draw(35,5),draw(48,10,22),draw(49,12,22),draw(61,29)]
        prefix = b'\x46\x55'+compiler.gt7_mdl4.COCKPIT_SETUP_PAYLOAD
        result = _draw_stream(draws, group)
        self.assertEqual(result, prefix + bytes.fromhex(
            '3b23000500 351c00 3e1600 3b30000a00 3b31000c00 0f 3b3d001d00 4700'))
        raw = bytearray(1100)
        struct.pack_into('<Q', raw, 0xd8, 256)
        struct.pack_into('<I', raw, 256+24, 160)
        struct.pack_into('<I', raw, 256+40, 4)
        struct.pack_into('<QQQ', raw, 256+64, 512, 768, 896)
        struct.pack_into('<4i', raw, 896, 0,-1,-1,145)
        raw[512:512+len(prefix)] = prefix
        raw[657:672] = bytes.fromhex('46 5c0000 5c0100 5c0200 5c0300 47 00')
        mdl = SimpleNamespace(data=bytes(raw), models={group:0},walk_model_vm=lambda g:draws)
        _live_programs(raw,mdl,{35,48})
        expected = _draw_stream(draws[:2],group)
        self.assertEqual(struct.unpack_from('<i',raw,908)[0],len(expected))
        self.assertEqual(raw[512:512+len(expected)], expected)
        self.assertEqual(raw[512+len(expected):527+len(expected)],mdl.data[657:672])
        self.assertFalse(any(raw[527+len(expected):672]))
        with self.assertRaises(ValueError):
            _live_programs(bytearray(mdl.data),mdl,{35,48,99})

    def test_camera_lens(self):
        import struct
        raw, buf = bytearray(1200), bytearray(1400)
        struct.pack_into('>II', raw, 88, 30, 128)
        struct.pack_into('<I4xQ', buf, 120, 34, 200)
        for i in (26, 27):
            struct.pack_into('>7f', raw, 128+i*32, -.25, -.75, .125, 0, (i-26)*180, 0, 2.)
        struct.pack_into('<f', buf, 200+33*32+24, 1.75)
        compiler._driving_cameras(raw, buf, 0)
        self.assertEqual(struct.unpack_from('<7f', buf, 200+33*32), (-.25,-.75,.125,0,0,0,1.75))
        self.assertEqual(struct.unpack_from('<f', buf, 200+27*32+16)[0], 180)
        with self.assertRaises(ValueError):
            compiler._driving_cameras(raw, buf[:900], 0)

    def test_body_constant(self):
        from modkit.frontends.gt5.factory_paint import _body_rgb
        def encode(rgb):
            return np.array([*rgb,0], dtype='>f4').view('>u2').reshape(4,2)[:,::-1].tobytes()
        op = bytes.fromhex('0e8e0440c9141c9dc8020001c9100001')
        program = op + encode([0., .5, 1.])
        self.assertEqual(_body_rgb(program), [0,188,255])
        self.assertIsNone(_body_rgb(program*2))
        self.assertIsNone(_body_rgb(op + encode([0.,np.nan,1.])))
        self.assertIsNone(_body_rgb(bytes(16) + encode([0.,.5,1.])))

    def test_camera_arrays_preserve_extensions(self):
        import struct
        raw, buf = bytearray(1200), bytearray(3200)
        struct.pack_into('>II', raw, 88, 30, 128)
        struct.pack_into('<I4xQ', buf, 120, 34, 512)
        struct.pack_into('<I4xQ', buf, 0x1a8, 34, 1664)
        for i in (18, 19, 26, 27, 28, 29):
            struct.pack_into('>7f', raw, 128+i*32, .4, -.8, .1, 0, i, 0, 2.)
        for pos in (512+33*32, 1664+33*40):
            struct.pack_into('<f', buf, pos+24, 1.75)
        struct.pack_into('<I', buf, 1664+26*40+36, 123)
        struct.pack_into('<f', buf, 1664+33*40+32, -.35)
        compiler._driving_cameras(raw, buf, 0)
        for i in (18, 19, 26, 27, 28, 29, 33):
            self.assertEqual(buf[512+i*32:540+i*32], buf[1664+i*40:1692+i*40])
        self.assertEqual(struct.unpack_from('<I',buf,1664+26*40+36)[0], 123)
        self.assertAlmostEqual(struct.unpack_from('<f',buf,1664+33*40+32)[0], .35)
        self.assertAlmostEqual(struct.unpack_from('<f',buf,1664+33*40)[0], .4)
        with self.assertRaises(ValueError):
            compiler._driving_cameras(raw, buf[:2000], 0)

    def test_interior_pass(self):
        from modkit.targets.gt7.surface_routes import cabin_surface
        for name in ('|GTBE_INTERIOR_SHARE|FIX', '|BASE|inte|meter6',
                     '|FIX|normal:LOD_INTERORS|DOOR', '|FIX|normal:STEER|'):
            self.assertTrue(cabin_surface(name))
        for name in ('|BODY|INTAKE|', '|LOD_INTERIORS_and_ENGINES|ENGINES|', '|light|GLASS|'):
            self.assertFalse(cabin_surface(name))

    def test_packed_carbon(self):
        from PIL import Image
        from modkit.targets.gt7.surface_routes import base_image
        image = Image.new('RGBA', (2, 2), (96, 32, 11, 128))
        self.assertEqual(base_image(image, 'G').getpixel((0,0)), (32,32,32))
        self.assertEqual(base_image(image, 'RGB').getpixel((0,0)), (96,32,11))
        self.assertEqual(image.getpixel((0,0)), (96,32,11,128))

    def test_window_stencil_grouping(self):
        from modkit.targets.gt7.cockpit import _window_slot
        front = np.array([[-.6,.6,-1.], [.6,.9,-.3]])
        self.assertEqual(_window_slot(front), 96)
        self.assertEqual(_window_slot(front+[0,0,1.5]), 21)
        self.assertEqual(_window_slot(front+[1,0,0]), 21)
        self.assertEqual(_window_slot(front-[1,0,0]), 21)

    def test_car5_steering_box_uses_actual_assembly(self):
        from modkit.targets.gt7.cockpit import bind_steering_box, steering_bounds
        points = np.array([[-.12,.35,-.51],[.14,.56,-.39],[.02,.37,-.68]], dtype='<f4')
        data = bytearray(256)
        data[160:172] = b'STEERING_BB\0'
        struct.pack_into('<QI', data, 16, 160, 8)
        bounds = steering_bounds(points)
        result = bind_steering_box(bytes(data), bounds)
        corners = np.frombuffer(result, '<f4', 24, 28).reshape(-1,3)
        np.testing.assert_array_equal(corners.min(0), points.min(0))
        np.testing.assert_array_equal(corners.max(0), points.max(0))
        self.assertEqual(result[:28]+result[124:], data[:28]+data[124:])
        self.assertEqual(result, bind_steering_box(result, bounds))
        points[0,0] = np.nan
        with self.assertRaises(ValueError):
            steering_bounds(points)

    @staticmethod
    def cockpit_fixture():
        gpu = 16384
        raw = bytearray(gpu+32768)
        struct.pack_into('<II', raw, 8, gpu, len(raw)-gpu)
        struct.pack_into('<QQ', raw, 0x108, 512, 640)
        raw[512:516], raw[640:644] = b'3SXT', b'2SHS'
        for ptr in (24, 560, 664):
            struct.pack_into('<Q', raw, ptr, gpu)
        struct.pack_into('<QQ', raw, 1024+112, 768, 832)
        struct.pack_into('<IIQQ', raw, 768+16, 24576, 12, gpu, gpu+24576)
        slot = 1024+81*128
        struct.pack_into('<I', raw, slot, 0x1000000)
        struct.pack_into('<Q', raw, slot+112, 896)
        struct.pack_into('<IIQQ', raw, 896+16, 36, 6, 12288, 12336)
        fvf = SimpleNamespace(stride1=12, attrs=[SimpleNamespace(stream=0)])
        return raw, SimpleNamespace(data=bytes(raw), _mesh_tbl=1024, _mesh_cnt=1, fvfs=[fvf])

    def test_cpu_occluder_grows_without_discarding_faces(self):
        from modkit.targets.gt7.cockpit import _occlusion_storage
        raw, mdl = self.cockpit_fixture()
        self.assertEqual(_occlusion_storage(raw, mdl, 36, 6), (12288,12336))
        self.assertEqual(raw, mdl.data)
        vb, ib = _occlusion_storage(raw, mdl, 475*12, 741*6)
        self.assertEqual(vb, 16384)
        self.assertGreaterEqual(ib, vb+475*12)
        self.assertEqual(ib%16, 0)
        for ptr in (24,560,664,768+24):
            self.assertEqual(struct.unpack_from('<Q',raw,ptr)[0], 32768)
        self.assertLessEqual(ib+741*6, 32768)
        self.assertEqual(raw[32768:], mdl.data[32768:])

    def test_cpu_occluder_rejects_live_or_aliased_storage(self):
        from modkit.targets.gt7.cockpit import _occlusion_storage
        for offset,value in [(16384,1),(768,1),(512+8,16400),(560,0)]:
            raw, mdl = self.cockpit_fixture()
            struct.pack_into('<Q', raw, offset, value)
            before = bytes(raw)
            with self.assertRaises(ValueError):
                _occlusion_storage(raw, mdl, 5000, 4000)
            self.assertEqual(before,raw)

    def test_inline_draw_replaces_both_stream_and_range_metadata(self):
        from modkit.targets.gt7.cockpit import validate_layout
        raw, mdl = self.cockpit_fixture()
        struct.pack_into('<II', raw, 1024+24, 2, 4)
        fake = np.zeros((3,3))
        compiler._patch_mesh_entry_with_buffers(raw, 1024, 0, mdl.fvfs,
            fake, fake, fake[:,:2], np.arange(3), existing_vb_ib=(16384,16432,36,6))
        mdl.data = bytes(raw)
        validate_layout(mdl, {0})
        for off in (1024+24,1024+28,832+12):
            damaged = bytearray(raw)
            struct.pack_into('<I', damaged, off, 4)
            mdl.data = bytes(damaged)
            with self.assertRaises(ValueError):
                validate_layout(mdl, {0})
