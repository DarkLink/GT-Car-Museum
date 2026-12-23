# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Synthetic assembly tests. The interactive vehicle gates stay independent."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from modkit.frontends.gt4.assembly import paired_centres, wheel_layout
from modkit.frontends.gt4.geometry import ShapeScene
from modkit.frontends.gt4.pose import (
    axle_dimensions, scale, static_path, tire_profile, transform, translation,
)
from modkit.targets.gt7 import mdl4_compiler
from modkit.targets.gt7.static_models import StaticAtlas


def program(*steps):
    commands = [dict(offset=i, opcode=op, operands=args, successors=[i + 1])
                for i, (op, *args) in enumerate(steps)]
    return dict(commands=0, program=commands)


def physics():
    return dict(chassis=dict(topology="single_front", tread_front_mm=0, tread_rear_mm=1200, wheelbase_mm=1700),
                gt4_raw=dict(parts={"SUSPENSION": dict(rideheightDFF=220, rideheightMDFR=220)},
                             car={"NoChangeWheel": 1},
                             tires={k: dict(tiresize=dict(width=22, diameter=130, flatness=12))
                                    for k in ("FRONTTIRE", "REARTIRE")}))


class TestGt4Assembly(unittest.TestCase):
    def test_split_pair_local_frames(self):
        from modkit.frontends.gt4.assembly import local_rims

        mounts = [dict(corner=i, callback=0, shared_rim=True, tire_width=.2,
                       position=[2 * i - 1, 0, 0]) for i in range(2)]
        pos = np.array([[x, y, z] for x in (-1., 1.) for y, z in ((0, 0), (0, 1), (1, 0))])
        geom = pos, pos.copy(), pos[:, 1:], np.arange(6)
        left, right = dict(local_rims(mounts, 0, geom)).values()
        np.testing.assert_allclose(left[0], right[0])
        np.testing.assert_allclose(left[0][:, 0], .1)
        np.testing.assert_array_equal(left[3], right[3][::-1])
        pos[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "crosses"):
            list(local_rims(mounts, 0, geom))
        with self.assertRaisesRegex(ValueError, "callback"):
            list(local_rims(mounts, 1, geom))

    def test_provisional_samples(self):
        from modkit.frontends.gt4.running_gear import samples
        engine = dict(torquevol=100)
        raw = [[1, 100], [2, 150]]
        gear = dict(gearflag_raw=0, ratios=[1.5])
        axles = [dict(rim_radius=.127, radius=.227)] * 2
        tires = {k: dict(tiresize=dict(flatness=20, width=20)) for k in ("FRONTTIRE", "REARTIRE")}
        phys = dict(chassis={}, gear=gear, engine=dict(torque_points_raw=raw),
                    gt4_raw=dict(tires=tires, parts=dict(ENGINE=engine)))
        self.assertEqual(samples(phys, axles)[2][-1], dict(rpm=200, torque_kgfm=1.5))
        for field, key, value in [(gear, "gearflag_raw", 2), (engine, "torquevol", 50)]:
            original = field[key]
            field[key] = value
            with self.assertRaises(ValueError):
                samples(phys, axles)
            field[key] = original
        raw.reverse()
        with self.assertRaises(ValueError):
            samples(phys, axles)
        raw.reverse()
        axles[0]["radius"] = .3
        with self.assertRaisesRegex(ValueError, "profile"):
            samples(phys, axles)

    def test_stack_column_major_and_callbacks(self):
        source = program((12,), (16, *translation(3, 0, 1).T.ravel()), (6, 11, 2), (89, 36),
                         (17, 1, 2, 3), (18, 2, 3, 4), (43, 2), (4, 5), (13,),
                         (80, 3), (4, 6), (0,))
        info = {}
        calls, wheels = static_path(source, np.eye(4), info, hubs=[translation(-3, 0, 0)])
        self.assertEqual([(c.shape, c.texture, c.slot) for c in calls], [(5, "local", 2), (6, "external", 3)])
        np.testing.assert_allclose(wheels[0], translation(0, 0, 1))
        np.testing.assert_allclose(calls[0].matrix, translation(1, 2, 4) @ scale(2, 3, 4))
        np.testing.assert_array_equal(calls[1].matrix, np.eye(4))

    def test_static_branch_selection_and_bad_programs(self):
        source = program((7, 0, 0, 0, 1, 2), (4, 0), (4, 1), (20, 90), (4, 2), (0,))
        source["program"][0]["successors"] = [3, 1]
        calls, _ = static_path(source, np.eye(4), {})
        self.assertEqual([c.shape for c in calls], [2])
        np.testing.assert_allclose(calls[0].matrix[:3, 1], [0, 0, 1], atol=1e-6)
        for bad in (program((13,), (0,)), program((12,), (0,)), program((19,), (0,)),
                    program((6, 7, 0), (0,)), program((6, 11, 2), (0,)), program((4, 1))):
            with self.assertRaises(ValueError):
                static_path(bad, np.eye(4), {})

    def test_reflected_winding_and_inverse_transpose(self):
        xyz = np.eye(3)
        src = dict(POSITION=xyz, NORMAL=np.ones((3, 3)))
        indices = np.arange(3)
        out, idx = transform(scale(-2, 1, 1), src, indices)
        np.testing.assert_array_equal(idx, [0, 2, 1])
        np.testing.assert_allclose(out["NORMAL"][0], [-1/3, 2/3, 2/3])
        with self.assertRaises(ValueError):
            transform(scale(0, 1, 1), src, indices)

    def test_tire_profile_preserves_endpoints(self):
        vertices = np.array([[0, 0, 2], [1, 3, 0], [.5, 0, -4]])
        out = tire_profile(dict(POSITION=vertices, NORMAL=np.eye(3)), 2, 4, .2, .3)
        np.testing.assert_allclose(out["POSITION"], [[0, 0, .2], [1, .25, 0], [.5, 0, -.3]])
        self.assertTrue(np.isfinite(out["NORMAL"]).all())
        with self.assertRaises(ValueError):
            tire_profile({}, 1, 1, .2, .3)

    def test_axle_units_and_no_fourth_wheel(self):
        p = physics()
        axles, hubs = axle_dimensions(p, 0)
        self.assertAlmostEqual(axles[0]["rim_radius"], .1651)
        self.assertEqual(hubs[0][0, 3], 0)
        callbacks = {i: hubs[i] for i in (0, 2, 3)}
        self.assertEqual(wheel_layout(callbacks, "single_front"), "single_front")
        self.assertEqual(wheel_layout(callbacks, "four_wheels"), "paired_front")
        with self.assertRaises(ValueError):
            wheel_layout(dict(enumerate(hubs)), "single_front")
        p["gt4_raw"]["tires"]["FRONTTIRE"]["tiresize"]["diameter"] = 29
        with self.assertRaises(ValueError):
            axle_dimensions(p, 0)
        self.assertEqual(axle_dimensions(p, 12)[0][0]["units"], "whole_inch_hypothesis")
        p["chassis"]["tread_front_mm"] = 1150
        with self.assertRaises(ValueError):
            axle_dimensions(p, 12)

    def test_paired_axle_needs_disconnected_rims(self):
        def packet(side):
            v = np.array([[side, 1, 0], [side, 0, 1], [side, -1, 0]])
            return None, 0, 0, 0, dict(POSITION=v), np.arange(3)
        left, right = packet(-2), packet(2)
        self.assertEqual(paired_centres([left, right]), [-2, 2])
        with self.assertRaises(ValueError):
            paired_centres([right])
        left[4]["POSITION"][0, 0] = 1
        with self.assertRaises(ValueError):
            paired_centres([left, right])

    def test_zero_alpha_card_keeps_uv_winding_and_partial_opacity(self):
        from modkit.frontends.gt4.cutouts import clip_cards, is_card

        uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        streams = dict(POSITION=np.column_stack((uv, np.zeros(4))), TEXCOORD_0=uv,
                       NORMAL=np.tile([0., 0., 1.], (4, 1)))
        idx = np.array([0, 1, 2, 2, 1, 3])
        mask = np.array([[0, 1], [255, 255]])
        out, remap = clip_cards(streams, idx, mask)
        triangles = out["POSITION"][remap].reshape(-1, 3, 3)
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.assertTrue((normal[:, 2] > 0).all())
        self.assertAlmostEqual(float(normal[:, 2].sum() / 2), .75)
        np.testing.assert_allclose(out["POSITION"][:, :2], out["TEXCOORD_0"])
        self.assertFalse(is_card(uv * 2, idx))
        self.assertFalse(is_card(uv, np.array([0, 1, 2])))
        self.assertIs(clip_cards(streams, idx, np.ones_like(mask))[1], idx)
        self.assertIs(clip_cards(streams, idx, np.zeros_like(mask))[1], idx)

    def test_embedded_diffuse_and_missing_normals(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            png = folder / "image.png"
            Image.new("RGBA", (8, 8), "green").save(png)
            scene = ShapeScene()
            attrs = dict(POSITION=scene.accessor(np.eye(3), True),
                         TEXCOORD_0=scene.accessor(np.array([[0., 0.], [1., 0.], [0., 1.]])))
            scene.add("source", {"draw_hints": [{"view": "static"}]}, [
                dict(attributes=attrs, indices=scene.accessor(np.arange(3)),
                     material=scene.material(0, 0, "local", 0, png))])
            glb = folder / "test.glb"
            scene.save(glb, all_shapes=False)
            with self.assertRaisesRegex(ValueError, "static source"):
                StaticAtlas(glb)
            scene.doc["extras"] = {"scope": "static-inspection"}
            scene.doc["scenes"].clear()
            scene.save(glb, all_shapes=False)
            atlas = StaticAtlas(glb)
            _, normals, uv, _ = mdl4_compiler.load_glb_buckets(glb, atlas=atlas)["paint"]
            self.assertEqual(atlas.derived, 3)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
            self.assertTrue((uv > 0).all() and (uv < 1).all())
