# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Synthetic source palette, donor, lamp and upright control contracts."""
import importlib
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from modkit.frontends.gt4 import paint
from modkit.frontends.gt5 import signal_surfaces
from modkit.targets import gt7
from modkit.targets.gt7 import (
    bench_clearance, runtime_pack, signal_lights, source_surfaces, texture_variants, vehicle_plan,
)


class TargetLayout(unittest.TestCase):
    def test_unique_flat_imports(self):
        folder = Path(gt7.__file__).parent
        names = {p.stem for p in folder.glob("*.py")}
        for name in gt7._SOURCE_DIRS:
            modules = list((folder / name).glob("*.py"))
            self.assertTrue(modules)
            for path in modules:
                self.assertNotIn(path.stem, names)
                names.add(path.stem)
                module = importlib.import_module(f"{gt7.__name__}.{path.stem}")
                self.assertIs(module, getattr(gt7, path.stem))
                self.assertEqual(Path(module.__file__).resolve(), path.resolve())

    def test_runtime_selection(self):
        with patch.object(runtime_pack, "available_donors", return_value=["legacy_787b"]), \
                patch.object(runtime_pack, "load", return_value={}) as load:
            body, info, decision = vehicle_plan.gt4_runtimes(None, "pack", ("a", "b"))
            self.assertIs(body, info)
            self.assertEqual(decision["reasons"], ["legacy-only-pack"])
            load.assert_called_once()
        decision = dict(body="body", info="open", source_gen="gt4")
        with patch.object(runtime_pack, "available_donors", return_value=["body", "open"]), \
                patch.object(runtime_pack, "load", side_effect=lambda *a, profile: profile), \
                patch.object(vehicle_plan, "plan", return_value=decision):
            self.assertEqual(vehicle_plan.gt4_runtimes(None, "pack", ("a", "b")), ("body", "open", decision))
            decision["source_gen"] = "gt5"
            with self.assertRaises(ValueError):
                vehicle_plan.gt4_runtimes(None, "pack", ("a", "b"))


class SourcePalette(unittest.TestCase):
    def banks(self):
        data = bytearray(96)
        data[:4] = b"Pat0"
        struct.pack_into("<HH", data, 16, 2, 2)
        struct.pack_into("<4I", data, 32, 48, 60, 72, 84)
        for i in range(4):
            struct.pack_into("<II4s", data, 48 + i * 12, 4 * (i % 2), 4, bytes([i]) * 4)
        return data

    def test_local_pointers_and_equal_layout(self):
        banks = paint.patch_banks(self.banks(), 8)
        self.assertEqual(banks[0][4], bytes([1]) * 4)
        self.assertEqual(banks[1][0], bytes([2]) * 4)
        for offset, value in ((0, 0), (32, 40), (36, 90), (60, 2), (72, 12), (84, 8), (88, 5)):
            data = self.banks()
            struct.pack_into("<I", data, offset, value)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                paint.patch_banks(data, 12)

    def test_chart_identity_by_content_and_padding(self):
        src = source_surfaces.InteriorAtlas(side=64)
        src.images = {11: Image.new("RGBA", (8, 8), "red"), 2: Image.new("RGBA", (8, 8), "green")}
        src.periods[11] = (2, 1)
        original = src.finish()
        key = paint.image_key(src.images[11].copy())
        dst, count = texture_variants.substitute(src, {key: Image.new("RGBA", (8, 8), "blue")}, paint.image_key)
        self.assertEqual(count, 1)
        self.assertEqual(original.getpixel((0, 0)), (255, 0, 0, 255))
        self.assertEqual(dst.getpixel((0, 0)), (0, 0, 255, 255))
        self.assertEqual(dst.getpixel((18, 2)), original.getpixel((18, 2)))
        for invalid in [{}, {key: Image.new("RGBA", (8, 9))}]:
            with self.assertRaises(ValueError):
                texture_variants.substitute(src, invalid, paint.image_key)


class LampSurfaces(unittest.TestCase):
    def test_reflector_requires_full_shader_evidence(self):
        samplers = {"innerEnvMapSampler": 1, "normalMapSampler": 2, "sphereColorMapSampler": 3}
        for name in ("pdiCgRaytrace1", "Remap_High_Rayt_R"):
            self.assertTrue(signal_surfaces.reflector(dict(name=name, samplers=samplers)))
        self.assertFalse(signal_surfaces.reflector(dict(name="diffuse", samplers=samplers)))
        for bad in ({"normalMapSampler": 1}, {**samplers, "diffuseMapSampler": 4}):
            self.assertFalse(signal_surfaces.reflector(dict(name="pdiCgRaytrace", samplers=bad)))

    def test_occlusion_duplicate_with_reversed_winding(self):
        pos = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
        mesh = SimpleNamespace(positions=pos, indices=np.array([0, 1, 2]))
        other = SimpleNamespace(positions=pos + 1., indices=np.array([2, 1, 0]))
        model = SimpleNamespace(decode_mesh=lambda i: other)
        signal_lights.verify_exclusive(model, [5, 6], 5, mesh)
        other.positions = mesh.positions.copy()
        with self.assertRaises(ValueError):
            signal_lights.verify_exclusive(model, [5, 6], 5, mesh)


class OpenControls(unittest.TestCase):
    def test_control_frame_and_axis(self):
        pose = [.1, 1.2, -.3, 0., 1., 0., .12] + [0.] * 6 + [-.1, .9, .2]
        lo, hi = [-.6, 0., -1.], [.6, 1.21, 1.]
        a, b = bench_clearance.tiller_frame(pose, lo, hi)
        self.assertTrue(np.all(a >= lo) and np.all(b <= hi))
        self.assertGreater(b[1] - a[1], .3)
        self.assertTrue(np.all(a <= pose[:3]) and np.all(b >= pose[:3]))
        x, y, z, w, *pivot = bench_clearance._steering_transform(pose)
        self.assertEqual(pivot, pose[:3])
        np.testing.assert_allclose([1-2*y*y-2*z*z, 2*x*y+2*w*z, 2*x*z-2*w*y], pose[3:6], atol=1e-6)
        for index, value in [(4, .3), (3, np.nan), (1, 1.5), (6, 0.), (15, -.4)]:
            bad = list(pose)
            bad[index] = value
            with self.assertRaises(ValueError):
                bench_clearance.tiller_frame(bad, lo, hi)
