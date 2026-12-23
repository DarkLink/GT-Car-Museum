# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Cross-generation target contracts exercised with synthetic source data."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from modkit.frontends.gt5.mdl3 import DecodedMesh
from modkit.frontends.gt6.mdl3_gt6 import write_glb
from modkit.targets.gt7 import mdl4_compiler, surface_routes


def _triangle_mesh(name: str, mat_idx: int = 37, z: float = 0.0) -> DecodedMesh:
    positions = np.array([[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]], dtype=np.float32)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (3, 1))
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint32)
    return DecodedMesh(
        mesh_idx=0,
        name=name,
        mat_idx=mat_idx,
        fvf_idx=0,
        positions=positions,
        normals=normals,
        uvs=uvs,
        indices=indices,
        bbox_min=(0.0, 0.0, z),
        bbox_max=(1.0, 1.0, z),
    )


class _RouteAtlas:
    """Minimal atlas surface for routing tests that do not pack images."""

    def __init__(self, *, source_uv: bool = False, separate_cabin: bool = False) -> None:
        self.routes: list[dict] = []
        self.source_uv = source_uv
        self.separate_cabin = separate_cabin
        self.canopy = False
        self.dome = False
        self.omit_splitter_glow = False
        self.finishing = False
        self.window_glass = True
        self.cabin_surface = surface_routes.cabin_surface

    def map_mesh(self, tid, pos, uv, idx, front_z):
        return uv, idx


class TestGenerationTargetContracts(unittest.TestCase):
    def test_imported_label_filter_excludes_both_source_generations(self) -> None:
        from modkit.targets.gt7.performance import _is_imported_label

        self.assertTrue(_is_imported_label("sample_car__gt5"))
        self.assertTrue(_is_imported_label("sample_car__gt6"))
        self.assertFalse(_is_imported_label("native_car"))

    def test_gt6_glb_preserves_material_identity_and_drops_extra_lods(self) -> None:
        materials = [{} for _ in range(38)]
        materials[37] = {
            "base_color": [0.20, 0.30, 0.40, 1.0],
            "shader_ref": {"name": "Body_Test", "diffuse_texture": 5, "slot_word": 0, "samplers": {}},
        }
        meshes = [
            _triangle_mesh("|GTBE_BODY|FIX|LEVEL_0|BODY|MAIN|BODY|"),
            _triangle_mesh("|GTBE_BODY|FIX|LEVEL_1|BODY|MAIN|BODY|"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            glb = root / "body.glb"
            write_glb(meshes, materials, glb)
            doc_len = int.from_bytes(glb.read_bytes()[12:16], "little")
            doc = json.loads(glb.read_bytes()[20:20 + doc_len])
            self.assertEqual(doc["materials"][0]["name"], "mat_37")
            self.assertEqual(doc["materials"][0]["extras"], {"gt5_diffuse": 5})

            mats_json = root / "materials.json"
            mats_json.write_text(json.dumps({
                "exterior_materials": [{
                    "mat_index": 37,
                    "base_color": [0.20, 0.30, 0.40, 1.0],
                    "shader_ref": {"name": "Body_Test", "diffuse_texture": 5, "slot_word": 0, "samplers": {}},
                }],
            }), encoding="utf-8")
            atlas = _RouteAtlas()
            buckets = mdl4_compiler.load_glb_buckets(str(glb), str(mats_json), atlas=atlas)

        self.assertEqual([r["route"] for r in atlas.routes], ["paint", "duplicate_lod"])
        self.assertEqual(atlas.routes[0]["material"], 37)
        self.assertEqual(atlas.routes[0]["shader"], "Body_Test")
        self.assertEqual(len(buckets["paint"][3]), 3)
        self.assertNotIn("duplicate_lod", buckets)

    def test_gt6_canopy_glass_and_hud_overlay_are_routed_explicitly(self) -> None:
        materials = [{} for _ in range(38)]
        materials[37] = {
            "base_color": [0.8, 0.8, 0.8, 1.0],
            "shader_ref": {"name": "Grass", "slot_word": 0, "samplers": {}},
        }
        meshes = [
            _triangle_mesh("|GTBE_BODY|FIX|GT_LOD|LOD_H|Win_Out_|Grass_|"),
            _triangle_mesh("|GTBE_BODY|FIX|GT_LOD|LOD_H|HUD_new1|GT_DAYNIGHT|GT_DAYTIME|HUD3|"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            glb = root / "body.glb"
            write_glb(meshes, materials, glb)
            mats_json = root / "materials.json"
            mats_json.write_text(json.dumps({
                "exterior_materials": [{
                    "mat_index": 37,
                    "base_color": [0.8, 0.8, 0.8, 1.0],
                    "shader_ref": {"name": "Grass", "slot_word": 0, "samplers": {}},
                }],
            }), encoding="utf-8")
            atlas = _RouteAtlas(source_uv=True, separate_cabin=True)
            buckets = mdl4_compiler.load_glb_buckets(str(glb), str(mats_json), atlas=atlas)

        routes = {r["path"]: r["route"] for r in atlas.routes}
        self.assertEqual(routes["|GTBE_BODY|FIX|GT_LOD|LOD_H|Win_Out_|Grass_|"], "glass")
        self.assertEqual(routes["|GTBE_BODY|FIX|GT_LOD|LOD_H|HUD_new1|GT_DAYNIGHT|GT_DAYTIME|HUD3|"],
                         "deferred_hud_glass")
        self.assertEqual(len(buckets["glass"][3]), 3)
        self.assertNotIn("deferred_hud_glass", buckets)


if __name__ == "__main__":
    unittest.main()
