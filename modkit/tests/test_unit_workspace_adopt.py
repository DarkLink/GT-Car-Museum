# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for workspace adopt profiles, hashing, and whitelisted rebase."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from modkit.workspace import adopt


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestWorkspaceAdopt(unittest.TestCase):
    def _fixture(self, root: Path):
        source = root / "old-data"
        glb = source / "modkit/ir/gt5/demo/geometry/exterior_hq.glb"
        glb.parent.mkdir(parents=True)
        glb.write_bytes(b"glb-demo")
        materials = {
            "textures": [],
            "exterior_materials": [],
            "parts": {"exterior_hq": {"glb_file": str(glb), "triangles_total": 1}},
        }
        materials_path = glb.parent / "materials.json"
        materials_path.write_text(json.dumps(materials, indent=2), encoding="utf-8")
        manifest = {
            "ir_version": "1.0",
            "museum_uid": "gt5:demo",
            "geometry_summary": {"exterior_hq": {"glb_file": str(glb), "triangles_total": 1}},
            "file_sha256": {"geometry/materials.json": _sha(materials_path)},
        }
        (materials_path.parents[1] / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (source / "modkit/registry").mkdir(parents=True)
        (source / "modkit/registry/id_allocations.json").write_text("{}", encoding="utf-8")
        (source / "cars").mkdir(parents=True)
        (source / "cars/catalog.json").write_text("[]", encoding="utf-8")
        (source / "modkit/build/gt7/diagnostics").mkdir(parents=True)
        (source / "modkit/build/gt7/diagnostics/runtime-v1.zip").write_bytes(b"PK\x05\x06" + bytes(18))
        (source / "modkit/build/gt7/deploy_manifest.json").write_text(
            json.dumps({"batch_run": "20260101-000000-000001"}), encoding="utf-8")
        run = source / "modkit/build/gt7/batch/runs/20260101-000000-000001"
        run.mkdir(parents=True)
        obj = source / "modkit/build/gt7/batch/objects/demo/1/abc"
        (run / "batch.json").write_text(json.dumps({
            "cars": [{"label": "demo", "path": str(obj)}],
        }), encoding="utf-8")
        return source, glb, materials_path

    def test_dry_run_and_rebase_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, old_glb, old_materials = self._fixture(root)
            dest = root / "workspace"
            dry = adopt(source, dest, profile="essential", dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertFalse(dest.exists())
            self.assertGreater(dry["planned"]["files"], 0)

            report = adopt(source, dest, profile="essential", rebase_paths=True, verify=True)
            self.assertTrue(report["ok"], report["errors"])
            self.assertTrue(report["copied"])
            self.assertTrue(report["verify_mismatches"] == [])
            dest_glb = (dest / "data/modkit/ir/gt5/demo/geometry/exterior_hq.glb").resolve()
            self.assertTrue(dest_glb.is_file())
            materials = json.loads((dest / "data/modkit/ir/gt5/demo/geometry/materials.json").read_text(encoding="utf-8"))
            self.assertEqual(materials["parts"]["exterior_hq"]["glb_file"], str(dest_glb))
            manifest = json.loads((dest / "data/modkit/ir/gt5/demo/manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["geometry_summary"]["exterior_hq"]["glb_file"], str(dest_glb))
            self.assertEqual(manifest["file_sha256"]["geometry/materials.json"],
                             _sha(dest / "data/modkit/ir/gt5/demo/geometry/materials.json"))
            batch = json.loads((dest / "data/modkit/build/gt7/batch/runs/20260101-000000-000001/batch.json").read_text(encoding="utf-8"))
            self.assertEqual(batch["cars"][0]["path_status"], "archived")
            self.assertTrue((dest / "adopt-report.json").is_file())
            self.assertTrue(report["post_doctor"]["ok"])
            verified = adopt(source, dest, profile="essential", verify_only=True)
            self.assertTrue(verified["ok"], verified.get("verify_only_errors"))

    def test_second_run_skips_identical_and_verify_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _old_glb, _old_materials = self._fixture(root)
            dest = root / "workspace"
            first = adopt(source, dest, profile="essential")
            self.assertTrue(first["ok"], first["errors"])
            second = adopt(source, dest, profile="essential")
            self.assertTrue(second["ok"], second["errors"])
            self.assertTrue(second["skipped"])
            self.assertEqual(len(second["copied"]), 0)
            verified = adopt(source, dest, profile="essential", verify_only=True)
            self.assertTrue(verified["ok"], verified.get("verify_only_errors"))

    def test_destination_conflict_requires_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _old_glb, _old_materials = self._fixture(root)
            dest = root / "workspace"
            target = dest / "data/cars/catalog.json"
            target.parent.mkdir(parents=True)
            target.write_text("[\"different\"]", encoding="utf-8")
            report = adopt(source, dest, profile="essential")
            self.assertFalse(report["ok"])
            self.assertTrue(report["errors"])


if __name__ == '__main__':
    unittest.main()
