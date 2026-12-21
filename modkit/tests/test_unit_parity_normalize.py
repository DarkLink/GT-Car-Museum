# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for declarative parity normalization."""

from __future__ import annotations

import unittest

from modkit.parity import (
    canonical_json, compare, normalize_batch, normalize_deploy_manifest,
    normalize_ir_manifest, normalize_materials, normalize_report,
)


class TestParityNormalize(unittest.TestCase):
    def test_deploy_manifest_removes_environment_fields(self):
        base = {"overlay_idx": "x", "overlay_vol": "y", "batch_run": "id", "cars": {"a": 1},
                "overlay_vol_sha256": "abc", "pvfs_index_sha256": "new"}
        out = normalize_deploy_manifest(base)
        self.assertNotIn("overlay_idx", out)
        self.assertNotIn("overlay_vol", out)
        self.assertNotIn("batch_run", out)
        self.assertEqual(out["cars"], {"a": 1})
        self.assertEqual(out["overlay_vol_sha256"], "abc")
        self.assertNotIn("pvfs_index_sha256", out)

    def test_batch_strips_cache_and_run_identity_only(self):
        value = {
            "compiler": "c1", "base_run": "b", "batch_run": "r", "complete": True, "selected": [["a", 1]],
            "cars": [{"label": "a", "key": "k", "path": "/tmp/x", "status": "built", "model_codes": {"a": "1"}}],
            "volume": {"verified": 3, "slots": {"p": 1}, "sha256": {"gt.idx": "old"}},
        }
        out = normalize_batch(value)
        self.assertNotIn("compiler", out)
        self.assertNotIn("base_run", out)
        self.assertNotIn("batch_run", out)
        self.assertEqual(out["cars"][0]["path"], "<artifact>")
        self.assertNotIn("key", out["cars"][0])
        self.assertEqual(out["cars"][0]["model_codes"], {"a": "1"})
        self.assertEqual(out["volume"]["verified"], 3)
        self.assertEqual(out["volume"]["slots"], {"p": 1})
        self.assertNotIn("sha256", out["volume"])

    def test_report_and_ir_paths(self):
        report = {"key": "x", "source_manifest": "/abs/ir/manifest.json", "files": {"a": {"sha256": "s"}}}
        out = normalize_report(report)
        self.assertNotIn("key", out)
        self.assertEqual(out["source_manifest"], "<ir>/manifest.json")
        self.assertEqual(out["files"], report["files"])
        manifest = {"geometry_summary": {"exterior_hq": {"glb_file": "relative/ir/geometry/exterior_hq.glb", "tris": 1}}}
        self.assertEqual(normalize_ir_manifest(manifest)["geometry_summary"]["exterior_hq"]["glb_file"],
                         "exterior_hq.glb")
        materials = {"parts": {"interior": {"glb_file": "/a/b/interior.glb", "size": 4}}}
        self.assertEqual(normalize_materials(materials)["parts"]["interior"], {"glb_file": "interior.glb", "size": 4})

    def test_canonical_json_and_compare(self):
        self.assertEqual(canonical_json({"b": 1.0, "a": 2}), canonical_json({"a": 2, "b": 1}))
        ok, _ = compare("json", {"a": [1, 2], "b": 1}, {"b": 1.0, "a": [1, 2]})
        self.assertTrue(ok)
        ok, _ = compare("report", {"key": "x", "files": {}}, {"key": "y", "files": {}})
        self.assertTrue(ok)
        ok, _ = compare("report", {"files": {"a": 1}}, {"files": {"a": 2}})
        self.assertFalse(ok)


if __name__ == '__main__':
    unittest.main()
