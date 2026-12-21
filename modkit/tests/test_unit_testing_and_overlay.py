# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit checks for test filtering and read-only overlay helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from modkit.config import load_config
from modkit.overlay import expected_hashes, load_releases, rehearse, select_release, status
from modkit import testing


class TestTestingFilter(unittest.TestCase):
    def test_unit_excludes_integration_modules(self):
        suite = testing.select_tests("unit")
        tests = list(testing._iter_tests(suite))
        self.assertTrue(tests)
        self.assertTrue(all(not testing.is_integration(t) for t in tests))
        integration = list(testing._iter_tests(testing.select_tests("integration")))
        self.assertTrue(any(testing.is_integration(t) for t in integration))


class TestOverlayReadOnly(unittest.TestCase):
    def test_release_selection_and_hash_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "target"
            contents = root / "app0/CUSA24769/contents"
            contents.mkdir(parents=True)
            shop = root / "data/CUSA24769/gt7offline/shop_catalog_1710.json"
            shop.parent.mkdir(parents=True)
            files = {"gt.idx": b"idx", "gt98.vol": b"vol98", "gt97.vol": b"vol97", "shop": b"{}"}
            (contents / "gt.idx").write_bytes(files["gt.idx"])
            (contents / "gt98.vol").write_bytes(files["gt98.vol"])
            (contents / "gt97.vol").write_bytes(files["gt97.vol"])
            shop.write_bytes(files["shop"])
            manifest = Path(tmp) / "overlay-releases.json"
            manifest.write_text(json.dumps({
                "releases": {
                    "Synthetic": {
                        "hashes": {
                            "idx": hashlib.sha256(files["gt.idx"]).hexdigest(),
                            "gt98": hashlib.sha256(files["gt98.vol"]).hexdigest(),
                            "gt97": hashlib.sha256(files["gt97.vol"]).hexdigest(),
                            "shop": hashlib.sha256(files["shop"]).hexdigest(),
                        }
                    }
                }
            }), encoding="utf-8")
            data = load_releases(manifest)
            name, release = select_release(data, "Synthetic")
            self.assertEqual(name, "Synthetic")
            self.assertEqual(set(expected_hashes(release)), {"gt.idx", "gt98.vol", "gt97.vol", "shop"})
            cfg = load_config(overrides={"overlay.releases": str(manifest)})
            before = {p: p.stat().st_mtime_ns for p in (contents / "gt.idx", contents / "gt98.vol", shop)}
            result = status(root, "Synthetic", cfg)
            self.assertTrue(result["ok"])
            self.assertTrue(result["read_only"])
            after = {p: p.stat().st_mtime_ns for p in (contents / "gt.idx", contents / "gt98.vol", shop)}
            self.assertEqual(before, after)
            rehearsed = rehearse(root, "Synthetic", cfg)
            self.assertTrue(rehearsed["ok"])
            self.assertTrue(rehearsed["temporary_copy"])
            self.assertTrue(rehearsed["live_untouched"])
            after_rehearsal = {p: p.stat().st_mtime_ns for p in (contents / "gt.idx", contents / "gt98.vol", shop)}
            self.assertEqual(before, after_rehearsal)
            (contents / "gt.idx").write_bytes(b"changed")
            self.assertFalse(status(root, "Synthetic", cfg)["ok"])


if __name__ == "__main__":
    unittest.main()
