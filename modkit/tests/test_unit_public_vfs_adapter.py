# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit checks for public plaintext VFS adapter compatibility."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from modkit.formats.gt7 import vfs as pvfs
from modkit.formats.gt7 import vfs_writer as writer
from modkit.targets.gt7 import batch_volume, runtime_pack


class TestPublicVfsAdapter(unittest.TestCase):
    def _archive(self, root: Path) -> pvfs.GT7Vfs:
        return writer.create_archive(root / "base.pvfs", {
            "car/0001/0102/hq/body": b"donor-body",
            "car/0001/0102/info": b"donor-info",
            "piece/4k/brand_logo_mono/template.img": b"<svg/>",
        })

    def test_lookup_hit_and_node_entry_are_compatible(self):
        with tempfile.TemporaryDirectory() as tmp:
            vfs = self._archive(Path(tmp))
            hit = vfs.lookup("car/0001/0102/hq/body")
            self.assertIsNotNone(hit)
            self.assertEqual(hit[0], "car/0001/0102/hq/body")
            self.assertIsInstance(hit[2], pvfs.NodeEntry)
            self.assertEqual(vfs.read_node(hit[2]), b"donor-body")
            self.assertFalse(vfs.lookup("missing/path"))
            slot, used = writer.mph_slot_index(vfs, "car/0001/0102/hq/body")
            self.assertTrue(used)
            self.assertEqual(slot, vfs.index.slot("car/0001/0102/hq/body"))

    def test_vacant_allocation_produces_disjoint_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            vfs = self._archive(Path(tmp))
            code, paths, slots = writer.find_vacant_car_model_code(vfs, "95", 1, ["hq/body", "info"])
            self.assertEqual(len(code), 8)
            self.assertEqual(len(paths), 2)
            self.assertEqual(len(set(slots)), 2)
            for path in paths:
                self.assertIsNone(vfs.lookup(path))

    def test_batch_volume_allocate_reuses_published_code_and_rejects_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            vfs = self._archive(Path(tmp))
            records = [{"label": "synthetic_car", "car_id": 1}]
            installed = {"cars": {"synthetic_car__gt5": {"model_code": "95000001"}}, "inserted_vfs_slots": {}}
            # The published code path should be reused only when its paths are vacant.
            codes = batch_volume.allocate(vfs, records, ["hq/body"], installed)
            self.assertEqual(codes["synthetic_car"], "95000001")
            # A reserved slot on the very same path is a collision when code reuse would hit it.
            path = "car/9500/0001/hq/body"
            slot, _ = writer.mph_slot_index(vfs, path)
            collision = {"cars": {"synthetic_car__gt5": {"model_code": "95000001"}},
                         "inserted_vfs_slots": {"other": slot}}
            with self.assertRaisesRegex(ValueError, "collision"):
                batch_volume.allocate(vfs, records, ["hq/body"], collision)

    def test_shared_vfs_rejects_vehicle_inputs(self):
        with self.assertRaises(ValueError):
            runtime_pack.SharedVfs.lookup(None, "car/0001/0102/hq/body")
        with self.assertRaises(ValueError):
            runtime_pack.SharedVfs.lookup(None, "/carsound/gtes2/70122/70122.gtesd1")


if __name__ == "__main__":
    unittest.main()
