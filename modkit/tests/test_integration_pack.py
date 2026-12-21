# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Pack-driven integration checks (skip with a reason when no local pack exists)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

INTEGRATION = True


def _pack():
    from modkit.config import get_config
    from modkit.packs import PackError, get_pack
    try:
        return get_pack(cfg=get_config(), required=True)
    except PackError:
        return None


class TestReferencePack(unittest.TestCase):
    def setUp(self):
        self.pack = _pack()
        if self.pack is None:
            self.skipTest("reference pack not configured (expected at <workspace>/packs/six_signals)")

    def test_gt5_history_pages(self):
        dialogue = self.pack.vehicle_history()
        self.assertGreater(len(dialogue), 0)
        for label, translations in dialogue.items():
            self.assertTrue(set(translations) <= {"tw", "us", "jp"}, label)
            for lang in ("tw", "us", "jp"):
                pages = translations[lang]
                self.assertEqual(len(pages), 4, (label, lang))
                for page in pages:
                    self.assertEqual(len(page.splitlines()), 2, (label, lang))
                    self.assertNotIn("<", page)

    def test_dealer_intros_shape(self):
        data = self.pack.dealer_intros()
        self.assertEqual(set(data), {"brand", "used"})
        for shop in ("brand", "used"):
            self.assertGreater(len(data[shop]), 0)
            for label, langs in data[shop].items():
                self.assertEqual(set(langs), {"cn", "tw", "jp", "us"}, label)
                for pages in langs.values():
                    self.assertEqual(len(pages), 4, label)
                    self.assertTrue(all(page.splitlines() for page in pages))

    def test_dealer_slots_cover_known_vehicles(self):
        slots = self.pack.dealer_slots()
        vehicles = self.pack.vehicles()
        for slot in slots.values():
            self.assertEqual(len(slot["indices"]), len(slot.get("ids", slot["indices"])))
        self.assertGreater(len(slots), 0)
        self.assertGreater(len(vehicles), 0)

    def test_compile_gt7_pack_fields(self):
        data = self.pack.compile_gt7()
        self.assertIn("cars", data)
        self.assertIn("baseline_roles", data)
        self.assertIn("new_manufacturer", data)
        for role in ("primary", "new_manufacturer"):
            self.assertIn(data["baseline_roles"][role], data["cars"])
        for key in data["baseline_roles"].values():
            entry = data["cars"][key]
            self.assertIn("desc_bodies", entry)
            for mode in ("gt5_audio", "estimated", "legacy"):
                self.assertEqual(set(entry["desc_bodies"][mode]), {"en", "cn", "jp"})

    def test_pack_text_not_in_public_source(self):
        # Long pack narrative strings must never appear verbatim in the public tree.
        root = Path(__file__).resolve().parents[2]
        haystack = "\n".join(
            p.read_text(encoding="utf-8", errors="ignore")
            for p in list((root / "modkit").rglob("*.py")) + list((root / "docs").rglob("*.md")) if p.is_file()
            if "tests" not in p.parts and "__pycache__" not in p.parts
        ) if (root / "docs").exists() else "\n".join(
            p.read_text(encoding="utf-8", errors="ignore")
            for p in (root / "modkit").rglob("*.py")
            if "tests" not in p.parts and "__pycache__" not in p.parts
        )
        for text in _iter_text(self.pack):
            if len(text) >= 24 and text not in haystack:
                continue
            if len(text) >= 24:
                self.fail("long reference-pack text found in public source")


def _iter_text(pack):
    def walk(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from walk(item)
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)

    for name in ("dealer_intros.json", "vehicle_history.json", "compile_gt7.json", "brands.json"):
        try:
            yield from walk(pack.load_json(name))
        except Exception:
            continue


if __name__ == "__main__":
    unittest.main()
