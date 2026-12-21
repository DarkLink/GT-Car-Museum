# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Local integration check: minimal catalog extractor vs a user-provided catalog."""

from __future__ import annotations

import json
import unittest

INTEGRATION = True


class TestCatalogIntegration(unittest.TestCase):
    def test_catalog_fields_match_reference_catalog(self):
        from modkit.config import get_config
        from modkit.formats.gt7.catalog import extract_catalog
        from modkit.paths import open_plaintext_vfs
        cfg = get_config()
        if cfg.gt7.plaintext_archive is None or not cfg.gt7.plaintext_archive.is_file():
            self.skipTest("plaintext PVFS archive not configured")
        if not cfg.paths.catalog.is_file():
            self.skipTest("reference catalog.json not configured")
        vfs = open_plaintext_vfs(cfg)
        rows = extract_catalog(vfs)
        reference = json.loads(cfg.paths.catalog.read_text(encoding="utf-8"))
        keys = ("id", "label", "modelCode", "brandSlug", "year")
        projected = sorted(({k: row.get(k) for k in keys} for row in rows), key=lambda row: row['id'])
        expected = sorted(({k: row.get(k) for k in keys} for row in reference), key=lambda row: row['id'])
        self.assertEqual(projected, expected)


if __name__ == "__main__":
    unittest.main()
