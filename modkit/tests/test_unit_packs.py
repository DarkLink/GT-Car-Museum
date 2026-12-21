# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for generic reference-pack loading and the synthetic example."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from modkit.config import REPO_ROOT, load_config
from modkit.packs import PackError, PackMissingError, content_digest, resolve_pack, validate_pack_directory

EXAMPLE = REPO_ROOT / "examples/packs/example"


class TestPacks(unittest.TestCase):
    def test_example_pack_is_valid(self):
        pack = validate_pack_directory(EXAMPLE)
        self.assertEqual(pack.pack_id, "example")
        self.assertEqual(pack.content_sha256, pack.manifest["content_sha256"])
        self.assertEqual(pack.load_json("sample.json")["vehicles"], {})

    def test_missing_pack_error(self):
        cfg = load_config(overrides={"packs.dir": str(REPO_ROOT / "does-not-exist-packs")})
        with self.assertRaises(PackMissingError):
            resolve_pack(cfg=cfg, required=True)
        self.assertIsNone(resolve_pack(cfg=cfg, required=False))

    def test_invalid_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pack"
            shutil.copytree(EXAMPLE, target)
            manifest = json.loads((target / "pack.json").read_text(encoding="utf-8"))
            manifest["files_sha256"]["sample.json"] = "0" * 64
            (target / "pack.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(PackError):
                validate_pack_directory(target)

    def test_unsafe_member_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "pack"
            shutil.copytree(EXAMPLE, target)
            manifest = json.loads((target / "pack.json").read_text(encoding="utf-8"))
            manifest["files"].append("../outside.json")
            manifest["files_sha256"]["../outside.json"] = "0" * 64
            (target / "pack.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(PackError):
                validate_pack_directory(target)

    def test_missing_member_accessor_errors(self):
        pack = validate_pack_directory(EXAMPLE)
        with self.assertRaises(PackMissingError):
            pack.dealer_intros()

    def test_content_digest_stable(self):
        files = {"b.json": "1" * 64, "a.json": "2" * 64}
        self.assertEqual(content_digest(files), content_digest(dict(reversed(list(files.items())))))

    def test_resolve_by_pack_id_under_configured_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            packs = Path(tmp)
            shutil.copytree(EXAMPLE, packs / "example")
            cfg = load_config(overrides={"packs.dir": str(packs)})
            pack = resolve_pack("example", cfg)
            self.assertEqual(pack.pack_id, "example")


if __name__ == "__main__":
    unittest.main()
