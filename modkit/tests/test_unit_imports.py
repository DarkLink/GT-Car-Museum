# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Static import/boundary audit for the public source tree."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
ALLOWED_THIRD_PARTY = {"numpy", "PIL", "texture2ddecoder", "crcmod", "pyzstd"}
FORBIDDEN_MODULES = {"Crypto", "Cryptodome", "gt7_vfs", "gt7_rt05", "gt7_rt05_writer", "vfs"}  # bare `vfs` is legacy
FORBIDDEN_TEXT = ("workspace/private", "private/legacy_gt7", "sys.path.insert", "sys.path.append",
                  "C:\\Users\\", ".gemini")


def _source_files():
    return [p for p in (ROOT / "modkit").rglob("*.py")
            if "__pycache__" not in p.parts and "tests" not in p.parts]


class TestImportsAndBoundaries(unittest.TestCase):
    def test_no_bare_local_or_crypto_imports(self):
        for path in _source_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                for name in names:
                    top = name.split(".")[0]
                    self.assertNotIn(top, FORBIDDEN_MODULES, f"{path}: forbidden import {name}")
                    if top not in sys.stdlib_module_names and top not in ALLOWED_THIRD_PARTY:
                        self.assertEqual(top, "modkit", f"{path}: unexpected import {name}")

    def test_no_private_boundary_or_path_injection_strings(self):
        for path in _source_files():
            text = path.read_text(encoding="utf-8")
            for token in FORBIDDEN_TEXT:
                self.assertNotIn(token, text, f"{path}: forbidden token {token!r}")

    def test_all_public_modules_import_from_arbitrary_cwd(self):
        import importlib
        import os
        old = os.getcwd()
        try:
            os.chdir(ROOT.parent)
            for module in (
                "modkit.config", "modkit.packs", "modkit.paths", "modkit.parity", "modkit.overlay",
                "modkit.generations", "modkit.doctor", "modkit.cli",
                "modkit.formats.gt7.vfs", "modkit.formats.gt7.vfs_writer", "modkit.formats.gt7.dmsb",
                "modkit.formats.gt7.mdl4", "modkit.formats.gt7.txs3", "modkit.formats.gt7.dmsb_writer",
                "modkit.formats.gt7.bc7", "modkit.formats.gt7.catalog",
                "modkit.frontends.gt5.vol_reader", "modkit.frontends.gt5.export_ir",
                "modkit.registry.build_registry",
                "modkit.targets.gt7.compile_gt7", "modkit.targets.gt7.batch", "modkit.targets.gt7.six_car",
                "modkit.targets.gt7.single_vehicle", "modkit.targets.gt7.batch_volume",
            ):
                importlib.import_module(module)
        finally:
            os.chdir(old)


if __name__ == "__main__":
    unittest.main()
