# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for layered configuration and compat write protection."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from modkit import config as config_module
from modkit.config import ConfigError, REPO_ROOT, load_config


def _defaults_config():
    with mock.patch.object(config_module, "_find_config_file", return_value=None), \
         mock.patch.object(config_module, "_parse_env", return_value={}):
        return load_config()


class TestConfig(unittest.TestCase):
    def test_defaults_are_workspace_relative(self):
        cfg = _defaults_config()
        self.assertEqual(cfg.workspace.root, (REPO_ROOT / "workspace").resolve())
        self.assertEqual(cfg.workspace.data, cfg.workspace.root / "data")
        self.assertEqual(cfg.workspace.diagnostics, cfg.workspace.data / "modkit/build/gt7/diagnostics")
        self.assertEqual(cfg.packs.default_pack, "six_signals")
        self.assertFalse(cfg.overlay.allow_live_writes)
        self.assertEqual(cfg.packs.dir, cfg.workspace.root / "packs")

    def test_toml_env_and_explicit_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            toml = root / "config.toml"
            toml.write_text(
                "[workspace]\nroot = \"" + root.as_posix() + "\"\ndata = \"" + data.as_posix() + "\"\n"
                "[packs]\ndefault_pack = \"from_toml\"\n[gt5]\ncache_dir = \"" + (root / "cache").as_posix() + "\"\n",
                encoding="utf-8",
            )
            old = os.environ.get("GTCM_DEFAULT_PACK")
            os.environ["GTCM_DEFAULT_PACK"] = "from_env"
            try:
                cfg = load_config(toml, overrides={"packs.default_pack": "from_cli"})
            finally:
                if old is None:
                    os.environ.pop("GTCM_DEFAULT_PACK", None)
                else:
                    os.environ["GTCM_DEFAULT_PACK"] = old
            self.assertEqual(cfg.packs.default_pack, "from_cli")
            self.assertEqual(cfg.workspace.data, data.resolve())
            self.assertEqual(cfg.build.dir, (data / "modkit/build/gt7").resolve())
            self.assertEqual(cfg.runtime.pack, (cfg.workspace.diagnostics / "runtime-v1.zip").resolve())
            self.assertEqual(cfg.rygt.root, None)

    def test_missing_explicit_config_errors(self):
        with self.assertRaises(ConfigError):
            load_config("definitely-not-a-config.toml")

    def test_compat_mode_cache_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "old-data"
            toml = root / "config.toml"
            toml.write_text(
                "[workspace]\nroot = \"" + (root / "ws").as_posix() + "\"\n"
                "data = \"" + source.as_posix() + "\"\ncompat = true\n",
                encoding="utf-8",
            )
            cfg = load_config(toml)
            self.assertTrue(cfg.workspace.compat)
            self.assertEqual(cfg.workspace.diagnostics, (source / "modkit/build/gt7/diagnostics").resolve())
            # Unset GT5 cache is redirected out of the read-only source data root.
            self.assertEqual(cfg.gt5.cache_dir, (root / "ws/data/modkit/cache/gt5").resolve())
            with self.assertRaises(ConfigError):
                cfg.ensure_output_path(source / "modkit/build/gt7/out", label="test output")
            self.assertEqual(cfg.ensure_output_path(root / "ws/out"), (root / "ws/out").resolve())

    def test_allow_live_writes_false_default(self):
        cfg = _defaults_config()
        self.assertFalse(cfg.overlay.allow_live_writes)


if __name__ == '__main__':
    unittest.main()
