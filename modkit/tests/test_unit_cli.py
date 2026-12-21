# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Small CLI error-path tests."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from modkit.cli import main


class TestCliErrors(unittest.TestCase):
    def test_runtime_build_without_plaintext_archive_is_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.local.toml"
            cfg.write_text(f"[workspace]\nroot = \"{root.as_posix()}\"\n", encoding="utf-8")
            out = root / "runtime.zip"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = main(["--config", str(cfg), "runtime", "build", "--out", str(out)])
            self.assertEqual(rc, 2)
            self.assertIn("plaintext_archive", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
