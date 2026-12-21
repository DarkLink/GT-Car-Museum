# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Test discovery and unit/integration filtering.

Tests live under ``modkit/tests``. A test module or class opts into the local
integration layer by setting ``INTEGRATION = True``; everything else is part of
the synthetic public unit suite and must not require game data, external tools,
network access, or a reference pack.
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


def _iter_tests(suite: unittest.TestSuite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_tests(item)
        else:
            yield item


def is_integration(test: unittest.TestCase) -> bool:
    cls = type(test)
    module = sys.modules.get(cls.__module__)
    return bool(getattr(cls, "INTEGRATION", False) or getattr(module, "INTEGRATION", False))


def discover_tests(start_dir: Path | None = None, pattern: str = "test*.py") -> unittest.TestSuite:
    start = start_dir or Path(__file__).resolve().parent / "tests"
    loader = unittest.TestLoader()
    return loader.discover(str(start), pattern=pattern, top_level_dir=str(start.parents[1]))


def select_tests(mode: str, start_dir: Path | None = None) -> unittest.TestSuite:
    if mode not in {"unit", "integration", "all"}:
        raise ValueError(f"Unknown test mode {mode!r}")
    suite = discover_tests(start_dir)
    selected = []
    for test in _iter_tests(suite):
        integration = is_integration(test)
        if mode == "all" or (mode == "integration") == integration:
            selected.append(test)
    return unittest.TestSuite(selected)


def run_tests(mode: str, start_dir: Path | None = None, verbosity: int = 2) -> int:
    suite = select_tests(mode, start_dir)
    if suite.countTestCases() == 0 and mode != "all":
        print(f"No {mode} tests found.", file=sys.stderr)
        return 5
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1
