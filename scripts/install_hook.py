#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Install the repository pre-commit hook (sets core.hooksPath=.githooks)."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only report whether the hook is installed")
    args = parser.parse_args(argv)
    if not (ROOT / ".githooks" / "pre-commit").is_file():
        print("hook file missing: .githooks/pre-commit", file=sys.stderr)
        return 2
    if args.check:
        result = subprocess.run(
            ["git", "config", "--get", "core.hooksPath"], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        installed = result.returncode == 0 and result.stdout.strip() == ".githooks"
        print("installed" if installed else "not installed")
        return 0 if installed else 1
    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=ROOT, check=True)
    print("installed: core.hooksPath=.githooks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
