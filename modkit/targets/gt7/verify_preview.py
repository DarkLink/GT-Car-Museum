# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Verify a plaintext GT7 PVFS preview without a six-car reference pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modkit.targets.gt7 import admission


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="preview output directory containing deploy_manifest.json")
    parser.add_argument("--manifest", type=Path, help="explicit manifest path")
    parser.add_argument("--no-geometry", action="store_true", help="skip inserted model geometry checks")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = admission.verify_preview(args.out, manifest=args.manifest, geometry=not args.no_geometry)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"verified {report['cars']} cars, {report['inserted']} inserted paths: {report['index']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
