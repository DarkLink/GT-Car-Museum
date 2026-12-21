#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Capture a redacted local baseline manifest (SHA-256 + size + mtime).

This helper never copies file contents and never writes into the scanned tree.
Use it on a local workspace/checkpoint directory to record reference hashes.
Local paths remain in the output JSON, which is for local use only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture(root: Path, *, max_files: int | None = None) -> dict:
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        stat = path.stat()
        files.append({
            "rel": path.relative_to(root).as_posix(),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256_file(path),
        })
        if max_files is not None and len(files) >= max_files:
            break
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "root": str(root),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory to hash read-only")
    parser.add_argument("--out", type=Path, required=True, help="output JSON path (outside the scanned tree recommended)")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    out = args.out.resolve()
    if out.is_relative_to(root):
        parser.error("--out must not be inside the scanned root")
    report = capture(root, max_files=args.max_files)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"captured {report['file_count']} files ({report['total_bytes']} bytes) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
