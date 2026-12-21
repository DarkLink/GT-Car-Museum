# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only overlay release table inspection.

The public layer never switches, repairs, or deploys a live installation. It
only reads a local ``overlay-releases.json`` table and verifies file hashes in
a target directory. Any write path belongs to a user's external tools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

from .config import Config, ConfigError, get_config

SHOP_REL = Path("data/CUSA24769/gt7offline/shop_catalog_1710.json")
CONTENTS_REL = Path("app0/CUSA24769/contents")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_releases(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise ConfigError(f"overlay release table not found: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ConfigError(f"invalid overlay release table: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("releases"), (dict, list)):
        raise ConfigError("overlay release table must contain releases")
    return data


def _release_items(data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    raw = data["releases"]
    if isinstance(raw, list):
        out = []
        for item in raw:
            if not isinstance(item, dict) or not item.get("name"):
                raise ConfigError("release entries need a name")
            out.append((str(item["name"]), item))
        return out
    return [(str(k), v) for k, v in raw.items() if isinstance(v, dict)]


def select_release(data: dict[str, Any], target: str | None = None) -> tuple[str, dict[str, Any]]:
    items = _release_items(data)
    if target is None:
        if not items:
            raise ConfigError("release table is empty")
        return items[0]
    for name, value in items:
        aliases = {name, str(value.get("checkpoint", "")), str(value.get("slug", ""))}
        if target in aliases:
            return name, value
    raise ConfigError(f"release {target!r} not found")


def expected_hashes(release: dict[str, Any]) -> dict[str, str]:
    hashes = release.get("hashes") or {k: release[k] for k in ("gt.idx", "gt98.vol", "gt97.vol", "shop") if k in release}
    mapping = {"idx": "gt.idx", "gt98": "gt98.vol", "gt97": "gt97.vol", "shop": "shop"}
    out: dict[str, str] = {}
    for key, value in hashes.items():
        out[mapping.get(key, key)] = str(value).lower()
    return out


def status(target_root: str | Path, target: str | None = None, cfg: Config | None = None) -> dict[str, Any]:
    cfg = cfg or get_config()
    data = load_releases(cfg.overlay.releases)
    name, release = select_release(data, target)
    root = Path(target_root)
    candidates = {
        "gt.idx": root / CONTENTS_REL / "gt.idx",
        "gt98.vol": root / CONTENTS_REL / "gt98.vol",
        "gt97.vol": root / CONTENTS_REL / "gt97.vol",
        "shop": root / SHOP_REL,
    }
    expected = expected_hashes(release)
    rows = []
    ok = True
    for key, path in candidates.items():
        wanted = expected.get(key)
        if wanted is None:
            continue
        found = _sha256_file(path) if path.is_file() else None
        match = found == wanted
        ok &= match
        rows.append({"file": key, "path": str(path), "expected": wanted, "actual": found, "match": match})
    return {"release": name, "target_root": str(root), "read_only": True, "ok": ok, "files": rows}


def rehearse(target_root: str | Path, target: str | None = None, cfg: Config | None = None) -> dict[str, Any]:
    """Verify a release on a temporary copy; the live target is never modified."""
    cfg = cfg or get_config()
    live = status(target_root, target, cfg)
    if not live["ok"]:
        raise ConfigError("rehearsal requires the live/selected target to match the release table first")
    root = Path(target_root)
    relative = {"gt.idx": CONTENTS_REL / "gt.idx", "gt98.vol": CONTENTS_REL / "gt98.vol",
                "gt97.vol": CONTENTS_REL / "gt97.vol", "shop": SHOP_REL}
    with tempfile.TemporaryDirectory(prefix="gtcm-overlay-rehearsal-") as tmp:
        trial = Path(tmp)
        for row in live["files"]:
            rel = relative[row["file"]]
            dest = trial / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, dest)
        checked = status(trial, target, cfg)
        if not checked["ok"]:
            raise ConfigError("temporary copy rehearsal failed verification")
    after = status(target_root, target, cfg)
    if not after["ok"]:
        raise ConfigError("live target changed during rehearsal (unexpected)")
    return {
        "release": checked["release"],
        "target_root": str(root),
        "read_only": True,
        "temporary_copy": True,
        "rehearsal": True,
        "live_untouched": True,
        "ok": checked["ok"] and after["ok"],
        "files": checked["files"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "rehearse"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--target", help="release name or checkpoint alias")
        cmd.add_argument("--target-root", type=Path, help="installed target directory (read-only)")
        cmd.add_argument("--releases", type=Path, help="overlay release table path")
        cmd.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    cfg = get_config()
    if args.releases:
        cfg.overlay.releases = args.releases.resolve()
    target_root = args.target_root or cfg.rygt.root
    if target_root is None:
        print("error: --target-root or [rygt] root is required", file=sys.stderr)
        return 2
    try:
        result = rehearse(target_root, args.target, cfg) if args.command == "rehearse" else status(target_root, args.target, cfg)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        by_name = {row["file"]: row for row in result["files"]}
        vol = (by_name.get("gt98.vol", {}).get("actual") or "")[:8]
        idx = (by_name.get("gt.idx", {}).get("actual") or "")[:8]
        prefix = "Rehearsal (temp copy, live untouched)" if args.command == "rehearse" else "Current"
        print(f"{prefix}: {result['release']} ({vol} / {idx})  {result['target_root']}")
        for row in result["files"]:
            state = "OK" if row["match"] else f"MISMATCH expected {row['expected']} got {row['actual']}"
            print(f"  {row['file']}: {state}")
        print("status:", "match" if result["ok"] else "mismatch")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
