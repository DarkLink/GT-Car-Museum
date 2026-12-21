# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Declarative normalization and comparison helpers for parity checks.

Only fields explicitly listed here are normalized. Payload bytes, pack text,
localization strings, slots/model codes, and L1 hashes are never normalized.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any
import zipfile


def _drop_keys(value: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in value.items() if k not in keys}


def normalize_deploy_manifest(value: dict[str, Any]) -> dict[str, Any]:
    """Remove environment-bound overlay paths and run id, keeping content hashes."""
    out = _drop_keys(value, ("overlay_idx", "overlay_vol", "batch_run"))
    # Public PVFS-only fields are reported separately rather than compared to
    # old encrypted-container fields.
    for key in list(out):
        if key.startswith(("pvfs_", "plaintext_")):
            out.pop(key)
    return out


def normalize_batch(value: dict[str, Any]) -> dict[str, Any]:
    """Normalize cache keys, run ids, and absolute artifact paths in batch.json."""
    out = _drop_keys(value, ("compiler", "base_run", "batch_run", "run_id", "started_at", "finished_at"))
    cars = []
    for item in out.get("cars", []):
        if isinstance(item, dict):
            copy = _drop_keys(item, ("key",))
            if "path" in copy:
                copy["path"] = "<artifact>"
            cars.append(copy)
        else:
            cars.append(item)
    out["cars"] = cars
    if isinstance(out.get("volume"), dict):
        volume = dict(out["volume"])
        # Old encrypted container hashes are compared only in private-layer
        # evidence; public PVFS output is compared structurally.
        volume.pop("sha256", None)
        out["volume"] = volume
    return out


def normalize_report(value: dict[str, Any]) -> dict[str, Any]:
    out = _drop_keys(value, ("key",))
    if "source_manifest" in out:
        out["source_manifest"] = "<ir>/manifest.json"
    return out


def normalize_ir_manifest(value: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(value))
    summary = out.get("geometry_summary")
    if isinstance(summary, dict):
        for entry in summary.values():
            if isinstance(entry, dict) and "glb_file" in entry:
                entry["glb_file"] = Path(str(entry["glb_file"])).name
    return out


def normalize_materials(value: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(value))
    for entry in (out.get("parts") or {}).values():
        if isinstance(entry, dict) and "glb_file" in entry:
            entry["glb_file"] = Path(str(entry["glb_file"])).name
    return out


def normalize_json_value(value: Any) -> Any:
    """Recursively normalize JSON numbers to a comparable canonical form."""
    if isinstance(value, dict):
        return {str(k): normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_json_value(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(normalize_json_value(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def zip_entries(path: str | Path) -> list[tuple[str, str]]:
    """Return (entry name, content SHA-256) in archive order."""
    with zipfile.ZipFile(path) as archive:
        return [
            (info.filename, hashlib.sha256(archive.read(info)).hexdigest())
            for info in archive.infolist()
            if not info.is_dir()
        ]


def sqlite_logical(path: str | Path) -> dict[str, dict[str, Any]]:
    """Return tables, columns, and sorted logical rows without page-layout noise."""
    connection = sqlite3.connect(str(path))
    try:
        cursor = connection.cursor()
        tables = [row[0] for row in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )]
        result: dict[str, dict[str, Any]] = {}
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            columns = [row[1] for row in cursor.execute(f"PRAGMA table_info({quoted})")]
            rows = cursor.execute(f"SELECT * FROM {quoted}").fetchall()
            rows.sort(key=lambda row: tuple("" if cell is None else str(cell) for cell in row))
            result[table] = {"columns": columns, "rows": [list(row) for row in rows]}
        return result
    finally:
        connection.close()


def csv_rows(path: str | Path) -> list[list[str]]:
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def normalize_object(kind: str, value: Any) -> Any:
    handlers = {
        "deploy_manifest": normalize_deploy_manifest,
        "batch": normalize_batch,
        "report": normalize_report,
        "ir_manifest": normalize_ir_manifest,
        "materials": normalize_materials,
        "json": normalize_json_value,
    }
    try:
        handler = handlers[kind]
    except KeyError as exc:
        raise ValueError(f"Unknown normalization kind {kind!r}") from exc
    return handler(value)


def compare(kind: str, left: Any, right: Any) -> tuple[bool, str]:
    a = canonical_json(normalize_object(kind, left))
    b = canonical_json(normalize_object(kind, right))
    if a == b:
        return True, "equal"
    # Provide a small deterministic description without dumping proprietary data.
    return False, f"differs (left {len(a)} chars, right {len(b)} chars)"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Normalize or compare parity JSON artifacts")
    sub = parser.add_subparsers(dest="command", required=True)
    norm = sub.add_parser("normalize", help="print normalized JSON")
    norm.add_argument("path", type=Path)
    norm.add_argument("--kind", default="json", choices=(
        "json", "deploy_manifest", "batch", "report", "ir_manifest", "materials"))
    run = sub.add_parser("run", help="compare two JSON artifacts after normalization")
    run.add_argument("left", type=Path)
    run.add_argument("right", type=Path)
    run.add_argument("--kind", default="json", choices=(
        "json", "deploy_manifest", "batch", "report", "ir_manifest", "materials"))
    args = parser.parse_args(argv)
    if args.command == "normalize":
        value = normalize_object(args.kind, _load_json(args.path))
        print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    ok, message = compare(args.kind, _load_json(args.left), _load_json(args.right))
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
