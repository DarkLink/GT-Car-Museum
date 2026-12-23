# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Build non-admissible GT4 source bundles for inspection and target research."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

from PIL import Image

from modkit.config import get_config

from .archive import archive, digest
from .car4 import fields
from .geometry import export_model
from .model_tool import tex1
from .specdb import identifier, normalized_physics, read_record


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _convert(folder, inventory, tool):
    models, issues = {}, []
    total = Counter()
    code = inventory["model_code"]
    for tier, car in inventory["car4"].items():
        name = f"car/{tier}/{code}"
        data = (folder / "source" / name).read_bytes()
        inventory["files"][name]["conversion"] = "CAR4 metadata and shape inspection"
        for role, section in car["sections"].items():
            if "mdls_bytes" not in section:
                if role not in ("info", "collision", "body_patch", "wheel_patch"):
                    issues.append(f"{tier}/{role} retained with unrecognized format")
                continue
            off = section["offset"]
            key = f"{tier}/{role}"
            model = data[off:off + section["mdls_bytes"]]
            path = folder / "geometry" / f"{key}.glb"
            try:
                entry = export_model(model, path, folder / "textures" / key, tier, role, tool)
            except ValueError as exc:
                issues.append(f"{key}: {exc}")
                models[key] = dict(status="unresolved", reason=str(exc))
                continue
            total.update(entry["coverage"])
            models[key] = entry
            issues.extend(f"{key}: {msg}" for msg in entry["issues"])
            if path.is_file():
                entry["file"] = path.relative_to(folder).as_posix()
                entry["status"] = "inspection"
            else:
                entry["status"] = "unresolved"
    if not total["triangles_decoded"]:
        raise ValueError("GT4 source contains no decodable geometry")
    for name, entry in inventory["files"].items():
        if not name.startswith("piece/") or not tool:
            continue
        data = (folder / "source" / name).read_bytes()
        if data[:4] != b"Tex1":
            issues.append(f"{name}: unknown image format")
            continue
        count, = fields(data, 20, "H")
        try:
            if not count:
                raise ValueError("Empty Tex1")
            destination = folder / "media" / Path(name).parent.name
            tex1(tool, data, count, destination)
            entry["conversion"] = "Tex1 PNG inspection"
            for index in range(count):
                with Image.open(destination / f"{index}.png") as image:
                    if image.getcolors(maxcolors=1):
                        issues.append(f"{name} image {index}: single color, thumbnail unresolved")
        except (OSError, ValueError):
            issues.append(f"{name}: incomplete Tex1 dump")
    return models, dict(total), issues


def _build(folder, source, db, label, tool):
    record = read_record(db, label)
    inventory = archive(source, db, record, folder / "source")
    if read_record(folder / "source" / "specdb.sqlite", label) != record:
        raise ValueError("GT4 database changed during archival")
    physics = normalized_physics(record)
    items = record["variants"]["american"]
    write_json(folder / "physics.json", physics)
    write_json(folder / "localization.json", {"names": record["names"]})
    write_json(folder / "variations.json", dict(count=len(items), items=items, default_status="unresolved",
                                                links=record["variation_links"], locales=record["variants"]))
    models, totals, issues = _convert(folder, inventory, tool)
    issues.extend(f"Missing CAR_NAME_{locale} row" for locale, name in record["names"].items() if name is None)
    write_json(folder / "source_inventory.json", inventory)
    write_json(folder / "geometry" / "materials.json", {"models": models})
    unresolved = [
        "Model commands, transforms, active LODs, motion and conditional draws",
        "Pat0 palettes, default color, texture selection, alpha and blend state",
        "Wheel and tire scale, axle transforms and brake attachment",
        "Lamp channels, effects, driver, cameras, displays and cockpit routing",
        "Audio bank activation and target conversion",
        "GT7 parts, physics units, maker mapping, thumbnails and target allocation",
    ]
    if physics["chassis"]["topology"] != "four_wheels":
        unresolved.append("Wheel layout has no verified GT7 four-corner mapping")
    manifest = dict(
        ir_version="gt4-inspection-1", source_gen="gt4", source_build=record["build"], museum_uid="gt4:" + label,
        orig_car_id=physics["car_id"], orig_label=label, orig_model_code=record["model_code"],
        source_inventory="source_inventory.json", export_status="partial", admissible=False,
        geometry_summary=totals, unresolved=unresolved, conversion_issues=issues,
        model_tool_sha256=digest(tool) if tool else None,
        file_sha256={p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()},
    )
    write_json(folder / "manifest.json", manifest)


def verify_archive(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    inventory = json.loads((folder / "source_inventory.json").read_text(encoding="utf-8"))
    files = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*")
             if p.is_file() and p != folder / "manifest.json"}
    if files != manifest["file_sha256"] or manifest["admissible"] is not False:
        raise ValueError("Invalid GT4 inspection archive")
    if {k[7:]: v for k, v in files.items() if k.startswith("source/")} != {
            k: v["sha256"] for k, v in inventory["files"].items()}:
        raise ValueError("GT4 inventory mismatch")
    return manifest


def export_vehicle(source, db, label, output, tool=None):
    source, db, output = source.resolve(strict=True), db.resolve(strict=True), output.resolve()
    if tool is not None:
        tool = tool.resolve(strict=True)
    target = output / identifier(label)
    if target.exists() or target.is_symlink():
        raise ValueError(f"Refusing to overwrite {target}, use a fresh GT4 inspection root")
    if output.is_relative_to(source) or source.is_relative_to(target) or target.is_reserved():
        raise ValueError("Use a separate GT4 output directory outside the source tree")
    output.mkdir(parents=True, exist_ok=True)
    # Inherit the destination ACL. Windows retains the private ACL of a
    # TemporaryDirectory's children even after moving them into the workspace.
    staging = output / f".gt4-{uuid4().hex}.tmp"
    staging.mkdir()
    try:
        _build(staging, source, db, label, tool)
        manifest = verify_archive(staging)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gen", choices=("gt4",), default="gt4")
    parser.add_argument("--cars", nargs="+", required=True, help="GT4 GENERIC_CAR labels")
    parser.add_argument("--source-root", required=True, type=Path, help="extracted GT4 volume directory")
    parser.add_argument("--specdb", required=True, type=Path, help="GTSpecDB.Sqlite export")
    parser.add_argument("--model-tool", type=Path, help="optional GTPS2ModelTool executable for texture extraction")
    parser.add_argument("--ir-root", type=Path, required=True, help="fresh GT4 inspection root, separate from GT5/GT6")
    args = parser.parse_args(argv)
    cfg = get_config()
    output = cfg.ensure_output_path(args.ir_root.resolve(), label="GT4 inspection root")
    if any(output.is_relative_to(path.resolve()) for path in cfg.ir.roots):
        raise ValueError("Use a separate GT4 inspection root")
    for label in args.cars:
        try:
            result = export_vehicle(args.source_root, args.specdb, label, output, args.model_tool)
        except (sqlite3.Error, OSError, KeyError) as exc:
            raise ValueError(f"Cannot export GT4 {label}: {exc}") from exc
        print(f"{result['museum_uid']} -> {output / label} (partial, GT7 admission blocked) "
              f"{result['geometry_summary']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
