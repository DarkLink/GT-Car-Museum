# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Inventory source files from an already extracted GT4 tree, before conversion."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil

from .car4 import TIERS, read_car4
from .specdb import PART_TABLES, identifier, parts_list


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(root: Path, db: Path, record: dict, dest: Path) -> dict:
    root = root.resolve(strict=True)
    car, code = record["car"], record["model_code"]
    label = identifier(car["Label"])
    files, tiers, missing = {}, {}, []
    db_dir = f"specdb/{record['build']}"

    def add(name, basis, required=False, external=None):
        path = external if external is not None else (root / name).resolve()
        if external is None and not path.is_relative_to(root):
            raise ValueError(f"Source path escaped GT4 root: {name}")
        if not path.is_file():
            if required:
                raise FileNotFoundError(f"Missing required GT4 source {name}")
            missing.append(name)
            return False
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        sha = digest(path)
        shutil.copyfile(path, target)
        if digest(target) != sha:
            raise ValueError(f"Source archive mismatch for {name}")
        files[name] = dict(status="archived", sha256=sha, size=target.stat().st_size,
                           basis=basis, conversion="deferred", integrated=False)
        return True

    add("specdb.sqlite", "GTSpecDB.Sqlite snapshot", required=True, external=db)
    for path in sorted((root / db_dir).iterdir()):
        if path.is_file() and (path.suffix in (".dbt", ".idi", ".sdb") or path.name == "DISABLED_CAR"):
            add(f"{db_dir}/{path.name}", "source SpecDB tables and string pools", True)
    parts_name = f"{db_dir}/CARS/{car['RowId']:016X}"
    add(parts_name, "GENERIC_CAR.RowId", True)
    available = parts_list((dest / parts_name).read_bytes())
    found = {(PART_TABLES.get(p["table_id"]), p["row_id"]) for p in available}
    for table, part in record["parts"].items():
        if (table, part["RowId"]) not in found:
            raise ValueError(f"GT4 default {table} missing from CARS list")
    files[parts_name]["conversion"] = "parts directory"
    files["specdb.sqlite"]["conversion"] = "selected rows and references"
    tires = set()
    patches = {identifier(v["ColorPatchFileName"]) for rows in record["variants"].values() for v in rows}
    for tier in TIERS:
        name = f"car/{tier}/{code}"
        if add(name, "VARIATION.ModelCode", tier != "open" or bool(car["OpenModel"])):
            info = read_car4((dest / name).read_bytes())
            tiers[tier] = info
            tires.update(t for pair in info["tire_pairs"] for t in pair)
        add(f"wheel/{tier}/{code}", "same model code, external wheel candidate")
        if tier != "menu":
            for patch in sorted(patches):
                add(f"car/{tier}/{patch}.pat", "VARIATION.ColorPatchFileName")
    for tire in sorted(tires):
        for tier in ("menu", "lod"):
            add(f"tire/{tier}/{tire}", "CAR4 tire pair directory")
    for folder in ("car_logo", "car_logo2", "car_mini", "car_pict"):
        add(f"piece/{folder}/{label}.img", "GENERIC_CAR.Label")
    add(f"piece/wheel_mini/{code}.img", "VARIATION.ModelCode")
    sound = record["parts"]["ENGINE"]["soundNum"]
    if not isinstance(sound, int) or not 0 <= sound <= 99999:
        raise ValueError("Unrecognized GT4 sound bank number")
    for folder in sorted((root / "sound").iterdir()):
        if folder.is_dir():
            add(f"sound/{folder.name}/{sound:05d}", "ENGINE.soundNum candidate, activation unresolved")
    return dict(orig_label=label, model_code=code, source_build=record["build"], files=files, car4=tiers,
                parts=available, absent_candidates=missing, files_archived=len(files), integrated=0)
