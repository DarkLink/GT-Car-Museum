# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Generic loader for local, non-public reference packs.

A pack is a directory containing ``pack.json`` (pack_id, schema_version,
files, files_sha256) plus JSON data files. Packs hold vehicle-specific names,
texts, brand facts, dealer-slot tables, and reference values that must not be
committed to the public repository. Public tests and examples use synthetic
packs only.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from .config import Config, get_config


class PackError(RuntimeError):
    """Invalid reference pack."""


class PackMissingError(PackError):
    """Reference pack or one of its data files is not available."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_digest(files_sha256: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(files_sha256, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Pack:
    root: Path
    manifest: dict[str, Any]

    @property
    def pack_id(self) -> str:
        return str(self.manifest["pack_id"])

    @property
    def content_sha256(self) -> str:
        return content_digest(self.manifest["files_sha256"])

    def path(self, name: str) -> Path:
        if name not in self.manifest["files"]:
            raise PackMissingError(f"pack {self.pack_id!r} does not provide {name}")
        target = (self.root / name).resolve()
        if not target.is_relative_to(self.root.resolve()):
            raise PackError(f"unsafe pack member {name!r}")
        return target

    def load_json(self, name: str) -> Any:
        target = self.path(name)
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PackError(f"cannot read pack member {name}: {exc}") from exc

    def dealer_intros(self) -> dict[str, Any]:
        data = self.load_json("dealer_intros.json")
        for key in ("brand", "used"):
            if key not in data:
                raise PackError("dealer_intros.json missing brand/used")
        return data

    def vehicle_history(self) -> dict[str, Any]:
        data = self.load_json("vehicle_history.json")
        if "dialogue" not in data:
            raise PackError("vehicle_history.json missing dialogue")
        return data["dialogue"]

    def compile_gt7(self) -> dict[str, Any]:
        data = self.load_json("compile_gt7.json")
        if not isinstance(data.get("cars"), dict):
            raise PackError("compile_gt7.json missing cars")
        return data

    def brands(self) -> dict[str, Any]:
        return self.load_json("brands.json")

    def localization(self) -> dict[str, Any]:
        return self.load_json("localization.json")

    def dealer_slots(self) -> dict[str, Any]:
        return self.load_json("dealer_slots.json")

    def vehicles(self) -> dict[str, Any]:
        return self.load_json("vehicles.json")

    def six_car(self) -> dict[str, Any]:
        return self.load_json("six_car.json")

    def test_expectations(self) -> dict[str, Any]:
        return self.load_json("tests_text_expectations.json")

    def provenance(self) -> dict[str, Any]:
        return self.load_json("provenance.json")


def validate_pack_directory(directory: str | Path) -> Pack:
    root = Path(directory).resolve()
    manifest_path = root / "pack.json"
    if not manifest_path.is_file():
        raise PackMissingError(f"pack.json not found in {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackError(f"invalid pack.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise PackError("pack.json must be an object")
    for key in ("pack_id", "schema_version", "files", "files_sha256"):
        if key not in manifest:
            raise PackError(f"pack.json missing {key}")
    if manifest["schema_version"] != "0.1":
        raise PackError(f"unsupported pack schema_version {manifest['schema_version']!r}")
    files = manifest["files"]
    hashes = manifest["files_sha256"]
    if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        raise PackError("pack.json files must be a non-empty list of names")
    if not isinstance(hashes, dict) or set(hashes) != set(files):
        raise PackError("pack.json files_sha256 must cover exactly the files list")
    for name in files:
        if Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
            raise PackError(f"unsafe pack member path {name!r}")
        target = root / name
        if not target.is_file():
            raise PackError(f"pack member missing: {name}")
        if _sha256_file(target) != str(hashes[name]).lower():
            raise PackError(f"pack member hash mismatch: {name}")
    expected = content_digest({k: str(v).lower() for k, v in hashes.items()})
    if "content_sha256" in manifest and str(manifest["content_sha256"]).lower() != expected:
        raise PackError("pack.json content_sha256 mismatch")
    return Pack(root=root, manifest=manifest)


def resolve_pack(reference_pack: str | Path | None = None, cfg: Config | None = None, *,
                 required: bool = True) -> Pack | None:
    """Resolve a pack from a path, pack id, or configured default."""
    cfg = cfg or get_config()
    try:
        if reference_pack is None or str(reference_pack) == "":
            target = cfg.packs.dir / cfg.packs.default_pack
        else:
            candidate = Path(reference_pack)
            if candidate.exists():
                target = candidate.parent if candidate.name == "pack.json" else candidate
            elif (cfg.packs.dir / str(reference_pack)).is_dir():
                target = cfg.packs.dir / str(reference_pack)
            else:
                target = candidate
        if not target.is_dir() or not (target / "pack.json").is_file():
            raise PackMissingError(
                f"reference pack not found at {target}; provide --reference-pack PATH or "
                "configure [packs] dir/default_pack"
            )
        return validate_pack_directory(target)
    except PackMissingError:
        if required:
            raise
        return None


def get_pack(reference_pack: str | Path | None = None, cfg: Config | None = None, *,
             required: bool = True) -> Pack | None:
    return resolve_pack(reference_pack, cfg, required=required)
