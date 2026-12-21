# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Local workspace layout helpers (non-public data stays outside Git)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .config import Config, ConfigError, get_config


def layout(cfg: Config | None = None) -> dict[str, Path]:
    cfg = cfg or get_config()
    data = cfg.workspace.data
    mk = data / "modkit"
    return {
        "root": cfg.workspace.root,
        "data": data,
        "ir": mk / "ir",
        "batch_ir": mk / "build/gt7/batch/ir",
        "batch_ir_turbo": mk / "build/gt7/batch/ir-turbo",
        "registry": cfg.registry.dir,
        "gt5_cache": cfg.gt5.cache_dir or (mk / "cache/gt5"),
        "build": cfg.build.dir,
        "diagnostics": cfg.workspace.diagnostics,
        "checkpoints": cfg.checkpoints.dir,
        "catalog": cfg.paths.catalog,
        "runtime_pack": cfg.runtime.pack,
        "packs": cfg.packs.dir,
        "screenshots": cfg.workspace.screenshots,
        "logs": cfg.workspace.logs,
        "baselines": cfg.workspace.baselines,
        "local_docs": cfg.workspace.local_docs,
        "overlay_releases": cfg.overlay.releases,
    }


def init_workspace(cfg: Config | None = None, *, create: bool = False) -> dict[str, Path]:
    """Return the workspace layout; optionally create public output directories.

    Source-compat data roots are never created or modified from here.
    """
    cfg = cfg or get_config()
    paths = layout(cfg)
    if create:
        for key in ("root", "screenshots", "logs", "baselines"):
            paths[key].mkdir(parents=True, exist_ok=True)
        for key in ("ir", "registry", "batch_ir", "batch_ir_turbo", "build", "checkpoints"):
            if not (cfg.workspace.compat and cfg.workspace.data in paths[key].parents):
                paths[key].mkdir(parents=True, exist_ok=True)
        if cfg.gt5.cache_dir is not None and not (
            cfg.workspace.compat and cfg.workspace.data in cfg.gt5.cache_dir.parents
        ):
            cfg.gt5.cache_dir.mkdir(parents=True, exist_ok=True)
        packs = cfg.packs.dir
        if not (cfg.workspace.compat and cfg.workspace.data in packs.parents):
            packs.mkdir(parents=True, exist_ok=True)
    return paths


def require_writable_target(path: str | Path, cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    try:
        return cfg.ensure_output_path(path)
    except ConfigError:
        raise


ESSENTIAL_CHECKPOINT_DIRS = ("SixSignals", "SixOptics", "wheel-motion")
ESSENTIAL_SOURCE_DIRS = (
    "modkit/ir",
    "modkit/build/gt7/batch/ir",
    "modkit/build/gt7/batch/ir-turbo",
    "modkit/registry",
    "modkit/build/gt7/diagnostics/wheel-motion",
)
ESSENTIAL_SOURCE_FILES = (
    "modkit/build/gt7/deploy_manifest.json",
    "modkit/build/gt7/factory_colors.csv",
    "modkit/build/gt7/native_race_sizes.csv",
    "modkit/build/gt7/stock_queue.csv",
    "modkit/build/gt7/vacant_slots_cache.json",
    "modkit/build/gt7/diagnostics/runtime-v1.zip",
    "modkit/cache/gt5/gtvol_files.txt",
    "modkit/cache/gt5/vol_meta.json",
    "cars/catalog.json",
)
ESSENTIAL_CACHE_DIRS = (
    "modkit/cache/gt5/raw",
    "modkit/cache/gt5/stock-pdipfs",
    "modkit/cache/gt5/base-alias",
)
ESSENTIAL_SOURCE_GLOBS = (
    "modkit/build/gt7/batch_*.csv",
    "modkit/cache/gt5/pdipfs-*.txt",
)
MINIMAL_SOURCE_DIRS = ("modkit/ir", "modkit/registry")
MINIMAL_SOURCE_FILES = (
    "modkit/build/gt7/diagnostics/runtime-v1.zip",
    "cars/catalog.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _normalize_rel(value: str) -> str:
    if value.strip() in (".", "./"):
        return "."
    text = value.replace("\\", "/").lstrip("/")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ConfigError(f"Unsafe workspace-relative path: {value!r}")
    return "/".join(parts)


class _Plan:
    def __init__(self, source_data: Path, profile: str):
        self.source_data = source_data
        self.profile = profile
        self.files: list[str] = []
        self.missing: list[str] = []
        self.blocked: list[dict] = []
        self._seen: set[str] = set()

    def add_file(self, rel: str) -> None:
        rel = _normalize_rel(rel)
        if rel in self._seen:
            return
        path = self.source_data / rel
        try:
            if not path.is_file():
                self.missing.append(rel)
                return
        except OSError as exc:
            self.blocked.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            return
        self._seen.add(rel)
        self.files.append(rel)

    def add_tree(self, rel: str) -> None:
        rel = _normalize_rel(rel)
        base = self.source_data / rel
        try:
            if base.is_file():
                self.add_file(rel)
                return
            if not base.is_dir():
                self.missing.append(rel)
                return
        except OSError as exc:
            self.blocked.append({"path": str(base), "error": f"{type(exc).__name__}: {exc}"})
            return

        def onerror(exc):
            self.blocked.append({"path": str(getattr(exc, "filename", base)),
                                 "error": f"{type(exc).__name__}: {exc}"})

        for dirpath, dirnames, filenames in os.walk(base, onerror=onerror):
            dirnames.sort()
            filenames.sort()
            for filename in filenames:
                path = Path(dirpath) / filename
                try:
                    rel_file = path.relative_to(self.source_data).as_posix()
                except ValueError:
                    continue
                if rel_file not in self._seen:
                    self._seen.add(rel_file)
                    self.files.append(rel_file)

    def add_glob(self, pattern: str) -> None:
        for path in sorted(self.source_data.glob(pattern)):
            if path.is_file():
                self.add_file(path.relative_to(self.source_data).as_posix())


def _build_plan(source_data: Path, profile: str) -> _Plan:
    plan = _Plan(source_data, profile)
    if profile == "minimal":
        for rel in MINIMAL_SOURCE_DIRS:
            plan.add_tree(rel)
        for rel in MINIMAL_SOURCE_FILES:
            plan.add_file(rel)
        return plan
    if profile == "full":
        plan.add_tree(".")
        return plan
    # essential
    for rel in ESSENTIAL_SOURCE_DIRS:
        plan.add_tree(rel)
    for name in ESSENTIAL_CHECKPOINT_DIRS:
        plan.add_tree(f"modkit/checkpoints/gt7/{name}")
    for rel in ESSENTIAL_CACHE_DIRS:
        plan.add_tree(rel)
    for rel in ESSENTIAL_SOURCE_FILES:
        plan.add_file(rel)
    for pattern in ESSENTIAL_SOURCE_GLOBS:
        plan.add_glob(pattern)
    # Copy only the small six-car shop JSON files from the dedicated checkpoint
    # directory; the full wheel-motion diagnostics tree is already included.
    for suffix in ("", ".bak"):
        plan.add_file(
            "modkit/build/gt7/diagnostics/Six1/data/CUSA24769/gt7offline/shop_catalog_1710.json" + suffix
        )
    # Follow the active run and its base run recorded in batch.json.
    manifest_path = source_data / "modkit/build/gt7/deploy_manifest.json"
    run_ids: list[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if isinstance(manifest.get("batch_run"), str):
            run_ids.append(manifest["batch_run"])
    except (OSError, ValueError):
        pass
    seen_runs: set[str] = set()
    index = 0
    while index < len(run_ids):
        run_id = run_ids[index]
        index += 1
        if not run_id or run_id in seen_runs:
            continue
        seen_runs.add(run_id)
        run_rel = f"modkit/build/gt7/batch/runs/{run_id}"
        batch_json = source_data / run_rel / "batch.json"
        try:
            if batch_json.is_file():
                plan.add_file(f"{run_rel}/batch.json")
                data = json.loads(batch_json.read_text(encoding="utf-8-sig"))
                base = data.get("base_run")
                if isinstance(base, str) and base:
                    run_ids.append(base)
        except OSError as exc:
            plan.blocked.append({"path": str(batch_json), "error": f"{type(exc).__name__}: {exc}"})
        preview_dir = source_data / run_rel / "preview"
        if preview_dir.exists():
            plan.add_tree(f"{run_rel}/preview")
    return plan


def _map_old_path(value: str, source_data: Path, dest_data: Path) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        candidate = Path(value)
        rel = candidate.resolve().relative_to(source_data.resolve())
    except (OSError, ValueError):
        try:
            rel = Path(os.path.normpath(value)).relative_to(Path(os.path.normpath(str(source_data))))
        except ValueError:
            return None
    target = (dest_data / rel).resolve()
    return target if target.exists() else None


def _rebase_dest(dest_data: Path, source_data: Path, copied_rels: list[str]) -> list[dict]:
    rebuilt: dict[str, dict] = {}
    rebased: list[dict] = []
    manifest_paths = [
        dest_data / rel for rel in copied_rels
        if rel.endswith("/manifest.json") and (
            rel.startswith("modkit/ir/") or "/batch/ir/" in rel or "/batch/ir-turbo/" in rel
        )
    ]
    manifest_objects: dict[str, dict] = {}
    for path in sorted(manifest_paths):
        try:
            manifest_objects[str(path)] = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
    manifest_dirs = {Path(str(mp)).parent for mp in manifest_objects}
    materials_paths = [
        dest_data / rel for rel in copied_rels
        if rel.endswith("/geometry/materials.json") and (dest_data / rel).parent.parent in manifest_dirs
    ]
    for material_path in sorted(materials_paths):
        try:
            data = json.loads(material_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        before_hash = _sha256(material_path)
        changed = False
        for part_name, part in (data.get("parts") or {}).items():
            if not isinstance(part, dict) or "glb_file" not in part:
                continue
            old = part["glb_file"]
            new = _map_old_path(old, source_data, dest_data)
            if new is not None and str(new) != str(old):
                part["glb_file"] = str(new)
                rebased.append({"file": material_path.relative_to(dest_data).as_posix(),
                                "field": f"parts.{part_name}.glb_file",
                                "old": old, "new": str(new)})
                changed = True
        if changed:
            material_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            new_hash = _sha256(material_path)
            vehicle_manifest = material_path.parent.parent / "manifest.json"
            manifest_obj = manifest_objects.get(str(vehicle_manifest))
            if manifest_obj is not None and "geometry/materials.json" in manifest_obj.get("file_sha256", {}):
                manifest_obj["file_sha256"]["geometry/materials.json"] = new_hash
                rebuilt[str(vehicle_manifest)] = manifest_obj
            rebased.append({"file": material_path.relative_to(dest_data).as_posix(),
                            "field": "sha256", "old": before_hash, "new": new_hash})
    for manifest_path_str, data in manifest_objects.items():
        manifest_path = Path(manifest_path_str)
        before_hash = _sha256(manifest_path)
        changed = manifest_path_str in rebuilt
        summary = data.get("geometry_summary")
        if isinstance(summary, dict):
            for entry_name, entry in summary.items():
                if not isinstance(entry, dict) or "glb_file" not in entry:
                    continue
                old = entry["glb_file"]
                new = _map_old_path(old, source_data, dest_data)
                if new is not None and str(new) != str(old):
                    entry["glb_file"] = str(new)
                    rebased.append({"file": manifest_path.relative_to(dest_data).as_posix(),
                                    "field": f"geometry_summary.{entry_name}.glb_file",
                                    "old": old, "new": str(new)})
                    changed = True
        if changed:
            manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            rebased.append({"file": manifest_path.relative_to(dest_data).as_posix(),
                            "field": "sha256", "old": before_hash, "new": _sha256(manifest_path)})
    for rel in copied_rels:
        if not rel.endswith("/batch.json") or "/batch/runs/" not in rel:
            continue
        path = dest_data / rel
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        before_hash = _sha256(path)
        changed = False
        for car in data.get("cars", []) if isinstance(data.get("cars"), list) else []:
            if not isinstance(car, dict) or "path" not in car:
                continue
            old_path = car["path"]
            mapped = _map_old_path(old_path, source_data, dest_data)
            if mapped is not None:
                car["path"] = str(mapped)
                car["path_status"] = "rebased"
                rebased.append({"file": rel, "field": "cars[].path", "label": car.get("label"),
                                "old": old_path, "new": str(mapped), "status": "rebased"})
            else:
                car["path_status"] = "archived"
                rebased.append({"file": rel, "field": "cars[].path", "label": car.get("label"),
                                "old": old_path, "new": None, "status": "archived"})
            changed = True
        if changed:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            rebased.append({"file": rel, "field": "sha256", "old": before_hash, "new": _sha256(path)})
    for rel in copied_rels:
        if not rel.endswith("/report.json") or "/objects/" not in rel:
            continue
        path = dest_data / rel
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        old = data.get("source_manifest")
        mapped = _map_old_path(old, source_data, dest_data)
        if mapped is not None and str(mapped) != str(old):
            before_hash = _sha256(path)
            data["source_manifest"] = str(mapped)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            rebased.append({"file": rel, "field": "source_manifest", "old": old, "new": str(mapped)})
            rebased.append({"file": rel, "field": "sha256", "old": before_hash, "new": _sha256(path)})
    return rebased


def adopt(source: str | Path, dest: str | Path, *, profile: str = "essential",
          rebase_paths: bool = False, dry_run: bool = False, verify: bool = False,
          verify_only: bool = False, force: bool = False, links: tuple[str, ...] | list[str] = ()) -> dict:
    """Copy the selected read-only source subset into a workspace and verify hashes."""
    if profile not in {"essential", "minimal", "full"}:
        raise ConfigError(f"Unknown adopt profile {profile!r}")
    source_data = Path(source).expanduser().resolve()
    dest_root = Path(dest).expanduser().resolve()
    if not source_data.is_dir():
        raise ConfigError(f"source data root not found: {source_data}")
    dest_data = dest_root / "data"
    if _is_within(dest_data, source_data) or _is_within(source_data, dest_data):
        raise ConfigError("source data and destination data must not overlap")
    link_rels = sorted({_normalize_rel(item) for item in links})
    plan = _build_plan(source_data, profile)
    relinked: list[dict] = []
    to_copy: list[str] = []
    for rel in plan.files:
        linked = next((link for link in link_rels if rel == link or rel.startswith(link + "/")), None)
        if linked is not None:
            if not any(item["rel"] == linked for item in relinked):
                relinked.append({"rel": linked,
                                 "source": str(source_data / linked),
                                 "dest": str(dest_data / linked)})
            continue
        to_copy.append(rel)
    # Resolve and validate link junctions before any writes.
    for link in link_rels:
        if not (source_data / link).exists():
            raise ConfigError(f"link source not found: {source_data / link}")
        if os.name != "nt":
            raise ConfigError("--link junctions are supported on Windows only")
    blocked = list(plan.blocked)
    entries: list[dict] = []
    total_bytes = 0
    for rel in to_copy:
        try:
            stat = (source_data / rel).stat()
        except OSError as exc:
            blocked.append({"path": str(source_data / rel), "error": f"{type(exc).__name__}: {exc}"})
            continue
        total_bytes += stat.st_size
        entries.append({"rel": rel, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    report: dict = {
        "tool": "gt-car-museum workspace adopt",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source_data),
        "dest": str(dest_root),
        "profile": profile,
        "dry_run": dry_run,
        "rebase_paths": rebase_paths,
        "verify": verify,
        "verify_only": verify_only,
        "planned": {"files": len(entries), "bytes": total_bytes},
        "blocked": blocked,
        "missing": sorted(set(plan.missing)),
        "relinked": relinked,
        "copied": [],
        "skipped": [],
        "rebased": [],
        "errors": [],
    }
    if dry_run:
        report["ok"] = True
        return report
    if verify_only:
        bad = []
        rebased_hashes: dict[str, str] = {}
        previous_report = dest_root / "adopt-report.json"
        if previous_report.is_file():
            try:
                previous = json.loads(previous_report.read_text(encoding="utf-8"))
                if (Path(str(previous.get("source", ""))).resolve() == source_data
                        and Path(str(previous.get("dest", ""))).resolve() == dest_root):
                    for change in previous.get("rebased", []):
                        if change.get("field") == "sha256" and change.get("file") and change.get("new"):
                            rebased_hashes[change["file"]] = str(change["new"]).lower()
            except (OSError, ValueError):
                pass
        for item in entries:
            dest_file = dest_data / item["rel"]
            if not dest_file.is_file():
                bad.append({"rel": item["rel"], "error": "missing"})
                continue
            try:
                actual = _sha256(dest_file)
                expected = rebased_hashes.get(item["rel"]) or _sha256(source_data / item["rel"])
                if actual != expected:
                    bad.append({"rel": item["rel"], "error": "hash mismatch"})
            except OSError as exc:
                bad.append({"rel": item["rel"], "error": str(exc)})
        report["verify_only_errors"] = bad
        report["ok"] = not bad
        return report
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_data.mkdir(parents=True, exist_ok=True)
    for item in relinked:
        target = Path(item["dest"])
        if target.exists():
            if target.is_dir():
                report["skipped"].append({"rel": item["rel"], "reason": "junction target exists"})
                continue
            raise ConfigError(f"refusing to replace existing path with junction: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cmd", "/c", "mklink", "/J", str(target), item["source"]],
                       check=True, capture_output=True, text=True)
    copied_rels: list[str] = []
    for item in entries:
        rel = item["rel"]
        source_file = source_data / rel
        dest_file = dest_data / rel
        try:
            source_sha = _sha256(source_file)
            if dest_file.exists():
                if dest_file.is_file() and _sha256(dest_file) == source_sha:
                    report["skipped"].append({"rel": rel, "reason": "already_present"})
                    copied_rels.append(rel)
                    continue
                if not force:
                    raise ConfigError(f"destination exists with different content: {dest_file}")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, dest_file)
            dest_sha = _sha256(dest_file)
            if dest_sha != source_sha:
                raise ConfigError(f"copy verification failed for {rel}")
            report["copied"].append({"rel": rel, "bytes": item["bytes"], "sha256": source_sha})
            copied_rels.append(rel)
        except PermissionError as exc:
            blocked.append({"path": str(source_file), "error": f"{type(exc).__name__}: {exc}"})
        except (OSError, ConfigError) as exc:
            report["errors"].append({"rel": rel, "error": f"{type(exc).__name__}: {exc}"})
    if rebase_paths and not report["errors"]:
        report["rebased"] = _rebase_dest(dest_data, source_data, copied_rels)
    if verify and not report["errors"]:
        mismatches = []
        rebased_files = {entry["file"] for entry in report["rebased"] if entry.get("field") == "sha256"}
        for item in report["copied"]:
            if item["rel"] in rebased_files:
                continue
            dest_file = dest_data / item["rel"]
            try:
                if _sha256(dest_file) != item["sha256"]:
                    mismatches.append(item["rel"])
            except OSError:
                mismatches.append(item["rel"])
        report["verify_mismatches"] = mismatches
        if mismatches:
            report["errors"].append({"verify": "hash mismatches", "files": mismatches[:100]})
    # Rebased path targets must exist.
    rebase_bad = []
    for change in report["rebased"]:
        if change.get("field") == "sha256" or change.get("status") == "archived":
            continue
        new = change.get("new")
        if new is None:
            continue
        if change["field"].endswith(".glb_file") and not Path(new).is_file():
            rebase_bad.append({"file": change["file"], "field": change["field"], "new": new})
        if change["field"] == "cars[].path" and not Path(new).exists():
            rebase_bad.append({"file": change["file"], "field": change["field"], "new": new})
    if rebase_bad:
        report["errors"].append({"rebase_verify": rebase_bad[:100]})
    report["ok"] = not report["errors"]
    try:
        from .doctor import run_doctor
        from .config import load_config
        check_cfg = load_config(overrides={
            "workspace.root": str(dest_root),
            "workspace.data": str(dest_data),
            "workspace.compat": "false",
            "packs.dir": str(dest_root / "packs"),
        })
        checks = run_doctor(check_cfg)
        report["post_doctor"] = {
            "ok": not any(c.status == "error" for c in checks),
            "counts": {status: sum(c.status == status for c in checks)
                       for status in ("ok", "info", "warn", "error")},
        }
    except Exception as exc:
        report["post_doctor"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    report_path = dest_root / "adopt-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="modkit workspace", description="Inspect or adopt local workspace state.")
    sub = parser.add_subparsers(dest="action")
    info = sub.add_parser("info", help="show effective workspace layout")
    info.add_argument("--json", action="store_true")
    adopt_p = sub.add_parser("adopt", help="copy an essential/minimal/full subset into a workspace (hash-verified)")
    adopt_p.add_argument("--source", required=True, help="source data root (read-only)")
    adopt_p.add_argument("--dest", required=True, help="destination workspace root")
    adopt_p.add_argument("--profile", choices=("essential", "minimal", "full"), default="essential")
    adopt_p.add_argument("--rebase-paths", action="store_true", help="rewrite whitelisted path fields after copy")
    adopt_p.add_argument("--dry-run", action="store_true", help="report the plan without writing")
    adopt_p.add_argument("--verify", action="store_true", help="re-hash destination files after copy")
    adopt_p.add_argument("--verify-only", action="store_true", help="verify an existing destination without copying")
    adopt_p.add_argument("--force", action="store_true", help="overwrite differing destination files")
    adopt_p.add_argument("--link", action="append", default=[], metavar="REL", help="create NTFS junction for source-relative subtree")
    args = parser.parse_args(argv)
    if args.action == "adopt":
        try:
            report = adopt(args.source, args.dest, profile=args.profile, rebase_paths=args.rebase_paths,
                           dry_run=args.dry_run, verify=args.verify, verify_only=args.verify_only,
                           force=args.force, links=args.link)
        except (ConfigError, OSError, subprocess.CalledProcessError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.dry_run or args.verify_only:
            summary = {k: report.get(k) for k in ("profile", "source", "dest", "dry_run", "verify_only",
                                                  "planned", "blocked", "missing", "relinked", "ok",
                                                  "verify_only_errors", "errors") if k in report}
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(json.dumps({k: report.get(k) for k in (
                "ok", "profile", "source", "dest", "planned", "report_path", "post_doctor")}, ensure_ascii=False, indent=2))
            print(f"copied={len(report['copied'])} skipped={len(report['skipped'])} "
                  f"blocked={len(report['blocked'])} relinked={len(report['relinked'])} "
                  f"rebased={len(report['rebased'])} errors={len(report['errors'])}")
        return 0 if report.get("ok") else 1
    if args.action is None or args.action == "info":
        cfg = get_config()
        if getattr(args, "json", False):
            print(json.dumps({k: str(v) for k, v in layout(cfg).items()}, indent=2))
        else:
            print(workspace_summary(cfg))
        return 0
    parser.error(f"unknown workspace action {args.action!r}")
    return 2


def workspace_summary(cfg: Config | None = None) -> str:
    cfg = cfg or get_config()
    lines = [
        f"workspace root: {cfg.workspace.root}",
        f"data root: {cfg.workspace.data}",
        f"compat (read-only source): {cfg.workspace.compat}",
        f"packs: {cfg.packs.dir} (default {cfg.packs.default_pack})",
        f"build: {cfg.build.dir}",
        f"plaintext archive: {cfg.gt7.plaintext_archive}",
    ]
    if cfg.config_file:
        lines.append(f"config: {cfg.config_file}")
    else:
        lines.append("config: built-in defaults / environment")
    return "\n".join(lines)
