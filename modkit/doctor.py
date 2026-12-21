# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Environment and workspace diagnostics with actionable messages."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

from . import __version__
from .config import Config, get_config, is_within
from .packs import PackError, get_pack


@dataclass
class Check:
    name: str
    status: str  # ok | info | warn | error
    detail: str


REQUIRED_PACKAGES = ("numpy", "Pillow", "pyzstd", "crcmod", "texture2ddecoder")


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _font_candidates() -> list[Path]:
    windir = os.environ.get("WINDIR")
    return [Path(windir) / "Fonts/arialbd.ttf"] if windir else []


def run_doctor(cfg: Config | None = None, *, redact: bool = False) -> list[Check]:
    cfg = cfg or get_config()
    checks: list[Check] = []
    checks.append(Check("version", "ok", f"gt-car-museum {__version__}"))
    checks.append(Check("platform", "ok" if sys.platform == "win32" else "warn",
                        f"{platform.platform()} / Python {platform.python_version()}"))
    if sys.version_info[:3] == (3, 12, 10):
        checks.append(Check("python", "ok", "Python 3.12.10 (baseline)"))
    elif sys.version_info[:2] == (3, 12):
        checks.append(Check("python", "warn", f"Python {platform.python_version()} (baseline tested 3.12.10)"))
    else:
        checks.append(Check("python", "error", f"Python {platform.python_version()} unsupported; use 3.12.x"))
    for package in REQUIRED_PACKAGES:
        version = _version(package)
        if version:
            checks.append(Check(f"package:{package}", "ok", version))
        else:
            checks.append(Check(f"package:{package}", "error",
                                f"missing; install requirements.txt (pip install -r requirements.txt)"))

    cfg_label = str(cfg.config_file) if cfg.config_file else "defaults/environment"
    checks.append(Check("config", "ok", cfg_label))
    if cfg.workspace.root.exists():
        checks.append(Check("workspace", "ok", str(cfg.workspace.root)))
    else:
        checks.append(Check("workspace", "info",
                            f"not created yet: {cfg.workspace.root} (config init / create on first run)"))
    if cfg.workspace.data.exists():
        checks.append(Check("data", "ok", str(cfg.workspace.data)))
    else:
        checks.append(Check("data", "warn",
                            f"data root not present: {cfg.workspace.data}; user must prepare IR/cache/catalog"))
    if cfg.workspace.compat:
        unsafe = []
        for label, path in (("build.dir", cfg.build.dir), ("gt5.cache_dir", cfg.gt5.cache_dir),
                            ("packs.dir", cfg.packs.dir)):
            if path is not None and is_within(path, cfg.workspace.data):
                unsafe.append(f"{label}={path}")
        if unsafe:
            checks.append(Check("compat-readonly", "error",
                                "writable paths inside read-only compat data root: " + ", ".join(unsafe)))
        else:
            checks.append(Check("compat-readonly", "ok", "outputs redirected outside source data root"))
    else:
        checks.append(Check("mode", "info", "normal workspace mode (not compat)"))
    if cfg.overlay.allow_live_writes:
        checks.append(Check("overlay", "error", "overlay.allow_live_writes must stay false in the public layer"))
    else:
        checks.append(Check("overlay", "ok", "live writes disabled"))

    archive = cfg.gt7.plaintext_archive
    if archive is None:
        checks.append(Check("gt7.plaintext_archive", "info",
                            "not configured; needed for plaintext GT7 inputs (PVFS index + .raw volumes)"))
    elif not archive.is_file():
        checks.append(Check("gt7.plaintext_archive", "warn", f"configured path missing: {archive}"))
    else:
        try:
            with archive.open("rb") as stream:
                magic = stream.read(8)
        except OSError as exc:
            checks.append(Check("gt7.plaintext_archive", "error", str(exc)))
        else:
            if magic == b"PVFS\x01\r\n\x1a":
                checks.append(Check("gt7.plaintext_archive", "ok", f"PVFS index present: {archive.name}"))
            else:
                checks.append(Check("gt7.plaintext_archive", "error",
                                    "not a plaintext PVFS v1 index (encrypted containers are not supported)"))
    for label, path in (("gt7.index", cfg.gt7.index), ("gt7.eboot", cfg.gt7.eboot)):
        if path is not None and path.is_file():
            checks.append(Check(label, "ok", "present (hash/binding only)"))
        elif path is not None:
            checks.append(Check(label, "warn", f"configured path missing: {path}"))

    try:
        pack = get_pack(cfg=cfg, required=True)
        if pack is not None:
            checks.append(Check("reference-pack", "ok",
                                f"{pack.pack_id} content_sha256={pack.content_sha256[:16]}..."))
    except (PackError, OSError) as exc:
        checks.append(Check("reference-pack", "info",
                            f"default pack unavailable ({exc}); public unit tests do not need a pack"))

    runtime = cfg.runtime.pack
    if runtime.is_file():
        checks.append(Check("runtime-pack", "ok", f"{runtime} ({runtime.stat().st_size} bytes)"))
    else:
        checks.append(Check("runtime-pack", "info",
                            f"not found: {runtime} (build it with `modkit runtime build --out PATH` from plaintext input)"))
    catalog = cfg.paths.catalog
    if catalog.is_file():
        checks.append(Check("catalog", "ok", f"{catalog} ({catalog.stat().st_size} bytes)"))
    else:
        checks.append(Check("catalog", "info",
                            f"not found: {catalog} (build with `modkit catalog build --out PATH`)"))

    if cfg.gt5.pdipfs_dir is None:
        checks.append(Check("gt5.pdipfs_dir", "info", "not configured (needed only for GT5 import)"))
    elif cfg.gt5.pdipfs_dir.is_dir():
        mod = cfg.gt5.pdipfs_dir.parent / "mod_installed.txt"
        before = cfg.gt5.pdipfs_dir.parent / "PDIPFS_before_mod"
        detail = "present" + (", mod_installed.txt" if mod.is_file() else ", mod_installed.txt MISSING")
        detail += (", PDIPFS_before_mod" if before.exists() else ", PDIPFS_before_mod MISSING")
        checks.append(Check("gt5.pdipfs_dir", "ok" if mod.is_file() and before.exists() else "warn", detail))
    else:
        checks.append(Check("gt5.pdipfs_dir", "warn", f"configured path missing: {cfg.gt5.pdipfs_dir}"))
    if cfg.gt5.vol_path is None:
        checks.append(Check("gt5.vol_path", "info", "not configured (needed when GT.VOL resources are not cached)"))
    elif cfg.gt5.vol_path.is_file():
        checks.append(Check("gt5.vol_path", "ok", f"present ({cfg.gt5.vol_path.stat().st_size} bytes)"))
    else:
        checks.append(Check("gt5.vol_path", "warn", f"configured path missing: {cfg.gt5.vol_path}"))
    if cfg.gt5.cache_dir is None or not cfg.gt5.cache_dir.exists():
        checks.append(Check("gt5.cache_dir", "info", f"cache not present yet: {cfg.gt5.cache_dir}"))
    else:
        checks.append(Check("gt5.cache_dir", "ok", str(cfg.gt5.cache_dir)))
    if cfg.gt5.key_dir is None:
        checks.append(Check("gt5.key_dir", "info", "not configured; user-supplied key.json lives outside the repo"))
    elif (cfg.gt5.key_dir / "key.json").is_file():
        checks.append(Check("gt5.key_dir", "ok", "user key.json present (not read by doctor)"))
    else:
        checks.append(Check("gt5.key_dir", "warn", "key.json not found in configured directory (external GTToolsSharp needs it)"))

    for label, path in (("tools.gttools", cfg.tools.gttools), ("tools.vgmstream", cfg.tools.vgmstream)):
        if path is None:
            checks.append(Check(label, "info", "not configured; required for GT5 extraction/audio paths"))
        elif path.is_file():
            checks.append(Check(label, "ok", path.name))
        else:
            checks.append(Check(label, "warn", f"configured path missing: {path}"))
    if cfg.tools.gttools is not None:
        dotnet = os.environ.get("DOTNET_ROOT") or "dotnet"
        checks.append(Check("dotnet", "info", f"GTToolsSharp needs .NET 10; verify with `{dotnet} --version`"))
    if any(path.is_file() for path in _font_candidates()):
        checks.append(Check("arialbd.ttf", "ok", "system Arial Bold found"))
    else:
        checks.append(Check("arialbd.ttf", "warn", "system Arial Bold not found; thumbnail rendering may fail"))
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable checks")
    parser.add_argument("--redact", action="store_true", help="redact local paths in text output")
    args = parser.parse_args(argv)
    checks = run_doctor(redact=args.redact)
    if args.json:
        print(json.dumps([asdict(c) for c in checks], ensure_ascii=False, indent=2))
    else:
        for check in checks:
            detail = check.detail
            if args.redact and ("/" in detail or "\\" in detail):
                detail = "<redacted local path>"
            print(f"[{check.status:5}] {check.name}: {detail}")
    return 1 if any(c.status == "error" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
