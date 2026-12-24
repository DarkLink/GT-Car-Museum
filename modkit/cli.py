# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Command-line entry point for the public plaintext layer.

Subcommand modules retain their own argument parsers; this dispatcher handles
global configuration selection, ``config``/``doctor``/``packs``/``test`` and
forwards the remaining arguments to the owning module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .config import ConfigError, format_config, get_config, load_config, set_config, write_default_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="modkit", description="GT-Car-Museum public plaintext toolkit")
    parser.add_argument("--version", action="version", version=f"gt-car-museum {__version__}")
    parser.add_argument("--config", help="path to config.local.toml (otherwise GTCM_CONFIG or repository default)")
    parser.add_argument("--workspace", help="override workspace.root for this invocation")
    sub = parser.add_subparsers(dest="command")

    test = sub.add_parser("test", help="run synthetic unit or local integration tests")
    test.add_argument("mode", choices=("unit", "integration", "all"), nargs="?", default="unit")

    cfg = sub.add_parser("config", help="create or display configuration")
    cfg.add_argument("action", choices=("init", "show"))
    cfg.add_argument("--out", type=Path, help="target path for config init (default: repository config.local.toml)")
    cfg.add_argument("--force", action="store_true")
    cfg.add_argument("--json", action="store_true")

    sub.add_parser("doctor", help="check environment, tools, workspace, pack, and inputs")

    packs = sub.add_parser("packs", help="validate or show a local reference pack")
    packs.add_argument("action", choices=("validate", "show"))
    packs.add_argument("path", nargs="?", help="pack directory (default: configured default pack)")
    packs.add_argument("--json", action="store_true")

    for name, help_text in (
        ("registry", "build the cross-generation registry"),
        ("ir", "export vehicle IR or experimental source bundles"),
        ("queue", "scan stock vehicles and write stock queue CSV"),
        ("batch", "prepare selected vehicles and optional plaintext PVFS preview"),
        ("single", "compile one vehicle's loose models"),
        ("compile", "compile configured GT5 IR bundles into a plaintext GT7 preview"),
        ("six", "stage and verify a six-car plaintext PVFS preview"),
        ("gt4", "build a plaintext preview from admissible GT4 target IRs"),
        ("merge-previews", "merge imported cars from a solo preview into a base preview"),
        ("verify-preview", "read back and verify any plaintext GT7 preview"),
        ("state-audit", "read-only state and active-wing evidence"),
        ("audit-overlay", "compare two plaintext PVFS preview builds"),
        ("race-sizes", "measure native race/body sizes"),
        ("screen", "screen stock queue parts conversion"),
        ("runtime", "build a runtime layout archive"),
        ("catalog", "extract the minimal GT7 vehicle catalog"),
        ("overlay", "read-only overlay release status/rehearse"),
        ("parity", "normalize or compare parity JSON artifacts"),
        ("workspace", "inspect layout or adopt local workspace state"),
    ):
        sub.add_parser(name, help=help_text, add_help=False)
    return parser


def _packs_command(args, rest):
    from .packs import PackError, resolve_pack
    cfg = get_config()
    path = args.path if args.path else None
    try:
        pack = resolve_pack(path, cfg, required=True)
    except PackError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.action == "validate":
        print(f"OK {pack.pack_id} schema={pack.manifest['schema_version']} content_sha256={pack.content_sha256}")
        return 0
    value = {
        "root": str(pack.root),
        "pack_id": pack.pack_id,
        "content_sha256": pack.content_sha256,
        "files": pack.manifest["files"],
        "files_sha256": pack.manifest["files_sha256"],
    }
    print(json.dumps(value, indent=2) if args.json else "\n".join(
        [f"pack_id: {pack.pack_id}", f"root: {pack.root}", f"content_sha256: {pack.content_sha256}"]
        + [f"  {name}: {pack.manifest['files_sha256'][name]}" for name in pack.manifest["files"]]
    ))
    return 0


def _runtime_command(rest):
    from .config import get_config
    from .paths import binding_hashes, open_plaintext_vfs, resolve_output
    from .targets.gt7 import runtime_pack
    parser = argparse.ArgumentParser(prog="modkit runtime build", description="Build a runtime layout archive from plaintext PVFS input.")
    parser.add_argument("--out", type=Path, required=True, help="output runtime zip")
    parser.add_argument("--plaintext-archive", type=Path, help="user-prepared plaintext PVFS input")
    args = parser.parse_args(rest)
    cfg = get_config()
    out = resolve_output(args.out, args.out, cfg, label="runtime output")
    vfs = open_plaintext_vfs(cfg, args.plaintext_archive)
    runtime_pack.prepare(vfs, out, *binding_hashes(cfg))
    print(out)
    return 0


def _workspace_command(rest):
    from .workspace import main as workspace_main
    return workspace_main(rest)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, rest = parser.parse_known_args(argv)
    try:
        overrides = {"workspace.root": args.workspace} if args.workspace else None
        cfg = load_config(args.config, overrides=overrides)
        set_config(cfg)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cmd = args.command
    if cmd is None:
        parser.print_help()
        return 0
    if cmd == "test":
        from .testing import run_tests
        return run_tests(args.mode)
    if cmd == "config":
        if args.action == "init":
            target = args.out or (cfg.repo_root / "config.local.toml")
            try:
                written = write_default_config(target, force=args.force)
            except ConfigError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            print(written)
            return 0
        print(json.dumps(cfg.to_dict(), indent=2) if args.json else format_config(cfg))
        return 0
    if cmd == "doctor":
        from .doctor import main as doctor_main
        return doctor_main(rest)
    if cmd == "packs":
        return _packs_command(args, rest)
    if cmd == "workspace":
        return _workspace_command(rest)
    if cmd == "runtime":
        if rest[:1] == ["build"]:
            try:
                return _runtime_command(rest[1:])
            except (ConfigError, FileNotFoundError, ValueError, OSError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        parser.error("expected `runtime build --out PATH`")
    try:
        if cmd == "registry":
            from .registry.build_registry import main as target_main
            if rest[:1] == ["build"]:
                rest = rest[1:]
        elif cmd == "ir":
            if rest[:1] == ["export"]:
                rest = rest[1:]
            selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            selector.add_argument("--gen", choices=("gt4", "gt5", "gt6"), default="gt5")
            generation = selector.parse_known_args(rest)[0].gen
            if generation == "gt4":
                from .frontends.gt4.export_ir import main as target_main
            elif generation == "gt6":
                from .frontends.gt6.export_ir import main as target_main
            else:
                from .frontends.gt5.export_ir import main as target_main
        elif cmd == "queue":
            from .targets.gt7.stock_queue import main as target_main
        elif cmd == "batch":
            from .targets.gt7.batch import main as target_main
        elif cmd == "single":
            from .targets.gt7.single_vehicle import main as target_main
        elif cmd == "compile":
            from .targets.gt7.compile_gt7 import main as target_main
        elif cmd == "six":
            from .targets.gt7.six_car import main as target_main
        elif cmd == "gt4":
            if rest[:1] == ["export"]:
                rest = rest[1:]
                from .frontends.gt4.vehicle import main as target_main
            else:
                if rest[:1] == ["build"]:
                    rest = rest[1:]
                from .targets.gt7.gt4_expansion import main as target_main
        elif cmd == "merge-previews":
            from .targets.gt7.preview_merge import main as target_main
        elif cmd == "verify-preview":
            from .targets.gt7.verify_preview import main as target_main
        elif cmd == "state-audit":
            from .targets.gt7.state_audit import main as target_main
        elif cmd == "audit-overlay":
            from .targets.gt7.audit_overlay import main as target_main
        elif cmd == "race-sizes":
            from .targets.gt7.race_sizes import main as target_main
        elif cmd == "screen":
            from .targets.gt7.batch import main as target_main
            rest = ["--screen", *rest]
        elif cmd == "catalog":
            from .formats.gt7.catalog import main as target_main
        elif cmd == "overlay":
            from .overlay import main as target_main
        elif cmd == "parity":
            from .parity import main as target_main
        else:
            parser.error(f"unknown command {cmd}")
        result = target_main(rest)
        return 0 if result is None else int(result)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
