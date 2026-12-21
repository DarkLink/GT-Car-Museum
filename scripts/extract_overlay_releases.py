#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Extract a local overlay release table from a user-supplied historical ps1.

The output JSON is for the public read-only ``modkit overlay status/rehearse``
tool. It contains local checkpoint hashes and must stay in the local workspace
(never commit it). Source checkpoint files are hashed read-only when
``--checkpoints`` is supplied.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _variables(text: str) -> dict[str, str]:
    return {
        name: value.lower()
        for name, value in re.findall(r"\$(\w+)\s*=\s*'([0-9a-fA-F]{64})'", text)
    }


def _tokenise(body: str, variables: dict[str, str]) -> list[str]:
    tokens = []
    for quoted, variable in re.findall(r"'([^']*)'|\$(\w+)", body):
        if quoted:
            tokens.append(quoted)
        elif variable in variables:
            tokens.append(variables[variable])
        else:
            raise ValueError(f"Unresolved PowerShell variable ${variable}")
    return tokens


def parse_overlay_script(text: str) -> dict:
    start = text.find("$releases = [ordered]@{")
    if start == -1:
        raise ValueError("No $releases table found in overlay script")
    end = text.find("\n}\n", start)
    if end == -1:
        end = len(text)
    block = text[start:end]
    variables = _variables(text)
    for key in ("baseShopHash", "sixShopHash"):
        if key not in variables:
            raise ValueError(f"Missing ${key} in overlay script")
    releases: dict[str, dict] = {}
    for match in re.finditer(r"(\w+)\s*=\s*@\(([^)]*)\)", block, re.S):
        name = match.group(1)
        tokens = _tokenise(match.group(2), variables)
        if len(tokens) not in (3, 4):
            raise ValueError(f"Release {name} has unexpected fields: {tokens!r}")
        checkpoint, vol, idx = tokens[:3]
        entry = {
            "checkpoint": checkpoint,
            "gt98.vol": vol.lower(),
            "gt.idx": idx.lower(),
        }
        if len(tokens) == 4:
            entry["gt97.vol"] = tokens[3].lower()
        releases[name] = entry
    if not releases:
        raise ValueError("No release entries parsed")
    shop_digest = re.search(r"function\s+Get-ShopDigest[\s\S]*?@\(([^)]*)\)", text)
    six_names = re.findall(r"'([^']+)'", shop_digest.group(1)) if shop_digest else []
    if not six_names:
        raise ValueError("Could not parse six-release shop names")
    unknown = [name for name in six_names if name not in releases]
    if unknown:
        raise ValueError(f"Shop-name list references unknown releases: {unknown}")
    shop_choice = re.search(
        r"\$catalog\s*=\s*if\s*\(\$Name\s+-in\s+@\([^)]*\)\)\s*\{\s*'([^']+)'\s*\}\s*else\s*\{\s*'([^']+)'\s*\}",
        text,
    )
    six_shop_checkpoint, base_shop_checkpoint = (
        (shop_choice.group(1), shop_choice.group(2)) if shop_choice else ("Six1", "wheel-motion")
    )
    for name, entry in releases.items():
        is_six = name in six_names
        entry["shop"] = variables["sixShopHash"] if is_six else variables["baseShopHash"]
        entry["shop_checkpoint"] = six_shop_checkpoint if is_six else base_shop_checkpoint
        entry["is_six_car"] = is_six
    aliases = {name: entry["checkpoint"] for name, entry in releases.items() if name != entry["checkpoint"]}
    return {
        "schema_version": "0.1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generated_from_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "base_shop_sha256": variables["baseShopHash"],
        "six_shop_sha256": variables["sixShopHash"],
        "shared_index": variables.get("sharedIndex"),
        "dealer_index": variables.get("dealerIndex"),
        "six_release_names": six_names,
        "shop_checkpoints": {"six": six_shop_checkpoint, "base": base_shop_checkpoint},
        "aliases": aliases,
        "releases": releases,
    }


def verify_checkpoints(data: dict, checkpoints: Path) -> dict:
    checked = 0
    missing = []
    mismatches = []
    manifest_mismatches = []
    for name, entry in data["releases"].items():
        folder = checkpoints / entry["checkpoint"]
        if not folder.is_dir():
            missing.append({"release": name, "path": str(folder), "reason": "checkpoint directory missing"})
            continue
        for key in ("gt98.vol", "gt.idx", "gt97.vol"):
            expected = entry.get(key)
            if expected is None:
                continue
            path = folder / key
            if not path.is_file():
                missing.append({"release": name, "path": str(path), "reason": "file missing"})
                continue
            actual = sha256_file(path)
            checked += 1
            if actual != expected:
                mismatches.append({"release": name, "file": key, "expected": expected, "actual": actual})
        manifest = folder / "deploy_manifest.json"
        if manifest.is_file():
            try:
                meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
            except ValueError as exc:
                manifest_mismatches.append({"release": name, "error": str(exc)})
                continue
            expectations = {
                "gt98.vol": "overlay_vol_sha256",
                "gt.idx": "overlay_idx_sha256",
                "gt97.vol": "overlay_race_sha256",
            }
            for key, field in expectations.items():
                if key not in entry:
                    continue
                declared = str(meta.get(field, "")).lower()
                if declared != entry[key]:
                    manifest_mismatches.append({
                        "release": name, "field": field, "manifest": declared, "release": entry[key],
                    })
    used = {entry["checkpoint"] for entry in data["releases"].values()}
    dirs = sorted(p.name for p in checkpoints.iterdir() if p.is_dir()) if checkpoints.is_dir() else []
    return {
        "checked_files": checked,
        "missing": missing,
        "mismatches": mismatches,
        "manifest_mismatches": manifest_mismatches,
        "unreferenced_checkpoint_dirs": sorted(set(dirs) - used),
        "ok": not missing and not mismatches and not manifest_mismatches,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ps1", type=Path, required=True, help="historical overlay PowerShell script")
    parser.add_argument("--out", type=Path, required=True, help="output overlay-releases.json (local only)")
    parser.add_argument("--checkpoints", type=Path, help="checkpoint root for read-only hash verification")
    parser.add_argument("--no-verify", action="store_true", help="skip checkpoint verification even if --checkpoints is set")
    args = parser.parse_args(argv)
    if not args.ps1.is_file():
        print(f"error: ps1 not found: {args.ps1}", file=sys.stderr)
        return 2
    data = parse_overlay_script(args.ps1.read_text(encoding="utf-8-sig"))
    if args.checkpoints and not args.no_verify:
        verification = verify_checkpoints(data, args.checkpoints)
        data["verification"] = verification
        if not verification["ok"]:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(json.dumps(verification, indent=2), file=sys.stderr)
            return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{args.out}: {len(data['releases'])} releases, {len(data['aliases'])} checkpoint aliases"
          + (f", verification ok ({data['verification']['checked_files']} files)" if "verification" in data else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
