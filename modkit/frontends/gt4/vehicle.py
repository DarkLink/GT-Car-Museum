# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Build a target-ready GT4 vehicle bundle from an inspection archive.

The source bundle keeps source measurements; this exporter compiles the
source-derived GT7 models, audio aliases, variants and media into a separate
target directory. It never touches a production IR root or game directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile

import numpy as np
from PIL import Image

from modkit.config import get_config
from modkit.paths import binding_hashes
from modkit.targets.gt7 import gt4_vehicle, vehicle_plan
from .assembly import verified_input
from .model_tool import tex1
from .specdb import identifier, read_record
from .target_physics import target_physics


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _rgb_from_word(word: int) -> str:
    b = int(word).to_bytes(4, "little")
    return f"#{b[0]:02X}{b[1]:02X}{b[2]:02X}"


def _variants(record: dict) -> dict:
    locales = record["variants"]
    american = sorted(locales["american"], key=lambda r: (int(r["VarOrder"]), r["RowId"]))
    japanese = {int(r["VarOrder"]): r.get("Name") or "" for r in locales.get("japanese", [])}
    items = []
    for pos, row in enumerate(american, 1):
        order = int(row["VarOrder"])
        chip = int(row["ColorChip0"])
        item = dict(
            var_index=pos, var_order=order, name_en=str(row.get("Name") or ""),
            name_ja=str(japanese.get(order) or row.get("Name") or ""),
            is_default=pos == 1,
            color_chip_int=chip, color_chip1_int=int(row.get("ColorChip1") or 0),
            color_chip2_int=int(row.get("ColorChip2") or 0),
            color_chip3_int=int(row.get("ColorChip3") or 0),
            color_chip_hex=_rgb_from_word(chip), rgb_hex=_rgb_from_word(chip),
            source_row=dict(row),
        )
        if chip >> 24 not in (0, 1, 3, 7):
            raise ValueError(f"Unsupported GT4 color chip flag {chip:#x}")
        items.append(item)
    if not items:
        raise ValueError("GT4 vehicle has no variations")
    return dict(count=len(items), items=items, default_status="unresolved_var_order_assumed",
                default_var_index=1, links=record["variation_links"])


def _audio(bundle: Path, record: dict, out: Path) -> tuple[list[str], dict]:
    sound = record["parts"]["ENGINE"]["soundNum"]
    if not isinstance(sound, int) or not 0 <= sound <= 99999:
        raise ValueError("Unrecognized GT4 sound bank number")
    source_id = f"{sound:05d}"
    inventory = json.loads((bundle / "source_inventory.json").read_text(encoding="utf-8"))
    files = inventory.get("files", {})
    available = []
    for rel in sorted(files):
        if re.fullmatch(rf"sound/[^/]+/{source_id}", rel):
            available.append(rel)
    for role, folder in (("engine", "sound/engine"), ("exhaust", "sound/normal0")):
        rel = f"{folder}/{source_id}"
        if rel not in files:
            raise ValueError(f"Missing required GT4 audio source {rel}")
    audio_files = []
    sources = {}
    for role, folder in (("engine", "sound/engine"), ("exhaust", "sound/normal0")):
        rel = f"{folder}/{source_id}"
        src = bundle / "source" / rel
        if not src.is_file() or _sha256(src) != files[rel]["sha256"]:
            raise ValueError(f"GT4 audio source changed: {rel}")
        target = out / "audio" / f"{role}.engn"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        sources[role] = dict(source=rel, format="ENGN", sha256=_sha256(target))
    audio_files = sorted(available)
    return audio_files, sources


def _thumbnail(bundle: Path, out: Path) -> str:
    # GT4's large car_pict is blank (alpha == 1) for some older/novelty cars.
    # Prefer a visible car_pict, otherwise fall back to the smaller car_mini.
    chosen = None
    fallback = None
    for rel in ("media/car_pict/0.png", "media/car_mini/0.png"):
        source = bundle / rel
        if not source.is_file():
            continue
        with Image.open(source) as im:
            if im.format != "PNG":
                raise ValueError(f"GT4 {rel} is not PNG")
            vehicle = im.convert("RGBA")
        alpha = np.asarray(vehicle)[:, :, 3]
        visible = int((alpha > 16).sum())
        if visible >= max(16, alpha.size // 200):
            chosen = (rel, vehicle)
            break
        if fallback is None:
            fallback = (rel, vehicle)
    if chosen is None:
        chosen = fallback
    if chosen is None:
        raise ValueError("Missing GT4 source car_pict/car_mini image for thumbnail")
    source_rel, vehicle = chosen
    width, height = 1200, 776
    y = np.linspace(0.0, 1.0, height)[:, None]
    top, bottom = np.array([236, 239, 243], dtype=float), np.array([209, 216, 223], dtype=float)
    gradient = (top[None, :] * (1 - y) + bottom[None, :] * y)
    canvas = Image.fromarray(np.uint8(np.rint(np.repeat(gradient[:, None, :], width, axis=1))))
    # Keep the whole transparent UI render, scaling to the canvas with a margin.
    margin = 90
    scale = min((width - 2 * margin) / vehicle.width, (height - 2 * margin) / vehicle.height)
    size = (max(1, int(round(vehicle.width * scale))), max(1, int(round(vehicle.height * scale))))
    vehicle = vehicle.resize(size, Image.Resampling.LANCZOS)
    canvas.paste(vehicle, ((width - size[0]) // 2, (height - size[1]) // 2), vehicle)
    target = out / "media/thumbnail_gt7_1200x776.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="PNG")
    return source_rel


def _brand(bundle: Path, source_root: Path, physics: dict, out: Path, tool: Path | None,
           brand_json: Path | None) -> dict:
    if brand_json is not None:
        meta = json.loads(Path(brand_json).read_text(encoding="utf-8"))
        slug = identifier(meta["slug"])
    else:
        code = str(physics["model_code"])
        prefix = re.match(r"[a-z]+", code)
        if not prefix or len(prefix.group(0)) < 3:
            raise ValueError("Cannot infer GT4 maker slug; pass --brand-json")
        letters = prefix.group(0)
        logos = sorted((source_root / "piece/tuner_logo").glob("*.img"))
        matches = [p for p in logos
                   if p.stem == letters or p.stem.startswith(letters) or letters.startswith(p.stem)]
        if len(matches) != 1:
            raise ValueError(f"Cannot resolve unique GT4 tuner logo for maker prefix {letters!r}; pass --brand-json")
        slug = identifier(matches[0].stem)
        name = slug.replace("_", " ").title()
        meta = dict(slug=slug, display_names=dict(en=name, zh_tw=name, ja=name, country="JP"),
                    tuner_names=dict(us=name, cn=name, tw=name, jp=name),
                    brandcentral_profile={k: ["", "", ""] for k in ("us", "cn", "tw", "jp")},
                    asiabrand=dict(language="jp", region="asia", country_code=85, order=1,
                                   lon=136.2833, lat=35.3333, year=0, extra=""),
                    tuner_sort=name.upper())
    logo = source_root / "piece/tuner_logo" / f"{slug}.img"
    if not logo.is_file():
        raise ValueError(f"Missing source tuner logo piece/tuner_logo/{slug}.img")
    target = out / "media/brand_logo.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    if tool is None:
        raise ValueError("GTPS2ModelTool is required to decode the GT4 brand logo")
    data = logo.read_bytes()
    if data[:4] != b"Tex1":
        raise ValueError("Unexpected GT4 brand logo format")
    count, = struct.unpack_from("<H", data, 20)
    if count != 1:
        raise ValueError("Expected a single GT4 brand logo image")
    with tempfile.TemporaryDirectory() as tmp:
        tex1(Path(tool), data, count, Path(tmp))
        shutil.copyfile(Path(tmp) / "0.png", target)
    meta["source_logo"] = f"piece/tuner_logo/{slug}.img"
    meta["logo_sha256"] = _sha256(target)
    _write_json(out / "brand.json", meta)
    return meta


def export_target(bundle: Path, source_root: Path, db: Path, label: str, out: Path, *,
                  runtime_path: Path | None = None, model_tool: Path | None = None,
                  brand_json: Path | None = None) -> dict:
    bundle = Path(bundle).resolve(strict=True)
    source_root = Path(source_root).resolve(strict=True)
    label = identifier(label)
    manifest, physics, tiers = verified_input(bundle)
    allowed_topologies = ("four_wheels", "single_front")
    if physics.get("chassis", {}).get("topology") not in allowed_topologies:
        raise ValueError("GT4 target import requires a four-wheel or single-front source chassis")
    record = read_record(db, label)
    if record["model_code"] != manifest["orig_model_code"]:
        raise ValueError("GT4 source database and inspection bundle disagree")
    physics = target_physics(record)
    if physics["chassis"]["topology"] not in allowed_topologies:
        raise ValueError("GT4 target import requires a four-wheel or single-front source chassis")
    out = Path(out)
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}")
    cfg = get_config()
    runtime_file = Path(runtime_path) if runtime_path else cfg.runtime.pack
    runtime, info_runtime, decision = vehicle_plan.gt4_runtimes(bundle, runtime_file, binding_hashes(cfg))
    out.mkdir(parents=True)
    try:
        _write_json(out / "physics.json", physics)
        _write_json(out / "localization.json", dict(
            names=record["names"], derived_description=(
                f"{record['names']['american']['Name']} · "
                f"{physics['engine']['layout']} {physics['engine']['displacement']}")))
        variations = _variants(record)
        _write_json(out / "variations.json", variations)
        inventory = json.loads((bundle / "source_inventory.json").read_text(encoding="utf-8"))
        _write_json(out / "source_inventory.json", inventory)
        audio_files, audio_sources = _audio(bundle, record, out)
        thumbnail_source = _thumbnail(bundle, out)
        brand = _brand(bundle, source_root, physics, out, model_tool, brand_json)
        models = {}
        model_axles = None
        for tier in ("menu", "lod"):
            result = gt4_vehicle.compile_tier(bundle, physics, tier, runtime, out / "models" / tier,
                                              model_tool=model_tool, info_runtime=info_runtime)
            if tier == "menu":
                model_axles = result["assembly"]["axles"]
            result.pop("assembly", None)
            models[tier] = result
            for name in ("body.mdl4", "wheel.mdl4", "info"):
                path = out / "models" / tier / name
                if path.is_file():
                    result[name] = _sha256(path)
        files = {p.relative_to(out).as_posix(): _sha256(p)
                 for p in sorted(out.rglob("*")) if p.is_file()}
        topology = physics["chassis"]["topology"]
        unresolved = [
            "GT4 body lamp channels and brake-light switching remain static",
            "No source cockpit interior; CAR5 cockpit cameras use the source in-car mount",
            "GT7 driving physics/PP values remain offline estimates",
        ]
        for tier, result in models.items():
            stats = result["body"]["stats"]
            if stats.get("unresolved_paint"):
                unresolved.append(f"{tier} factory colors unresolved ({stats['unresolved_paint']})")
            paint = stats.get("texture_variants")
            if paint:
                if paint["chips"] != [row["color_chip_int"] for row in variations["items"]]:
                    raise ValueError("GT4 paint patch and exported dealer order disagree")
                if paint["unresolved_material_records"]:
                    unresolved.append(f"{tier} Pat0 material constants archived only")
        if physics.get("vehicle_category", {}).get("status") == "special_to_road_fallback":
            unresolved.append(
                "GT4 category 100 (special/classic/novelty) mapped to GT7 road class; "
                "no native GT7 equivalent class is proven")
        if topology == "single_front":
            unresolved.append(
                "Single front wheel is centered using the front-left wheel slot. "
                "GT7 still simulates two contacts on a narrow front track and may "
                "draw both procedural tires. Handling remains experimental.")
        if physics["gear"]["gear_count"] in (1, 2) and not physics["gear"]["auto_set"]:
            unresolved.append(
                "Short fixed gearbox: in-game selector display, fuel gauge and "
                "owned-car performance calculation require validation")
        if model_axles and any(a["radius"] * 2000 > 1000 for a in model_axles):
            unresolved.append(
                "GT4 fixed-wheel tire diameter exceeds the 1000 mm native GT7 range "
                f"({[round(a['radius'] * 2000, 1) for a in model_axles]} mm); "
                "source float dimensions are stored as experimental")
        target_manifest = dict(
            ir_version="gt4-target-1", source_gen="gt4", source_build=record["build"],
            museum_uid="gt4:" + label, orig_car_id=physics["car_id"], orig_label=label,
            orig_model_code=record["model_code"], export_status="target-import",
            admissible=True, source_manifest_sha256=_sha256(bundle / "manifest.json"),
            geometry_summary=manifest.get("geometry_summary"),
            topology=topology, thumbnail_source=thumbnail_source,
            axles=model_axles,
            donor_plan=decision, runtime_pack_sha256=_sha256(runtime_file),
            audio_files=audio_files, audio_sources=audio_sources, brand=brand,
            models={tier: {k: v for k, v in r.items() if k != "assembly"} for tier, r in models.items()},
            variations=dict(count=variations["count"], default_status=variations["default_status"]),
            unresolved=unresolved,
            file_sha256=files,
        )
        _write_json(out / "manifest.json", target_manifest)
        return target_manifest
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, help="GT4 inspection bundle")
    parser.add_argument("--source-root", required=True, type=Path, help="extracted GT4 volume directory")
    parser.add_argument("--specdb", required=True, type=Path, help="GTSpecDB.Sqlite export")
    parser.add_argument("--cars", nargs="+", required=True, help="GT4 GENERIC_CAR labels")
    parser.add_argument("--ir-root", required=True, type=Path, help="fresh target IR directory")
    parser.add_argument("--runtime-pack", type=Path)
    parser.add_argument("--model-tool", type=Path)
    parser.add_argument("--brand-json", type=Path)
    args = parser.parse_args(argv)
    for label in args.cars:
        bundle = args.bundle / identifier(label)
        target = args.ir_root / label
        result = export_target(bundle, args.source_root, args.specdb, label, target,
                               runtime_path=args.runtime_pack, model_tool=args.model_tool,
                               brand_json=args.brand_json)
        print(f"{result['museum_uid']} -> {target} ({len(result['file_sha256'])} files)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
