#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Museum Vehicle IR v1 exporter for Gran Turismo 6 vehicles.

Reads pre-extracted GT6 vehicle asset directories (either flat
``car__XXXX__YYYY__hq__body`` names or nested ``hq/body`` paths) together with
optional user-supplied decrypted SQLite SpecDB and plaintext ``RT04`` files.
Never embeds keys, game data, or decryption code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from modkit.config import get_config
from modkit.frontends.gt5.car5_be import parse_car5_be
from modkit.frontends.gt5.lamp_controls import read_controls
from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.txs3_ps3 import decode_txs3_all
from modkit.frontends.gt6.mdl3_gt6 import (
    decode_body_s_meshes,
    decode_inline_pmsh_mdl3,
    decompress_body_s,
    decompress_body_s_packs,
    extract_gt6_textures,
    extract_gt6_textures_from_packs,
    write_glb,
)
from modkit.frontends.gt6.rtext_rt04 import Gt6RtextReader
from modkit.frontends.gt6.specdb import Gt6SpecDb, build_normalized_physics


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _make_gt7_thumbnail(src_img: Image.Image, badge_text: str = "GT6") -> Image.Image:
    """Create a 1200x776 GT7 dealership-aspect preview thumbnail with generation badge."""
    tw, th = 1200, 776
    sw, sh = src_img.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = src_img.convert("RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - tw) // 2)
    top = max(0, (nh - th) // 2)
    canvas = resized.crop((left, top, left + tw, top + th))

    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad = 24
    bw, bh = 132, 48
    x0, y0 = tw - pad - bw, pad
    draw.rounded_rectangle(
        [x0, y0, x0 + bw, y0 + bh],
        radius=8,
        fill=(14, 22, 38, 220),
        outline=(228, 178, 64, 255),
        width=3,
    )
    try:
        font = ImageFont.truetype("arialbd.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    draw.text((x0 + bw // 2, y0 + bh // 2), badge_text, fill=(255, 248, 220, 255), anchor="mm", font=font)
    return Image.alpha_composite(canvas, overlay)


def _find_asset(source_dir: Path, *suffixes: str) -> Path | None:
    """Locate a GT6 asset by nested relative path or flattened ``__`` filename."""
    for rel in suffixes:
        direct = source_dir / rel
        if direct.is_file():
            return direct
        flat_suffix = "__" + rel.replace("/", "__")
        matches = sorted(p for p in source_dir.iterdir() if p.is_file() and p.name.endswith(flat_suffix))
        if matches:
            return matches[0]
    return None


def _find_thumbnails(source_dir: Path) -> list[Path]:
    hits: list[Path] = []
    for p in sorted(source_dir.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.lower()
        if "thumbnail_l" in low or "thumbnail_m" in low or "thumbnail_s" in low:
            hits.append(p)
    return hits


def _find_audio_files(source_dir: Path) -> list[Path]:
    hits: list[Path] = []
    for p in sorted(source_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".esgx", ".sgd", ".at3", ".vag"):
            hits.append(p)
    return hits


def _write_audio_aliases(audio_dir: Path, audio_files: list[Path]) -> dict[str, str]:
    """Map source-named GT6 sound files to the canonical IR names.

    The target audio compiler expects ``engine.esgx``, ``exhaust.esgx`` and
    ``start.sgd``. GT6 source names carry the bank id and variant
    (``carsound__normal0__58025.esgx``). Pick only unambiguous variants using
    the same policy as the GT5 exporter; leave ambiguous sets unaliased.
    """
    names = {p.name.lower(): p.name for p in audio_files}
    aliases: dict[str, str] = {}

    def pick(predicate) -> str | None:
        matches = sorted(name for key, name in names.items() if predicate(key))
        return matches[0] if len(matches) == 1 else None

    engine = pick(lambda n: "__engine__" in n and n.endswith(".esgx")) or pick(lambda n: n == "engine.esgx")
    if engine:
        aliases["engine.esgx"] = engine
    start = pick(lambda n: "__start__" in n and n.endswith(".sgd")) or pick(lambda n: n == "start.sgd")
    if start:
        aliases["start.sgd"] = start
    normals = sorted(name for key, name in names.items()
                     if "__normal" in key and key.endswith(".esgx"))
    turbos = sorted(name for key, name in names.items()
                    if "__turbo" in key and key.endswith(".esgx"))
    normal0 = next((name for key, name in names.items() if "__normal0__" in key), None)
    if normal0:
        aliases["exhaust.esgx"] = normal0
    elif len(normals) == 1:
        aliases["exhaust.esgx"] = normals[0]
    elif not normals and len(turbos) == 1:
        aliases["exhaust.esgx"] = turbos[0]
    return aliases


def _safe_read_lamp_controls(mdl_bytes: bytes) -> dict[str, Any]:
    if not mdl_bytes.startswith(b"MDL3"):
        return {}
    try:
        return read_controls(Mdl3ModelSet(mdl_bytes))
    except (ValueError, IndexError, struct.error, OverflowError):
        return {}


def _attach_lamp_controls(materials: list[dict[str, Any]], controls: dict[Any, Any]) -> None:
    """Attach source lamp-control metadata and ``tail_control`` flags onto materials."""
    for material in materials:
        shader = material.get("shader_ref")
        if not shader:
            continue
        slot_key = shader.get("slot_word", 0) >> 16
        targets = controls.get(slot_key, controls.get(str(slot_key), []))
        shader["lamp_controls"] = targets
        tail = any(t.get("channel") == "basicTail" and t.get("parameter") == "emissionColor" for t in targets)
        if tail and "diffuse_texture" in shader:
            shader["tail_control"] = True


def _attach_decal_semantics(materials: list[dict[str, Any]]) -> None:
    """Mark source decal materials for half-sheet UV scaling and alpha cutout."""
    for material in materials:
        shader = material.get("shader_ref")
        if not shader:
            continue
        name = str(shader.get("name") or "").upper()
        samplers = shader.get("samplers") or {}
        if (shader.get("diffuse_texture") is not None
                and "alphaMapSampler" in samplers
                and ("DEC" in name or "CC_LINE" in name)):
            shader["source_decal"] = True


def export_car_ir_from_dir(
    car_label: str,
    source_dir: Path | str,
    ir_root: Path | str,
    *,
    specdb: Gt6SpecDb | None = None,
    rtext: Gt6RtextReader | None = None,
    langs: tuple[str, ...] = ("US", "TW", "JP"),
    source_build: str = "GT6",
    badge_text: str = "GT6",
    copy_source: bool = True,
) -> Path:
    """Export one pre-extracted GT6 vehicle directory into a Museum Vehicle IR v1 bundle."""
    src_dir = Path(source_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"GT6 source directory not found: {src_dir}")

    out_dir = Path(ir_root) / "gt6" / car_label
    geom_dir = out_dir / "geometry"
    tex_dir = geom_dir / "textures"
    media_dir = out_dir / "media"
    audio_dir = out_dir / "audio"
    for d in (out_dir, geom_dir, tex_dir, media_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Source inventory (lossless copy when requested)
    src_files: dict[str, dict[str, Any]] = {}
    if copy_source:
        dst_src = out_dir / "source"
        dst_src.mkdir(parents=True, exist_ok=True)
    for fp in sorted(src_dir.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(src_dir).as_posix()
        src_files[rel] = {"status": "archived" if copy_source else "referenced", "bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
        if copy_source:
            dst = out_dir / "source" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dst)
    (out_dir / "source_inventory.json").write_text(
        json.dumps({"scope": "gt6_source_dir", "car_label": car_label, "files": src_files}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. Physics / SpecDB (normalized generation-neutral top level + verbatim gt6_raw)
    spec_rec: dict[str, Any] = {}
    phys_doc: dict[str, Any] = {}
    if specdb is not None:
        try:
            spec_rec = specdb.get_car_record(car_label)
            phys_doc = build_normalized_physics(spec_rec)
        except KeyError:
            spec_rec = {"missing": True}
            phys_doc = {"missing": True}
    (out_dir / "physics.json").write_text(json.dumps(phys_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    raw_vars = spec_rec.get("VARIATIONS", [])
    variations_list = []
    for idx, v in enumerate(raw_vars, start=1):
        item = dict(v)
        item["var_index"] = int(v.get("var_order") or idx)
        if len(raw_vars) == 1:
            item["is_default"] = True
        variations_list.append(item)
    (out_dir / "variations.json").write_text(
        json.dumps({"count": len(variations_list), "items": variations_list}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 3. Localization (RT04 plaintext descriptions)
    descriptions: dict[str, str] = {}
    if rtext is not None:
        for lang in langs:
            text = rtext.get_description(lang, car_label)
            if text:
                descriptions[lang.lower()] = text
    localization = {
        "source_gen": "gt6",
        "generation_tag": f"[{badge_text}]",
        "descriptions": descriptions,
    }
    (out_dir / "localization.json").write_text(json.dumps(localization, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. CAR5 (BE) metadata
    car_info_path = _find_asset(src_dir, "info")
    car_info: dict[str, Any] = {"missing": True}
    if car_info_path is not None:
        raw_info = car_info_path.read_bytes()
        try:
            car_info = parse_car5_be(raw_info)
            car_info["sha256"] = _sha256_file(car_info_path)
        except (ValueError, IndexError, struct.error, OverflowError) as exc:
            car_info = {"error": str(exc)}
    (out_dir / "car_info.json").write_text(json.dumps(car_info, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Geometry (hq body+body_s, race body+body_s, interior, meter, textures, lamp controls)
    geom_stats: dict[str, Any] = {}
    materials_doc: dict[str, Any] = {"textures": [], "exterior_materials": [], "lamp_controls": {}, "parts": {}}

    hq_body = _find_asset(src_dir, "hq/body")
    hq_body_s = _find_asset(src_dir, "hq/body_s")
    if hq_body is not None and hq_body_s is not None:
        body_bytes = hq_body.read_bytes()
        hq_packs = decompress_body_s_packs(body_bytes, hq_body_s.read_bytes())
        hq_bufs = [p[1] for p in hq_packs]
        mdl, meshes, dec_meta = decode_body_s_meshes(
            body_bytes, hq_bufs[0], exclude_proxies=True, extra_packs=hq_bufs[1:]
        )
        hq_ctrls = _safe_read_lamp_controls(body_bytes)
        _attach_lamp_controls(mdl.materials, hq_ctrls)
        _attach_decal_semantics(mdl.materials)
        materials_doc["textures"] = extract_gt6_textures_from_packs(body_bytes, hq_bufs, tex_dir)
        materials_doc["exterior_materials"] = mdl.materials
        materials_doc["lamp_controls"] = hq_ctrls
        stats = write_glb(meshes, mdl.materials, geom_dir / "exterior_hq.glb")
        stats["decode_meta"] = {k: v for k, v in dec_meta.items() if k != "pmsh_quant"}
        geom_stats["exterior_hq"] = stats
        shutil.copyfile(geom_dir / "exterior_hq.glb", geom_dir / "exterior_textured.glb")

    race_body = _find_asset(src_dir, "race/body")
    race_body_s = _find_asset(src_dir, "race/body_s")
    if race_body is not None and race_body_s is not None:
        r_bytes = race_body.read_bytes()
        r_packs = decompress_body_s_packs(r_bytes, race_body_s.read_bytes())
        r_bufs = [p[1] for p in r_packs]
        rmdl, rmeshes, rdec_meta = decode_body_s_meshes(
            r_bytes, r_bufs[0], exclude_proxies=True, extra_packs=r_bufs[1:]
        )
        r_ctrls = _safe_read_lamp_controls(r_bytes)
        _attach_lamp_controls(rmdl.materials, r_ctrls)
        _attach_decal_semantics(rmdl.materials)
        race_tex_dir = geom_dir / "race_textures"
        race_mats_doc = {
            "textures": extract_gt6_textures_from_packs(r_bytes, r_bufs, race_tex_dir),
            "exterior_materials": rmdl.materials,
            "lamp_controls": r_ctrls,
        }
        (geom_dir / "race_materials.json").write_text(
            json.dumps(race_mats_doc, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        rstats = write_glb(rmeshes, rmdl.materials, geom_dir / "exterior_race.glb")
        rstats["decode_meta"] = {k: v for k, v in rdec_meta.items() if k != "pmsh_quant"}
        geom_stats["exterior_race"] = rstats

    # Record interior layout (single-stream vs split interior+interior_s) and meter presence.
    interior_path = _find_asset(src_dir, "interior")
    interior_s_path = _find_asset(src_dir, "interior_s")
    meter_path = _find_asset(src_dir, "meter")
    hq_wheel = _find_asset(src_dir, "hq/wheel")
    race_wheel = _find_asset(src_dir, "race/wheel")

    for key, wpath, out_name in (
        ("wheel_hq", hq_wheel, "wheel_hq.glb"),
        ("wheel_race", race_wheel, "wheel_race.glb"),
        ("interior", interior_path, "interior.glb"),
    ):
        if wpath is None:
            continue
        raw_mdl = wpath.read_bytes()
        if not raw_mdl.startswith(b"MDL3"):
            continue
        try:
            if b"PMSH" in raw_mdl:
                wmdl, wmeshes, wmeta = decode_inline_pmsh_mdl3(raw_mdl, exclude_proxies=False)
                if wmeshes:
                    wstats = write_glb(wmeshes, wmdl.materials, geom_dir / out_name)
                    wstats["decode_meta"] = wmeta
                    geom_stats[key] = wstats
                    continue
            wmdl = Mdl3ModelSet(raw_mdl)
            geom_stats[key] = wmdl.export_glb(geom_dir / out_name, filter_primary=False)
        except (ValueError, IndexError, struct.error, OverflowError):
            pass

    materials_doc["cockpit"] = {
        "has_interior": interior_path is not None,
        "has_interior_s": interior_s_path is not None,
        "interior_layout": (
            "split" if (interior_path and interior_s_path) else ("single" if interior_path else "missing")
        ),
        "has_meter": meter_path is not None,
    }
    materials_doc["parts"] = geom_stats
    (geom_dir / "materials.json").write_text(json.dumps(materials_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Audio (lossless copy plus canonical target aliases)
    audio_files = _find_audio_files(src_dir)
    audio_summary: list[str] = []
    audio_aliases: dict[str, str] = {}
    if audio_files:
        audio_dir.mkdir(parents=True, exist_ok=True)
        for af in audio_files:
            dst = audio_dir / af.name
            shutil.copy2(af, dst)
            audio_summary.append(f"audio/{af.name}")
        audio_aliases = _write_audio_aliases(audio_dir, audio_files)
        for target, origin in audio_aliases.items():
            shutil.copy2(audio_dir / origin, audio_dir / target)

    # 7. Media (thumbnails)
    media_stats: dict[str, Any] = {}
    thumbs = _find_thumbnails(src_dir)
    if thumbs:
        # Prefer largest thumbnail (_L) when available.
        chosen = sorted(thumbs, key=lambda p: (0 if "thumbnail_l" in p.name.lower() else 1, p.name))[0]
        try:
            imgs = decode_txs3_all(chosen.read_bytes(), 0)
            if imgs:
                src_thumb = media_dir / "thumbnail_source.png"
                imgs[0].save(src_thumb, format="PNG")
                gt7_thumb = media_dir / "thumbnail_gt7_1200x776.png"
                _make_gt7_thumbnail(imgs[0], badge_text).save(gt7_thumb, format="PNG")
                media_stats = {
                    "thumbnail_source": {
                        "file": "media/thumbnail_source.png",
                        "width": imgs[0].width,
                        "height": imgs[0].height,
                    },
                    "thumbnail_gt7_1200x776": {
                        "file": "media/thumbnail_gt7_1200x776.png",
                        "width": 1200,
                        "height": 776,
                    },
                }
        except (ValueError, IndexError, struct.error, OverflowError):
            pass

    # 8. Manifest with SHA-256 of every exported artifact
    checksums: dict[str, str] = {}
    for fp in sorted(out_dir.rglob("*")):
        if fp.is_file() and fp.name != "manifest.json":
            rel = fp.relative_to(out_dir).as_posix()
            checksums[rel] = _sha256_file(fp)

    manifest = {
        "ir_version": "1.0",
        "museum_uid": f"gt6:{car_label}",
        "source_gen": "gt6",
        "source_build": source_build,
        "orig_car_id": phys_doc.get("car_id", 0),
        "orig_label": car_label,
        "orig_model_code": phys_doc.get("model_code", ""),
        "source_inventory": "source_inventory.json",
        "normalized": spec_rec.get("normalized", {}),
        "geometry_summary": geom_stats,
        "cockpit": materials_doc["cockpit"],
        "lamp_control_count": len(materials_doc["lamp_controls"]),
        "audio_files": audio_summary,
        "audio_aliases": audio_aliases,
        "media_summary": media_stats,
        "file_sha256": checksums,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    cfg = get_config()
    parser = argparse.ArgumentParser(description="Export pre-extracted GT6 vehicles into Museum Vehicle IR v1.")
    parser.add_argument("--gen", choices=("gt6",), default="gt6", help="source generation")
    parser.add_argument("--cars", nargs="+", required=True, help="GT6 car labels to export")
    parser.add_argument("--source-root", type=Path, required=True, help="directory containing <car>/ or <car>/source/ folders")
    parser.add_argument("--ir-root", type=Path, help="IR output root (default: first ir.roots entry)")
    parser.add_argument("--specdb", type=Path, help="optional decrypted GT6 SQLite SpecDB path")
    parser.add_argument("--rtext-dir", type=Path, help="optional extracted GT6 plaintext RT04 directory")
    parser.add_argument("--no-copy-source", action="store_true", help="reference source files instead of copying into IR")
    args = parser.parse_args(argv)

    ir_root = args.ir_root.resolve() if args.ir_root else cfg.ir.roots[0]
    ir_root = cfg.ensure_output_path(ir_root, label="IR root")
    spec_path = args.specdb or cfg.gt6.specdb_path
    rtext_dir = args.rtext_dir or cfg.gt6.rtext_dir

    specdb = Gt6SpecDb(spec_path) if spec_path and Path(spec_path).is_file() else None
    rtext = Gt6RtextReader(rtext_dir) if rtext_dir and Path(rtext_dir).is_dir() else None
    try:
        for lbl in args.cars:
            candidate = args.source_root / lbl / "source"
            src_dir = candidate if candidate.is_dir() else (args.source_root / lbl)
            out = export_car_ir_from_dir(
                lbl,
                src_dir,
                ir_root,
                specdb=specdb,
                rtext=rtext,
                copy_source=not args.no_copy_source,
            )
            m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            ext = m["geometry_summary"].get("exterior_hq", {})
            print(
                f"Exported {m['museum_uid']} -> {out} | "
                f"tris={ext.get('triangles_total')} dims={ext.get('dimensions_m')} "
                f"lamps={m['lamp_control_count']} audio={len(m['audio_files'])}"
            )
    finally:
        if specdb is not None:
            specdb.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
