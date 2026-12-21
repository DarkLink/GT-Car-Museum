#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Museum Vehicle IR v1 exporter for Gran Turismo 5 vehicles and missing manufacturers."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw, ImageFont

from modkit.frontends.gt5.car5_be import parse_car5_be
from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.specdb import Gt5SpecDb
from modkit.frontends.gt5.variation import default_variation, thumbnail
from modkit.frontends.gt5.source_inventory import VehicleFiles, archive_shared, archive_vehicle
from modkit.frontends.gt5.txs3_ps3 import decode_txs3_all
from modkit.frontends.gt5.vol_reader import Gt5ArchiveReader
from modkit.config import get_config
from modkit.packs import Pack, get_pack
from modkit.registry.build_registry import build_registry


def _default_ir_root() -> Path:
    return get_config().ir.roots[0]


def _localization_pack(pack: Pack | None = None) -> dict:
    pack = pack or get_pack(required=True)
    return pack.localization()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _make_gt7_thumbnail(src_img: Image.Image, badge_text: str = 'GT5') -> Image.Image:
    """Create a 1200x776 GT7 dealership-aspect preview thumbnail with generation badge."""
    tw, th = 1200, 776
    sw, sh = src_img.size
    scale = max(tw / sw, th / sh)
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = src_img.convert('RGBA').resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - tw) // 2)
    top = max(0, (nh - th) // 2)
    canvas = resized.crop((left, top, left + tw, top + th))

    overlay = Image.new('RGBA', (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad = 24
    bw, bh = 132, 48
    x0, y0 = tw - pad - bw, pad
    draw.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=8, fill=(14, 22, 38, 220), outline=(228, 178, 64, 255), width=3)
    try:
        font = ImageFont.truetype('arialbd.ttf', 26)
    except Exception:
        font = ImageFont.load_default()
    draw.text((x0 + bw // 2, y0 + bh // 2), badge_text, fill=(255, 248, 220, 255), anchor='mm', font=font)
    return Image.alpha_composite(canvas, overlay)


def export_manufacturer_package(
    maker_code: str,
    maker_id: int,
    reader: Gt5ArchiveReader,
    ir_root: Path | None = None,
    pack: Pack | None = None,
) -> Path:
    """Extract and decode a GT5 manufacturer logo package (L/M/S) into ir/manufacturers/<maker>/."""
    if ir_root is None:
        ir_root = _default_ir_root()
    mdir = ir_root / 'manufacturers' / maker_code
    mdir.mkdir(parents=True, exist_ok=True)
    raw_dir = reader.cache_dir / 'raw'

    logo_paths = {}
    for size_tag in ('L', 'M', 'S'):
        vpath = f'piece/tunner_logo_{size_tag}/{maker_code}.img'
        if reader.resolve_source(vpath):
            logo_paths[size_tag] = vpath

    extracted = reader.extract_files(logo_paths.values(), raw_dir) if logo_paths else {}
    decoded_logos: Dict[str, dict] = {}
    for size_tag, vpath in logo_paths.items():
        img_file = extracted[vpath]
        imgs = decode_txs3_all(img_file.read_bytes(), 0)
        if imgs:
            out_png = mdir / f'{maker_code}_{size_tag}.png'
            imgs[0].save(out_png, format='PNG')
            decoded_logos[size_tag] = {
                'source_vfs_path': vpath,
                'source_archive': reader.resolve_source(vpath),
                'file': out_png.name,
                'width': imgs[0].width,
                'height': imgs[0].height,
                'sha256': _sha256_file(out_png),
            }

    maker_names = _localization_pack(pack).get('maker_display_names', {})
    meta = maker_names.get(
        maker_code,
        {'en': maker_code.upper(), 'zh_tw': maker_code.upper(), 'ja': maker_code.upper(), 'country': 'XX'},
    )
    info = {
        'ir_version': '1.0',
        'maker_code': maker_code,
        'gt5_maker_id': maker_id,
        'gt7_present': False,
        'source_gen': 'gt5',
        'source_build': reader.build_info['title_id'],
        'display_names': meta,
        'logos': decoded_logos,
    }
    (mdir / 'manufacturer.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    return mdir


def export_car_ir(
    car_label: str,
    specdb: Gt5SpecDb,
    reader: Gt5ArchiveReader,
    alloc_map: Dict[str, dict],
    ir_root: Path | None = None,
    source_index: Optional[VehicleFiles] = None,
    pack: Pack | None = None,
) -> Path:
    """Export one GT5 vehicle into a complete Museum Vehicle IR v1 bundle."""
    if ir_root is None:
        ir_root = _default_ir_root()
    locpack = _localization_pack(pack)
    tag = locpack['generation_tag']
    templates = locpack['provenance_header_templates']
    rec = specdb.get_car_record(car_label)
    uid = f'gt5:{rec["orig_label"]}'
    alloc = alloc_map[uid]
    mc = rec['model_code']

    out_dir = ir_root / 'gt5' / rec['orig_label']
    geom_dir = out_dir / 'geometry'
    tex_dir = geom_dir / 'textures'
    media_dir = out_dir / 'media'
    for d in (out_dir, geom_dir, tex_dir, media_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Identify all required GT5 archive assets
    candidate_assets = {
        'hq_mdl': f'car/hq/{mc}',
        'interior_mdl': f'car/interior/{mc}',
        'wheel_mdl': f'wheel/hq/{mc}',
        'car_info': f'car/info/{mc}',
        'thumb_m': thumbnail(rec['orig_label'], default_variation(rec['variations'])),
    }
    sound_id = rec['engine'].get('sound_id')
    if sound_id:
        candidate_assets['engine_sound'] = f'carsound/engine/{sound_id:05}.esgx'
        candidate_assets['engine_start'] = f'carsound/start/{sound_id:05}.sgd'
        # Some cars expose a stock exhaust plus upgrades; others have only a race bank.
        exhausts = [f'carsound/normal{i}/{sound_id:05}.esgx' for i in range(4)]
        choices = [p for p in exhausts if reader.resolve_source(p)]
        if not choices:
            # A turbo-only bank may have a single race exhaust. Never mix
            # families or guess a tuning level when multiple banks exist.
            turbo = [f'carsound/turbo{i}/{sound_id:05}.esgx' for i in range(4)]
            choices = [p for p in turbo if reader.resolve_source(p)]
        if len(choices) == 1 or exhausts[0] in choices:
            candidate_assets['exhaust_sound'] = choices[0]
    available = {k: vp for k, vp in candidate_assets.items() if reader.resolve_source(vp)}
    asset_sources = {k: reader.resolve_source(vp) for k, vp in available.items()}

    extracted = archive_vehicle(reader, source_index or VehicleFiles(reader), rec, candidate_assets, out_dir)
    for key, name in (('engine_sound', 'engine.esgx'), ('exhaust_sound', 'exhaust.esgx'),
                      ('engine_start', 'start.sgd')):
        if key in available:
            (out_dir / 'audio').mkdir(exist_ok=True)
            (out_dir / 'audio' / name).write_bytes(extracted[available[key]].read_bytes())

    # 1. Localization (5D differentiation: [GT5] tag + origin provenance block)
    names = rec['names']
    en_name = names['en']['name'] or rec['orig_label']
    zh_name = names['zh_tw']['name'] or en_name
    ja_name = names['ja']['name'] or en_name
    fields = {'title_id': reader.build_info['title_id'], 'car_id': rec['car_id']}
    prov_en = templates['en'].format(**fields)
    prov_zh = templates['zh_tw'].format(**fields)
    prov_ja = templates['ja'].format(**fields)

    localization = {
        'source_gen': 'gt5',
        'generation_tag': tag,
        'source_names': names,
        'gt7_target_names': {
            'en': {'name': f'{en_name} {tag}', 'short_name': f'{names["en"]["short_name"] or en_name} {tag}'},
            'zh_tw': {'name': f'{zh_name} {tag}', 'short_name': f'{names["zh_tw"]["short_name"] or zh_name} {tag}'},
            'ja': {'name': f'{ja_name} {tag}', 'short_name': f'{names["ja"]["short_name"] or ja_name} {tag}'},
        },
        'provenance_header': {'en': prov_en, 'zh_tw': prov_zh, 'ja': prov_ja},
    }
    (out_dir / 'localization.json').write_text(json.dumps(localization, indent=2, ensure_ascii=False), encoding='utf-8')

    # 2. Physics
    physics = {
        'car_id': rec['car_id'],
        'orig_label': rec['orig_label'],
        'model_code': mc,
        'year': rec['year'],
        'price_cr': rec['price'],
        'maker_id': rec['maker_id'],
        'maker_code': rec['maker_code'],
        'tuner_id': rec['tuner_id'],
        'tuner_code': rec['tuner_code'],
        'default_part_ids': rec['default_part_ids'],
        'engine': rec['engine'],
        'chassis': rec['chassis'],
        'suspension': rec['suspension'],
        'lsd': rec['lsd'],
        'brake': rec['brake'],
        'gear': rec['gear'],
        'drivetrain': rec['drivetrain'],
        'raw_tables_hex': rec['raw_tables_hex'],
    }
    (out_dir / 'physics.json').write_text(json.dumps(physics, indent=2, ensure_ascii=False), encoding='utf-8')

    # 3. Variations / Paint colors
    variations = {
        'count': len(rec['variations']),
        'items': rec['variations'],
    }
    (out_dir / 'variations.json').write_text(json.dumps(variations, indent=2, ensure_ascii=False), encoding='utf-8')

    # 4. CAR5 (BE) metadata
    car_info = {'missing': True}
    if 'car_info' in available:
        car_info = parse_car5_be(extracted[available['car_info']].read_bytes())
    (out_dir / 'car_info.json').write_text(json.dumps(car_info, indent=2, ensure_ascii=False), encoding='utf-8')

    # 5. Geometry (exterior_hq.glb, interior.glb, wheel_hq.glb, materials.json, textures/*.png)
    geom_stats: Dict[str, Any] = {}
    materials_doc: Dict[str, Any] = {'textures': [], 'exterior_materials': [], 'parts': {}}

    if 'hq_mdl' in available:
        hq_mdl = Mdl3ModelSet(extracted[available['hq_mdl']].read_bytes())
        materials_doc['textures'] = hq_mdl.extract_textures(tex_dir)
        materials_doc['exterior_materials'] = hq_mdl.materials
        geom_stats['exterior_hq'] = hq_mdl.export_glb(geom_dir / 'exterior_hq.glb', filter_primary=True)
        # Keep the reference GLB byte-identical for compat and round10 builds.
        geom_stats['exterior_textured'] = Mdl3ModelSet(hq_mdl.data, textured=True).export_glb(
            geom_dir / 'exterior_textured.glb', filter_primary=True,
        )

    if 'interior_mdl' in available:
        int_mdl = Mdl3ModelSet(extracted[available['interior_mdl']].read_bytes())
        geom_stats['interior'] = int_mdl.export_glb(geom_dir / 'interior.glb', filter_primary=False)

    if 'wheel_mdl' in available:
        whl_mdl = Mdl3ModelSet(extracted[available['wheel_mdl']].read_bytes())
        geom_stats['wheel_hq'] = whl_mdl.export_glb(geom_dir / 'wheel_hq.glb', filter_primary=False)

    materials_doc['parts'] = geom_stats
    (geom_dir / 'materials.json').write_text(json.dumps(materials_doc, indent=2, ensure_ascii=False), encoding='utf-8')

    # Separate inspection scenes keep the compatibility GLBs reproducible.
    scene_stats = {}
    for vpath, asset in extracted.items():
        if not vpath.startswith(('car/', 'wheel/')):
            continue
        raw = asset.read_bytes()
        if not raw.startswith(b'MDL3'):
            continue
        dest = geom_dir / 'states' / (vpath + '.glb')
        model = Mdl3ModelSet(raw, textured=True)
        stats = model.export_glb(dest, filter_primary=False, state_scenes=True)
        stats['glb_file'] = dest.relative_to(out_dir).as_posix()
        stats['source_meshes'] = model.mesh_cnt
        scene_stats[vpath] = stats

    # 6. Media (thumbnails)
    media_stats: Dict[str, Any] = {}
    if 'thumb_m' in available:
        imgs = decode_txs3_all(extracted[available['thumb_m']].read_bytes(), 0)
        if imgs:
            src_thumb = media_dir / 'thumbnail_source.png'
            imgs[0].save(src_thumb, format='PNG')
            gt7_thumb = media_dir / 'thumbnail_gt7_1200x776.png'
            _make_gt7_thumbnail(imgs[0], tag.strip('[]')).save(gt7_thumb, format='PNG')
            media_stats = {
                'thumbnail_source': {'file': 'media/thumbnail_source.png', 'width': imgs[0].width, 'height': imgs[0].height},
                'thumbnail_gt7_1200x776': {'file': 'media/thumbnail_gt7_1200x776.png', 'width': 1200, 'height': 776},
            }

    # 7. Missing manufacturer package if maker not in GT7
    maker_pkg = None
    if not alloc['maker_in_gt7'] and rec['maker_code'] not in ('', '-'):
        pkg_dir = export_manufacturer_package(rec['maker_code'], rec['maker_id'], reader, ir_root, pack=pack)
        maker_pkg = str(pkg_dir.relative_to(ir_root)).replace('\\', '/')

    # 8. Manifest with SHA-256 of every exported artifact
    checksums: Dict[str, str] = {}
    for fp in sorted(out_dir.rglob('*')):
        if fp.is_file() and fp.name != 'manifest.json':
            rel = str(fp.relative_to(out_dir)).replace('\\', '/')
            checksums[rel] = _sha256_file(fp)

    manifest = {
        'ir_version': '1.0',
        'museum_uid': uid,
        'source_gen': 'gt5',
        'source_build': reader.build_info['title_id'],
        'orig_car_id': rec['car_id'],
        'orig_label': rec['orig_label'],
        'orig_model_code': mc,
        'source_inventory': 'source_inventory.json',
        'target_car_id': alloc['target_car_id'],
        'target_car_label': alloc['target_car_label'],
        'target_model_code': alloc['target_model_code'],
        'variant_category': alloc['variant_category'],
        'quality_tier': alloc['quality_tier'],
        'gt7_overlap_status': alloc['gt7_overlap_status'],
        'maker': {
            'gt5_maker_id': rec['maker_id'],
            'maker_code': rec['maker_code'],
            'maker_in_gt7': alloc['maker_in_gt7'],
            'manufacturer_ir_package': maker_pkg,
        },
        'gt5_asset_sources': {k: {'vfs_path': available[k], 'archive': asset_sources[k]} for k in available},
        'geometry_summary': geom_stats,
        'state_scenes': scene_stats,
        'media_summary': media_stats,
        'file_sha256': checksums,
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    return out_dir




def main(argv=None) -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(description='Export GT5 vehicles into Museum Vehicle IR v1.')
    parser.add_argument('--gen', choices=('gt5',), default='gt5', help='source generation')
    parser.add_argument('--cars', nargs='*', help='GT5 car labels to export')
    parser.add_argument('--all', action='store_true', help='Export all vehicles in SpecDB')
    parser.add_argument('--ir-root', type=Path, help='IR output root (default: first ir.roots entry)')
    parser.add_argument('--reference-pack', help='local non-public reference pack directory')
    args = parser.parse_args(argv)
    if not args.cars and not args.all:
        parser.error('provide --cars LABEL [...] or --all')
    ir_root = args.ir_root.resolve() if args.ir_root else cfg.ir.roots[0]
    ir_root = cfg.ensure_output_path(ir_root, label='IR root')
    pack = get_pack(args.reference_pack, cfg, required=True)
    alloc_path = cfg.registry.dir / 'id_allocations.json'
    if not alloc_path.exists():
        build_registry(gt7_catalog_path=cfg.paths.catalog, output_dir=cfg.registry.dir, reference_pack=pack)
    alloc_map = json.loads(alloc_path.read_text(encoding='utf-8'))

    reader = Gt5ArchiveReader()
    reader.ensure_indexes()
    source_index = VehicleFiles(reader)
    shared = archive_shared(reader, source_index, ir_root)
    specdb = Gt5SpecDb.load(reader=reader, cache_raw_dir=shared)

    targets = sorted(specdb.label_to_car_id.keys()) if args.all else args.cars
    for lbl in targets:
        out = export_car_ir(lbl, specdb, reader, alloc_map, ir_root=ir_root,
                            source_index=source_index, pack=pack)
        m = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        ext = m['geometry_summary'].get('exterior_hq', {})
        print(
            f'Exported {m["museum_uid"]} -> {m["target_car_label"]} (id={m["target_car_id"]}, mc={m["target_model_code"]}) | '
            f'tris={ext.get("triangles_total")} dims={ext.get("dimensions_m")} textures={len(list((out/"geometry"/"textures").glob("*.png")))}'
        )


if __name__ == '__main__':
    main()
