#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Cross-generation Vehicle Registry & zero-conflict ID allocator.

Loads:
- GT7 baseline catalog (587 cars, read-only from data/cars/catalog.json)
- GT5 SpecDB + PDIPFS/GT.VOL index (1,149 cars)

Outputs (under data/modkit/registry/):
- vehicles.sqlite
- id_allocations.json
- registry_summary.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from modkit.config import get_config
from modkit.frontends.gt5.specdb import Gt5SpecDb
from modkit.frontends.gt5.vol_reader import Gt5ArchiveReader
from modkit.packs import PackError, get_pack

# Generation-partitioned modelCode prefixes & overflow car_id base
GEN_PREFIX_MAP = {
    'gt1': '91',
    'gt2': '92',
    'gt3': '93',
    'gt4': '94',
    'gt5': '95',
    'gt6': '96',
    'gts': '97',
    'gtp': '98',
    'ext': '99',
}
GT5_OVERFLOW_CAR_ID_BASE = 15000
MAX_GT7_CAR_LABEL_LEN = 34

_PROMO_SUFFIXES = ('_ac', '_cf', '_crl', '_dl', '_bm', '_bm_un', '_gtcolor', '_gtcolor_pc', '_pc', '_sc_mp2', '_sc_mp3', '_gamestop_10')
_REGIONAL_SUFFIXES = ('_eu', '_us', '_jp')


def _canonicalize_label(orig_label: str, year: int, maker_code: str) -> str:
    s = orig_label.lower().strip()
    # Strip trailing quality / region / promo variants carefully
    changed = True
    while changed:
        changed = False
        for suf in ('_std', '_rm', '_eu', '_us', '_jp', '_ac', '_cf', '_crl', '_dl', '_bm', '_bm_un', '_gtcolor_pc', '_gtcolor', '_pc'):
            if s.endswith(suf):
                s = s[: -len(suf)]
                changed = True
                break
    # Strip promo suffixes inserted before year (e.g. mx5_eu_89 -> mx5_89)
    s = re.sub(r'_(eu|us|jp|std|rm|ac|cf|crl|dl|bm|gtcolor)(?=_\d{2}(?:_|$))', '', s)

    # Regional twin synonyms
    s = re.sub(r'\b(eunos_)?(mx5|miata)\b', 'roadster', s)
    s = s.replace('mx5_', 'roadster_').replace('miata_', 'roadster_')
    s = re.sub(r'^vitz_', 'yaris_', s)
    s = s.replace('lutecia_', 'clio_')
    s = re.sub(r'^vauxhall_', 'opel_', s)
    s = re.sub(r'^acura_nsx', 'nsx', s)
    s = re.sub(r'^acura_integra', 'integra', s)
    s = re.sub(r'^acura_rsx', 'integra', s)

    maker_norm = re.sub(r'^au_', '', maker_code.lower().strip())
    if maker_norm in ('vauxhall',):
        maker_norm = 'opel'
    return f'{maker_norm}:{s}:{year}'


def classify_gt5_variant(orig_label: str, has_hq_model: bool, has_thumb: bool) -> str:
    lbl = orig_label.lower()
    if not has_hq_model and not has_thumb:
        return 'hidden_or_test'
    if lbl.startswith('!') or lbl.startswith('#') or lbl.endswith('_bm_un'):
        return 'hidden_or_test'
    if re.search(r'_std($|_)', lbl):
        return 'standard_twin'
    if re.search(r'_rm($|_)', lbl):
        return 'racing_modification'
    if any(tok in lbl for tok in ('_ac', '_cf', '_crl', '_dl', '_bm', '_gtcolor', 'gamestop', 'chromeline', 'stealth', 'x2010_5g')):
        return 'promo_stealth_chrome'
    if (
        re.search(r'_(eu|us|jp)(_|$)', lbl)
        or lbl.startswith(('mx5_', 'miata_', 'vauxhall_', 'lutecia_', 'vitz_', 'acura_nsx', 'acura_integra'))
    ):
        return 'regional_duplicate'
    return 'official_unique'


def classify_quality_tier(hq_size: int, has_meter: bool) -> str:
    if hq_size >= 500_000:
        return 'premium' if has_meter else 'standard_upgraded'
    return 'standard'


def make_target_car_label(orig_label: str, gen: str = 'gt5') -> str:
    suffix = f'__{gen}'
    candidate = f'{orig_label}{suffix}'
    if len(candidate) <= MAX_GT7_CAR_LABEL_LEN:
        return candidate
    h = hashlib.sha1(orig_label.encode('utf-8')).hexdigest()[:4]
    max_prefix = MAX_GT7_CAR_LABEL_LEN - len(suffix) - 1 - len(h)
    return f'{orig_label[:max_prefix]}_{h}{suffix}'


GT4_TARGET_CAR_ID_BASE = 20000
GT4_TARGET_VARIANT = 'target_import'
GT4_TARGET_TIER = 'experimental'


def iter_gt4_target_roots(ir_roots) -> List[Tuple[Path, dict]]:
    """Yield ``(root, manifest)`` for explicit GT4 target IR roots."""
    found: Dict[str, Tuple[Path, dict]] = {}
    for raw in ir_roots or ():
        base = Path(raw)
        if not base.exists():
            raise ValueError(f'GT4 target IR root not found: {base}')
        if (base / 'manifest.json').is_file():
            candidates = [base]
        elif base.is_dir():
            candidates = sorted(p.parent for p in base.glob('*/manifest.json'))
        else:
            candidates = []
        for root in candidates:
            try:
                manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise ValueError(f'Unreadable GT4 manifest: {root / "manifest.json"}') from exc
            if manifest.get('source_gen') != 'gt4':
                continue
            if manifest.get('ir_version') != 'gt4-target-1':
                if manifest.get('ir_version') == 'gt4-inspection-1':
                    continue
                raise ValueError(f'Unexpected GT4 IR schema in {root}: {manifest.get("ir_version")!r}')
            key = root.resolve().as_posix()
            if key not in found:
                found[key] = (root.resolve(), manifest)
    if ir_roots and not found:
        raise ValueError('No admissible gt4-target-1 IR found in --gt4-ir-root')
    return [found[key] for key in sorted(found)]


def allocate_gt4_targets(ir_roots, *, allocated_ids: Set[int], allocated_labels: Set[str],
                         allocated_mcs: Set[str], gt7_brands_norm: Set[str]) -> List[dict]:
    """Validate GT4 target IRs and append deterministic allocations in place."""
    from modkit.targets.gt7.vehicle_input import _load_gt4_target

    specs = []
    for root, manifest in iter_gt4_target_roots(ir_roots):
        brand = manifest.get('brand') or {}
        slug = str(brand.get('slug') or '').strip()
        if not slug:
            raise ValueError(f'GT4 target IR lacks brand slug: {root}')
        uid = f'gt4:{root.name}'
        provisional = {
            'orig_car_id': manifest.get('orig_car_id'),
            'orig_label': root.name,
            'orig_model_code': manifest.get('orig_model_code'),
            'target_car_id': 1,
            'target_car_label': make_target_car_label(root.name, gen='gt4'),
            'target_model_code': '94000001',
            'quality_tier': GT4_TARGET_TIER,
            'variant_category': GT4_TARGET_VARIANT,
            'maker_code': slug,
        }
        spec = _load_gt4_target(root, manifest, {uid: provisional})
        specs.append((spec, slug))

    records: List[dict] = []
    model_seq = 1
    for spec, slug in sorted(specs, key=lambda pair: pair[0]['ir_key']):
        root = Path(spec['ir_dir'])
        manifest, phys, loc = spec['man'], spec['phys'], spec['loc']
        orig_label = spec['ir_key']
        uid = f'gt4:{orig_label}'
        target_label = make_target_car_label(orig_label, gen='gt4')
        if target_label in allocated_labels:
            raise ValueError(f'GT4 target label collision: {target_label}')
        target_id = GT4_TARGET_CAR_ID_BASE
        while target_id in allocated_ids:
            target_id += 1
        while True:
            target_mc = f"{GEN_PREFIX_MAP['gt4']}{model_seq:06d}"
            model_seq += 1
            if target_mc not in allocated_mcs:
                break
        allocated_ids.add(target_id)
        allocated_labels.add(target_label)
        allocated_mcs.add(target_mc)
        names = loc.get('names', {})
        en = ((names.get('american') or {}).get('Name')
              or (names.get('british') or {}).get('Name') or orig_label)
        zh = ((names.get('big5') or {}).get('Name')
              or (names.get('american') or {}).get('Name') or orig_label)
        ja = ((names.get('japanese') or {}).get('Name')
              or (names.get('american') or {}).get('Name') or orig_label)
        maker_norm = re.sub(r'[^a-z0-9]', '', slug.lower())
        maker_in_gt7 = maker_norm in gt7_brands_norm
        records.append({
            'museum_uid': uid,
            'source_gen': 'gt4',
            'source_build': manifest.get('source_build', 'GT4'),
            'orig_car_id': int(manifest['orig_car_id']),
            'orig_label': orig_label,
            'orig_model_code': str(manifest['orig_model_code']),
            'canonical_vehicle_key': _canonicalize_label(orig_label, int(phys.get('year') or 0), slug),
            'canonical_primary_uid': uid,
            'is_internal_duplicate': False,
            'variant_category': GT4_TARGET_VARIANT,
            'quality_tier': GT4_TARGET_TIER,
            'gt7_overlap_status': 'gt4_target',
            'year': int(phys.get('year') or 0),
            'price': int(phys.get('price_cr') or 0),
            'maker_id': int(phys.get('maker_id') or 0),
            'maker_code': slug,
            'maker_in_gt7': maker_in_gt7,
            'tuner_id': int(phys.get('maker_id') or 0),
            'tuner_code': slug,
            'name_en': str(en),
            'name_zh_tw': str(zh),
            'name_ja': str(ja),
            'mass_kg': phys.get('chassis', {}).get('mass_kg'),
            'hq_size_bytes': sum((root / name).stat().st_size for name in (
                'models/menu/body.mdl4', 'models/menu/wheel.mdl4')),
            'hq_source': 'gt4_target_ir',
            'has_meter': False,
            'has_thumb': True,
            'target_car_id': target_id,
            'target_car_label': target_label,
            'target_model_code': target_mc,
        })
    return records


def load_gt7_baseline(catalog_path: Path | None = None) -> List[dict]:
    if catalog_path is None:
        catalog_path = get_config().paths.catalog
    if not catalog_path.exists():
        raise FileNotFoundError(f'GT7 baseline catalog not found: {catalog_path}')
    data = json.loads(catalog_path.read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        raise ValueError(f'Unexpected GT7 catalog structure in {catalog_path}')
    return data


def build_registry(
    gt7_catalog_path: Path | None = None,
    output_dir: Path | None = None,
    reference_pack: str | Path | None = None,
    gt4_ir_roots: List[Path] | None = None,
) -> dict:
    cfg = get_config()
    if gt7_catalog_path is None:
        gt7_catalog_path = cfg.paths.catalog
    if output_dir is None:
        output_dir = cfg.registry.dir
    output_dir = cfg.ensure_output_path(output_dir, label='registry output')
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = Gt5ArchiveReader()
    reader.ensure_indexes()
    specdb = Gt5SpecDb.load(reader=reader)
    gt7_cars = load_gt7_baseline(gt7_catalog_path)

    gt7_ids: Set[int] = {int(c['id']) for c in gt7_cars}
    gt7_labels: Set[str] = {str(c['label']) for c in gt7_cars}
    gt7_model_codes: Set[str] = {str(c['modelCode']) for c in gt7_cars}
    gt7_brands: Set[str] = {str(c.get('brandSlug', '')).lower() for c in gt7_cars}
    # Normalize GT7 makers that differ slightly in slug (e.g. alfa_romeo vs alfaromeo)
    gt7_brands_norm: Set[str] = {re.sub(r'[^a-z0-9]', '', b) for b in gt7_brands if b}

    meter_paths = set(reader.list_paths('car/meter/'))
    thumb_paths = set(reader.list_paths('car/thumbnail_M/'))

    # Map canonical keys among GT7 cars for canonical overlap detection
    gt7_canon_keys: Set[str] = set()
    for c in gt7_cars:
        gt7_canon_keys.add(_canonicalize_label(str(c['label']), int(c.get('year') or 0), str(c.get('brandSlug', ''))))

    # Build GT5 vehicle entries
    gt5_records: List[dict] = []
    allocated_ids: Set[int] = set(gt7_ids) | {3700, 3701}  # reserve Round #1 PoC IDs too
    allocated_labels: Set[str] = set(gt7_labels) | {'rygt_roadster_89', 'rygt_roadster_us_89'}
    allocated_mcs: Set[str] = set(gt7_model_codes) | {'90003700', '90003701'}

    seen_canon: Dict[str, str] = {}
    for cid in sorted(specdb.car_labels.keys()):
        orig_label = specdb.car_labels[cid]
        rec = specdb.get_car_record(cid)
        mc = rec['model_code']
        hq_path = f'car/hq/{mc}' if mc else ''
        hq_entry = reader.get_entry(hq_path) if hq_path else None
        hq_size = hq_entry.size if hq_entry else 0
        hq_src = hq_entry.source if hq_entry else 'missing'
        has_meter = f'car/meter/{mc}' in meter_paths
        thumb_path = f'car/thumbnail_M/{orig_label}_00'
        has_thumb = thumb_path in thumb_paths

        variant_cat = classify_gt5_variant(orig_label, bool(hq_entry), has_thumb)
        quality_tier = classify_quality_tier(hq_size, has_meter)
        canon_key = _canonicalize_label(orig_label, rec['year'], rec['maker_code'])

        if orig_label in gt7_labels:
            overlap_status = 'exact_label_match'
        elif canon_key in gt7_canon_keys:
            overlap_status = 'canonical_match'
        else:
            overlap_status = 'gt7_missing'

        is_internal_dup = canon_key in seen_canon
        canon_primary = seen_canon.setdefault(canon_key, f'gt5:{orig_label}')

        maker_norm = re.sub(r'[^a-z0-9]', '', rec['maker_code'].lower())
        maker_in_gt7 = maker_norm in gt7_brands_norm

        # Deterministic zero-conflict target IDs
        target_id = cid if cid not in allocated_ids else (GT5_OVERFLOW_CAR_ID_BASE + cid)
        while target_id in allocated_ids:
            target_id += 1
        allocated_ids.add(target_id)

        target_label = make_target_car_label(orig_label, 'gt5')
        assert target_label not in allocated_labels, f'Target label collision: {target_label}'
        assert len(target_label) <= MAX_GT7_CAR_LABEL_LEN
        allocated_labels.add(target_label)

        target_mc = f"{GEN_PREFIX_MAP['gt5']}{cid:06d}"
        assert target_mc not in allocated_mcs, f'Target modelCode collision: {target_mc}'
        allocated_mcs.add(target_mc)

        gt5_records.append(
            {
                'museum_uid': f'gt5:{orig_label}',
                'source_gen': 'gt5',
                'source_build': reader.build_info['title_id'],
                'orig_car_id': cid,
                'orig_label': orig_label,
                'orig_model_code': mc,
                'canonical_vehicle_key': canon_key,
                'canonical_primary_uid': canon_primary,
                'is_internal_duplicate': is_internal_dup,
                'variant_category': variant_cat,
                'quality_tier': quality_tier,
                'gt7_overlap_status': overlap_status,
                'year': rec['year'],
                'price': rec['price'],
                'maker_id': rec['maker_id'],
                'maker_code': rec['maker_code'],
                'maker_in_gt7': maker_in_gt7,
                'tuner_id': rec['tuner_id'],
                'tuner_code': rec['tuner_code'],
                'name_en': rec['names']['en']['name'],
                'name_zh_tw': rec['names']['zh_tw']['name'],
                'name_ja': rec['names']['ja']['name'],
                'mass_kg': rec['chassis'].get('mass_kg'),
                'hq_size_bytes': hq_size,
                'hq_source': hq_src,
                'has_meter': has_meter,
                'has_thumb': has_thumb,
                'target_car_id': target_id,
                'target_car_label': target_label,
                'target_model_code': target_mc,
            }
        )

    gt4_records: List[dict] = []
    if gt4_ir_roots:
        gt4_records = allocate_gt4_targets(
            gt4_ir_roots, allocated_ids=allocated_ids, allocated_labels=allocated_labels,
            allocated_mcs=allocated_mcs, gt7_brands_norm=gt7_brands_norm,
        )

    # Write SQLite database
    db_path = output_dir / 'vehicles.sqlite'
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE source_builds (
                source_gen TEXT PRIMARY KEY,
                build_id TEXT NOT NULL,
                pfs_ver TEXT,
                vehicle_count INTEGER NOT NULL
            );
            CREATE TABLE manufacturers (
                source_gen TEXT NOT NULL,
                maker_id INTEGER NOT NULL,
                maker_code TEXT NOT NULL,
                maker_in_gt7 INTEGER NOT NULL,
                PRIMARY KEY (source_gen, maker_id)
            );
            CREATE TABLE vehicles (
                museum_uid TEXT PRIMARY KEY,
                source_gen TEXT NOT NULL,
                orig_car_id INTEGER NOT NULL,
                orig_label TEXT NOT NULL,
                orig_model_code TEXT,
                canonical_vehicle_key TEXT NOT NULL,
                canonical_primary_uid TEXT,
                is_internal_duplicate INTEGER NOT NULL,
                variant_category TEXT NOT NULL,
                quality_tier TEXT NOT NULL,
                gt7_overlap_status TEXT NOT NULL,
                year INTEGER,
                price INTEGER,
                maker_code TEXT,
                maker_in_gt7 INTEGER NOT NULL,
                tuner_code TEXT,
                name_en TEXT,
                name_zh_tw TEXT,
                name_ja TEXT,
                mass_kg INTEGER,
                hq_size_bytes INTEGER,
                hq_source TEXT,
                has_meter INTEGER NOT NULL,
                has_thumb INTEGER NOT NULL
            );
            CREATE TABLE allocations (
                museum_uid TEXT PRIMARY KEY,
                target_car_id INTEGER UNIQUE NOT NULL,
                target_car_label TEXT UNIQUE NOT NULL,
                target_model_code TEXT UNIQUE NOT NULL
            );
            CREATE INDEX idx_vehicles_gen ON vehicles(source_gen);
            CREATE INDEX idx_vehicles_canon ON vehicles(canonical_vehicle_key);
            CREATE INDEX idx_vehicles_variant ON vehicles(variant_category);
            """
        )

        cur.execute(
            'INSERT INTO source_builds VALUES (?, ?, ?, ?)',
            ('gt7', 'GT7-PS4-1.71', '1.71', len(gt7_cars)),
        )
        cur.execute(
            'INSERT INTO source_builds VALUES (?, ?, ?, ?)',
            ('gt5', reader.build_info['title_id'], str(reader.build_info['pfs_ver']), len(gt5_records)),
        )
        if gt4_records:
            builds = sorted({r['source_build'] for r in gt4_records})
            if len(builds) != 1:
                raise ValueError(f'Mixed GT4 source builds in one registry: {builds}')
            cur.execute(
                'INSERT INTO source_builds VALUES (?, ?, ?, ?)',
                ('gt4', builds[0], '1.01', len(gt4_records)),
            )

        for mid, mcode in sorted(specdb.makers.items()):
            mnorm = re.sub(r'[^a-z0-9]', '', mcode.lower())
            cur.execute(
                'INSERT INTO manufacturers VALUES (?, ?, ?, ?)',
                ('gt5', mid, mcode, int(mnorm in gt7_brands_norm)),
            )
        for mid, mcode, maker_in_gt7 in sorted({
                (r['maker_id'], r['maker_code'], int(r['maker_in_gt7'])) for r in gt4_records}):
            cur.execute(
                'INSERT OR IGNORE INTO manufacturers VALUES (?, ?, ?, ?)',
                ('gt4', mid, mcode, maker_in_gt7),
            )

        # Insert GT7 baseline rows
        for c in gt7_cars:
            lbl = str(c['label'])
            cid = int(c['id'])
            mc = str(c['modelCode'])
            uid = f'gt7:{lbl}'
            brand = str(c.get('brandSlug', ''))
            yr = int(c.get('year') or 0)
            canon = _canonicalize_label(lbl, yr, brand)
            names = c.get('names') or {}
            cur.execute(
                'INSERT INTO vehicles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (
                    uid, 'gt7', cid, lbl, mc, canon, uid, 0,
                    'gt7_baseline', 'gt7_native', 'gt7_native',
                    yr, int(c.get('priceCr') or 0), brand, 1, brand,
                    names.get('en', ''), names.get('zh-CN', ''), names.get('ja', ''),
                    c.get('weightKg'), 0, 'gt7_vol', 1, 1,
                ),
            )
            cur.execute(
                'INSERT INTO allocations VALUES (?, ?, ?, ?)',
                (uid, cid, lbl, mc),
            )

        # Insert GT5 and GT4 target rows
        for r in (*gt5_records, *gt4_records):
            cur.execute(
                'INSERT INTO vehicles VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (
                    r['museum_uid'], r['source_gen'], r['orig_car_id'], r['orig_label'], r['orig_model_code'],
                    r['canonical_vehicle_key'], r['canonical_primary_uid'], int(r['is_internal_duplicate']),
                    r['variant_category'], r['quality_tier'], r['gt7_overlap_status'],
                    r['year'], r['price'], r['maker_code'], int(r['maker_in_gt7']), r['tuner_code'],
                    r['name_en'], r['name_zh_tw'], r['name_ja'], r['mass_kg'],
                    r['hq_size_bytes'], r['hq_source'], int(r['has_meter']), int(r['has_thumb']),
                ),
            )
            cur.execute(
                'INSERT INTO allocations VALUES (?, ?, ?, ?)',
                (r['museum_uid'], r['target_car_id'], r['target_car_label'], r['target_model_code']),
            )

        conn.commit()
    finally:
        conn.close()

    alloc_map = {
        r['museum_uid']: {
            'target_car_id': r['target_car_id'],
            'target_car_label': r['target_car_label'],
            'target_model_code': r['target_model_code'],
            'orig_car_id': r['orig_car_id'],
            'orig_label': r['orig_label'],
            'orig_model_code': r['orig_model_code'],
            'maker_code': r['maker_code'],
            'maker_in_gt7': r['maker_in_gt7'],
            'variant_category': r['variant_category'],
            'quality_tier': r['quality_tier'],
            'gt7_overlap_status': r['gt7_overlap_status'],
        }
        for r in (*gt5_records, *gt4_records)
    }
    (output_dir / 'id_allocations.json').write_text(json.dumps(alloc_map, indent=2, ensure_ascii=False), encoding='utf-8')

    # Compute summary
    by_variant: Dict[str, int] = {}
    by_tier: Dict[str, int] = {}
    by_overlap: Dict[str, int] = {}
    missing_makers: Set[str] = set()
    for r in (*gt5_records, *gt4_records):
        by_variant[r['variant_category']] = by_variant.get(r['variant_category'], 0) + 1
        by_tier[r['quality_tier']] = by_tier.get(r['quality_tier'], 0) + 1
        by_overlap[r['gt7_overlap_status']] = by_overlap.get(r['gt7_overlap_status'], 0) + 1
        if not r['maker_in_gt7'] and r['maker_code'] not in ('', '-'):
            missing_makers.add(r['maker_code'])

    flagship_uids: List[str] = []
    pack = get_pack(reference_pack, cfg, required=False)
    if pack is not None:
        try:
            flagship_uids = [f'gt5:{label}' for label in pack.six_car().get('baseline_cars', [])]
        except PackError:
            flagship_uids = []
    summary = {
        'gt7_baseline_count': len(gt7_cars),
        'gt5_total_count': len(gt5_records),
        'gt5_unique_canonical_keys': len(seen_canon),
        'gt5_internal_duplicates': sum(1 for r in gt5_records if r['is_internal_duplicate']),
        'by_variant_category': by_variant,
        'by_quality_tier': by_tier,
        'by_gt7_overlap_status': by_overlap,
        'missing_gt5_makers_count': len(missing_makers),
        'missing_gt5_makers_sample': sorted(missing_makers),
        'flagship_targets': {
            uid: alloc_map[uid] for uid in flagship_uids if uid in alloc_map
        },
    }
    if gt4_records or gt4_ir_roots:
        summary['gt4_target_count'] = len(gt4_records)
        summary['gt4_targets'] = {
            r['museum_uid']: alloc_map[r['museum_uid']] for r in gt4_records
        }
    (output_dir / 'registry_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary




def main(argv: list[str] | None = None) -> None:
    import argparse
    cfg = get_config()
    parser = argparse.ArgumentParser(description='Build the cross-generation vehicle registry.')
    parser.add_argument('--out', type=Path, help='registry output directory (default: registry.dir)')
    parser.add_argument('--catalog', type=Path, help='GT7 baseline catalog JSON (default: paths.catalog)')
    parser.add_argument('--reference-pack', help='optional local reference pack for flagship summaries')
    parser.add_argument('--gt4-ir-root', type=Path, action='append', default=None,
                        help='GT4 target IR root (gt4-target-1 directories) to allocate; repeatable')
    args = parser.parse_args(argv)
    summary = build_registry(gt7_catalog_path=args.catalog, output_dir=args.out,
                             reference_pack=args.reference_pack, gt4_ir_roots=args.gt4_ir_root)
    print('Registry built successfully:')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
