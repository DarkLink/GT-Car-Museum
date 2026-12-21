# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Preflight registered GT5 cars against the stock archive. No game writes or model builds."""
from collections import Counter
import argparse
import csv
import json
from pathlib import Path

from modkit.config import get_config

from modkit.frontends.gt5.source_inventory import VehicleFiles
from modkit.frontends.gt5.specdb import Gt5SpecDb
from modkit.frontends.gt5.variation import default_variation, thumbnail
from modkit.frontends.gt5.vol_reader import Gt5ArchiveReader
from modkit.targets.gt7.stock_import import decode_wheel, wheel_table
from modkit.targets.gt7.dealer_paint import swatch_words
from modkit.targets.gt7.vehicle_input import physics_gaps


def scan(root=None, paints=None):
    cfg = get_config()
    if root is None:
        root = cfg.workspace.data / 'modkit'
    root = Path(root)
    reader = Gt5ArchiveReader()
    files = VehicleFiles(reader)
    shared = None
    for candidate in (root / 'ir/shared/gt5' / reader.patch_sha256,
                      *(Path(r) / 'shared/gt5' / reader.patch_sha256 for r in cfg.ir.roots)):
        if (candidate / 'source_inventory.json').exists():
            shared = candidate
            break
    if shared is None:
        raise FileNotFoundError('Run the GT5 IR exporter first')
    db = Gt5SpecDb.load(reader, shared / 'source')
    wheels, labels = wheel_table(shared)
    registry_path = cfg.registry.dir / 'id_allocations.json'
    if not registry_path.is_file():
        registry_path = root / 'registry/id_allocations.json'
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    for uid, alloc in sorted(registry.items()):
        if not uid.startswith('gt5:'):
            continue
        label, mc = alloc['orig_label'], alloc['orig_model_code']
        cid = alloc['orig_car_id']
        reasons = []
        row = {'label': label, 'maker': alloc['maker_code'], 'existing_maker': alloc['maker_in_gt7'],
               'category': alloc['variant_category'], 'overlap': alloc['gt7_overlap_status'],
               'source_id': cid, 'model_code': mc, 'quality': alloc['quality_tier'],
               'layout': None, 'gears': None, 'physics_gaps': 'unknown',
               'colors': 0, 'default_color': None, 'wheel': '', 'source_files': 0, 'missing': '', 'notes': ''}
        try:
            record = db.get_car_record(cid)
            row.update(layout=record['drivetrain'].get('layout'), gears=record['gear'].get('gear_count'),
                       physics_gaps=', '.join(physics_gaps(record)))
            if (record['orig_label'], record['model_code']) != (label, mc):
                reasons.append('registry mismatch')
            variants = record['variations']
            row['colors'] = len(variants)
            row['default_color'] = default_variation(variants)
            if labels.get(cid) != label:
                reasons.append('wheel label')
            axles = decode_wheel(wheels[cid], mc)
            row['wheel'] = ' / '.join(f'{width}/{aspect}R{rim:g}' for rim, aspect, width, _ in axles)
        except (KeyError, ValueError, IndexError) as exc:
            reasons.append(f'{type(exc).__name__} {exc}')
        found = {p for p in files.models[mc] | files.thumbs[label] if reader.resolve_source(p)}
        if paints is not None and row['default_color']:
            for item in sorted(variants, key=lambda v: v['var_index']):
                index = item['var_index']
                path = thumbnail(label, index)
                colors = swatch_words(item)
                paints.append(dict(label=label, source_id=cid, model_code=mc, index=index,
                                   default=index == row['default_color'], name_en=item['name_en'],
                                   name_ja=item['name_ja'], rgb=item['rgb_hex'],
                                   packed=' '.join(f'{c:08X}' for c in colors),
                                   extra=any(colors[1:]), thumbnail=path if path in found else '',
                                   paint_id=item['paint_color_info_id']))
        required = {f'{group}/{mc}' for group in ('car/info', 'car/hq', 'car/race', 'car/interior',
                                                  'wheel/hq', 'wheel/race')}
        if row['default_color']:
            required.add(thumbnail(label, row['default_color']))
        row['source_files'] = len(found)
        row['missing'] = ' '.join(sorted(required - found))
        row['notes'] = ', '.join(reasons)
        yield row




def main(argv=None):
    cfg = get_config()
    parser = argparse.ArgumentParser(description='Scan registered GT5 cars against the stock archive.')
    parser.add_argument('--out', type=Path, help='output directory for stock_queue.csv/factory_colors.csv')
    args = parser.parse_args(argv)
    root = cfg.workspace.data / 'modkit'
    out_dir = cfg.ensure_output_path(args.out or cfg.build.dir, label='stock queue output')
    out_dir.mkdir(parents=True, exist_ok=True)
    paints = []
    rows = list(scan(root, paints))
    out = out_dir / 'stock_queue.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, records in ((out, rows), (out.with_name('factory_colors.csv'), paints)):
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(len(paints), 'paints,', sum(p['extra'] for p in paints), 'multi-slot,',
          sum(bool(p['thumbnail']) for p in paints), 'with numbered thumbnails')
    queue = [r for r in rows if r['category'] == 'official_unique']
    for group in (rows, queue):
        valid = [r for r in group if not r['missing'] and not r['notes']]
        print(sum(not r['physics_gaps'] for r in valid), 'also pass initial physics checks')
        print(Counter(gap for r in valid if r['physics_gaps'] for gap in r['physics_gaps'].split(', ')))
        print(len(group), 'registered,', len(valid), 'pass source checks,',
              sum(r['colors'] == 1 for r in valid), 'with one color')
        print(Counter(r['notes'] for r in group if r['notes']).most_common(6))
    print(out)


if __name__ == '__main__':
    main()
