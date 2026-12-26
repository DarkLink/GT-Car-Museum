# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only parts preflight. Does not export or register any vehicle."""

from __future__ import annotations

from pathlib import Path
import csv
import json

from modkit.config import get_config
from modkit.paths import open_plaintext_vfs
from modkit.registry.build_registry import make_target_car_label
from modkit.targets.gt7 import compile_gt7 as gt
from modkit.targets.gt7 import stock_import as stock
from modkit.frontends.gt5 import export_ir


def check(ed, classes, label, phys):
    stock.vehicle_type(ed['CarType'], phys)
    stock.combustion_engine(ed['ENGINE'], phys['engine'])
    stock.transmission(ed['GEAR'], phys['gear'], gt4_raw=phys.get('gt4_raw'))
    su = stock.suspension_row(ed['SUSPENSION'], phys)
    gt._apply_gt5_springs(label, phys['suspension'], su)
    gt._apply_gt5_dampers(label, phys['suspension'], su)
    gt._apply_gt5_aero_alignment(label, phys['chassis'], phys['suspension'], bytearray(464), su)
    stock.running_base(ed['DRIVETRAIN'], phys, 7000, classes)


def _shared_raw_dir(cfg, reader, out_dir):
    candidates = [Path(root) for root in cfg.ir.roots] + [Path(out_dir) / 'ir', cfg.build.dir / 'batch/ir']
    for root in candidates:
        shared = root / 'shared/gt5' / reader.patch_sha256 / 'source'
        if shared.is_dir():
            return shared
    fallback = cfg.gt5.cache_dir / 'raw' if cfg.gt5.cache_dir is not None else cfg.build.dir / 'cache/raw'
    return fallback


def screen(rows, *, out_dir=None, plaintext_archive=None):
    cfg = get_config()
    out_dir = cfg.ensure_output_path(out_dir or cfg.build.dir, label='screen output')
    out_dir.mkdir(parents=True, exist_ok=True)
    vfs = open_plaintext_vfs(cfg, plaintext_archive)
    raw = vfs.read_node(vfs.lookup(gt.GPB_VFS_PATH)[2])
    writer = gt.gt7_dmsb_writer
    tables = {k.split('/')[-1][:-5]: data for k, data in writer.parse_gpb4_full(raw)[1]
              if k.endswith('.dmsb')}
    ed = {name: writer.DmsbEditor(tables[name], name)
          for name in ('GEAR', 'ENGINE', 'SUSPENSION', 'CarType', 'DRIVETRAIN')}
    ct = ed['CarType']
    classes = [frozenset(ct.get_str(r, 8) for r in ct.rows if r[off]) for off in (20, 21)]
    reader = export_ir.Gt5ArchiveReader()
    db = export_ir.Gt5SpecDb.load(reader, _shared_raw_dir(cfg, reader, out_dir))
    manifest = cfg.build.published_manifest
    live = json.loads(manifest.read_text('utf8'))['cars'] if manifest.exists() else {}
    registry = json.loads((cfg.registry.dir / 'id_allocations.json').read_text('utf8'))
    for row in rows:
        label = row['label']
        alloc = registry['gt5:' + label]
        if (alloc['target_car_label'] != make_target_car_label(label)
                or alloc['orig_car_id'] != int(row['source_id'])):
            raise ValueError(f'Stale queue entry: {label}')
        row['target_car_label'] = alloc['target_car_label']
        row['target_car_id'] = alloc['target_car_id']
        row['installed'] = row['target_car_label'] in live
        row['model_check'] = 'premium: cockpit/meter pending' if row['quality'] == 'premium' else 'not evaluated'
        row['conversion_gaps'] = 'skipped' if row['physics_gaps'] else ''
        if not row['physics_gaps']:
            phys = json.loads(json.dumps(db.get_car_record(int(row['source_id']))))
            try:
                check(ed, classes, label, phys)
            except (KeyError, ValueError, IndexError) as exc:
                row['conversion_gaps'] = f'{type(exc).__name__}: {exc}'
    passed = [r for r in rows if not r['installed'] and not r['conversion_gaps']]
    for name, items in [('batch_screen', rows), ('batch_shortlist', passed)]:
        out = out_dir / (name + '.csv')
        with out.open('w', encoding='utf-8-sig', newline='') as stream:
            csvout = csv.DictWriter(stream, fieldnames=list(rows[0]))
            csvout.writeheader()
            csvout.writerows(items)
        print(out, len(items))
