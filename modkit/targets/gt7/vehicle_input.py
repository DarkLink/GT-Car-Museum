# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Validated single vehicle input. Logical registry codes are not VFS allocations."""
import hashlib
import json
from pathlib import Path

from modkit.frontends.gt5.variation import default_variation
from modkit.registry.build_registry import make_target_car_label


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_vehicle(root, registry, *, gen: str = 'gt5'):
    root = Path(root).resolve()
    manifest = read_json(root / 'manifest.json')
    if gen == 'gt4' or manifest.get('source_gen') == 'gt4':
        raise ValueError('Experimental GT4 source bundle is not admissible for GT7 vehicle compilation')
    uid = f'{gen}:{root.name}'
    allocation = registry[uid]
    if manifest['museum_uid'] != uid or manifest['ir_version'] != '1.0' or manifest['source_gen'] != gen:
        raise ValueError('Unexpected vehicle identity or schema')
    for key in ('orig_car_id', 'orig_label', 'orig_model_code', 'target_car_id',
                'target_car_label', 'target_model_code', 'quality_tier', 'variant_category'):
        if manifest[key] != allocation[key]:
            raise ValueError(f'{uid} registry mismatch at {key}')
    if manifest['orig_label'] != root.name or manifest['target_car_label'] != make_target_car_label(root.name, gen=gen):
        raise ValueError('Unexpected vehicle label')
    hashes = manifest['file_sha256']
    required = {'physics.json', 'localization.json', 'source_inventory.json', 'variations.json',
                'geometry/wheel_hq.glb', 'geometry/exterior_hq.glb', 'geometry/materials.json',
                'media/thumbnail_gt7_1200x776.png'}
    if gen == 'gt5':
        required.update({'geometry/exterior_textured.glb',
                         f"geometry/states/wheel/race/{manifest['orig_model_code']}.glb"})
    if required - hashes.keys():
        raise ValueError(f'Unverified vehicle inputs {sorted(required - hashes.keys())}')
    for name, expected in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'{uid} stale IR file {name}')
    phys, loc, inventory, colors = [read_json(root / (key + '.json'))
                                    for key in ('physics', 'localization', 'source_inventory', 'variations')]
    if (phys['car_id'] != manifest['orig_car_id'] or phys['orig_label'] != root.name
            or phys['maker_code'] != allocation['maker_code'] or inventory.get('orig_label', inventory.get('car_label')) != root.name
            or phys['model_code'] != manifest['orig_model_code']):
        raise ValueError(f'{gen.upper()} source identity mismatch')
    if gen == 'gt5' and inventory['model_code'] != phys['model_code']:
        raise ValueError('GT5 source identity mismatch')
    for name, entry in inventory['files'].items():
        if entry.get('status') == 'archived' and hashes.get('source/' + name) != entry['sha256']:
            raise ValueError(f'Unverified source {name}')
    if len(colors['items']) != colors['count']:
        raise ValueError('Invalid variation count')
    if gen == 'gt5':
        default_color = default_variation(colors['items'])
    else:
        marked = [v['var_index'] for v in colors['items'] if v.get('is_default')]
        default_color = marked[0] if marked else (colors['items'][0]['var_index'] if colors['items'] else 1)
    return dict(ir_key=root.name, ir_dir=str(root), phys=phys, man=manifest, loc=loc,
                car_id=manifest['target_car_id'], label=manifest['target_car_label'],
                year=phys['year'], price=phys['price_cr'], default_color=default_color)


def chassis_offsets(phys):
    ch = phys['chassis']
    wb, front, rear = [float(ch[k]) / 2000 for k in ('wheelbase_mm', 'tread_front_mm', 'tread_rear_mm')]
    single_front = (ch.get('topology') == 'single_front'
                    and int(ch.get('wheel_layout_raw', -1)) == 2)
    if not (0 < wb < float('inf') and 0 < rear < float('inf')):
        raise ValueError('Invalid GT5 wheelbase or track')
    if not (front > 0 or (single_front and front == 0)):
        raise ValueError('Invalid GT5 wheelbase or track')
    return -wb, wb, front, rear


def gearbox(gear):
    count = gear['gear_count']
    ratios = gear['ratios']
    if not (1 <= count <= 11 and 0 < gear['final_drive_min'] <= gear['final_drive'] <= gear['final_drive_max']):
        raise ValueError('gear range')
    if gear['auto_set']:
        low, high, preset = gear['speed_range_kmh']
        if not (4 <= count <= 9) or ratios or not (0 < low <= preset <= high):
            raise ValueError('adjustable gears')
    elif len(ratios) != count or min(ratios) <= 0 or gear['reverse_ratio'] <= 0:
        raise ValueError('fixed gears')


def rear_differential(diff):
    front, rear = diff['front'], diff['rear']
    fields = ('initial_torque', 'acceleration', 'braking')
    if front['type_code'] != 102 or any(front[k] != [0, 0, 0] for k in fields):
        raise ValueError('front differential')
    kind = (diff['category'], rear['type_code'])
    # Category describes adjustability independently of the axle mechanism.
    # 34/35 same-label fixed 109 samples correspond to GT7 type 3.
    mapping = {(1, 109): (10003, 3), (0, 109): (10000, 3), (0, 104): (10000, 4),
               # GT4 open/non-LSD types carry zero triplets; GT7 open rows are
               # category 10000 type 0 with the same zeroed parameters.
               (0, 102): (10000, 0), (0, 110): (10000, 0)}
    if kind not in mapping:
        raise ValueError('rear differential')
    category, axle_type = mapping[kind]
    for field, limit in zip(fields, (30, 100, 100)):
        lo, hi, default = rear[field]
        if not (0 <= lo <= default <= hi and default <= limit and (lo == hi) == (category == 10000)):
            raise ValueError('differential range')
    return category, axle_type


def physics_gaps(phys):
    gaps = []
    for check, key in ((chassis_offsets, None), (gearbox, 'gear'), (rear_differential, 'lsd')):
        try:
            check(phys if key is None else phys[key])
        except KeyError:
            gaps.append('missing ' + (key or 'chassis'))
        except ValueError as exc:
            gaps.append(str(exc))
    dt, br = phys.get('drivetrain', {}), phys.get('brake', {})
    layout = dt.get('layout')
    names = {0: 'FR', 1: 'FF', 2: '4WD', 3: 'MR', 4: 'RR'}
    if (layout not in names or not 0 < dt.get('inertia', 0) <= 1
            or dt.get('layout_name', names.get(layout)) != names[layout]):
        gaps.append('drivetrain')
    if not 0 < br.get('rear_raw', 0) <= br.get('front_raw', 0) <= 255:
        gaps.append('brake')
    return gaps
