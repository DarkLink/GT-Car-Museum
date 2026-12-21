# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only evidence for source states and GT7 active wing registrations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

from modkit.config import get_config
from modkit.paths import open_plaintext_vfs, resolve_output
from modkit.targets.gt7 import compile_gt7 as gt


def inspect_glb(path):
    raw = path.read_bytes()
    size, kind = struct.unpack_from('<I4s', raw, 12)
    if raw[:4] != b'glTF' or kind != b'JSON':
        raise ValueError(path)
    doc = json.loads(raw[20:20 + size])
    groups = Counter()
    candidates = []
    for node in doc['nodes']:
        name = node.get('name', '')
        meta = node.get('extras', {})
        group = name.strip('|').split('|')[0]
        groups[group] += 1
        wing = bool(re.search('wing|aero|spoiler|active', name, re.I))
        if wing or group != 'GTBE_BODY' or meta.get('switches') or re.search('light|brake|night|day|effect', name, re.I):
            candidates.append(dict(path=name, source=meta, wing_name=wing,
                                   custom_option='GT5_CUSTOM_C_OPT_' in name))
    return dict(groups=groups, animation_tracks=len(doc.get('animations', [])), candidates=candidates)


def coverage(root, manifest):
    result = {}
    for label, car in manifest['cars'].items():
        folder = root / label.split('__')[0]
        inventory = json.loads((folder / 'source_inventory.json').read_text('utf8'))
        assets = {}
        for key, item in inventory['files'].items():
            entry = dict(status=item['status'], inputs=item.get('ir_inputs', []))
            if item['status'] == 'archived':
                raw = (folder / 'source' / item['archive_path']).read_bytes()
                if len(raw) != item['bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
                    raise ValueError(f'Archive mismatch: {label}/{key}')
                entry['verified'] = True
            assets[key] = entry
        passes = {}
        for mode in ('body', 'race_body'):
            data = car[mode]
            routes = data.get('source_routes', [])
            passes[mode] = dict(source='geometry/exterior_textured.glb', routes=routes,
                                counts=Counter(r['route'] for r in routes),
                                live_materials=data.get('live_materials'),
                                brake=data.get('brake'), paint=data.get('diffuse_atlas', {}).get('native_paint'))
        result[label] = dict(assets=assets, passes=passes)
    return result


def main(argv=None):
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, help='directory containing deploy_manifest.json')
    parser.add_argument('--out', type=Path, help='explicit output JSON path (default: do not write)')
    parser.add_argument('--ir-root', type=Path, help='GT5 IR root (default: first ir.roots entry)')
    parser.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS input')
    args = parser.parse_args(argv)
    folder = args.build or cfg.build.dir
    manifest_path = folder / 'deploy_manifest.json' if folder.is_dir() else folder
    manifest = json.loads(manifest_path.read_text('utf8'))
    vfs = open_plaintext_vfs(cfg, args.plaintext_archive)
    database = vfs.read_node(vfs.lookup(gt.GPB_VFS_PATH)[2])
    writer = gt.gt7_dmsb_writer
    data, = [d for key, d in writer.parse_gpb4_full(database)[1] if key.endswith('/ACTIVEWING.dmsb')]
    table = writer.DmsbEditor(data, 'ACTIVEWING')
    labels = sorted(table.get_str(row, 16) for row in table.rows)
    report = dict(gt7_activewing_labels=labels, models={})
    root = (args.ir_root or cfg.ir.roots[0]) / 'gt5'
    report['overlay'] = manifest.get('overlay_vol_sha256')
    report['coverage'] = coverage(root, manifest)
    for path in sorted(root.glob('*/geometry/states/*/*/*.glb')):
        key = path.relative_to(root)
        state = inspect_glb(path)
        state['gt7_label_match'] = key.parts[0] in labels
        report['models'][key.as_posix()] = state
        wings = [c for c in state['candidates'] if c['wing_name']]
        print(key, 'wing names / outside custom options', len(wings),
              sum(not c['custom_option'] for c in wings), 'groups', dict(state['groups']))
    if not report['models']:
        raise FileNotFoundError(root)
    if args.out is not None:
        out = resolve_output(args.out, args.out, cfg, label='state-audit output')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(out)
    else:
        print('state audit computed; pass --out PATH to write JSON')


if __name__ == '__main__':
    main()
