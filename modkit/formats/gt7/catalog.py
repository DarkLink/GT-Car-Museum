# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Minimal GT7 vehicle catalog extractor from plaintext GPB tables.

Outputs only the public fields required by the registry and race-size tools:
``id``, ``label``, ``modelCode``, ``brandSlug``, and ``year``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modkit.config import get_config
from modkit.formats.gt7 import dmsb
from modkit.paths import open_plaintext_vfs, resolve_output
from modkit.targets.gt7.compile_gt7 import GPB_VFS_PATH


def extract_catalog(vfs) -> list[dict]:
    hit = vfs.lookup(GPB_VFS_PATH)
    if hit is None:
        raise ValueError(f'GPB archive not found in plaintext input: {GPB_VFS_PATH}')
    gpb = dmsb.parse_gpb4(vfs.read_node(hit[2]))
    cc = dmsb.DmsbTable(gpb['CarCodeList.dmsb'], 'CarCodeList')
    tuner = dmsb.DmsbTable(gpb['TUNER.dmsb'], 'TUNER')
    variants = dmsb.DmsbTable(gpb['VARIATION_CARLIST.dmsb'], 'VARIATION_CARLIST')

    tuner_info = {}
    for i in range(tuner.row_count):
        row = tuner.row(i)
        tuner_info[tuner.u32(row, 0)] = tuner.str(row, 8)
    model_by_label = {}
    for i in range(variants.row_count):
        row = variants.row(i)
        label = variants.str(row, 8)
        code = variants.str(row, 16)
        if label and label not in model_by_label:
            model_by_label[label] = code
    rows = []
    for i in range(cc.row_count):
        row = cc.row(i)
        label = cc.str(row, 8)
        if not label:
            continue
        maker_id = cc.u32(row, 0x24)
        slug = tuner_info.get(maker_id, 'unknown')
        year = cc.u32(row, 0x1C)
        rows.append({
            'id': cc.u32(row, 0),
            'label': label,
            'modelCode': model_by_label.get(label, ''),
            'brandSlug': slug,
            'year': year,
            '_sort': (slug, year or 9999, label, cc.u32(row, 0)),
        })
    rows.sort(key=lambda item: item['_sort'])
    for item in rows:
        item.pop('_sort', None)
    return rows


def main(argv=None) -> int:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build', help='extract the catalog to JSON')
    build.add_argument('--out', type=Path, help='output JSON path')
    build.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS input')
    args = parser.parse_args(argv)
    try:
        vfs = open_plaintext_vfs(cfg, args.plaintext_archive)
        rows = extract_catalog(vfs)
    except Exception as exc:
        print(f'error: {exc}', flush=True)
        return 1
    if args.out is None:
        parser.error('--out is required')
    out = resolve_output(args.out, args.out, cfg, label='catalog output')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(out, len(rows), 'vehicles')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
