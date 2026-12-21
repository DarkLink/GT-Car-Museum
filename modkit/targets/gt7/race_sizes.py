# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Measure native race/body bytes, independently of project release policy."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from modkit.config import get_config
from modkit.paths import open_plaintext_vfs, resolve_output
from modkit.targets.gt7 import compile_gt7 as gt


def main(argv=None):
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='output CSV path (default: build.dir/native_race_sizes.csv)')
    parser.add_argument('--catalog', type=Path, help='GT7 baseline catalog JSON')
    parser.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS input')
    args = parser.parse_args(argv)
    catalog_path = args.catalog or cfg.paths.catalog
    catalog = json.loads(Path(catalog_path).read_text('utf8'))
    vfs = open_plaintext_vfs(cfg, args.plaintext_archive)
    rows = []
    for car in catalog:
        code = car['modelCode']
        path = f'car/{code[:4]}/{code[4:]}/race/body'
        entry = vfs.lookup(path)
        if not entry:
            raise ValueError(f'Missing stock path: {path}')
        node = entry[2]
        rows.append(dict(label=car['label'], path=path, compressed=node.compressed_size,
                         bytes=node.uncompressed_size))
    rows.sort(key=lambda r: -r['bytes'])
    largest = rows[0]
    raw = vfs.read_node(vfs.lookup(largest['path'])[2])
    if len(raw) != largest['bytes'] or raw[:4] != b'4LDM':
        raise ValueError('Largest native body did not match index')
    out = resolve_output(args.out, cfg.build.dir / 'native_race_sizes.csv', cfg, label='race-sizes output')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(largest))
        writer.writeheader()
        writer.writerows(rows)
    print(out, len(rows), 'cars,', sum(r['bytes'] >= gt.mdl4_compiler.PROJECT_RACE_BODY_BUDGET for r in rows),
          'at or above project budget. Largest verified:', largest)


if __name__ == '__main__':
    main()
