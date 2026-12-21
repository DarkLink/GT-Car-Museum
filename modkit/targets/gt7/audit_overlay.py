# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only comparison of two plaintext PVFS preview builds and model geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.formats.gt7.vfs import GT7Vfs
from modkit.targets.gt7 import compile_gt7


def _find_index(path: Path) -> Path | None:
    if path.is_file():
        return path if path.suffix.lower() == '.pvfs' else None
    for rel in ('preview/gt.pvfs', 'preview/preview.pvfs', 'gt.pvfs',
                'app0/CUSA24769/contents/gt.pvfs'):
        candidate = path / rel
        if candidate.is_file():
            return candidate
    return None


def opened(root, manifest=None):
    root = Path(root)
    desc = {}
    if root.is_dir():
        manifest_path = Path(manifest) if manifest is not None else root / 'deploy_manifest.json'
        if manifest_path.is_file():
            desc = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    index = _find_index(root)
    if index is None:
        raise FileNotFoundError(f'No plaintext PVFS index found under {root}')
    return desc, GT7Vfs.open(index)


def read(vfs, path):
    slot = vfs.lookup(path)
    if not slot:
        raise ValueError(f'No VFS entry for {path}')
    return vfs.read_node(slot[2])


def _read_or_none(vfs, path):
    hit = vfs.lookup(path)
    return None if hit is None else vfs.read_node(hit[2])


def geometry(raw):
    model = gt7_mdl4.parse_mdl4(raw, None)
    result = {}
    for i in range(model._mesh_cnt):
        mesh = model.decode_mesh(i)
        if mesh is None:
            continue
        if not all(np.isfinite(a).all() for a in (mesh.positions, mesh.normals, mesh.uvs) if a is not None):
            raise ValueError(f'Non-finite data in mesh {i}')
        if len(mesh.indices) and (mesh.indices.min() < 0 or mesh.indices.max() >= len(mesh.positions)):
            raise ValueError(f'Bad index in mesh {i}')
        digest = hashlib.sha256(mesh.positions.astype('<f4').tobytes())
        digest.update(mesh.indices.astype('<u4').tobytes())
        result[i] = digest.digest()
    return result


def compare(base, trial, stock=None):
    old, left = opened(base)
    new, right = opened(trial)
    old_paths = set(old.get('inserted_vfs_slots', {}))
    paths = set(new.get('inserted_vfs_slots', {}))
    delta = paths ^ old_paths
    if any(not p.endswith(('/hq/body.sepdat', '/meter')) for p in delta):
        raise ValueError('Inserted paths changed. Compare model allocations separately.')
    check = set(delta) | {compile_gt7.GPB_VFS_PATH}
    for category in ('common', 'car_description'):
        for lang in compile_gt7.RTEXT_LANGS:
            path = f'rtext/{category}/{lang}.rt2'
            if left.lookup(path) is not None or right.lookup(path) is not None:
                check.add(path)
    changed = sorted(p for p in check if _read_or_none(left, p) != _read_or_none(right, p))
    report = {'paths_checked': len(check), 'changed': changed, 'cars': {}}
    stock_vfs = None
    if stock is not None:
        index = _find_index(Path(stock))
        if index is not None:
            stock_vfs = GT7Vfs.open(index)
    if stock_vfs is not None:
        for suffix in ('race/body', 'hq/body', 'race/wheel', 'hq/wheel', 'hq/body.sepdat'):
            hit = stock_vfs.lookup('car/0001/0102/' + suffix)
            if hit is None:
                continue
            original = stock_vfs.read_node(hit[2])
            meshes = {} if suffix.endswith('sepdat') else geometry(original)
            for label, spec in new.get('cars', {}).items():
                path = spec['vfs_dir'] + '/' + suffix
                raw = _read_or_none(right, path)
                if raw is None:
                    continue
                info = {'identical_to_donor': raw == original}
                if meshes:
                    current = geometry(raw)
                    info['decoded_meshes'] = len(current)
                    info['matching_donor_geometry'] = [i for i, key in current.items() if key in meshes.values()]
                report['cars'].setdefault(label, {})[suffix] = info
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='baseline build dir or .pvfs')
    parser.add_argument('trial', type=Path, help='trial build dir or .pvfs')
    parser.add_argument('--stock-pvfs', type=Path, help='optional reference PVFS archive with donor geometry')
    parser.add_argument('--only', nargs='+', help='Fail unless exactly these vehicle suffixes changed for all cars')
    args = parser.parse_args(argv)
    result = compare(args.base, args.trial, args.stock_pvfs)
    print(json.dumps(result, indent=2))
    if args.only:
        manifest = json.loads((Path(args.trial) / 'deploy_manifest.json').read_text(encoding='utf-8-sig'))
        expected = {car['vfs_dir'] + '/' + s for s in args.only for car in manifest['cars'].values()}
        if set(result['changed']) != expected:
            raise SystemExit('Unexpected payload differences')


if __name__ == '__main__':
    main()
