# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Keep effective GT5 archive files independently of preview and runtime filters."""
from collections import defaultdict
import hashlib
import json
from pathlib import PurePosixPath
import re
import struct

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.specdb import SPECDB_REL_PREFIX


class VehicleFiles:
    """Index both catalogs once for a batch. Match complete keys, never substrings."""

    def __init__(self, reader):
        self.models = defaultdict(set)
        self.thumbs = defaultdict(set)
        self.sounds = defaultdict(set)
        self.shared = set()
        for path in reader.gtvol_entries.keys() | reader.pdipfs_entries.keys():
            root, _, rest = path.partition('/')
            shared = path.startswith((f'{SPECDB_REL_PREFIX}/', 'piece/tunner_logo_',
                                      'car/decken/', 'car/wheel_thumb/')) or path in ('car/cc.bin', 'car/cd.bin')
            if not shared and root not in {'car', 'wheel', 'carsound'}:
                continue
            if '\\' in path or ':' in path or '..' in path.split('/') or str(PurePosixPath(path)) != path:
                raise ValueError(f'Unsafe archive path {path!r}')
            stem = PurePosixPath(path).stem
            if shared:
                self.shared.add(path)
            elif root == 'carsound':
                self.sounds[stem].add(path)
            elif rest.startswith('thumbnail_'):
                self.thumbs[stem].add(path)
                match = re.fullmatch(r'(.+)_[0-9]{2}', stem)
                if match:
                    self.thumbs[match[1]].add(path)
            else:
                self.models[stem].add(path)

    def paths(self, record):
        result = self.models[record['model_code']] | self.thumbs[record['orig_label']]
        sid = record['engine'].get('sound_id')
        if sid is not None:
            result.update(self.sounds[f'{sid:05}'])
        return result


def describe(raw):
    if not raw.startswith(b'MDL3'):
        return {}
    try:
        model = Mdl3ModelSet(raw)
    except (ValueError, IndexError, struct.error, OverflowError) as exc:
        return {'metadata_error': str(exc)}
    # Preserve unnamed shapes and full paths, including every state and LOD.
    return {'mesh_paths': [model.mesh_names.get(i) for i in range(model.mesh_cnt)]}


def _archive(reader, paths, candidates, out_dir):
    sources = {p: reader.resolve_source(p) for p in sorted(paths)}
    # Extract fresh from the effective overlay. A preview cache can predate a patch.
    available = [p for p, source in sources.items() if source]
    extracted = reader.extract_files(available, out_dir / 'source', overwrite=True)
    # A patch may rename a base-volume file without storing new data.
    # Require an unambiguous original entry, not just a matching filename.
    aliases = {}
    missing = [p for p, source in sources.items() if not source and p in reader.pdipfs_entries]
    if missing:
        by_id = defaultdict(list)
        for entry in reader.gtvol_entries.values():
            by_id[entry.file_index].append(entry)
        for p in missing:
            patch = reader.pdipfs_entries[p]
            matches = [e for e in by_id[patch.file_index]
                       if (e.cache_rel, e.size, e.zsize, e.compressed) ==
                       (patch.cache_rel, patch.size, patch.zsize, patch.compressed)]
            if len(matches) == 1 and reader.resolve_source(matches[0].path) == 'gtvol':
                aliases[p] = matches[0].path
    if aliases:
        originals = reader.extract_files(aliases.values(), reader.cache_dir / 'base-alias', overwrite=True)
        for p, physical in aliases.items():
            dst = out_dir / 'source' / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(originals[physical].read_bytes())
            sources[p], extracted[p] = 'gtvol', dst
    files = {}
    for path, source in sources.items():
        if not source:
            files[path] = {'status': 'unresolved'}
            continue
        raw = extracted[path].read_bytes()
        files[path] = {
            'archive': source, 'status': 'archived', 'bytes': len(raw),
            'archive_path': aliases.get(path, path),
            'sha256': hashlib.sha256(raw).hexdigest(),
            'ir_inputs': sorted(k for k, p in candidates.items() if p == path),
            **describe(raw),
        }
    return extracted, files


def archive_shared(reader, index, ir_root):
    """Preserve the entire active SpecDB and unassigned common car assets once per export."""
    out_dir = ir_root / 'shared' / 'gt5' / reader.patch_sha256
    _, files = _archive(reader, index.shared, {}, out_dir)
    (out_dir / 'source_inventory.json').write_text(
        json.dumps({'specdb': SPECDB_REL_PREFIX, 'patch_sha256': reader.patch_sha256,
                    'files': files}, indent=2, ensure_ascii=False), encoding='utf-8')
    return out_dir / 'source'


def archive_vehicle(reader, index, record, candidates, out_dir):
    paths = index.paths(record) | set(candidates.values())
    extracted, files = _archive(reader, paths, candidates, out_dir)
    inventory = {
        'scope': 'Effective GT.VOL + PDIPFS by model code, thumbnail label and engine sound ID',
        'patch_sha256': reader.patch_sha256,
        'model_code': record['model_code'], 'orig_label': record['orig_label'],
        'sound_id': record['engine'].get('sound_id'), 'files': files,
    }
    (out_dir / 'source_inventory.json').write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False), encoding='utf-8')
    return extracted
