# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Local, version-bound GT7 runtime layouts. Never publish the generated archive.

The bootstrap still depends on GT7 programs, material layouts, mixer graphs and
CAR5 records. Device code and unclassified control data are not portable.
"""
import hashlib
import json
from pathlib import Path
import struct
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.formats.gt7 import vfs as pvfs
from modkit.targets.gt7 import engine_audio

MODELS = ('hq/body', 'race/body', 'hq/wheel', 'race/wheel')
BANKS = (70122, 70141)


class SharedVfs(pvfs.GT7Vfs):
    """Plaintext VFS view that forbids native vehicle/sound conversion inputs."""
    def lookup(self, raw_path):
        key = raw_path.replace(chr(92), '/').strip('/').lower()
        if key.startswith(('car/', 'carsound/')):
            raise ValueError(f'Native vehicle input forbidden during conversion: {raw_path}')
        return super().lookup(raw_path)


def _q(data, pos):
    return struct.unpack_from('<Q', data, pos)[0]


def _strip_model(data, name):
    model = gt7_mdl4.parse_mdl4(data, None)
    out = bytearray(data)
    spans = []
    for i in range(model._mesh_cnt):
        p = _q(data, model._mesh_tbl + 128*i + 112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', data, p+16)
        spans.extend(((vb, vs), (ib, size)))
    for i, desc in enumerate(model.txs3.descs):
        if not desc.name.startswith('ct_') or i in model.img_sep:
            continue
        off, length, *_ = model.txs3.img_entries[desc.img_idx]
        spans.append((off, length))
    for start, size in spans:
        if not 0 < start < start+size <= len(data):
            raise ValueError(f'Invalid {name} resource span')
        out[start:start+size] = bytes(size)
    if name.endswith('/body'):
        # The native ground pass expects two mirrored repeats on a unit quad.
        plane = 171 if name.startswith('hq') else 123
        pointer = _q(data, model._mesh_tbl + 128*plane + 112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', data, pointer+16)
        if (vs, size) != (80, 12):
            raise ValueError('Unexpected ground allocation')
        for i, (x, z) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
            struct.pack_into('<5f', out, vb+i*20, x, -.085, z, x+1, (1-z)/2)
        struct.pack_into('<6H', out, ib, 0, 1, 2, 0, 2, 3)
        if name == 'race/body':
            p = _q(data, model._mesh_tbl + 12*128 + 112)
            nv, = struct.unpack_from('<I', data, p)
            values = np.ndarray((nv,), '<f2', data, _q(data, p+24)+20, (28,))
            if not np.all(values == .5):
                raise ValueError('Unexpected basicTail constant')
            np.ndarray((nv,), '<f2', out, _q(data, p+24)+20, (28,))[:] = .5
    return bytes(out)


def _strip_streams(data):
    out = bytearray(data)
    for _, offset in engine_audio._sections(data):
        size, = struct.unpack_from('<I', data, offset)
        start = offset+4
        header = data[start:start+size]
        first = min(struct.unpack_from('<I', header, p+48)[0] for p, _ in engine_audio.wave_rows(header))
        if not 0 < first < size or start+size > len(data):
            raise ValueError('Invalid audio layout')
        out[start+first:start+size] = bytes(size-first)
    return bytes(out)


def prepare(vfs, path, index_hash, executable_hash):
    def read(key):
        return vfs.read_node(vfs.lookup(key)[2])

    entries = {name: _strip_model(read('car/0001/0102/'+name), name) for name in MODELS}
    info = bytearray(read('car/0001/0102/info'))
    # Remove inputs that will be authored by the GT5 CAR5 translator.
    bbox = _q(info, 40)
    info[bbox:bbox+24] = bytes(24)
    entries['info'] = bytes(info)
    thumb = read('car/0328/0001/thumbnail/73_00.img')
    if len(thumb) != 384368 or thumb[112:116] != b'3SXT':
        raise ValueError('Unknown thumbnail layout')
    entries['thumbnail'] = thumb[:368]
    for bank in BANKS:
        control, stream, start = map(read, engine_audio.bank_paths(bank))
        entries[f'{bank}/control'] = control
        entries[f'{bank}/streams'] = _strip_streams(stream)
        entries[f'{bank}/start'] = start[:65536]
    manifest = dict(version=1, index=index_hash, executable=executable_hash,
                    entries={key: hashlib.sha256(data).hexdigest() for key, data in entries.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as target:
        for key, data in entries.items():
            target.writestr(key, data)
        target.writestr('layout.json', json.dumps(manifest, sort_keys=True))


def load(path, index_hash, executable_hash):
    with ZipFile(path) as source:
        manifest = json.loads(source.read('layout.json'))
        if (manifest['version'], manifest['index'], manifest['executable']) != (1, index_hash, executable_hash):
            raise ValueError('Runtime layout does not match the installed game')
        result = {}
        for key, digest in manifest['entries'].items():
            data = source.read(key)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'Runtime layout changed: {key}')
            result[key] = data
    expected = {*MODELS, 'thumbnail', 'info'}
    expected.update(f'{bank}/{kind}' for bank in BANKS for kind in ('control', 'streams', 'start'))
    if result.keys() != expected or len(result['thumbnail']) != 368:
        raise ValueError('Unexpected or incomplete GT7 runtime layout')
    result['thumbnail'] += bytes(384000)
    return result
