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


def _strip_model(data, name, *, profile=None):
    model = gt7_mdl4.parse_mdl4(data, None)
    out = bytearray(data)
    spans = []
    for i in range(model._mesh_cnt):
        if i in model.mesh_sep:
            continue
        p = _q(data, model._mesh_tbl + 128*i + 112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', data, p+16)
        if vb and vs and vb + vs <= len(data):
            spans.append((vb, vs))
        if ib and size and ib + size <= len(data):
            spans.append((ib, size))
    for i, desc in enumerate(model.txs3.descs):
        if not desc.name.startswith('ct_') or desc.img_idx in model.img_sep:
            continue
        off, length, *_ = model.txs3.img_entries[desc.img_idx]
        if off and length:
            spans.append((off, length))
    for start, size in spans:
        if not 0 < start < start+size <= len(data):
            raise ValueError(f'Invalid {name} resource span')
        out[start:start+size] = bytes(size)
    if name.endswith('/body'):
        # The native ground pass expects two mirrored repeats on a unit quad.
        plane = (int(profile['shadow_plane_slot']) if profile is not None
                 else (171 if name.startswith('hq') else 123))
        pointer = _q(data, model._mesh_tbl + 128*plane + 112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', data, pointer+16)
        if (vs, size) != (80, 12):
            raise ValueError('Unexpected ground allocation')
        for i, (x, z) in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
            struct.pack_into('<5f', out, vb+i*20, x, -.085, z, x+1, (1-z)/2)
        struct.pack_into('<6H', out, ib, 0, 1, 2, 0, 2, 3)
        if name == 'race/body':
            tail_slot = int(profile['basic_tail_slot']) if (profile is not None and profile.get('basic_tail_slot') is not None) else (12 if profile is None else None)
            if tail_slot is not None:
                p = _q(data, model._mesh_tbl + tail_slot*128 + 112)
                nv, = struct.unpack_from('<I', data, p)
                fvf_idx = struct.unpack_from('<I', data, model._mesh_tbl + tail_slot*128 + 8)[0]
                fvf = model.fvfs[fvf_idx]
                r1 = next((a for a in fvf.attrs if a.name == 'R1' and a.dtype == 7), None)
                if r1 is not None and nv > 0:
                    values = np.ndarray((nv,), '<f2', data, _q(data, p+24)+r1.offset, (fvf.stride1,))
                    if profile is None and not np.all(values == .5):
                        raise ValueError('Unexpected basicTail constant')
                    fill = .5 if profile is None else float(values[0])
                    np.ndarray((nv,), '<f2', out, _q(data, p+24)+r1.offset, (fvf.stride1,))[:] = fill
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


def prepare_multi(vfs, path, index_hash, executable_hash, *, archetypes=None):
    """Build a version-2 multi-archetype runtime pack with auto-discovered donor profiles."""
    from modkit.targets.gt7 import donor_profiles

    selected = dict(donor_profiles.DONOR_ARCHETYPES if archetypes is None else archetypes)
    if 'legacy_787b' not in selected:
        raise ValueError('Multi-donor runtime pack must include legacy_787b')

    def read(key):
        return vfs.read_node(vfs.lookup(key)[2])

    entries = {}
    profiles = {}
    # Shared wheels, thumbnail, and audio banks come from the legacy baseline.
    entries['hq/wheel'] = _strip_model(read('car/0001/0102/hq/wheel'), 'hq/wheel')
    entries['race/wheel'] = _strip_model(read('car/0001/0102/race/wheel'), 'race/wheel')
    thumb = read('car/0328/0001/thumbnail/73_00.img')
    if len(thumb) != 384368 or thumb[112:116] != b'3SXT':
        raise ValueError('Unknown thumbnail layout')
    entries['thumbnail'] = thumb[:368]
    for bank in BANKS:
        control, stream, start = map(read, engine_audio.bank_paths(bank))
        entries[f'{bank}/control'] = control
        entries[f'{bank}/streams'] = _strip_streams(stream)
        entries[f'{bank}/start'] = start[:65536]

    for name, meta in selected.items():
        vdir = meta['vfs_dir'].strip('/')
        raw_hq = read(f'{vdir}/hq/body')
        raw_rc = read(f'{vdir}/race/body')
        info = bytearray(read(f'{vdir}/info'))
        hq_prof = donor_profiles.inspect_donor_body(raw_hq, hq=True)
        rc_prof = donor_profiles.inspect_donor_body(raw_rc, hq=False)
        bbox = _q(info, 40)
        info[bbox:bbox+24] = bytes(24)
        entries[f'donors/{name}/hq/body'] = _strip_model(raw_hq, 'hq/body', profile=hq_prof)
        entries[f'donors/{name}/race/body'] = _strip_model(raw_rc, 'race/body', profile=rc_prof)
        entries[f'donors/{name}/info'] = bytes(info)
        profiles[name] = {
            'name': name,
            'meta': dict(meta),
            'hq': hq_prof,
            'race': rc_prof,
        }

    manifest = dict(
        version=2,
        index=index_hash,
        executable=executable_hash,
        donor_profiles=profiles,
        entries={key: hashlib.sha256(data).hexdigest() for key, data in entries.items()},
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as target:
        for key, data in entries.items():
            target.writestr(key, data)
        target.writestr('layout.json', json.dumps(manifest, sort_keys=True))
    return manifest


def available_donors(path) -> list[str]:
    """List donor archetype names stored in a runtime pack zip."""
    with ZipFile(path) as source:
        manifest = json.loads(source.read('layout.json'))
    if manifest['version'] == 1:
        return ['legacy_787b']
    if manifest['version'] == 2:
        return sorted(manifest['donor_profiles'])
    raise ValueError(f"Unsupported runtime pack version: {manifest['version']}")


def load(path, index_hash, executable_hash, *, profile: str = 'legacy_787b'):
    with ZipFile(path) as source:
        manifest = json.loads(source.read('layout.json'))
        version = manifest['version']
        if (manifest['index'], manifest['executable']) != (index_hash, executable_hash):
            raise ValueError('Runtime layout does not match the installed game')
        if version == 1:
            if profile != 'legacy_787b':
                raise ValueError(f'Runtime pack v1 only supports legacy_787b, not {profile!r}')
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
        if version == 2:
            profiles = manifest['donor_profiles']
            if profile not in profiles:
                raise ValueError(f'Donor profile {profile!r} missing from runtime pack v2: {sorted(profiles)}')
            wanted = {
                'hq/wheel': 'hq/wheel',
                'race/wheel': 'race/wheel',
                'thumbnail': 'thumbnail',
                'hq/body': f'donors/{profile}/hq/body',
                'race/body': f'donors/{profile}/race/body',
                'info': f'donors/{profile}/info',
            }
            for bank in BANKS:
                for kind in ('control', 'streams', 'start'):
                    wanted[f'{bank}/{kind}'] = f'{bank}/{kind}'
            result = {}
            for out_key, arc_key in wanted.items():
                if arc_key not in manifest['entries']:
                    raise ValueError(f'Missing entry in runtime pack v2: {arc_key}')
                data = source.read(arc_key)
                if hashlib.sha256(data).hexdigest() != manifest['entries'][arc_key]:
                    raise ValueError(f'Runtime layout changed: {arc_key}')
                result[out_key] = data
            if len(result['thumbnail']) != 368:
                raise ValueError('Unexpected thumbnail size in runtime pack v2')
            result['thumbnail'] += bytes(384000)
            result['donor_profile'] = profiles[profile]
            result['available_donors'] = sorted(profiles)
            return result
        raise ValueError(f'Unsupported runtime pack version: {version}')
