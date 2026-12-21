# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Offline new-manufacturer resources and in-memory DMSB row validation."""
import hashlib
import json
from pathlib import Path

from modkit.packs import get_pack
from modkit.targets.gt7.compile_gt7 import gt7_dmsb_writer as db, logo_compiler, vfs_writer

# Brand metadata is loaded from a user-supplied local pack; no coordinates or
# dates are embedded in the public source tree.


def _locations(pack=None):
    pack = pack or get_pack(required=True)
    raw = pack.brands().get('locations_raw') or pack.brands().get('locations') or {}
    result = {}
    for code, value in raw.items():
        if isinstance(value, dict):
            result[code] = (value['country'], value['lon'], value['lat'], value['year'])
        else:
            result[code] = tuple(value)
    return result


def check_row(editor, row):
    editor.rows.append(row)
    buf = editor.serialize()
    check = db.DmsbEditor(buf, editor.name)
    found, = [r for r in check.rows if check.u32(r, 0) == editor.u32(row, 0)]
    if bytes(found) != bytes(row) or check.get_str(found, 8) != editor.get_str(row, 8):
        raise ValueError('Manufacturer row changed during serialization')
    return hashlib.sha256(buf).hexdigest()


def preview(vfs, gpb_path, root, code, installed, reserved, pack=None):
    locations = _locations(pack)
    country, lon, lat, year = locations[code]
    package = root/'manufacturers'/code
    meta = json.loads((package/'manufacturer.json').read_text('utf8'))
    logo = meta['logos']['L']
    image = package/(code+'_L.png')
    if (meta['maker_code'] != code or meta['display_names']['country'].lower() != country
            or hashlib.sha256(image.read_bytes()).hexdigest() != logo['sha256']):
        raise ValueError('Stale manufacturer package, re-export the GT5 manufacturer')
    tables = {k.split('/')[-1]: data for k, data in db.parse_gpb4_full(vfs.read_node(vfs.lookup(gpb_path)[2]))[1]}
    tuner = db.DmsbEditor(tables['TUNER.dmsb'], 'TUNER')
    europe = db.DmsbEditor(tables['EuropeBrand.dmsb'], 'EuropeBrand')
    if (tuner.row_size, europe.row_size) != (32, 80):
        raise ValueError('Unexpected manufacturer schema')
    slug, paths, slots = vfs_writer.find_vacant_brand_slug(vfs, prefix=code, include_2k=True,
                                                            reserved_slots=reserved)
    if any(ed.get_str(r, 8) in (code, slug) for ed in (tuner, europe) for r in ed.rows):
        raise ValueError('Manufacturer already registered')
    logos = logo_compiler.compile_brand_logos_from_png(vfs, slug, str(image), include_2k=True, detailed=True)
    if set(paths) != set(logos) or len(set(slots)) != len(paths) or reserved.intersection(slots):
        raise ValueError('Unexpected brand paths')
    reserved.update(slots)
    result = register(tuner, europe, code, slug, meta, installed, location=locations[code])
    return logos, dict(result, logos=sorted(logos), registered=False)


def register(tuner, europe, code, slug, meta, installed, *, location=None):
    if location is None:
        location = _locations(get_pack(required=True))[code]
    country, lon, lat, year = location
    # Derive the country ID and order from the actual region, never an unrelated maker.
    region = [r for r in europe.rows if europe.get_str(r, 16) == country]
    names = {europe.get_str(r, 8) for r in region}
    nation, = {tuner.u32(r, 16) for r in tuner.rows if tuner.get_str(r, 8) in names}
    tuner_id = max([tuner.max_u32(0)] + [m['tuner_id'] for k, m in installed.items()
                                       if k.endswith('_manufacturer')]) + 1
    brand_id = max(europe.u32(r, 0) for r in region) + 1
    if any(europe.u32(r, 0) == brand_id for r in europe.rows):
        raise ValueError('No free brand ID at end of country group')
    order = max(europe.u32(r, 32) for r in region) + 10
    t, e = bytearray(32), bytearray(80)
    for off, val in [(0, tuner_id), (16, nation), (20, 1)]:
        tuner.set_u32(t, off, val)
    tuner.set_str(t, 8, slug)
    tuner.set_str(t, 24, meta['display_names']['en'])
    for off, val in [(0, brand_id), (32, order), (36, 1), (56, year)]:
        europe.set_u32(e, off, val)
    for off, val in [(8, slug), (16, country), (24, 'europe'), (72, '')]:
        europe.set_str(e, off, val)
    europe.set_f64(e, 40, lon)
    europe.set_f64(e, 48, lat)
    return dict(slug=slug, tuner_id=tuner_id, europe_brand_id=brand_id, nation=nation,
                       names=meta['display_names'],
                       roundtrip={'TUNER': check_row(tuner, t), 'EuropeBrand': check_row(europe, e)})
