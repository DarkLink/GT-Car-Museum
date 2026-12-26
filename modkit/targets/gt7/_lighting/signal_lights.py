# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Bind isolated signal surfaces to GT7's textured, independently driven emissive passes."""
from __future__ import annotations

import hashlib
import struct

import numpy as np
from PIL import Image

from modkit.formats.gt7 import mdl4, txs3
from modkit.targets.gt7 import body_textures, donor_profiles, mdl4_mesh, reverse_lights, surface_audit


def _blinkers(raw):
    """Require paired RGB vectors with distinct VM variables and a pulse on each side."""
    def q(at):
        return struct.unpack_from('<Q', raw, at)[0]

    p = q(0x150)
    if not p:
        return {}
    size, = struct.unpack_from('<I', raw, 0x58)
    code = raw[q(0x138):q(0x138)+size]
    inputs = {}
    for i in range(struct.unpack_from('<I', raw, 0x44)[0]):
        off, width, reg = struct.unpack_from('<IHH', raw, q(0x128) + i*8)
        if width == 1:
            inputs[bytes(raw[q(0xc8)+off:q(0xc8)+off+32]).split(b'\0')[0]] = reg
    for key in (b'hazard', b'turnSignal'):
        if key not in inputs or struct.pack('<BH', 0x12, inputs[key] | 0x8000) not in code:
            return {}
    channels, curves = struct.unpack_from('<HH', raw, p)
    result = {}
    for i in range(channels):
        name, var, count, _, ptr = struct.unpack_from('<QHHIQ', raw, q(p+8) + 32*i)
        side = {b'leftBlinker': 0, b'rightBlinker': 1}.get(bytes(raw[name:name+20]).split(b'\0')[0])
        if side is None or var == 0xffff or struct.pack('<BH', 0x14, var) not in code:
            continue
        for j in range(count):
            row = struct.unpack_from('<8H', raw, ptr + j*16)
            if row[1] != side*12 or row[7] != 65535 or max(row[4:7]) >= curves:
                continue
            for idx in set(row[4:7]):
                at = q(p+16) + 16*idx
                kind, size = struct.unpack_from('<HH', raw, at)
                if kind != 1 or size < 3 or not q(at+8) or q(at+8) + size*8 > len(raw):
                    raise ValueError('Invalid signal pulse')
                x, y = np.frombuffer(raw, '<f4', 2*size, q(at+8)).reshape(-1, 2).T
                if (not np.isfinite([x, y]).all() or (np.diff(x) < 0).any()
                        or y[0] != 0 or y[-1] != 0 or min(y) < 0 or max(y) <= 0):
                    raise ValueError('Invalid signal endpoints')
            pair = result.setdefault(row[0], [None, None])
            if pair[side] is not None:
                raise ValueError('Duplicate signal material component')
            pair[side] = var
    return {k: v for k, v in result.items() if None not in v and v[0] != v[1]}


def _layout(model, slot, role):
    fmt, = struct.unpack_from('<I', model.data, model._mesh_tbl + slot*128 + 8)
    expected = {'position': (0, 6, 3), 'normal': (0, 9, 1), 'map1': (0, 6, 2), 'tangent1': (0, 0, 4)}
    expected.update({'G1R1': (0, 7, 2)} if role == 'turn' else {'R1': (0, 7, 1)})
    attrs = {a.name: (a.stream, a.dtype, a.count) for a in model.fvfs[fmt].attrs}
    return fmt if attrs == expected else None


def discover(model, commands, sources):
    found = {}
    for role in sources:
        drivers = _blinkers(model.data) if role == 'turn' else reverse_lights._direct_rgb(model.data)
        candidates = []
        for slot in map(int, commands):
            rm = model.resolve_mesh_material(slot)[0]
            if rm not in drivers or len(model.materials[rm].tex_ids) != 1:
                continue
            fmt = _layout(model, slot, role)
            if fmt is not None and donor_profiles._is_ordinary_inline(model.data, model, slot):
                candidates.append(dict(slot=slot, material=rm, fvf=fmt, components=drivers[rm]))
        if len(candidates) == 1:
            found[role] = candidates[0]
    return found


def _reserve_normal(buf, active):
    # Both verified layouts use the same linear tangent normal sampler. No donor pixels survive.
    model = mdl4.parse_mdl4(bytes(buf), None)
    used = {model.txs3.descs[tid].img_idx for slot in active
            for tid in model.materials[model.resolve_mesh_material(slot)[0]].tex_ids if tid != 0xffffffff}
    for tid in reversed(range(len(model.txs3.descs))):
        desc = model.txs3.descs[tid]
        idx = desc.img_idx
        if (idx in used or idx in model.img_sep or desc.is_srgb or desc.dfmt != txs3.DFMT_BC7
                or not model.txs3.img_entries[idx][0] or not desc.name.startswith('ct_')):
            continue
        image = Image.new('RGBA', (32, 32), (128, 128, 26, 255))
        return tid, body_textures._append_bc7(buf, model, tid, image, srgb=False)
    raise ValueError('No unused inline BC7 signal normal')


def _selectors(raw, fvf, vb, count):
    attr, = [a for a in fvf.attrs if a.name == 'G1R1']
    return np.ndarray((count, 2), '<f2', raw, vb + attr.offset, (fvf.stride1, 2))


def _digest(pos, idx):
    return hashlib.sha256(pos.astype('<f4').tobytes() + idx.astype('<u2').tobytes()).hexdigest()


def _face_keys(mesh, low, high):
    """Canonicalise actual indexed triangles independent of index order or winding."""
    triangles = mesh.positions[mesh.indices.reshape(-1, 3)]
    nearby = ((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high)).all(axis=1)
    return {tuple(sorted(map(tuple, tri))) for tri in triangles[nearby]}


def verify_exclusive(model, slots, slot, mesh):
    low, high = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
    expected = _face_keys(mesh, low, high)
    if slot not in slots or not expected:
        raise ValueError('Missing dedicated reverse draw')
    for other in slots:
        if other == slot:
            continue
        opaque = model.decode_mesh(other)
        if opaque is None or expected.intersection(_face_keys(opaque, low, high)):
            raise ValueError('Missing base draw or duplicated reverse lamp surface')


def bind(buf, model, drivers, sources, active, protected):
    tid, digest = _reserve_normal(buf, active)
    report, boxes = {}, {}
    for role, driver in drivers.items():
        slot, rm = driver['slot'], driver['material']
        if rm in protected:
            raise ValueError('Signal material also used for a static surface')
        parts = sources[role]
        geometry = {e['mesh']: (m.positions, m.normals, m.uvs, m.indices.astype(np.uint32))
                    for e, m in parts}
        pos, nrm, uv, idx = mdl4_mesh._merge_bucket_geometry(geometry)
        if len(pos) > 65535 or not np.isfinite(nrm).all() or not np.isfinite(uv).all():
            raise ValueError('Invalid signal geometry')
        vb, *_ = mdl4_mesh._patch_mesh_entry_with_buffers(buf, model._mesh_tbl, slot, model.fvfs, pos, nrm, uv, idx)
        if role == 'turn':
            _selectors(buf, model.fvfs[driver['fvf']], vb, len(pos))[:] = np.c_[pos[:, 0] > 0, np.ones(len(pos))]
        else:
            boxes = reverse_lights._boxes(pos)
        mats, = struct.unpack_from('<Q', buf, struct.unpack_from('<Q', buf, 0x100)[0]+0x48)
        sampler, = struct.unpack_from('<Q', buf, mats + rm*48 + 16)
        if not sampler or struct.unpack_from('<I', buf, sampler)[0] != model.materials[rm].tex_ids[0]:
            raise ValueError('Unexpected signal sampler')
        struct.pack_into('<I', buf, sampler, tid)
        report[role] = dict(driver, source=[e for e, _ in parts], triangles=len(idx)//3, vertices=len(pos),
                            geometry=_digest(pos, idx), normal=tid, bc7_sha256=digest)
    return report, boxes


def verify(model, stats, *, projected, hq):
    raw = model.data
    report = stats['signal_emitters']
    slots = {d['slot'] for d in report.values()}
    images = {model.txs3.descs[d['normal']].img_idx for d in report.values()}
    if len(slots) != len(report):
        raise ValueError('Two signals share one draw')
    for slot in set(stats['geometry_cleanup']['live']) - slots:
        if any(model.txs3.descs[tid].img_idx in images
               for tid in model.materials[model.resolve_mesh_material(slot)[0]].tex_ids if tid != 0xffffffff):
            raise ValueError('Unrelated draw uses the signal normal')
    for role, d in report.items():
        slot, rm = d['slot'], d['material']
        mesh = model.decode_mesh(slot)
        drivers = _blinkers(raw) if role == 'turn' else reverse_lights._direct_rgb(raw)
        if (role not in ('turn', 'reverse') or mesh is None or mesh.indices.size != d['triangles']*3
                or model.resolve_mesh_material(slot)[0] != rm or drivers.get(rm) != d['components']
                or _layout(model, slot, role) != d['fvf'] or model.materials[rm].tex_ids != [d['normal']]
                or _digest(mesh.positions, mesh.indices) != d['geometry']):
            raise ValueError('Disconnected signal geometry, material or driver')
        surface_audit._texture(model, d['normal'], d['bc7_sha256'], False)
        if role == 'turn':
            p3, = struct.unpack_from('<Q', raw, model._mesh_tbl + slot*128 + 112)
            vb, = struct.unpack_from('<Q', raw, p3 + 24)
            sel = _selectors(raw, model.fvfs[d['fvf']], vb, len(mesh.positions))
            if not np.array_equal(sel[:, 0], mesh.positions[:, 0] > 0) or not np.all(sel[:, 1] == 1):
                raise ValueError('Crossed left/right signal selectors')
        else:
            if d.get('exclusive'):
                p3, = struct.unpack_from('<Q', raw, model._mesh_tbl + slot*128 + 112)
                vb, = struct.unpack_from('<Q', raw, p3 + 24)
                fmt = model.fvfs[d['fvf']]
                attr, = [a for a in fmt.attrs if a.name == 'R1']
                weights = np.ndarray(len(mesh.positions), '<f2', raw, vb + attr.offset, (fmt.stride1,))
                if not np.all(weights == 1):
                    raise ValueError('Disabled textured reverse surface')
                verify_exclusive(model, stats['body_geometry_slots'], slot, mesh)
            boxes = reverse_lights._boxes(mesh.positions)
            if boxes != stats['reverse_lamp_boxes']:
                raise ValueError('Moved textured reverse surface')
            if projected:
                reverse_lights.verify_spots(raw, boxes, hq=hq)
