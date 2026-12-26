# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT7 paired reverse emitters, including the separate flare and material drivers."""
from __future__ import annotations

import struct

import numpy as np

from modkit.targets.gt7 import mdl4_lights


def _direct_rgb(raw):
    """Read native RGB component curves actually driven by the scalar back input."""
    def q(off):
        return struct.unpack_from('<Q', raw, off)[0]

    p = q(0x150)
    if not p:
        return {}
    inputs, = struct.unpack_from('<I', raw, 0x44)
    back = []
    for i in range(inputs):
        name, width, reg = struct.unpack_from('<IHH', raw, q(0x128) + 8*i)
        if width == 1 and raw.startswith(b'back\0', q(0xc8) + name):
            back.append(reg)
    if len(back) != 1 or back[0] >= 0x8000:
        return {}
    length, = struct.unpack_from('<I', raw, 0x58)
    code = raw[q(0x138):q(0x138)+length]
    direct = struct.pack('<BHBB', 0x12, 0x8000 | back[0], 0x3c, 0x14)
    channels, curves = struct.unpack_from('<HH', raw, p)
    bindings = {}
    for i in range(channels):
        _, var, count, _, ptr = struct.unpack_from('<QHHIQ', raw, q(p+8) + 32*i)
        if not count or var == 0xffff or direct + struct.pack('<H', var) not in code:
            continue
        for j in range(count):
            row = struct.unpack_from('<8H', raw, ptr + 16*j)
            used = [k for k, c in enumerate(row[4:]) if c != 0xffff]
            if row[1] != 0 or len(used) != 1 or used[0] >= 3:
                continue
            k, = used
            idx = row[4+k]
            if idx >= curves:
                raise ValueError('Invalid reverse curve index')
            at = q(p+16) + 16*idx
            kind, size = struct.unpack_from('<HH', raw, at)
            if kind != 1 or size < 2 or not q(at+8) or q(at+8) + 8*size > len(raw):
                raise ValueError('Invalid reverse component curve')
            xy = np.frombuffer(raw, '<f4', 2*size, q(at+8)).reshape(-1, 2)
            x, y = xy.T
            if (not np.isfinite(xy).all() or (np.diff(x) < 0).any()
                    or np.interp(0, x, y) != 0 or np.interp(1, x, y) <= 0):
                raise ValueError('Invalid reverse component endpoints')
            parts = bindings.setdefault(row[0], {})
            if k in parts:
                raise ValueError('Ambiguous reverse component')
            parts[k] = var
    return {rm: [parts[k] for k in range(3)] for rm, parts in bindings.items() if len(parts) == 3}


def _flare_pair(raw):
    p, _, ns, _, nf, _, _ = mdl4_lights._parse_p178_tables(raw)
    _, names = mdl4_lights._read_p178_vm_bindings(raw, p, ns, nf)
    return sorted(i for i, name in names.items() if name == 'reverseLight')


def _layout(model, slot):
    fmt, = struct.unpack_from('<I', model.data, model._mesh_tbl + slot*128 + 8)
    fvf = model.fvfs[fmt]
    attrs = {a.name: (a.stream, a.dtype, a.count) for a in fvf.attrs}
    if attrs == {'position': (0, 6, 3), 'normal': (0, 9, 1),
                 'R1': (0, 7, 1), 'lightIdxs': (0, 0, 2)}:
        return fmt, fvf
    return None


def discover(model, commands):
    """Require both a driven untextured body material and two named flare slots."""
    from modkit.targets.gt7 import donor_profiles

    raw = model.data
    pair = _flare_pair(raw)
    if len(pair) != 2 or max(pair) > 127:
        return None
    rgb = _direct_rgb(raw)
    candidates = []
    for slot in map(int, commands):
        material = model.resolve_mesh_material(slot)[0]
        if material not in rgb or model.materials[material].tex_ids:
            continue
        layout = _layout(model, slot)
        if layout is None or not donor_profiles._is_ordinary_inline(raw, model, slot):
            continue
        candidates.append(dict(slot=slot, material=material, fvf=layout[0],
                               components=rgb[material], flares=pair))
    return candidates[0] if len(candidates) == 1 else None


def _boxes(pos):
    if not len(pos) or not np.isfinite(pos).all() or pos[:, 2].min() <= 0:
        raise ValueError('Invalid rear emitter positions')
    boxes = {}
    for key, mask in (('reverse_left', pos[:, 0] < 0), ('reverse_right', pos[:, 0] > 0)):
        points = pos[mask]
        if len(points) < 3:
            raise ValueError('Missing paired reverse surface')
        boxes[key] = [points.min(0).tolist(), points.max(0).tolist()]
    return boxes


def _indices(raw, fvf, vb, count):
    attr, = [a for a in fvf.attrs if a.name == 'lightIdxs']
    return np.ndarray((count, 2), 'i1', raw, vb + attr.offset, (fvf.stride1, 1))


def bind(buf, model, driver, geometry):
    from modkit.targets.gt7.mdl4_compiler import _patch_mesh_entry_with_buffers

    pos, _, _, idx = geometry
    boxes = _boxes(pos)
    if len(pos) > 65535 or len(idx) % 3 or not len(idx) or idx.min() < 0 or idx.max() >= len(pos):
        raise ValueError('Invalid reverse draw')
    slot = driver['slot']
    vb, *_ = _patch_mesh_entry_with_buffers(buf, model._mesh_tbl, slot, model.fvfs, *geometry)
    _indices(buf, model.fvfs[driver['fvf']], vb, len(pos))[:] = driver['flares']
    return dict(driver, triangles=len(idx)//3), boxes


def verify(model, stats, *, projected, hq):
    driver = stats['reverse_emitter']
    slot, mat = driver['slot'], driver['material']
    raw = model.data
    layout = _layout(model, slot)
    mesh = model.decode_mesh(slot)
    if (layout is None or layout[0] != driver['fvf'] or mesh is None
            or mesh.indices.size != driver['triangles'] * 3
            or model.resolve_mesh_material(slot)[0] != mat or model.materials[mat].tex_ids
            or _direct_rgb(raw).get(mat) != driver['components']):
        raise ValueError('Disconnected reverse bulb or back input')
    pair = _flare_pair(raw)
    p3, = struct.unpack_from('<Q', raw, model._mesh_tbl + slot*128 + 112)
    vb, = struct.unpack_from('<Q', raw, p3+24)
    if (len(pair) != 2 or pair != driver['flares']
            or not np.all(_indices(raw, layout[1], vb, len(mesh.positions)) == pair)):
        raise ValueError('Disconnected reverse flare indices')
    boxes = _boxes(mesh.positions)
    if boxes != stats['reverse_lamp_boxes']:
        raise ValueError('Moved reverse bulb geometry')
    if not projected:
        return
    p, sp, ns, fl, nf, _, _ = mdl4_lights._parse_p178_tables(raw)
    names, _ = mdl4_lights._read_p178_vm_bindings(raw, p, ns, nf)
    expected = [np.mean(box, axis=0) for box in boxes.values()]
    for idx, center in zip(pair, expected):
        row = fl + idx*0x60
        pos = struct.unpack_from('<3f', raw, row)
        direction = struct.unpack_from('<3f', raw, row+16)
        rgb = struct.unpack_from('<3f', raw, row+48)
        if (not np.allclose(pos, center + [0, 0, 0.02], atol=1e-5)
                or direction[2] <= 0.5 or not all(np.isfinite(c) and c > 0 for c in rgb)):
            raise ValueError('Reverse flare misses its emitter')
    verify_spots(raw, boxes, hq=hq)


def verify_spots(raw, boxes, *, hq):
    p, sp, ns, _, nf, _, _ = mdl4_lights._parse_p178_tables(raw)
    names, _ = mdl4_lights._read_p178_vm_bindings(raw, p, ns, nf)
    expected = [np.mean(boxes[k], axis=0) for k in ('reverse_left', 'reverse_right')]
    spots = [sp + i*0x50 for i, name in names.items() if name == 'reverseSpotlight']
    targets = np.asarray(expected) + [0, 0, 0.02]
    if not hq:
        targets = targets.mean(axis=0, keepdims=True)
    if len(spots) != len(targets):
        raise ValueError('Missing or duplicate reverse spotlight')
    for offset, target in zip(sorted(spots, key=lambda p: struct.unpack_from('<f', raw, p)[0]), targets):
        pos = struct.unpack_from('<3f', raw, offset)
        distance, = struct.unpack_from('<f', raw, offset+12)
        direction = struct.unpack_from('<3f', raw, offset+16)
        rgb = struct.unpack_from('<3f', raw, offset+48)
        if (not np.allclose(pos, target, atol=1e-5)
                or not np.isfinite([distance, *direction, *rgb]).all()
                or direction[2] <= 0.5 or distance <= 0 or min(rgb) <= 0):
            raise ValueError('Reverse spotlight misses its emitter')
