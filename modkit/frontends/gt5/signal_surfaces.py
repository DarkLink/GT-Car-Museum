# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Identify separate MDL3 emitters, reflector plates and covering surfaces."""
from __future__ import annotations

import re
import struct

import numpy as np


def texture_name(model, sid):
    table, = struct.unpack_from('>I', model.data, model.p_mats_hdr+20)
    ptr, = struct.unpack_from('>I', model.data, table + sid*68 + 64)
    return model.data[ptr:ptr+512].split(bytes(1), 1)[0].lower().split(b'/')[-1]


def reflector(shader):
    """Ray-traced lamp interiors use a sphere map, a local normal and an inner environment."""
    return ("rayt" in shader.get("name", "").lower()
            and set(shader.get("samplers", {})) == {
                "innerEnvMapSampler", "normalMapSampler", "sphereColorMapSampler"})


def classify(path, textures, *, has_back, has_emission, tail):
    """Recognize an individual emitter, never a whole combined lens, mask or brake sheet."""
    path = path.lower()
    if not path.startswith(('|gtbe_body|', '|gtbe_interior_share|')) or 'gt_lod' not in path:
        return None
    words = set(re.findall(r'[a-z]+', path + ' ' + ' '.join(textures)))
    if tail or words.intersection(('brake', 'tail', 'stop')) or 'lightmask' in words:
        return None
    if has_back:
        if has_emission and ('backlamp' in words or 'back_light' in path):
            return 'reverse'
        return None
    if 'winker' in words and ('|winker|' in path or '|raytraces|' in path):
        return 'turn'
    return None


def paired(positions, indices):
    """Each triangle belongs to exactly one half. Pair front and rear independently."""
    if (not len(indices) or len(indices) % 3 or indices.min() < 0 or indices.max() >= len(positions)
            or not np.isfinite(positions).all()):
        return False
    sides = np.sign(positions[indices.reshape(-1, 3), 0])
    return bool((sides == sides[:, :1]).all() and set(sides.flatten()) == {-1, 1})


def collect(model, controls, back):
    groups = {}
    rejected = []
    for i in range(model.mesh_cnt):
        name = model.mesh_names.get(i, '')
        mi, = struct.unpack_from('>H', model.data, model.p_meshes + 48*i + 4)
        if mi >= len(model.materials) or not (shader := model.materials[mi]['shader_ref']):
            continue
        param = shader['slot_word'] >> 16
        samplers = shader['samplers']
        textures = {texture_name(model, sid).decode('ascii', 'ignore') for sid in samplers.values()}
        role = classify(name, textures, has_back=param in back, has_emission='emissionMapSampler' in samplers,
                        tail=any(t['channel'] == 'basicTail' for t in controls.get(param, ())))
        if not role:
            if any('winker' in s for s in textures) or param in back and 'LIGHT_MASK' in name:
                rejected.append(dict(mesh=i, reason='mask-or-shared-surface'))
            continue
        mesh = model.decode_mesh(i)
        if mesh is None or mesh.normals is None or mesh.uvs is None:
            rejected.append(dict(mesh=i, reason='missing-attributes'))
            continue
        p = mesh.positions
        end = 'rear' if (p[:, 2] > 0).all() else 'front' if (p[:, 2] < 0).all() else None
        if not end or role == 'reverse' and end != 'rear':
            rejected.append(dict(mesh=i, reason='ambiguous-end'))
            continue
        evidence = dict(mesh=i, parameter=param, end=end, path=name)
        if role == 'reverse':
            evidence['components'] = back[param]
        groups.setdefault((role, end), []).append((evidence, mesh))

    sources = {}
    for (role, end), pieces in groups.items():
        p = np.concatenate([mesh.positions for _, mesh in pieces])
        offsets = np.cumsum([0] + [len(mesh.positions) for _, mesh in pieces[:-1]])
        idx = np.concatenate([mesh.indices.astype(np.int64) + offset
                              for offset, (_, mesh) in zip(offsets, pieces)])
        if not paired(p, idx):
            rejected.append(dict(role=role, end=end, reason='unpaired-or-crossed'))
            continue
        sources.setdefault(role, []).extend(pieces)
    return sources, rejected


def inspect_tier(root, tier):
    """Dry-run source evidence without exporting an atlas or touching the destination."""
    import hashlib
    import json
    from . import lamp_controls, mdl3

    inventory = json.loads((root/'source_inventory.json').read_text(encoding='utf8'))
    key = 'car/' + tier + '/' + inventory['model_code']
    raw = (root/'source'/key).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != inventory['files'][key]['sha256']:
        raise ValueError('Source body changed during planning')
    model = mdl3.Mdl3ModelSet(raw, textured=True)
    model.materials = model._parse_materials_summary(all_shapes=True)
    back = lamp_controls.reverse_emission_slots(model)
    sources, rejected = collect(model, lamp_controls.read_controls(model), back)
    roles = {'textured_reverse' if role == 'reverse' else role: [e for e, _ in parts]
             for role, parts in sources.items()}
    # The original untextured path consumes directly linked rear body surfaces.
    if back and 'textured_reverse' not in roles:
        sides = {}
        for i, name in model.mesh_names.items():
            if not name.startswith('|GTBE_BODY|'):
                continue
            mi, = struct.unpack_from('>H', model.data, model.p_meshes + 48*i + 4)
            shader = model.materials[mi]['shader_ref'] if mi < len(model.materials) else None
            if not shader or shader['slot_word'] >> 16 not in back:
                continue
            mesh = model.decode_mesh(i)
            if mesh is not None and np.all(mesh.positions[:, 2] > 0):
                sides[i] = mesh.positions[:, 0]
        if sides and set(np.sign(np.concatenate(list(sides.values())))) == {-1, 1}:
            roles['paired_reverse'] = sorted(sides)
    return dict(sha256=digest, signals=roles, back_inputs=sorted(back), excluded=rejected)
