# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Resolve per-variation GT5 exterior material sets without renumbering samplers."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.txs3_ps3 import parse_txs3_entries, decode_txs3_entry


def inspect_sets(raw, count):
    mdl = Mdl3ModelSet(raw, textured=True)
    stride = 1 + max(struct.unpack_from('>H', raw, mdl.p_meshes + i * 48 + 4)[0]
                     for i in range(mdl.mesh_cnt))
    table = mdl._parse_materials_summary(all_shapes=True)
    nsets, remainder = divmod(len(table), stride)
    if remainder or nsets not in (count, count + 1):
        raise ValueError(f'Unresolved GT5 variation layout {len(table)} / {stride} for {count} paints')
    entries = parse_txs3_entries(raw, mdl.p_txs3)
    sampler_count = struct.unpack_from('>H', raw, mdl.p_mats_hdr + 6)[0]
    sampler_base = struct.unpack_from('>I', raw, mdl.p_mats_hdr + 20)[0]
    if sampler_base + sampler_count * 68 > mdl.p_txs3:
        raise ValueError('Invalid sampler table')
    result = {}
    for slot in range(stride):
        rows = []
        for group in range(nsets):
            shader = table[group * stride + slot]['shader_ref']
            bindings = {}
            for name, sid in shader['samplers'].items():
                tid = None
                if sid < sampler_count:
                    tid = struct.unpack_from('>H', raw, sampler_base + 68 * sid + 58)[0]
                bindings[name] = [sid, tid]
            rows.append({'parameter': shader['slot_word'] >> 16, 'bindings': bindings})
        if any(item != rows[0] for item in rows[1:]):
            result[slot] = rows
    return {'stride': stride, 'sets': nsets, 'source_sha256': hashlib.sha256(raw).hexdigest(),
            'varying': result}, entries


def load_groups(root, index, mode):
    root = Path(root)
    inventory = json.loads((root / 'source_inventory.json').read_text(encoding='utf-8'))
    palette = json.loads((root / 'variations.json').read_text(encoding='utf-8'))
    path = f"car/{mode}/{inventory['model_code']}"
    raw = (root / 'source' / path).read_bytes()
    if not 1 <= index <= palette['count']:
        raise ValueError('Unknown GT5 color')
    report, entries = inspect_sets(raw, palette['count'])
    if report['source_sha256'] != inventory['files'][path]['sha256']:
        raise ValueError(f'Stale paint inputs for {path}')
    if palette['count'] == 1:
        return {}, report
    targets = {}
    for slot, rows in report['varying'].items():
        bindings = rows[index - 1]['bindings']
        if not {'materialSelectMapSampler', 'reflectColorShiftMapSampler', 'diffuseMapSampler'} <= bindings.keys():
            continue
        diffuse, mask, lut = [bindings[k][1] for k in
                              ('diffuseMapSampler', 'materialSelectMapSampler', 'reflectColorShiftMapSampler')]
        if None in (diffuse, mask, lut):
            continue
        if max(diffuse, mask, lut) >= len(entries):
            raise ValueError('Paint sampler outside the texture table')
        if entries[diffuse].width < 256:
            continue
        targets.setdefault((diffuse, mask, lut), []).append(slot)
    if not targets and report['varying']:
        # Separate paint surfaces can have a reflection ramp but no diffuse or mask.
        # Identify the row that changes across the numbered variants only.
        solid = {}
        for slot, rows in report['varying'].items():
            colors = []
            for row in rows[:palette['count']]:
                bindings = row['bindings']
                if 'diffuseMapSampler' in bindings or 'materialSelectMapSampler' in bindings:
                    break
                tid = bindings.get('reflectColorShiftMapSampler', [None, None])[1]
                if tid is None:
                    colors.append(None)
                    continue
                if tid >= len(entries) or entries[tid].base_fmt != 0x85:
                    break
                im = np.asarray(decode_txs3_entry(raw, entries[tid]))
                if im.shape != (4, 64, 4):
                    break
                colors.append(im[:, 32, [1, 0, 3]])
            if len(colors) != palette['count']:
                break
            known = np.asarray([c for c in colors if c is not None])
            if len(known) < 2:
                break
            varying = np.flatnonzero(np.any(known != known[0], axis=(0, 2)))
            if len(varying) != 1:
                break
            selected = colors[index-1]
            if selected is None:
                # Accept a missing sampler only when the other rows unanimously
                # give the source paint chip for this variation.
                chip, = [v['rgb_hex'] for v in palette['items'] if v['var_index'] == index]
                rgb = list(bytes.fromhex(chip.lstrip('#')))
                if not np.all(np.delete(known, varying, axis=1) == rgb):
                    break
                solid[slot] = rgb
            else:
                solid[slot] = selected[varying[0]].tolist()
        if len(solid) == len(report['varying']):
            report['solid_slots'] = solid
            return {}, report
    if not targets:
        raise ValueError(f'Unresolved factory paint groups for {path}: {targets}')
    groups = {}
    report['groups'] = []
    for (diffuse, mask, lut), slots in targets.items():
        if diffuse in groups:
            raise ValueError('A single diffuse map has conflicting paint bindings')
        inputs, selected = _decode_group(raw, entries, index, diffuse, mask, lut, slots)
        groups[diffuse] = inputs
        report['groups'].append(selected)
    return groups, report


def load(root, index, mode):
    groups, report = load_groups(root, index, mode)
    if not groups:
        return None, report
    if len(groups) != 1:
        raise ValueError('Multiple factory paint maps require the automatic atlas')
    report['selected'], = report.pop('groups')
    return next(iter(groups.values())), report


def _decode_group(raw, entries, index, diffuse, mask, lut, slots):
    image, select, ramp = [np.asarray(decode_txs3_entry(raw, entries[i])) for i in (diffuse, mask, lut)]
    if ramp.shape != (4, 64, 4) or select.shape != image.shape or entries[lut].base_fmt != 0x85:
        raise ValueError('Unsupported GT5 color shift texture layout')
    # These LUTs store B,G,R,0. The PS3 decoder returns bytes 1,2,3,0.
    # A fixed view approximation for the combined0 material, not a PS3 reflection shader.
    rgb = ramp[:, :, [1, 0, 3]]
    active = np.flatnonzero(np.any(rgb != 255, axis=(1, 2)))
    if len(active) != 1:
        raise ValueError('Expected one colored row in the body reflection ramp')
    color = rgb[active[0], 32].tolist()
    selected = {'index': index, 'slots': slots, 'diffuse': diffuse, 'selector': mask,
                          'ramp': lut, 'sample_rgb': color, 'row': int(active[0])}
    return (image, select, color), selected


def bake(inputs):
    image, select, color = inputs
    # Preserve the complementary material region. Convert the multiplier in
    # linear space and re-encode the combined0 diffuse as sRGB.
    rgb = image[:, :, :3].astype(np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    weight = select[:, :, 1:2].astype(np.float32) / 255
    linear *= weight + (1 - weight) * np.array(color, np.float32) / 255
    result = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1/2.4) - .055)
    return np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)


def body_constant(model, shader):
    """Read a known untextured body MAD constant. Other layouts stay unresolved."""
    if set(shader['samplers']) != {'dirtLayerMapSampler'}:
        return None
    raw = model.data

    def word(at):
        if not 0 < at <= len(raw)-4:
            raise ValueError('Invalid GT5 material pointer')
        return struct.unpack_from('>I', raw, at)[0]

    slot = shader['slot_word'] >> 16
    if slot >= word(model.p_mats_hdr) >> 16:
        return None
    material = word(model.p_mats_hdr+12) + slot*40
    passes = word(material+36)
    if not passes:
        return None
    fp = word(passes+16)
    if not fp or word(fp+28) < 24:
        return None
    entry = word(fp+28)-24
    if word(entry) != word(fp):
        return None
    start, length = word(entry+4), word(entry+8)
    if not length or length % 16 or not 0 < start <= len(raw)-length:
        return None
    return _body_rgb(raw[start:start+length])


def _body_rgb(program):
    # Inline RSX float constants have their big-endian 16-bit halves exchanged.
    # The replicated scalar and RGB variants use different source swizzles.
    candidates = []
    for i in range(0, len(program)-31, 16):
        op = program[i:i+16]
        if op[:8] != bytes.fromhex('0e8e0440c9141c9d') or op[12:] != bytes.fromhex('c9100001'):
            continue
        swizzle = op[8:12]
        if swizzle not in (bytes.fromhex('c8020001'), bytes.fromhex('00020000')):
            continue
        words = np.frombuffer(program, '>u2', 8, i+16).reshape(4,2)
        linear = words[:, ::-1].copy().view('>f4').reshape(4)
        if not np.isfinite(linear).all() or linear[3] != 0 or linear.min() < 0 or linear.max() > 1:
            continue
        rgb = linear[:3] if swizzle[0] else np.repeat(linear[0], 3)
        srgb = np.where(rgb <= .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)
        candidates.append(np.rint(srgb*255).astype(int).tolist())
    return candidates[0] if len(candidates) == 1 else None
