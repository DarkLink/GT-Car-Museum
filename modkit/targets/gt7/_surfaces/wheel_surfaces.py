# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Bind the source wheel maps without reusing GT7 vehicle textures."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet, wheel_switch
from modkit.frontends.gt5.txs3_ps3 import decode_txs3_entry, parse_txs3_entries
from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.targets.gt7.body_textures import _append_bc7


def wheel_uv(model, mesh):
    # The wheel map12 pair is stored as big-endian binary16. The legacy
    # reader exposes the exact signed words divided by 32767 for dtype 3.
    attrs = model.fvfs[mesh.fvf_idx].attrs
    if not any(a.name == 'map12' and a.dtype == 3 and a.count == 2 for a in attrs):
        raise ValueError('Unknown wheel UV format')
    uv = np.rint(mesh.uvs*32767).astype('<i2').view('<f2').astype('<f4')
    if not np.isfinite(uv).all() or uv.min() < -.05 or uv.max() > 1.05:
        raise ValueError('Unsupported wheel texture coordinates')
    return uv


def bind(raw, root, level, stats, *, include_discs=False):
    root = Path(root)
    inventory = json.loads((root/'source_inventory.json').read_text('utf8'))
    path = root/'source/wheel'/level/inventory['model_code']
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != inventory['files'][f'wheel/{level}/{path.name}']['sha256']:
        raise ValueError('Stale wheel input')
    source = Mdl3ModelSet(data, textured=True)
    materials = source._parse_materials_summary(all_shapes=True)
    textures = parse_txs3_entries(data, source.p_txs3)
    state = (root/'geometry/states/wheel'/level/(path.name+'.glb')).read_bytes()
    doc = json.loads(state[20:20+struct.unpack_from('<I', state, 12)[0]])
    groups, geometry, ramps = {}, {}, {}
    use_ramps = not any(r['shader_ref'].get('diffuse_texture') is not None for r in materials)
    sampler_base, = struct.unpack_from('>I', data, source.p_mats_hdr+20)
    sampler_count, = struct.unpack_from('>H', data, source.p_mats_hdr+6)
    atlas = Image.new('RGBA', (1024, 512), 'white')
    tiles = {}
    sizes = {}
    names = [node['name'].upper() for node in doc['nodes']]
    if level == 'hq' and len(names) != len(set(names)):
        from modkit.targets.gt7.mdl4_compiler import _wheel_groups
        pieces = []
        for node, name in zip(doc['nodes'], names):
            part = source.decode_mesh(node['extras']['gt5_mesh'])
            pieces.append((name, (part.positions, None, None, part.indices.reshape(-1))))
        names = [name for name, _ in _wheel_groups(pieces)]
    for node, name in zip(doc['nodes'], names):
        tokens = name.strip('|').split('|')
        if 'FIX' not in tokens:
            continue
        key = tokens[0]
        if 'SHADOW' in key:
            continue
        if key.endswith('_WHEEL_FRONT'):
            key = 'FIX1'
        elif key.endswith('_WHEEL_REAR'):
            key = 'FIX3'
        if key not in ('FIX1', 'FIX3') and 'FRONT_' not in key and 'REAR_' not in key:
            continue
        axle = int(key == 'FIX3' or 'REAR_' in key)
        side = int('RIGHT' in key)
        extra = node['extras']
        mesh = source.decode_mesh(extra['gt5_mesh'])
        branch = wheel_switch(tokens) or extra['switches'].get('wheel', 'common')
        if branch == 'blur' and len(mesh.indices) == 6 and np.ptp(mesh.positions[:, 0]) < 1e-6:
            continue
        shader = materials[mesh.mat_idx]['shader_ref']
        tid = shader.get('diffuse_texture')
        sid = shader['samplers'].get('reflectColorShiftMapSampler')
        if use_ramps and sid is not None:
            if sid >= sampler_count:
                raise ValueError('Invalid wheel ramp sampler')
            ramp, = struct.unpack_from('>H', data, sampler_base+68*sid+58)
            if ramp not in ramps:
                entry = textures[ramp]
                image = np.asarray(decode_txs3_entry(data, entry))
                if entry.base_fmt != 0x85 or image.shape != (4, 64, 4) or len(ramps) >= 8:
                    raise ValueError('Unexpected wheel reflection ramp')
                samples = image[:, 32, [1, 0, 3]]
                if not np.all(samples == samples[0]):
                    raise ValueError('Wheel ramp requires a material selector')
                x = 128*len(ramps)
                atlas.paste(tuple(samples[0].tolist())+(255,), (x, 0, x+128, 128))
                ramps[ramp] = x+64
            uv = np.full((len(mesh.positions), 2), (ramps[ramp]/1024, .125), dtype='<f4')
        elif tid is None:
            uv = np.full((len(mesh.positions), 2), (.95, .5), dtype='<f4')
        else:
            if tid not in tiles:
                image = np.asarray(decode_txs3_entry(data, textures[tid]).convert('RGBA'))
                if max(image.shape[:2]) > 256 or len(tiles) >= 2:
                    raise ValueError('Unsupported source wheel atlas')
                sizes[tid] = image.shape[1::-1]
                tiles[tid] = 32 + 320*len(tiles)
                atlas.paste(Image.fromarray(np.pad(image, ((32, 32), (32, 32), (0, 0)), mode='wrap')),
                            (tiles[tid]-32, 96))
            uv = (wheel_uv(source, mesh)*sizes[tid] + (tiles[tid], 128))/atlas.size
        groups.setdefault((axle, side, branch), []).append(uv)
        geometry.setdefault((axle, side, branch), []).append(mesh)
    if not tiles and not ramps:
        raise ValueError('No GT5 wheel texture')
    if include_discs:
        from modkit.targets.gt7.brake_surfaces import disks, CORNERS
        rotors = disks(root, level, atlas, stats)
    else:
        rotors = {}
    race = level == 'race'
    model = gt7_mdl4.parse_mdl4(raw, None)
    out = bytearray(raw)
    slots = ((8, 16, 24, 32), (3, 11, 20, 28)) if race else ((1, 7, 13, 18),)
    independent = any('RIGHT' in s.upper() and 'SHADOW' not in s.upper()
                      for s in source.mesh_names.values())
    for branch, draws in zip(('model', 'blur'), slots):
        for corner, slot in enumerate(draws):
            axle, side = divmod(corner, 2)
            if not any(k[0] == axle for k in groups):
                axle = 0
            if not any(k[:2] == (axle, side) for k in groups):
                side = 0
            parts = groups.get((axle, side, 'common'), []) + groups.get((axle, side, branch), [])
            uv = np.concatenate(parts).astype('<f4')
            base = model._mesh_tbl + slot*128
            fvf = model.fvfs[struct.unpack_from('<I', raw, base+8)[0]]
            p3, = struct.unpack_from('<Q', raw, base+112)
            count, = struct.unpack_from('<I', raw, p3)
            size, index_size, vb, ib = struct.unpack_from('<IIQQ', raw, p3+16)
            if side and (len(uv) != count or independent):
                # Four independent GT5 corner meshes can have different vertex
                # counts. Rebuild the right side instead of copying the left VB.
                from modkit.targets.gt7.mdl4_compiler import _patch_mesh_entry_with_buffers
                meshes = geometry.get((axle, side, 'common'), []) + geometry.get((axle, side, branch), [])
                offsets = np.cumsum([0]+[len(m.positions) for m in meshes[:-1]])
                pos = np.concatenate([m.positions for m in meshes])
                normals = np.concatenate([m.normals for m in meshes])
                indices = np.concatenate([m.indices + int(o) for m, o in zip(meshes, offsets)])
                if len(pos) != len(uv) or indices.max() >= len(pos) or not np.isfinite(pos).all():
                    raise ValueError('Invalid source right wheel')
                right_slots = [slot]
                if not race:
                    right_slots.extend((slot-1, 27+corner))
                elif branch == 'model':
                    right_slots.append(slot+1)
                for draw in right_slots:
                    _patch_mesh_entry_with_buffers(out, model._mesh_tbl, draw, model.fvfs,
                                                   pos, normals, uv, indices)
                continue
            if (len(uv) != count or size != count*36 or fvf.stride1 != 36
                    or not any(a.name == 'map1' and a.offset == 12 for a in fvf.attrs)):
                raise ValueError(f'Incompatible {level} wheel slot {slot}, {len(uv)} vs {count}')
            # Left/right share geometry storage but can have distinct GT5 maps.
            if side:
                out.extend(bytes(-len(out)%256))
                start = len(out)
                out.extend(raw[vb:vb+size])
                out.extend(bytes(-len(out)%256))
                struct.pack_into('<QQ', out, p3+24, start, len(out))
                out.extend(raw[ib:ib+index_size])
                vb = start
            np.ndarray(uv.shape, '<f4', out, vb+12, (36, 4))[:] = uv
    if rotors:
        from modkit.targets.gt7.mdl4_compiler import _patch_mesh_entry_with_buffers, _merge_bucket_geometry
        updated = gt7_mdl4.parse_mdl4(bytes(out))
        # Geometry is the only appended region so far. Rebuild all 12 live
        # slots from the decoded rim and disc instead of keeping two sets of VBs.
        size = stats['geometry_cleanup']['runtime_size']
        live = set(stats['geometry_cleanup']['live'])
        if not 0 < size <= len(raw) or any(off+length > size for off,length,*_ in model.txs3.img_entries):
            raise ValueError('Unexpected appended wheel payload')
        out = out[:size]
        shared = {}
        for corner,tag in enumerate(CORNERS):
            for branch,draws in enumerate(slots):
                slot = draws[corner]
                wheel = updated.decode_mesh(slot)
                merged = _merge_bucket_geometry(dict(
                    rim=(wheel.positions,wheel.normals,wheel.uvs,wheel.indices.ravel()),disk=rotors[tag]))
                if len(merged[0]) > 65535:
                    raise ValueError('Oversized wheel and disc assembly')
                # Each physical corner owns its disc. The inner face pass and
                # stationary shadow use the same positions with their own FVF.
                copies = [slot]
                if not race:
                    copies.extend([slot-1,27+corner])
                elif not branch:
                    copies.append(slot+1)
                for target in copies:
                    live.remove(target)
                    fvf, = struct.unpack_from('<I',out,model._mesh_tbl+128*target+8)
                    key = (fvf,tuple(hashlib.sha256(a.tobytes()).digest() for a in merged))
                    shared[key] = _patch_mesh_entry_with_buffers(
                        out,model._mesh_tbl,target,model.fvfs,*merged,existing_vb_ib=shared.get(key))
                stats['discs'][tag]['draws'].append(slot)
        if live:
            raise ValueError('Missing wheel draw')
    stats.update(source_tiles=tiles, reflection_ramps=ramps)
    return install_maps(out, model, atlas, race, stats)


def install_maps(out, model, atlas, race, stats):
    raw = out
    color, normal = (6, 4) if race else (4, 2)
    report = {}
    for tid, image, srgb in ((color, atlas, True),
                             (normal, Image.new('RGBA', (32, 32), (128, 128, 0, 255)), False),
                             (1, Image.new('RGBA', (32, 32), (255, 0, 0, 255)), False)):
        off, size, *_ = model.txs3.img_entries[tid]
        if not struct.unpack_from('<I', raw, 8)[0] <= off < off+size <= len(raw):
            raise ValueError('Unexpected wheel texture span')
        out[off:off+size] = bytes(size)
        report[str(tid)] = _append_bc7(out, model, tid, image, srgb=srgb)
    out.extend(bytes(-len(out)%256))
    struct.pack_into('<I', out, 12, len(out)-struct.unpack_from('<I', raw, 8)[0])
    stats.update(wheel_maps=report, output_size=len(out))
    return bytes(out)
