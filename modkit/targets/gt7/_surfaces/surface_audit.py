# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read back issued meshes and inline textures from the assembled six-car VFS."""
import hashlib
import struct

import numpy as np


def _texture(model, tid, digest, srgb):
    desc = model.txs3.descs[tid]
    start,size,*_ = model.txs3.img_entries[desc.img_idx]
    if (desc.is_srgb != srgb or size == 0
            or not desc.name.startswith('ct_'+digest[:48])
            or hashlib.sha256(model.data[start:start+size]).hexdigest() != digest):
        raise ValueError(f'Invalid inline surface {tid}')


def _samplers(model, slot):
    return model.materials[model.resolve_mesh_material(slot)[0]].tex_ids


def _transfer(model, slot, report, low=False):
    base = model._mesh_tbl+128*slot
    fmt, = struct.unpack_from('<I',model.data,base+8)
    fvf = model.fvfs[fmt]
    p3, = struct.unpack_from('<Q',model.data,base+112)
    vb, = struct.unpack_from('<Q',model.data,p3+24)
    n, = struct.unpack_from('<I',model.data,p3)
    if n != report['vertices'] or not n:
        raise ValueError('Missing irradiance vertices')
    means = []
    for name in (['R1'] if low else ['R1','OSH_NEXT','SSH_Y']):
        attr, = [a for a in fvf.attrs if a.name == name]
        half = attr.dtype == 7
        values = np.ndarray((n,attr.count),'<f2' if half else 'u1',model.data,vb+attr.offset,
                            (fvf.stride1,2 if half else 1))
        means.extend(values.mean(0,dtype=float)*(255 if half else 1))
    if not np.allclose(means,report['mean'][:len(means)],atol=.07):
        raise ValueError(f'Mismatched cockpit lighting in slot {slot}')


def interior(model, stats):
    _texture(model,47,stats['texture'],True)
    slots = set(stats['geometry_cleanup']['live']) - set(map(int,stats['auxiliary']))
    if set(map(int,stats['ambient_transfer'])) != slots:
        raise ValueError('Incomplete window lighting')
    for slot in slots:
        _transfer(model,slot,stats['ambient_transfer'][str(slot)])
    relief = stats.get('normal_atlas')
    if relief:
        _texture(model,49,relief['albedo'],True)
        _texture(model,29,relief['normal'],False)
        if any(_samplers(model,i) != [49,29] for i in relief['slots']):
            raise ValueError('Normal map detached from cockpit colour')
        bound = {int(k) for k,v in stats['surface_bindings'].items() if v['xy']}
        if not bound or bound != set(relief['meshes']):
            raise ValueError('Incorrect normal assignments')
    face = stats.get('dial_backing')
    if face:
        _texture(model,face['slot'],face['sha256'],True)
        panel = model.decode_mesh(stats['display_slot'])
        if len(panel.positions) != len(face['cells'])*4 or not face['cells']:
            raise ValueError('Wrong number of instrument faces')


def lamps(model, stats, race):
    from modkit.targets.gt7.source_lights import verify
    lights = stats.get('light_states', {})
    donor_profile = stats.get('donor_profile')
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if race and 'lit' in lights.get('draws', {}) and not lights.get('low_pair') and not non_legacy:
        raise ValueError('Night emitter is dark at dipped beam')
    verify(model, stats, donor_profile=donor_profile)
    atlas = stats.get('diffuse_atlas', {})
    if 'tail' in atlas:
        state = atlas['tail']
        _texture(model, state['slot'], state['bc7_sha256'], True)
        for role in ('braking', 'released') if state.get('marker') else ('braking',):
            slot = stats['brake'][role]
            if (model.decode_mesh(slot) is None or model.resolve_mesh_material(slot)[0] != state['material']
                    or _samplers(model, slot) != [state['slot']]):
                raise ValueError('Disconnected tail light ' + role)
    tail = atlas.get('controlled_tail')
    if not tail:
        return
    if not race or model.materials[tail['material']].light_channel != 'taillight':
        raise ValueError('Missing native tail material')
    if bool(tail['draws']) != bool(stats['buckets'].get('tail')):
        raise ValueError('Missing GT5 tail geometry')
    reference = None
    for slot in tail['draws']:
        mesh = model.decode_mesh(slot)
        if (model.resolve_mesh_material(slot)[0] != tail['material'] or _samplers(model, slot) != [atlas['slot']]
                or mesh is None or mesh.indices.size != 3 * stats['buckets']['tail']):
            raise ValueError('Disconnected GT5 controlled tail surface')
        # Both distance choices must still point to the same source buffers
        # after the race body has been repacked and relocated.
        ptr, = struct.unpack_from('<Q', model.data, model._mesh_tbl + 128 * slot + 112)
        buffers = struct.unpack_from('<IIQQ', model.data, ptr + 16)
        if reference is not None and reference != buffers:
            raise ValueError('Tail buffers differ between distance choices')
        reference = buffers
    if tail.get('stop'):
        switch = stats['brake']
        off, on = switch['released'], switch['braking']
        released, braking = model.decode_mesh(off), model.decode_mesh(on)
        if (released is None or braking is None or braking.indices.size != 3 * stats['buckets']['stop']
                or model.resolve_mesh_material(on)[0] != tail['material']
                or model.resolve_mesh_material(off)[0] == tail['material']
                or _samplers(model, on) != [atlas['slot']] or atlas['slot'] not in _samplers(model, off)
                or not np.array_equal(released.positions, braking.positions)
                or not np.array_equal(released.indices, braking.indices)):
            raise ValueError('Disconnected brake-only surface')


def body(model, stats, race):
    lamps(model, stats, race)
    if 'dealer_indices' in stats:
        table = model.t4_tables[1]
        paint = stats['factory_rows']
        slot = paint['mesh']
        indices = stats['dealer_indices']
        if (len(indices)+2 != table.n_rows or len(paint['materials']) != len(indices)
                or model.decode_mesh(slot).indices.size != stats['buckets']['factory']*3):
            raise ValueError('Incomplete live paint panel')
        ms, = struct.unpack_from('<Q',model.data,256)
        materials, = struct.unpack_from('<Q',model.data,ms+72)
        for i,expected in enumerate(paint['materials']):
            material = model.resolve_mesh_material(slot,variant_row=i)[0]
            values, = struct.unpack_from('<Q',model.data,materials+48*material+24)
            payload = 32 * len(model.materials[material].tex_ids)
            rgb = struct.unpack_from('<3f',model.data,values+payload)
            if material!=expected or not np.allclose(np.array(rgb)*255,paint['colors'][i]):
                raise ValueError('Incorrect paint variant')
    atlas = stats['diffuse_atlas']
    ground = stats['ground_shadow']
    _texture(model,atlas['slot'],atlas['bc7_sha256'],True)
    _texture(model,ground['slot'],ground['bc7_sha256'],False)
    prof = stats.get('donor_profile')
    sh_slot = (int((prof['hq'] if not race else prof['race'])['shadow_plane_slot'])
               if prof is not None else (123 if race else 171))
    if not ground.get('source') or _samplers(model, sh_slot)[0] != ground['slot']:
        raise ValueError('Missing GT5 contact shadow')
    routes = stats['source_routes']
    # Isolated emissive overlays originate in the MDL3 frontend and never
    # pass through the base GLB atlas. Count the verified live draws once.
    extra = sum(model.decode_mesh(s['slot']).indices.size // 3
                for s in stats.get('signal_emitters', {}).values())
    passes = stats.get('surface_passes',{})
    deferred = 0
    if stats.get('cabin_skipped'):
        # GTBE_MENU_INTERIOR is a separate HQ program. An archived cabin
        # bucket with no such consumer must not count as exterior geometry.
        deferred = sum(r.get('emitted_triangles', 0) for r in routes if r['route'] == 'cabin')
        if (not prof or prof.get('name') == 'legacy_787b' or passes.get('cabin') != []
                or deferred != stats['buckets'].get('cabin') or not deferred
                or any(model.decode_mesh(c.mesh_idx) is not None for c in (
                    model.walk_model_vm('GTBE_MENU_INTERIOR') if 'GTBE_MENU_INTERIOR' in model.models else ()))):
            raise ValueError('Inconsistent deferred cabin geometry')
    if sum(r.get('emitted_triangles',0) for r in routes) + extra - deferred != stats['total_tris']:
        raise ValueError('Duplicated or missing body triangles')
    if 'lens' in passes:
        non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
        count = 0
        for i in passes['lens']:
            if not struct.unpack_from('<I', model.data, model._mesh_tbl + 128*i)[0] & 8:
                raise ValueError('Opaque lamp cover')
            sams = _samplers(model, i)
            if non_legacy:
                if any(t != 0xffffffff for t in sams):
                    raise ValueError('Wrong lamp glass sampler')
            elif sams != [0xffffffff]*4:
                raise ValueError('Wrong lamp glass sampler')
            count += model.decode_mesh(i).indices.size//3
        if not count or count != stats['buckets']['lens']:
            raise ValueError('Missing lamp covers')
    for i in passes.get('cabin',[]):
        if _samplers(model,i) != [atlas['slot']]:
            raise ValueError('Incorrect display interior shader')
        _transfer(model,i,stats['cabin_transfer'][str(i)],low=race)


def wheel(model, stats, race):
    from modkit.targets.gt7.brake_surfaces import CORNERS
    for tid,digest in stats['wheel_maps'].items():
        _texture(model,int(tid),digest,int(tid) == (6 if race else 4))
    slots = set(stats['geometry_cleanup']['live'])
    for corner,tag in enumerate(CORNERS):
        d = stats['discs'][tag]
        expected = [8,16,24,32][corner] if race else [1,7,13,18][corner]
        draws = [expected,[3,11,20,28][corner]] if race else [expected]
        if not d['source'] or d['draws'] != draws or not d['triangles'] or not d['vertices']:
            raise ValueError('Incomplete disc '+tag)
        draws.extend([expected+1] if race else [expected-1,27+corner])
        reference = None
        for i in draws:
            slots.remove(i)
            mesh = model.decode_mesh(i)
            n = len(mesh.positions)-d['vertices']
            tri = mesh.indices.ravel()[-3*d['triangles']:]
            if n <= 0 or len(tri) != 3*d['triangles'] or tri.min() < n or tri.max() >= len(mesh.positions):
                raise ValueError('Invalid disc index range')
            points = mesh.positions[n:]
            if reference is not None and not np.allclose(points,reference,atol=.001):
                raise ValueError('Disc moved between wheel passes')
            reference = points
    if slots:
        raise ValueError('Unexpected wheel pass')
