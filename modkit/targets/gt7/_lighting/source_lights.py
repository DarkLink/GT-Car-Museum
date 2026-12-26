# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Route GT5 fixed lamp surfaces and day/night alternatives to GT7 lightMode."""
import struct

import numpy as np

from modkit.frontends.gt5.lamp_controls import source_targets as source_targets


BEAMS = {'basicLight2': (25, 100), 'basicLight': (26, 99)}


def classify(name, shader, pos):
    """Prefer authored emitter controls, including separate left/right meshes."""
    parts = {s.split(':')[-1].upper() for s in name.split('|')}
    if pos[:,2].max() >= 0:
        return None
    if any(p.startswith(('GT_BRAKE_', 'HUD')) for p in parts):
        return None
    additive = shader.get('name','').upper().startswith('CADD')
    if additive:
        return None
    bilateral = pos[:,0].min() < 0 < pos[:,0].max()
    projector = name.split('|')[-1].split(':')[-1].upper().startswith(('PROJECTOR','PROJECTER'))
    if 'lamp_controls' in shader and not parts & {'GT_DAY', 'GT_DAYTIME', 'GT_NIGHT'}:
        # A control can drive a reflector, an emission mask or a bulb. Only
        # an unambiguous emission target can use the untextured native pair.
        targets = shader['lamp_controls']
        if targets:
            if (len(targets) == 1 and targets[0]['channel'] in BEAMS
                    and targets[0]['parameter'] == 'emissionColor'
                    and 'alphaMapSampler' not in shader.get('samplers', {})):
                modes = targets[0].get('modes', ())
                if len(modes) != 4 or modes[0] or not modes[3]:
                    return None
                return 'basicLight2' if modes[2] else 'basicLight'
            return None
        if bilateral and projector and 'emissionMapSampler' not in shader.get('samplers', {}):
            if not shader.get('samplers') and 'diffuse_texture' not in shader:
                return 'projector_lens'
            return None
    if not bilateral:
        return None
    if parts & {'GT_DAY','GT_DAYTIME'}:
        return 'day'
    if 'GT_NIGHT' in parts:
        if ('emissionMapSampler' in shader.get('samplers',{}) and
                not shader.get('name','').upper().startswith('CBASE5')):
            return 'lit'
        return 'night'
    if ('DENKYU' in parts and 'emissionMapSampler' in shader.get('samplers',{}) or projector):
        return 'projector'
    return None


def cover_faces(image, uv, indices, *, trim=False):
    """Split translucent lens islands from the opaque trim on one GT5 sheet."""
    alpha = np.asarray(image.getchannel('A'))
    h,w = alpha.shape
    centers = uv[indices.reshape(-1,3)].mean(axis=1)
    if not np.isfinite(centers).all():
        raise ValueError('Invalid lamp cover UV')
    x,y = np.floor(centers*(w,h)).astype(int).T
    # Tinted covers retain opacity even in the clear part of the sheet.
    return alpha[y%h,x%w] < (255 if trim else 128)


def bulb_sides(x,low):
    # The two native pairs have opposite left/right order.
    return np.where(x<0,1,0) if low else np.where(x<0,2,3)


def paired_tail_sheet(images, states):
    """Pack explicit released/braking maps for the one native tail sampler."""
    from PIL import Image
    if not all(np.array_equal(states[0][k], states[1][k]) for k in (0, 3)):
        raise ValueError('Unmatched GT5 brake surfaces')
    width = max(i.width for i in images)
    height = max(i.height for i in images)
    if any(n & (n-1) for n in (width, height)):
        raise ValueError('Unsupported tail sheet dimensions')
    strips = []
    remapped = {}
    for branch, image in enumerate(images):
        pos, nrm, uv, idx = states[branch]
        if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
            raise ValueError('Wrapped brake UVs cannot share a sheet')
        strips.append(np.pad(np.asarray(image.convert('RGBA')),
                             ((0, height-image.height), (0, width-image.width), (0, 0)), mode='edge'))
        at = (uv * image.size + (0, branch * height)) / (width, 2 * height)
        remapped[branch] = (pos, nrm, at.astype(np.float32), idx)
    return Image.fromarray(np.vstack(strips)), remapped


def schedule(hq):
    # Ordered as day, optional housing, bulb, two unused draws. Keep
    # each mesh attached to its own command ID. Never fill patch meshes.
    return ([(117,97),(156,98),(26,99),(25,100),(134,101)] if hq else
            [(136,108),(104,109),(26,99),(29,105),(27,106)])


def check_inline(data, base):
    # A subdivision descriptor survives a change of material/FVF and p4.
    # Its control-point metadata is mirrored in both the mesh and ptr3.
    p3, = struct.unpack_from('<Q',data,base+112)
    if (not p3 or struct.unpack_from('<I',data,base+32)[0] or
            struct.unpack_from('<I',data,p3+12)[0]):
        raise ValueError('Lamp requires an ordinary triangle slot')


def commands(pairs):
    return b''.join(struct.pack('<BHH',0x3b,i,j) for i,j in pairs)


def program(pairs, roles, var):
    day = commands([pairs[0]])
    night = commands([pairs[k] for k in (1,2) if k in roles])
    if not night:
        raise ValueError('Missing night branch')
    # Case 0 jumps to the last five bytes. The nonzero fallthrough draws
    # only the night parts and then jumps past the day draw and padding.
    block = struct.pack('<BHBH',0x36,var,1,14) + night
    block += bytes([9,25-len(block)-2])
    return block.ljust(20,bytes(1))+day


def light_register(data):
    def q(at):
        return struct.unpack_from('<Q',data,at)[0]
    pool = q(0xc8)
    inputs = {}
    for i in range(struct.unpack_from('<I',data,0x44)[0]):
        off,width,idx = struct.unpack_from('<IHH',data,q(0x128)+8*i)
        if width == 1:
            inputs[bytes(data[pool+off:data.index(0,pool+off)])] = idx
    # The native tail-light program saves the last non-transient mode.
    # Read its actual variable rather than allocating a new named input.
    signal = struct.pack('<BH',0x12,0x8000|inputs[b'lightMode'])
    pattern = signal+bytes.fromhex('11 04 00 00 00 35 26 06 00')+signal+b'\x14'
    code = data[q(0x138):q(0x138)+struct.unpack_from('<I',data,0x58)[0]]
    found = []
    for i in range(len(code)-len(pattern)):
        if code.startswith(pattern,i):
            j = i+len(pattern)
            dest = code[j:j+2]
            if code.startswith(b'\x12'+dest+bytes.fromhex('11 00 00 00 00 39 26'),j+2):
                found.append(struct.unpack('<H',dest)[0])
    var, = found
    if not 0 < var < struct.unpack_from('<I',data,0x48)[0]:
        raise ValueError('Night selector outside native variable storage')
    return var


def _use_layout(out, mdl, slot, reference, live):
    if slot in live:
        raise ValueError('Occupied lamp draw')
    src, dst = (mdl._mesh_tbl + 128 * n for n in (reference, slot))
    check_inline(out, dst)
    out[dst:dst+12] = out[src:src+12]
    out[dst+20:dst+22] = out[src+20:src+22]
    live.add(slot)


def bind_tail(out, mdl, materials, texture, paint, tail, stop, live, *, donor_profile=None):
    """Keep both native distance choices and share one source tail vertex/index buffer."""
    from modkit.targets.gt7 import mdl4_compiler as compiler
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if non_legacy:
        tier_prof = donor_profile['race']
        pair = list(tier_prof['lights'].get('basic_tail_pair') or [])
        if not pair:
            raise ValueError('Donor missing race basicTail slot')
        reference = int(pair[-1])
        far_slot = int(pair[0]) if len(pair) >= 2 else None
        rm = mdl.resolve_mesh_material(reference)[0]
        mat = mdl.materials[rm]
        base = mdl._mesh_tbl + 128 * reference
        fmt, = struct.unpack_from('<I', out, base + 8)
        fvf = mdl.fvfs[fmt]
        red, = [a for a in fvf.attrs if a.name == 'R1']
        if len(mat.tex_ids) != 1 or mat.light_channel != 'taillight' or (red.dtype, red.count, red.stream) != (7, 1, 0):
            raise ValueError('Unexpected donor tail draw')
        ptr, = struct.unpack_from('<Q', out, base + 112)
        count, = struct.unpack_from('<I', out, ptr)
        old, = struct.unpack_from('<Q', out, ptr + 24)
        values = np.ndarray((count,), '<f2', mdl.data, old + red.offset, (fvf.stride1,))
        if not count or not np.isfinite(values[0]):
            raise ValueError('Missing donor tail attribute')
        r1_val = float(values[0])
        sampler, = struct.unpack_from('<Q', out, materials + 48 * rm + 16)
        struct.pack_into('<I', out, sampler, texture)

        def _is_inline_slot(k):
            try:
                check_inline(out, mdl._mesh_tbl + 128 * k)
                return True
            except ValueError:
                return False

        def _alloc_slot(avoid):
            for cand in tier_prof.get('unconditional_slots', ()):
                if cand not in live and cand not in avoid and _is_inline_slot(int(cand)):
                    return int(cand)
            for k in sorted(int(x) for x in tier_prof.get('body_vm_cmds', ())):
                if k not in live and k not in avoid and k != int(tier_prof['shadow_plane_slot']) and _is_inline_slot(k):
                    return int(k)
            raise ValueError('No spare slot for tail/stop draw')

        def write_nl(slot, geo, *, released=False, shared=None):
            if len(geo[0]) > 65535:
                raise ValueError('Oversized tail assembly')
            _use_layout(out, mdl, slot, paint if released else reference, live)
            buffers = compiler._patch_mesh_entry_with_buffers(
                out, mdl._mesh_tbl, slot, mdl.fvfs, *geo, existing_vb_ib=shared)
            if not released and not shared:
                np.ndarray((len(geo[0]),), '<f2', out, buffers[0] + red.offset, (fvf.stride1,))[:] = r1_val
            return buffers

        def _alloc_cmd_slot(avoid):
            for k in sorted(int(x) for x in tier_prof.get('body_vm_cmds', ())):
                if k not in live and k not in avoid and k != int(tier_prof['shadow_plane_slot']) and _is_inline_slot(k):
                    return k
            return _alloc_slot(avoid)

        result = dict(material=rm, draws=[], r1_offset=int(red.offset), stride=int(fvf.stride1))
        if tail is not None:
            buffers = write_nl(reference, tail)
            if far_slot is not None and far_slot != reference and far_slot not in live:
                write_nl(far_slot, tail, shared=buffers)
                result.update(draw=reference, draws=[far_slot, reference])
            else:
                result.update(draw=reference, draws=[reference])
            # Native basicTail is emissive-only.  Keep a static atlas-albedo
            # draw of the same ring so the lights remain visible when the
            # brake/position circuit is off; braking adds the emissive layer.
            albedo_slot = _alloc_cmd_slot({reference, far_slot} if far_slot is not None else {reference})
            _use_layout(out, mdl, albedo_slot, paint, live)
            compiler._patch_mesh_entry_with_buffers(
                out, mdl._mesh_tbl, albedo_slot, mdl.fvfs, *tail)
            result['albedo'] = albedo_slot
        if stop is not None:
            rel_slot = _alloc_slot({result.get('albedo')} if result.get('albedo') is not None else set())
            brk_slot = _alloc_slot({rel_slot} | ({result['albedo']} if result.get('albedo') is not None else set()))
            write_nl(rel_slot, stop, released=True)
            write_nl(brk_slot, stop)
            result.update(stop=True, stop_released=rel_slot, stop_braking=brk_slot)
        return result

    reference = 12
    rm = mdl.resolve_mesh_material(reference)[0]
    mat = mdl.materials[rm]
    base = mdl._mesh_tbl + 128 * reference
    fmt, = struct.unpack_from('<I', out, base+8)
    fvf = mdl.fvfs[fmt]
    red, = [a for a in fvf.attrs if a.name == 'R1']
    if (mat.tex_ids != [41] or mat.light_channel != 'taillight' or
            (red.dtype, red.count, red.stream) != (7, 1, 0)):
        raise ValueError('Unexpected native tail draw')
    ptr, = struct.unpack_from('<Q', out, base+112)
    count, = struct.unpack_from('<I', out, ptr)
    old, = struct.unpack_from('<Q', out, ptr+24)
    values = np.ndarray((count,), '<f2', mdl.data, old + red.offset, (fvf.stride1,))
    if not count or not np.all(values == values[0]) or not np.isfinite(values[0]):
        raise ValueError('Missing native tail attribute')
    sampler, = struct.unpack_from('<Q', out, materials + 48 * rm + 16)
    struct.pack_into('<I', out, sampler, texture)

    def write(slot, geo, *, released=False, shared=None):
        if len(geo[0]) > 65535:
            raise ValueError('Oversized tail assembly')
        _use_layout(out, mdl, slot, paint if released else reference, live)
        buffers = compiler._patch_mesh_entry_with_buffers(
            out, mdl._mesh_tbl, slot, mdl.fvfs, *geo, existing_vb_ib=shared)
        if not released and not shared:
            np.ndarray((len(geo[0]),), '<f2', out, buffers[0] + red.offset, (fvf.stride1,))[:] = values[0]
        return buffers

    result = dict(material=rm, draws=[])
    if tail is not None:
        # 0x56 chooses between the original detailed housing and distant
        # card. Retiring the first draw left the near branch empty.
        buffers = write(reference, tail)
        write(11, tail, shared=buffers)
        result.update(draw=reference, draws=[11, reference])
    if stop is not None:
        # Match stock_states.install_switch. The unlit surface keeps its
        # source albedo and never receives the running-light contribution.
        write(108, stop, released=True)
        write(20, stop)
        result['stop'] = True
    return result


def _write_bulb(out, mdl, slot, geo, vb, low):
    rm = mdl.resolve_mesh_material(slot)[0]
    if (not low and mdl.materials[rm].light_channel != 'headlight') or mdl.materials[rm].tex_ids:
        raise ValueError('Unexpected headlight runtime')
    fmt, = struct.unpack_from('<I', out, mdl._mesh_tbl + 128 * slot + 8)
    fvf = mdl.fvfs[fmt]
    attr, = [a for a in fvf.attrs if a.name == 'lightIdxs']
    if (attr.count, attr.dtype, attr.stream) != (1, 0, 0):
        raise ValueError('Unknown lamp index format')
    np.ndarray((len(geo[0]),), 'i1', out, vb+attr.offset, (fvf.stride1,))[:] = bulb_sides(geo[0][:,0], low)
    return rm


def bind(out, mdl, hq, paint, groups, live, *, donor_profile=None):
    from modkit.targets.gt7 import mdl4_compiler as compiler
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if non_legacy:
        tier_prof = donor_profile['hq'] if hq else donor_profile['race']
        l_prof = tier_prof['lights']
        var = l_prof.get('light_var') or light_register(out)
        controlled = BEAMS.keys() & groups.keys()
        fixed = 'projector' in groups
        if fixed:
            if len(groups) != 1:
                raise ValueError('Mixed pop-up and fixed projector states')
            groups = {'lit': groups['projector']}
        roles = {k: role for k, role in enumerate(('day', 'night', 'lit')) if role in groups}
        if not controlled and not fixed and 0 not in roles:
            raise ValueError('Missing daytime geometry')
        bl = l_prof.get('basic_light')
        bl2 = l_prof.get('basic_light2')

        def _alloc_slot(preferred=None):
            if preferred is not None and preferred not in live:
                try:
                    check_inline(out, mdl._mesh_tbl + 128 * preferred)
                    return int(preferred)
                except ValueError:
                    pass
            for cand in tier_prof.get('unconditional_slots', ()):
                if cand not in live:
                    try:
                        check_inline(out, mdl._mesh_tbl + 128 * cand)
                        return int(cand)
                    except ValueError:
                        continue
            for k in sorted(int(x) for x in tier_prof.get('body_vm_cmds', ())):
                if k not in live and k != int(tier_prof['shadow_plane_slot']):
                    try:
                        check_inline(out, mdl._mesh_tbl + 128 * k)
                        return int(k)
                    except ValueError:
                        continue
            raise ValueError('No free slot for non-legacy lamp geometry')

        def _write_bulb_nl(slot, desc, geo, vb, is_low):
            rm = int(desc['material'])
            fmt, = struct.unpack_from('<I', out, mdl._mesh_tbl + 128 * slot + 8)
            fvf = mdl.fvfs[fmt]
            names = {a.name: a for a in fvf.attrs}
            if 'lightIdxs' in names:
                attr = names['lightIdxs']
                if attr.count == 1:
                    np.ndarray((len(geo[0]),), 'i1', out, vb + attr.offset, (fvf.stride1,))[:] = bulb_sides(geo[0][:, 0], is_low)
                else:
                    np.ndarray((len(geo[0]), attr.count), 'i1', out, vb + attr.offset, (fvf.stride1, 1))[:, 0] = bulb_sides(geo[0][:, 0], is_low)
            if 'R1' in names:
                attr = names['R1']
                if attr.dtype == 7:
                    np.ndarray((len(geo[0]),), '<f2', out, vb + attr.offset, (fvf.stride1,))[:] = 1.0
                elif attr.dtype == 1:
                    np.ndarray((len(geo[0]),), 'u1', out, vb + attr.offset, (fvf.stride1,))[:] = 255
            return rm

        def _borrow_layout(dst_slot, ref_slot):
            if dst_slot in live:
                raise ValueError('Occupied lamp draw')
            src, dst = mdl._mesh_tbl + 128 * ref_slot, mdl._mesh_tbl + 128 * dst_slot
            check_inline(out, dst)
            ms = struct.unpack_from('<Q', out, 0x100)[0]
            p_mats = struct.unpack_from('<Q', out, ms + 0x48)[0]
            layouts = struct.unpack_from('<Q', out, ms + 0x50)[0]
            ref_rm, _ = mdl.resolve_mesh_material(ref_slot)
            ref_lay = struct.unpack_from('<H', out, p_mats + ref_rm * 48 + 8)[0]
            if struct.unpack_from('<I', out, layouts + 40 * ref_lay + 4)[0] != 0xFFFFFFFF:
                raise ValueError(f'Lamp reference slot {ref_slot} uses subdiv layout 0x{ref_lay:x}')
            ref_p4 = struct.unpack_from('<Q', out, src + 120)[0]
            if not ref_p4 or struct.unpack_from('<I', out, ref_p4)[0] != 0:
                raise ValueError(f'Lamp reference slot {ref_slot} uses subdiv draw range')
            ref_fvf_idx, = struct.unpack_from('<I', out, src + 8)
            ref_fvf = mdl.fvfs[ref_fvf_idx]
            if any(a.stream != 0 for a in ref_fvf.attrs):
                # Multi-stream donor bulb (e.g. huracan basicLight): borrow material only,
                # keep single-stream paint FVF for CPU packing.
                paint_tbl = mdl._mesh_tbl + 128 * paint
                out[dst:dst + 8] = out[src:src + 8]
                out[dst + 8:dst + 12] = out[paint_tbl + 8:paint_tbl + 12]
                out[dst + 20:dst + 22] = out[src + 20:src + 22]
            else:
                out[dst:dst + 12] = out[src:src + 12]
                out[dst + 20:dst + 22] = out[src + 20:src + 22]
            live.add(dst_slot)

        if controlled:
            if controlled != groups.keys():
                raise ValueError('Conflicting front lamp states')
            record = dict(variable=var, fixed=True, non_legacy=True, draws={}, materials={}, triangles={}, offsets={}, channels={})
            for channel in sorted(controlled):
                desc = bl2 if (channel == 'basicLight2' and bl2 is not None) else (bl or bl2)
                geo = compiler._merge_bucket_geometry(groups[channel])
                if len(geo[0]) > 65535:
                    raise ValueError('Oversized lamp assembly')
                if desc is None:
                    # Clean fallback when donor only carries subdiv bulb shaders (e.g. race_general).
                    slot = _alloc_slot()
                    _borrow_layout(slot, paint)
                    compiler._patch_mesh_entry_with_buffers(out, mdl._mesh_tbl, slot, mdl.fvfs, *geo)
                    record['draws'][channel] = slot
                    record['triangles'][channel] = len(geo[-1]) // 3
                    record['channels'][channel] = 'paint_fallback'
                    continue
                ref_slot = int(desc['mesh'])
                slot = _alloc_slot(None if desc.get('needs_borrow') else ref_slot)
                _borrow_layout(slot, ref_slot)
                vb, *_ = compiler._patch_mesh_entry_with_buffers(out, mdl._mesh_tbl, slot, mdl.fvfs, *geo)
                rm = _write_bulb_nl(slot, desc, geo, vb, channel == 'basicLight2')
                record['materials'][channel] = rm
                record['draws'][channel] = slot
                record['triangles'][channel] = len(geo[-1]) // 3
                record['channels'][channel] = 'basicLight2' if (desc is bl2) else 'basicLight'
            return record

        low = (not hq) and ('lit' in groups) and (bl2 is not None)
        desc = bl2 if (low and bl2 is not None) else (bl or bl2)
        record = dict(variable=var, offset=0, non_legacy=True, draws={}, triangles={}, fixed=fixed, low_pair=low,
                      channel=('paint_fallback' if desc is None else ('basicLight2' if desc is bl2 else 'basicLight')))
        for k, role in roles.items():
            geo = compiler._merge_bucket_geometry(groups[role])
            if len(geo[0]) > 65535:
                raise ValueError('Oversized lamp assembly')
            if role == 'lit' and desc is not None:
                ref_slot = int(desc['mesh'])
                slot = _alloc_slot(None if desc.get('needs_borrow') else ref_slot)
                _borrow_layout(slot, ref_slot)
            else:
                slot = _alloc_slot()
                _borrow_layout(slot, paint)
            vb, *_ = compiler._patch_mesh_entry_with_buffers(out, mdl._mesh_tbl, slot, mdl.fvfs, *geo)
            if role == 'lit' and desc is not None:
                record['material'] = _write_bulb_nl(slot, desc, geo, vb, low)
            record['draws'][role] = slot
            record['triangles'][role] = len(geo[-1]) // 3
        return record

    pairs = schedule(hq)
    controlled = BEAMS.keys() & groups.keys()
    fixed = 'projector' in groups
    if fixed:
        if len(groups) != 1:
            raise ValueError('Mixed pop-up and fixed projector states')
        # The native bulb is present even when unlit. basicLight drives
        # its brightness independently of the pop-up animation selector.
        groups = {'lit':groups['projector']}
    roles = {k:role for k,role in enumerate(('day','night','lit')) if role in groups}
    if not controlled and not fixed and 0 not in roles:
        raise ValueError('Missing daytime geometry')
    var = light_register(out)
    row, = struct.unpack_from('<Q',out,0xd8)
    addr, = struct.unpack_from('<Q',out,row+64)
    size, = struct.unpack_from('<I',out,row+24)
    def locate(cmd):
        if out.count(cmd,addr,addr+size)!=1:
            raise ValueError('Unrecognized lamp command range')
        return out.index(cmd,addr,addr+size)

    if controlled:
        if controlled != groups.keys():
            raise ValueError('Conflicting front lamp states')
        # Both HQ and race templates expose the two native bulb pairs (26,99)
        # for basicLight and (25,100) for basicLight2. Keep them separate so
        # dipped/full beam curves and lightIdxs stay per-channel.
        record = dict(variable=var, fixed=True, draws={}, materials={}, triangles={}, offsets={})
        for channel in sorted(controlled):
            pair = BEAMS[channel]
            slot = pair[0]
            geo = compiler._merge_bucket_geometry(groups[channel])
            if len(geo[0]) > 65535:
                raise ValueError('Oversized lamp assembly')
            _use_layout(out, mdl, slot, slot, live)
            vb, *_ = compiler._patch_mesh_entry_with_buffers(out, mdl._mesh_tbl, slot, mdl.fvfs, *geo)
            rm = _write_bulb(out, mdl, slot, geo, vb, channel == 'basicLight2')
            record['materials'][channel] = rm
            record['offsets'][channel] = locate(commands([pair]))
            record['draws'][channel] = slot
            record['triangles'][channel] = len(geo[-1]) // 3
        return record

    # A single GT_NIGHT emitter must also light in dipped-beam mode.
    # basicLight reaches its threshold only at full beam.
    low = not hq and 'lit' in groups
    if low:
        pairs[2] = (25,100)
    bulb = locate(commands([pairs[2]]))
    at = bulb
    if not fixed:
        if {k for k,_ in pairs} & live:
            raise ValueError('Occupied lamp command')
        if hq:
            at = locate(commands(pairs))
        else:
            # The only free consecutive span includes three subdivision
            # draws. Swap the native lamp command with a retired one, so
            # its original unconditional site cannot draw a second bulb.
            retired = (28,107)
            if retired[0] in live:
                raise ValueError('Race patch draw still active')
            at = locate(commands([*pairs[3:],retired,*pairs[:2]]))
            out[bulb:bulb+5] = commands([retired])
    record = dict(variable=var, offset=at, draws={}, triangles={}, fixed=fixed, low_pair=low)
    for k,role in roles.items():
        geo = compiler._merge_bucket_geometry(groups[role])
        if len(geo[0])>65535:
            raise ValueError('Oversized lamp assembly')
        slot = pairs[k][0]
        _use_layout(out, mdl, slot, slot if role == 'lit' else paint, live)
        vb,_,_,_ = compiler._patch_mesh_entry_with_buffers(out,mdl._mesh_tbl,slot,mdl.fvfs,*geo)
        if role=='lit':
            record['material'] = _write_bulb(out, mdl, slot, geo, vb, low)
        record['draws'][role] = slot
        record['triangles'][role] = len(geo[-1])//3
    if not fixed:
        out[at:at+25] = program(pairs,roles,var)
    return record


def selected(block, inputs):
    """Interpret an isolated draw/choice block without relying on the encoder."""
    i = 0
    draws = []
    while i<len(block):
        op = block[i]
        if op == 0x36:
            var,count = struct.unpack_from('<HB',block,i+1)
            i += 4
            case = inputs[var]
            if 0 <= case < count:
                i += case*2
                i += 2+struct.unpack_from('<H',block,i)[0]
            else:
                i += count*2
        elif op == 0x09:
            i += 2+block[i+1]
        elif op == 0x3b:
            draws.append(struct.unpack_from('<H',block,i+1)[0])
            i += 5
        else:
            raise ValueError(f'Invalid lamp instruction at {i}')
    if i != len(block):
        raise ValueError('Lamp program ran into the next draw')
    return draws


def _verify_driver(data, channel, material, *, internal_tail=False):
    """Follow the native material target, its RGB curves and its VM output variable."""
    def q(at):
        return struct.unpack_from('<Q', data, at)[0]

    p = q(0x150)
    count, num_curves = struct.unpack_from('<HH', data, p)
    matches = []
    for n in range(count):
        name, var, size, _, ptr = struct.unpack_from('<QHHIQ', data, q(p+8) + 32*n)
        if data.startswith(channel.encode() + b'\0', name):
            for j in range(size):
                row = struct.unpack_from('<8H', data, ptr + 16*j)
                if row[0] == material:
                    matches.append((var, row))
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous lamp driver ' + channel)
    var, row = matches[0]
    if row[1] or row[7] != 65535 or max(row[4:7]) >= num_curves:
        raise ValueError('Invalid lamp parameter target')
    output = {'basicLight': b'headLightHigh', 'basicLight2': b'headLightLow', 'basicTail': b'tailLight'}[channel]
    code = data[q(0x138):q(0x138) + struct.unpack_from('<I', data, 0x58)[0]]
    if internal_tail:
        # Some templates export only a projected tailSpotlight. The material
        # still takes basicTail from the native taillamp state machine.
        regs = [struct.unpack_from('<IHH', data, q(0x128) + 8*n)
                for n in range(struct.unpack_from('<I', data, 0x44)[0])]
        signals = [reg for off, width, reg in regs if width == 1 and data.startswith(b'taillamp\0', q(0xc8)+off)]
        if (len(signals) != 1 or struct.pack('<BH', 0x12, 0x8000 | signals[0]) not in code
                or struct.pack('<BH', 0x14, var) not in code):
            raise ValueError('Disconnected native tail input')
    else:
        for n in range(struct.unpack_from('<I', data, 0x4c)[0]):
            off, width, dest = struct.unpack_from('<IHH', data, q(0x130) + 8*n)
            if width == 1 and data.startswith(output + b'\0', q(0xc8) + off):
                if struct.pack('<BHBBH', 0x12, var, 0xc2, 0x14, dest) in code:
                    break
        else:
            raise ValueError('Disconnected lamp VM output ' + channel)
    for index in set(row[4:7]):
        at = q(p+16) + 16*index
        kind, size = struct.unpack_from('<HH', data, at)
        if kind != 1 or size < 2 or not q(at+8) or q(at+8) + size*8 > len(data):
            raise ValueError('Invalid native lamp curve')
        x, y = np.frombuffer(data, '<f4', size*2, q(at+8)).reshape(-1, 2).T
        if not np.isfinite([x, y]).all() or (np.diff(x) < 0).any():
            raise ValueError('Invalid native lamp keys')
        off, marker, low, full = np.interp([0, .5, 2/3, 1], x, y)
        if (off != 0 or full <= 0 or (channel == 'basicTail' and not 0 < marker < full
                                     and not (internal_tail and marker == 0))
                or (channel == 'basicLight2' and low <= 0) or (channel == 'basicLight' and low != 0)):
            raise ValueError('Inactive or crossed lamp curve ' + channel)


def _verify_brake_input(data, variable):
    pool, = struct.unpack_from('<Q', data, 0xc8)
    table, = struct.unpack_from('<Q', data, 0x1b8)
    for n in range(struct.unpack_from('<I', data, 0x88)[0]):
        name, _, var, count, choices = struct.unpack_from('<IIIIQ', data, table + 24*n)
        if var == variable and count == 2 and data.startswith(b'BRAKE\0', pool + name):
            off, on = struct.unpack_from('<II', data, choices)
            if (data.startswith(b'GT_BRAKE_OFF\0', pool + off)
                    and data.startswith(b'GT_BRAKE_ON\0', pool + on)):
                return
    raise ValueError('Missing named brake switch')


def _verify_paths(mdl, lights, tail, brake, covers=()):
    """Trace the body from its entry point, including the distance switches."""
    slots = lights.get('draws', {})
    rear = tail.get('draws', [])
    if ('draw' in tail or rear) and (len(set(rear)) != 2 or len(rear) != 2 or rear[-1] != tail.get('draw')):
        raise ValueError('Missing a race tail distance branch')
    start, _ = mdl.model_vm_ranges[mdl.models['GTBE_BODY']]
    groups = struct.unpack_from('<H', mdl.data, start+2)[0] if mdl.data[start+1] == 0x55 else 0
    if groups > 256:
        raise ValueError('Invalid LOD directory')
    for far in (0, 1):
        for mode in range(4):
            for braking in (0, 1) if brake else (0,):
                inputs = {lights['variable']: mode} if lights else {}
                if brake:
                    inputs[brake['variable']] = braking
                calls = mdl.walk_model_vm('GTBE_BODY', inputs, lod_map=dict.fromkeys(range(groups), far),
                                          require_end=True)
                drawn = [c.mesh_idx for c in calls]
                if rear and [k for k in drawn if k in rear] != [rear[far]]:
                    raise ValueError('Missing or overlapping tail draw')
                if lights.get('fixed'):
                    expected = set(slots.values())
                else:
                    expected = {slot for role, slot in slots.items() if (role == 'day') == (mode == 0)}
                visible = [k for k in drawn if k in slots.values()]
                if sorted(visible) != sorted(expected):
                    raise ValueError('Missing or overlapping headlight draw')
                if covers and not far and visible:
                    if any(k not in drawn or drawn.index(k) <= drawn.index(visible[-1]) for k in covers):
                        raise ValueError('Lamp cover must follow the light source')
                if brake:
                    both = (brake['released'], brake['braking'])
                    wanted = [] if not mode and not braking and 'night_marker' in lights else [both[braking]]
                    if [k for k in drawn if k in both] != wanted:
                        raise ValueError('Incorrect marker/brake combination')


def verify(mdl, stats, *, donor_profile=None):
    data = mdl.data
    lights = stats.get('light_states', {})
    atlas = stats.get('diffuse_atlas', {})
    tail = atlas.get('controlled_tail', {})
    non_legacy = (donor_profile is not None and donor_profile.get('name') != 'legacy_787b') or lights.get('non_legacy', False)
    if non_legacy:
        from modkit.targets.gt7 import donor_profiles
        if stats.get('brake'):
            _verify_brake_input(data, stats['brake']['variable'])
        if tail:
            _verify_driver(data, 'basicTail', tail['material'], internal_tail=True)
            if any(mdl.resolve_mesh_material(s)[0] != tail['material'] for s in tail['draws']):
                raise ValueError('Tail surface detached from its material')
        slots = lights.get('draws', {})
        for role, slot in slots.items():
            mesh = mdl.decode_mesh(slot)
            if mesh is None or mesh.indices.size != 3 * lights['triangles'][role]:
                raise ValueError('Missing non-legacy lamp geometry ' + role)
        reverse = stats.get('reverse_emitter')
        signals = stats.get('signal_emitters', {})
        if signals:
            from modkit.targets.gt7 import signal_lights
            signal_lights.verify(mdl, stats, projected='mdl4_lights' in stats, hq=stats['mode'].startswith('hq'))
        if lights or tail or stats.get('brake') or reverse or signals:
            start, _ = mdl.model_vm_ranges[mdl.models['GTBE_BODY']]
            groups = struct.unpack_from('<H', data, start + 2)[0] if data[start + 1] == 0x55 else 0
            base_map = donor_profiles.normal_case_map(data)
            rear = tail.get('draws', [])
            brake = stats.get('brake')
            covers = stats.get('surface_passes', {}).get('lens', ())
            for far in ((0, 1) if groups or len(rear) == 2 else (0,)):
                for mode in range(4):
                    for braking in (0, 1) if brake else (0,):
                        inputs = dict(base_map)
                        if lights:
                            inputs[lights['variable']] = mode
                        if brake:
                            inputs[brake['variable']] = braking
                        calls = mdl.walk_model_vm('GTBE_BODY', inputs, lod_map=dict.fromkeys(range(groups), far),
                                                  require_end=True)
                        drawn = [c.mesh_idx for c in calls]
                        if reverse and drawn.count(reverse['slot']) != 1:
                            raise ValueError('Reverse emitter must be present once in every body state')
                        for signal in signals.values():
                            if drawn.count(signal['slot']) != 1:
                                raise ValueError('Signal must be present once in every body state')
                        if rear and [k for k in drawn if k in rear] != [rear[far] if len(rear) == 2 else rear[0]]:
                            raise ValueError(f'Missing or overlapping non-legacy tail draw (far={far})')
                        if lights.get('fixed'):
                            expected = set(slots.values())
                        else:
                            expected = {slot for role, slot in slots.items() if (role == 'day') == (mode == 0)}
                        visible = [k for k in drawn if k in slots.values()]
                        if sorted(visible) != sorted(expected):
                            raise ValueError(f'Missing or overlapping non-legacy headlight draw (mode={mode})')
                        if covers and not far:
                            emitters = visible + [s['slot'] for s in signals.values()]
                            last = max((drawn.index(k) for k in emitters), default=-1)
                            if any(drawn.count(k) != 1 or drawn.index(k) <= last for k in covers):
                                raise ValueError('Lamp cover must follow the light source')
                        if brake:
                            both = (brake['released'], brake['braking'])
                            wanted = [] if not mode and not braking and 'night_marker' in lights else [both[braking]]
                            if [k for k in drawn if k in both] != wanted:
                                raise ValueError(f'Incorrect non-legacy brake combination (mode={mode}, braking={braking})')
        return
    if lights and light_register(data) != lights['variable']:
        raise ValueError('Light mode variable changed')
    slots = lights.get('draws', {})
    for role, slot in slots.items():
        if 'fixed' in lights:
            check_inline(data, mdl._mesh_tbl + 128*slot)
        mesh = mdl.decode_mesh(slot)
        if mesh is None or mesh.indices.size != 3*lights['triangles'][role]:
            raise ValueError('Missing lamp geometry ' + role)
        if role not in BEAMS and role != 'lit':
            continue
        channel = role if role in BEAMS else ('basicLight2' if lights.get('low_pair') else 'basicLight')
        bulb = BEAMS[channel]
        rm = mdl.resolve_mesh_material(slot)[0]
        expected = lights['materials'][role] if role in BEAMS else lights['material']
        if rm != expected or mdl.materials[rm].tex_ids:
            raise ValueError('Missing native headlight control')
        _verify_driver(data, channel, rm)
        base = mdl._mesh_tbl + slot*128
        fvf = mdl.fvfs[struct.unpack_from('<I', data, base+8)[0]]
        p3, = struct.unpack_from('<Q', data, base+112)
        vb, = struct.unpack_from('<Q', data, p3+24)
        attr, = [a for a in fvf.attrs if a.name == 'lightIdxs']
        indices = np.ndarray((len(mesh.positions),), 'i1', data, vb + attr.offset, (fvf.stride1,))
        if not np.array_equal(indices, bulb_sides(mesh.positions[:,0], channel == 'basicLight2')):
            raise ValueError('Incorrect headlight side')
        if 'fixed' in lights:
            start, end = mdl.model_vm_ranges[mdl.models['GTBE_BODY']]
            if slot != bulb[0] or data.count(commands([bulb]), start, end) != 1:
                raise ValueError('Expected one native bulb draw')
        if lights.get('fixed'):
            at = lights['offsets'][role] if role in BEAMS else lights['offset']
            if data[at:at+5] != commands([bulb]):
                raise ValueError('Fixed projector must follow native brightness')
    if lights and not lights.get('fixed'):
        for mode in range(4):
            at = lights['offset']
            expected = [slots['day']] if not mode else [slots[k] for k in ('night','lit') if k in slots]
            if selected(data[at:at+25], {lights['variable']: mode}) != expected:
                raise ValueError('Overlapping day/night draws')
    if tail:
        _verify_driver(data, 'basicTail', tail['material'])
        if tail.get('stop') and 'brake' not in stats:
            raise ValueError('Missing stop-lamp switch')
    if 'tail' in atlas:
        _verify_driver(data, 'basicTail', atlas['tail']['material'])
    brake = stats.get('brake')
    if brake:
        _verify_brake_input(data, brake['variable'])
    if lights or tail or brake:
        covers = stats.get('surface_passes', {}).get('lens', ()) if tail else ()
        _verify_paths(mdl, lights, tail, brake, covers)


def bind_source_boxes(info, source):
    """Reorder GT5 bounding corners into the native target layout."""
    from modkit.targets.gt7.mdl4_compiler import _write_part_box
    out = bytearray(info)
    names = (b'HEAD_BB',b'L_HEADLIGHT',b'R_HEADLIGHT',b'TAIL_BB',b'L_TAILLIGHT',b'R_TAILLIGHT')
    if not all(name+bytes(1) in source for name in names):
        raise ValueError('Missing GT5 lamp boxes')
    for name in names:
        ptr = source.index(name+bytes(1))
        ref = source.index(struct.pack('>II',ptr,8))
        points = np.frombuffer(source,'>f4',24,ref+8).reshape(8,3)
        if (not np.isfinite(points).all() or len(np.unique(points,axis=0))!=8 or
                any(len(np.unique(axis))!=2 for axis in points.T)):
            raise ValueError('Unrecognized GT5 lamp volume')
        _write_part_box(out,name,points.min(0),points.max(0))
    return bytes(out)


def classify_extended(name, shader, pos):
    """Classify extended street-car lamps (reverse / blinker) for multi-donor routing."""
    parts = {s.split(':')[-1].upper() for s in name.split('|')}
    if pos[:, 2].max() > 0:
        for t in shader.get('lamp_controls', ()):
            ch = str(t.get('channel') or '').lower()
            if ch in ('back', 'reverse', 'reverselight', 'reversespotlight'):
                return 'reverse'
        if any(tok in p for p in parts for tok in ('BACK_LIGHT', 'GT_BACK', 'REVERSE_LIGHT', 'REVERSE')):
            return 'reverse'
    for t in shader.get('lamp_controls', ()):
        ch = str(t.get('channel') or '').lower()
        if 'blinker' in ch or 'winker' in ch:
            return 'blinker'
    if any(tok in p for p in parts for tok in ('WINKER', 'BLINKER', 'TURN_SIGNAL')):
        return 'blinker'
    return None


def bind_head_geometry(info, race, states):
    """For a legacy car lacking named CAR5 parts, follow its active GT5 lenses."""
    from modkit.targets.gt7.mdl4_compiler import _write_part_box,gt7_mdl4
    model = gt7_mdl4.parse_mdl4(race)
    points = model.decode_mesh(states['draws']['lit']).positions
    if not np.isfinite(points).all() or points[:,2].max() >= 0:
        raise ValueError('Invalid headlight positions')
    out = bytearray(info)
    for name,v in ((b'HEAD_BB',points),(b'L_HEADLIGHT',points[points[:,0]<0]),
                   (b'R_HEADLIGHT',points[points[:,0]>0])):
        if len(v)<3:
            raise ValueError('Missing lamp side')
        _write_part_box(out,name,np.floor(v.min(0)*1000-.5)/1000,np.ceil(v.max(0)*1000+.5)/1000)
    return bytes(out)
