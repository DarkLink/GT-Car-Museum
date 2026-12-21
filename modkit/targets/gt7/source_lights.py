# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Route GT5 fixed lamp surfaces and day/night alternatives to GT7 lightMode."""
import struct

import numpy as np


def source_targets(data, name):
    """MDL3 named control records target shader slots, not mesh/material IDs."""
    import re
    targets = set()
    for match in re.finditer(re.escape(name+b'\0'),data):
        for ref in re.finditer(re.escape(struct.pack('>I',match.start())),data):
            at = ref.start()
            if at%4 or at+16>len(data):
                continue
            kind,count,ptr = struct.unpack_from('>HHI',data,at+4)
            if kind!=3 or not 0<count<=256 or not ptr or ptr+16*count>len(data):
                continue
            rows = list(struct.iter_unpack('>8H',data[ptr:ptr+16*count]))
            if all(row[-1]==65535 for row in rows):
                targets.update(row[0] for row in rows)
    return targets


def classify(name, shader, pos):
    """Use only authored front light states and identifiable bilateral optics."""
    parts = {s.split(':')[-1].upper() for s in name.split('|')}
    if pos[:,2].max() >= 0 or not pos[:,0].min() < 0 < pos[:,0].max():
        return None
    if any(p.startswith('GT_BRAKE_') for p in parts):
        return None
    additive = shader.get('name','').upper().startswith('CADD')
    if additive:
        return None
    if parts & {'GT_DAY','GT_DAYTIME'}:
        return 'day'
    if 'GT_NIGHT' in parts:
        if ('emissionMapSampler' in shader.get('samplers',{}) and
                not shader.get('name','').upper().startswith('CBASE5')):
            return 'lit'
        return 'night'
    if ('DENKYU' in parts and 'emissionMapSampler' in shader.get('samplers',{})
            or name.split('|')[-1].split(':')[-1].upper().startswith(('PROJECTOR','PROJECTER'))):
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


def bind(out, mdl, hq, paint, groups, live):
    from modkit.targets.gt7 import mdl4_compiler as compiler
    pairs = schedule(hq)
    fixed = 'projector' in groups
    if fixed:
        if len(groups) != 1:
            raise ValueError('Mixed pop-up and fixed projector states')
        # The native bulb is present even when unlit. basicLight drives
        # its brightness independently of the pop-up animation selector.
        groups = {'lit':groups['projector']}
    roles = {k:role for k,role in enumerate(('day','night','lit')) if role in groups}
    if not fixed and 0 not in roles:
        raise ValueError('Missing daytime geometry')
    var = light_register(out)
    row, = struct.unpack_from('<Q',out,0xd8)
    addr, = struct.unpack_from('<Q',out,row+64)
    size, = struct.unpack_from('<I',out,row+24)
    def locate(cmd):
        if out.count(cmd,addr,addr+size)!=1:
            raise ValueError('Unrecognized lamp command range')
        return out.index(cmd,addr,addr+size)

    # The native race projector pair 0/1 uses basicLight2. The other
    # pair (2/3) alone did not illuminate in a normal night race.
    low = fixed and not hq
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
        src,dst = (mdl._mesh_tbl+128*i for i in (slot if role=='lit' else paint,slot))
        if slot in live:
            raise ValueError('Lamp draw in use')
        check_inline(out,dst)
        out[dst:dst+12] = out[src:src+12]
        out[dst+20:dst+22] = out[src+20:src+22]
        vb,_,_,_ = compiler._patch_mesh_entry_with_buffers(out,mdl._mesh_tbl,slot,mdl.fvfs,*geo)
        if role=='lit':
            rm = mdl.resolve_mesh_material(slot)[0]
            if (not low and mdl.materials[rm].light_channel != 'headlight') or mdl.materials[rm].tex_ids:
                raise ValueError('Unexpected headlight runtime')
            fvf = mdl.fvfs[struct.unpack_from('<I',out,dst+8)[0]]
            attr, = [a for a in fvf.attrs if a.name=='lightIdxs']
            if (attr.count,attr.dtype,attr.stream)!=(1,0,0):
                raise ValueError('Unknown lamp index format')
            # Native basicLight draw uses 2 at negative X and 3 at positive X.
            np.ndarray((len(geo[0]),),'i1',out,vb+attr.offset,(fvf.stride1,))[:] = bulb_sides(geo[0][:,0],low)
            record['material'] = rm
        live.add(slot)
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


def verify(mdl, stats):
    data = mdl.data
    lights = stats['light_states']
    signal = light_register(data)
    if signal != lights['variable']:
        raise ValueError('Light mode variable changed')
    slots = lights['draws']
    low = lights.get('low_pair',False)
    bulb = (25,100) if low else (26,99)
    channel = b'basicLight2\0' if low else b'basicLight\0'
    for role,slot in slots.items():
        if 'fixed' in lights:
            check_inline(data,mdl._mesh_tbl+128*slot)
        mesh = mdl.decode_mesh(slot)
        if mesh is None or mesh.indices.size != 3*lights['triangles'][role]:
            raise ValueError('Missing lamp geometry '+role)
        if role=='lit':
            rm = mdl.resolve_mesh_material(slot)[0]
            if rm != lights['material'] or (not low and mdl.materials[rm].light_channel != 'headlight'):
                raise ValueError('Missing native headlight control')
            p150, = struct.unpack_from('<Q',data,0x150)
            params, = struct.unpack_from('<Q',data,p150+8)
            found = False
            for n in range(struct.unpack_from('<H',data,p150)[0]):
                name,_,count,_,targets = struct.unpack_from('<QHHIQ',data,params+n*32)
                if data.startswith(channel,name) and any(
                        struct.unpack_from('<H',data,targets+16*j)[0]==rm for j in range(count)):
                    found = True
            if not found:
                raise ValueError('Lost native basicLight targets')
            base = mdl._mesh_tbl+slot*128
            fvf = mdl.fvfs[struct.unpack_from('<I',data,base+8)[0]]
            p3, = struct.unpack_from('<Q',data,base+112)
            vb, = struct.unpack_from('<Q',data,p3+24)
            attr, = [a for a in fvf.attrs if a.name=='lightIdxs']
            indices = np.ndarray((len(mesh.positions),),'i1',data,vb+attr.offset,(fvf.stride1,))
            if not np.array_equal(indices,bulb_sides(mesh.positions[:,0],low)):
                raise ValueError('Incorrect headlight side')
    if 'fixed' in lights:
        row, = struct.unpack_from('<Q',data,0xd8)
        addr, = struct.unpack_from('<Q',data,row+64)
        size, = struct.unpack_from('<I',data,row+24)
        if 'lit' in slots and (slots['lit'] != bulb[0] or data.count(commands([bulb]),addr,addr+size)!=1):
            raise ValueError('Expected one native bulb draw')
    if lights.get('fixed'):
        at = lights['offset']
        if slots != {'lit':bulb[0]} or data[at:at+5]!=commands([bulb]):
            raise ValueError('Fixed projector must follow native brightness')
        return
    for mode in range(4):
        at = lights['offset']
        expected = [slots['day']] if not mode else [slots[k] for k in ('night','lit') if k in slots]
        if selected(data[at:at+25],{signal:mode})!=expected:
            raise ValueError('Overlapping day/night draws')
        if 'brake' in stats:
            s = stats['brake']
            at = s['offset']
            for braking in (0,1):
                expected = [s['braking']] if braking else [s['released']]
                if not braking and not mode and 'night_marker' in lights:
                    expected = []
                if selected(data[at:at+25],{signal:mode,s['variable']:braking})!=expected:
                    raise ValueError('Incorrect marker/brake combination')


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
