# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Convert the verified GT5 STRB timeline subset to GT7 STRB v2."""
import hashlib
import json
import struct

import numpy as np

from modkit.frontends.gt5.txs3_ps3 import morton_unswizzle_2d, parse_txs3_entries


def _sprites(raw, entries, rendered=None):
    from modkit.formats.gt7 import bc7 as logo

    count = len(entries)
    names = 112 + count * 120
    base = (names + 256) & ~255
    tx = bytearray(base)
    struct.pack_into('<4s20xIHHQQQ', tx, 0, b'3SXT', 2, count, count, 112, 112+72*count, base)
    for i, (offset, size, w, h, reserved) in enumerate(entries):
        if rendered is not None:
            rgba = np.asarray(rendered[i])
            if rgba.shape != (h,w,4):
                raise ValueError('Invalid rendered instrument layer')
        else:
            image, = parse_txs3_entries(raw, offset)
            if (reserved or (w,h) != (image.width,image.height) or image.fmt not in (0x85,0x9e,0xa5,0xbe)
                    or image.data_size != 4*w*h or image.mip_count != 1
                    or offset+size > len(raw)):
                raise ValueError('Unsupported STRB sprite')
            pixels = raw[image.data_off:image.data_off+4*w*h]
            if not image.is_linear:
                pixels = morton_unswizzle_2d(pixels,w,h,4)
            rgba = np.frombuffer(pixels,'u1').reshape(h,w,4)[:,:,[1,2,3,0]]
        linear = logo.encode_bc7_mode6_linear(np.pad(rgba, ((0,-h%4),(0,-w%4),(0,0)), mode='edge'))
        tiled = logo.swizzle_1d_thin_elements(linear,(w+3)//4,(h+3)//4,16)
        pitch = (w+31)&~31
        struct.pack_into('<16IQ',tx,112+72*i,0,0x02900000,0x70000000|((h-1)<<14)|(w-1),
                         0x94d00fac,(pitch-1)<<13,0,0,len(tiled),0x124,0xfff000,0x2500000,
                         0,0,i<<16,0,0,names)
        struct.pack_into('<QIIHHI',tx,112+72*count+48*i,len(tx),len(tiled),0x01010700,w,h,1)
        tx.extend(tiled)
    struct.pack_into('<I',tx,4,len(tx))
    return tx, base


def convert(raw, *, rendered=None):
    def read(fmt, offset):
        return struct.unpack_from('<'+fmt,raw,offset)

    if read('4sII',0) != (b'STRB',0,len(raw)):
        raise ValueError('Not a GT5 STRB v0 meter')
    sections = [read('II',48+8*i) for i in range(18)]
    if any(n for i,(_,n) in enumerate(sections) if i not in (0,1,7,13,16)):
        raise ValueError('Unmapped STRB section')
    out = bytearray(400)
    out[32:48] = raw[16:32]
    struct.pack_into('<4sI',out,0,b'STRB',2)
    struct.pack_into('<I',out,48,1)
    channels = []
    def pad(n=8):
        out.extend(bytes(-len(out)%n))

    def reserve(size):
        start = len(out)
        out.extend(bytes(size))
        return start

    def section(i, n):
        struct.pack_into('<QQ',out,64+16*i,len(out),n)

    films, total = sections[0]
    section(0,total)
    table = reserve(72*total)
    for i in range(total):
        layers,n,start,skip,mid,extra,frames,count,duration = read('9I',films+36*i)
        if skip or duration != count or start != mid:
            raise ValueError('Unexpected STRB frame layout')
        if extra:
            if not (mid < frames <= len(raw) and mid + 12 * extra <= frames):
                raise ValueError('Unexpected STRB frame layout')
            for k in range(extra):
                frame_idx, name_ptr, name_len = read('III', mid + 12 * k)
                if not (frame_idx < count and mid + 12 * extra <= name_ptr and name_len >= 1
                        and name_ptr + name_len <= frames):
                    raise ValueError('Unexpected STRB frame label record')
                label = raw[name_ptr:name_ptr + name_len]
                if not label.endswith(bytes(1)) or not all(32 <= b < 127 for b in label[:-1]):
                    raise ValueError('Invalid STRB frame label string')
        elif mid != frames:
            raise ValueError('Unexpected STRB frame layout')
        layer_table = reserve(64*n)
        for j in range(n):
            rec = layers+40*j
            control,unused,keys,num,name,length = read('6I',rec+16)
            if unused or control != keys or name != keys+36*num:
                raise ValueError('Unsupported STRB key layout')
            new_keys = len(out)
            for k in range(num):
                key = keys+36*k
                if read('I',key+28)[0] != 0:
                    raise ValueError('Unmapped keyframe extension')
                out.extend(raw[key:key+36])
            # STRB v2 widens table pointers only. Pad after the entire key array.
            pad()
            dest = layer_table+64*j
            out[dest:dest+16] = raw[rec:rec+16]
            struct.pack_into('<6Q',out,dest+16,new_keys,0,new_keys,num,len(out),length)
            if length:
                label = raw[name:name+length]
                if not label.endswith(bytes(1)):
                    raise ValueError('Invalid STRB input name')
                channels.append(label[:-1].decode('ascii'))
                out.extend(label)
                pad()
        timeline = reserve(count*16)
        struct.pack_into('<8QIi',out,table+72*i,layer_table,n,timeline,0,timeline,0,
                         timeline,count,duration,-1)
        for j in range(count):
            src, number = read('II',frames+j*8)
            if any(x>=n for x in read(f'{number}H',src)):
                raise ValueError('Invalid frame layer')
            struct.pack_into('<QQ',out,timeline+16*j,len(out),number)
            out.extend(raw[src:src+number*2])
            pad()

    shapes, number = sections[1]
    section(1,number)
    table = reserve(32*number)
    for i in range(number):
        shape = shapes+24*i
        ptr, count = read('II',shape+16)
        if count < 1:
            raise ValueError('Empty STRB shape')
        here = len(out)
        struct.pack_into('<16sQQ',out,table+32*i,raw[shape:shape+16],here,count)
        entries_off = reserve(16*count)
        for q in range(count):
            qptr, qone = read('II',ptr+8*q)
            tid, p1, one2, mask, p2, four = read('4I8x2I',qptr)
            if (qone != 1 or p1 != qptr+12 or one2 != 1 or mask != 0x1ffff
                    or p2 != qptr+32 or four != 4):
                raise ValueError('Expected STRB quad layout')
            q_out = len(out)
            struct.pack_into('<QQ',out,entries_off+16*q,q_out,1)
            out.extend(struct.pack('<4Q8sQQ',tid,q_out+24,1,0x1ffff,raw[qptr+16:qptr+24],q_out+56,4))
            out.extend(raw[qptr+32:qptr+112])
    for i in range(2,16):
        src, count = sections[i]
        section(i,count)
        if count:
            stride = {7:8,13:64}[i]
            out.extend(raw[src:src+stride*count])
    textures, count = sections[16]
    section(16,count)
    entries = [read('IIHHI',textures+16*i) for i in range(count)]
    for i,(_,_,w,h,_) in enumerate(entries):
        out.extend(struct.pack('<HHI',w,h,i))
    section(17,0)
    section(18,0)
    pad(4096)
    tx, start = _sprites(raw,entries,rendered)
    struct.pack_into('<Q',out,24,len(out)+start)
    struct.pack_into('<Q',out,56,len(out))
    out.extend(tx)
    struct.pack_into('<Q',out,8,len(out))
    validate_tracks(out)
    return bytes(out),dict(inputs=channels, timelines=total, shapes=number, sprites=count)


def validate_tracks(data):
    movies, count = struct.unpack_from('<QQ', data, 64)
    for i in range(count):
        base, layers = struct.unpack_from('<QQ', data, movies+72*i)
        for j in range(layers):
            keys, n, name = struct.unpack_from('<3Q', data, base+64*j+32)
            end = keys+36*n
            if (keys % 8 or name != (end+7)//8*8 or name > len(data)
                    or any(data[end:name])):
                raise ValueError(f'Invalid STRB key layout in movie {i}, layer {j}')


def build(root):
    inv = json.loads((root/'source_inventory.json').read_text('utf8'))
    key = 'car/meter/'+inv['model_code']
    if key not in inv['files']:
        from modkit.targets.gt7.analog_meter import synthesize
        return synthesize(root, inv)
    raw = (root/'source'/key).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != inv['files'][key]['sha256']:
        raise ValueError('Stale GT5 meter')
    data, stats = convert(raw)
    stats.update(source=digest, sha256=hashlib.sha256(data).hexdigest())
    return data, stats
