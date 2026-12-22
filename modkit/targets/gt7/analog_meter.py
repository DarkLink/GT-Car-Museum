# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Project GT5 two-dial local needle transforms onto their original meter surface."""
import hashlib
import struct

import numpy as np
from PIL import Image, ImageDraw

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.txs3_ps3 import parse_txs3_entries, decode_txs3_entry
from modkit.targets.gt7.meter import convert


def _motions(raw):
    # Recognize two input * gain + origin controls, with independent outputs.
    names, _, size, program = struct.unpack_from('>4I', raw, 0x58)
    if size < 37 or raw[program+36:program+37] != b'\x23':
        return {}
    signals = {}
    for i in range(struct.unpack_from('>H',raw,0x1e)[0]):
        ptr, count, register = struct.unpack_from('>IHH',raw,names+8*i)
        if count == 1:
            signals[register] = raw[ptr:ptr+40].split(bytes(1))[0]
    result = {}
    for pos in (program,program+18):
        op = raw[pos:pos+18]
        if (op[:1] != b'\x12' or op[2:4] != b'\x80\x11' or op[8:10] != b'\x82\x11'
                or op[14:16] != b'\x84\x14'):
            return {}
        name = signals.get(op[1])
        if name not in (b'engineRPM',b'speed'):
            return {}
        gain, = struct.unpack_from('<f',op,4)
        origin, = struct.unpack_from('<f',op,10)
        if not -10 < gain < 0 or not np.isfinite(origin):
            return {}
        result[int.from_bytes(op[16:],'little')] = (name,gain,origin)
    return result


def _timeline(size, images, tracks):
    # Build the logical 32-bit layout used by the shared STRB timeline writer.
    buf = bytearray(208)
    def put(fmt,*values):
        buf.extend(struct.pack('<'+fmt,*values))
    def section(i,n):
        struct.pack_into('<II',buf,48+8*i,len(buf),n)
    def reserve(n):
        base = len(buf)
        buf.extend(bytes(n))
        return base
    struct.pack_into('<4s12x2fIfI',buf,0,b'STRB',*size,0xffffff,12.,65537)
    section(0,3)
    movies = reserve(3*36)
    for movie in range(3):
        count = 1 if movie == 0 else tracks[movie-1]['frames']
        layers = 3 if not movie else 1
        start = reserve(40*layers)
        for j in range(layers):
            name = tracks[j-1]['input'].encode('ascii')+bytes(1) if j else b''
            keys = len(buf)
            for frame in range(count):
                if not movie:
                    x,y = tracks[j-1]['pivot'] if j else (0.,0.)
                    radians = 0.
                else:
                    x,y = 0.,0.
                    radians = np.deg2rad(tracks[movie-1]['step']*frame)
                put('6f3I',radians,0.,1.,1.,x,y,0x80808080,0,0)
            struct.pack_into('<10I',buf,start+j*40,2 if j else 0,count+((movie or j)<<16),
                             (1,2,4)[j],0,keys,0,keys,count,len(buf),len(name))
            buf.extend(name)
            buf.extend(bytes(-len(buf)%4))
        frame_table = reserve(count*8)
        struct.pack_into('<9I',buf,movies+36*movie,start,layers,frame_table,0,frame_table,0,frame_table,count,count)
        for frame in range(count):
            struct.pack_into('<II',buf,frame_table+8*frame,len(buf),layers)
            put(f'{layers}H',*range(layers))
            buf.extend(bytes(-len(buf)%4))
    section(1,3)
    shapes = reserve(72)
    matrices = []
    for i,image in enumerate(images):
        w,h = image.size
        left,top = (-w/2,-h/2) if i else (0.,0.)
        right,bottom = left+w,top+h
        ptr = len(buf)
        struct.pack_into('<4fII',buf,shapes+i*24,left,top,right,bottom,ptr,1)
        put('6IffII',ptr+8,1,i,ptr+20,1,0x1ffff,right,bottom,ptr+40,4)
        for x,y in ((left,bottom),(left,top),(right,top),(right,bottom)):
            put('I4f',0,(right+x)/2,(bottom+y)/2,x,y)
            right,bottom = x,y
        matrix = np.eye(4,dtype='<f4')
        matrix[0,0],matrix[1,1] = 1/w,1/h
        matrix[3,:2] = (-left/w,-top/h)
        matrices.append(matrix)
    for i in range(2,16):
        section(i,3 if i in (7,13) else 0)
        if i == 7:
            for j in range(3):
                put('HHI',4,j,j)
        if i == 13:
            for matrix in matrices:
                buf.extend(matrix.tobytes())
    section(16,3)
    for image in images:
        put('IIHHI',0,0,*image.size,0)
    section(17,0)
    struct.pack_into('<I',buf,8,len(buf))
    return convert(bytes(buf), rendered=images)


def synthesize(root, inv):
    path = 'car/interior/'+inv['model_code']
    raw = (root/'source'/path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != inv['files'][path]['sha256']:
        raise ValueError('Stale analog instrument source')
    motions = _motions(raw)
    if len(motions) != 2:
        return None, None
    model = Mdl3ModelSet(raw,textured=True)
    model.source_uv = True
    materials = model._parse_materials_summary(all_shapes=True)
    textures = parse_txs3_entries(raw,model.p_txs3)
    def image(mesh):
        tid = materials[mesh.mat_idx]['shader_ref']['diffuse_texture']
        return decode_txs3_entry(raw,textures[tid])
    faces = []
    for i,name in model.mesh_names.items():
        if '|METER|' not in name.upper() or 'GTAOROTATE' in name.upper():
            continue
        mesh = model.decode_mesh(i)
        if mesh and 'emissionMapSampler' in materials[mesh.mat_idx]['shader_ref']['samplers']:
            faces.append(i)
    if len(faces)!=1:
        return None,None
    face = model.decode_mesh(faces[0])
    points = face.positions[:,:2]
    uv = face.uvs / face.uvs.max(0)
    fit = np.linalg.lstsq(np.c_[points,np.ones(len(points))],uv,rcond=None)[0]
    if np.max(np.abs(np.c_[points,np.ones(len(points))]@fit-uv)) > .01:
        return None,None
    masks = []
    for i,name in model.mesh_names.items():
        if '|METER|' not in name.upper() or i == faces[0]:
            continue
        mesh = model.decode_mesh(i)
        if (mesh and 'alphaMapSampler' in materials[mesh.mat_idx]['shader_ref']['samplers']
                and mesh.positions.shape == face.positions.shape
                and np.allclose(mesh.positions[:,:2],points,atol=.001)):
            masks.append(i)
    base_img = image(face).convert('RGBA')
    for mask_idx in masks:
        mask_img = image(model.decode_mesh(mask_idx)).convert('RGBA')
        if mask_img.size != base_img.size:
            mask_img = mask_img.resize(base_img.size, Image.Resampling.BILINEAR)
        base_img = Image.alpha_composite(base_img, mask_img)
    texture = base_img.convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    h = texture.height
    w = round(h * fit[1,1]/fit[0,0])
    if not 0 < h <= w <= 2048:
        return None,None
    images = [texture.resize((w,h),Image.Resampling.LANCZOS).convert('RGBA')]
    tracks = []
    start = struct.unpack_from('>I',raw,0x30)[0]
    vm, length = struct.unpack_from('>II',raw,start+24)
    stream = raw[vm:vm+length]
    for index,(signal,gain,origin) in motions.items():
        tag = b'\x2c\x0e\x33'+index.to_bytes(2,'big')+b'\x3e\xff\xff\x3b'
        off = stream.find(tag)
        if off < 66 or stream[off-66:off-64]!=b'\x0e\x11' or stream[off+11]!=59:
            return None,None
        transform = np.frombuffer(stream[off-64:off],'>f4').reshape(4,4)
        indices = [stream[off+9],stream[off+12]]
        if any('GTAOROTATE' not in model.mesh_names[j].upper() for j in indices):
            return None,None
        center = transform[3,:2]
        u,v = np.r_[center,1.]@fit
        if not (0<u<1 and 0<v<1 and origin == 360.):
            return None,None
        layers = []
        for j in indices:
            part = model.decode_mesh(j)
            projected = part.positions@transform[:3,:2]@fit[:2]*[w,-h]
            shader = materials[part.mat_idx]['shader_ref']
            if 'diffuse_texture' in shader:
                im = image(part)
                color = im.getpixel(tuple(np.floor(part.uvs[0]*im.size).astype(int)))
            else:
                sid = shader['samplers']['reflectColorShiftMapSampler']
                base, = struct.unpack_from('>I',raw,model.p_mats_hdr+20)
                tid, = struct.unpack_from('>H',raw,base+68*sid+58)
                red,green,_,blue = decode_txs3_entry(raw,textures[tid]).getpixel((32,0))
                color = (green,red,blue,255)
            layers.append((projected,part.indices.reshape(-1,3),color))
        radius = int(np.ceil(max(np.linalg.norm(p,axis=1).max() for p,_,_ in layers)))+1
        sprite = Image.new('RGBA',(radius*8,radius*8))
        draw = ImageDraw.Draw(sprite)
        for points,triangles,color in layers:
            for triangle in triangles:
                draw.polygon([tuple(x) for x in (points[triangle]+radius)*4],fill=color)
        images.append(sprite.resize((radius*2,radius*2),Image.Resampling.LANCZOS))
        rpm = signal == b'engineRPM'
        tracks.append(dict(input='RPM' if rpm else 'MPH', pivot=[u*w,(1-v)*h],
                           step=-gain*(100 if rpm else .44704), frames=101 if rpm else 221,
                           source_gain=gain, meshes=indices))
    data,stats = _timeline((w,h),images,tracks)
    stats.update(source=digest,sha256=hashlib.sha256(data).hexdigest(),face=faces[0],tracks=tracks,mask_meshes=masks)
    return data,stats
