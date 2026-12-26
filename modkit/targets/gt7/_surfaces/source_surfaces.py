# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT5 material inputs used by both menu LODs and driving interiors."""
import struct

import numpy as np
from PIL import Image

from modkit.targets.gt7 import surface_routes


def parameter_colors(model, shader):
    """Read named float4s through the P0 parameter index, never the mesh index."""
    raw = model.data
    count, = struct.unpack_from('>H', raw, model.p_mats_hdr+2)
    base, = struct.unpack_from('>I', raw, model.p_mats_hdr+12)
    slot = shader['slot_word'] >> 16
    if slot >= count:
        return {}
    n, values, names = struct.unpack_from('>HII', raw, base+40*slot+10)
    if not values or not names or n > 64 or max(values+16*n, names+8*n) > len(raw):
        return {}
    result = {}
    for j in range(n):
        p, index = struct.unpack_from('>II', raw, names+8*j)
        if p and index < n:
            name = raw[p:p+80].split(bytes(1),1)[0].decode('ascii', 'replace')
            result[name] = struct.unpack_from('>3f', raw, values+16*index)
    return result


def constant_color(model, shader):
    """Recognised RGB MAD forms with a literal multiplicand and register addend."""
    if set(shader['samplers']) - {'dirtLayerMapSampler', 'normalMapSampler', 'ambientOcclusionMapSampler',
                                  'reflectColorShiftMapSampler', 'specularMapSampler'}:
        return None
    raw = model.data
    def word(at):
        return struct.unpack_from('>I', raw, at)[0] if 0 < at <= len(raw)-4 else 0
    slot = shader['slot_word'] >> 16
    if slot >= (word(model.p_mats_hdr) & 65535):
        return None
    passes = word(word(model.p_mats_hdr+12)+slot*40+36)
    fp = word(passes+16) if passes else 0
    entry = word(fp+28)-24 if fp else 0
    if entry <= 0 or word(entry) != word(fp):
        return None
    start, length = word(entry+4), word(entry+8)
    if not start or not length or length % 16 or start+length > len(raw):
        return None
    colors = []
    for at in range(start, start+length-16, 16):
        op = raw[at:at+16]
        if not (op[0] == 14 and op[1] & 0xf1 == 128 and op[2:5] == b'\x04\x40\xc9'
                and op[6:8] == b'\x1c\x9d' and op[12] == 201 and op[14:] == b'\0\1'):
            continue
        swizzle = {0x00020000: (0,0,0), 0xaa020000: (1,1,1), 0x54020001: (2,2,2),
                   0xc8020001: (0,1,2)}.get(word(at+8))
        if swizzle is None:
            continue
        v = np.frombuffer(raw, '>u2', 8, at+16).reshape(4,2)[:,::-1].copy().view('>f4').ravel()
        if v[3] == 0 and np.isfinite(v).all() and v.min() >= 0:
            if v.max() > 1:
                return None
            rgb = v[list(swizzle)]
            srgb = np.where(rgb <= .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)
            colors.append(np.rint(srgb*255).astype(int).tolist())
    # A second MAD with a zero multiplier contributes nothing. Never pick
    # between competing nonzero literals or interpret HDR gains as albedo.
    nonzero = {tuple(c) for c in colors if any(c)}
    if len(nonzero) == 1:
        return list(nonzero.pop())
    return [0,0,0] if colors and not nonzero else None


def base_channel(model, shader):
    sid = shader['samplers'].get('diffuseMapSampler')
    if sid is None:
        return None
    name = surface_routes.texture_name(model, sid)
    # RGBA8 palette data and BC3 normal+colour surfaces are different layouts.
    if b'colors_' in name and b'888' in name:
        return 'GRA'
    if (sid == shader['samplers'].get('normalMapSampler') and b'dxt5' in name):
        return 'R'
    return surface_routes.weave(model, shader)


def diffuse(image, channel):
    if channel == 'GRA':
        if image.getchannel('B').getextrema() != (0,0):
            raise ValueError('Unsupported GT5 palette layout')
        return Image.merge('RGB', tuple(image.getchannel(c) for c in channel))
    return surface_routes.base_image(image, channel)


def normal_texture(model, shader, entries):
    sid = shader['samplers'].get('normalMapSampler')
    if sid is None:
        return None
    count, = struct.unpack_from('>H',model.data,model.p_mats_hdr+6)
    table, = struct.unpack_from('>I',model.data,model.p_mats_hdr+20)
    if not table or not 0 <= sid < count:
        raise ValueError('Invalid normal sampler')
    tid, = struct.unpack_from('>H',model.data,table+68*sid+58)
    return tid if tid < len(entries) and entries[tid].height > 4 else None


def normal_xy(image):
    # Blue-up normals and DXT5nm are distinct even among BC3 surfaces.
    pixels = np.asarray(image.convert('RGBA'))
    means = pixels.mean(axis=(0,1))
    if means[2] > 200 and abs(means[0]-128) < 48 and abs(means[1]-128) < 48:
        channels = 'RG'
    elif abs(means[1]-128) < 48 and abs(means[3]-128) < 32 and np.ptp(pixels[:,:,3]):
        channels = 'AG'
    else:
        return None
    # Keep the neutral GT7 response for the unknown gloss channel.
    x,y = (image.getchannel(k) for k in channels)
    return Image.merge('RGBA',(x,y,Image.new('L',x.size),Image.new('L',x.size,255))),channels


def fixed_sheet(uv):
    # Quantized half sheets can include a small bleed on either edge. The
    # lower bound is tight; the upper edge tolerates up to 1/64 (0.510986 in
    # the source window-frame meshes) while staying far below full sheets.
    lo, hi = uv.min(0), uv.max(0)
    return (np.all(lo >= -1/128) and np.all(lo <= 1/128)
            and np.all(hi >= .5 - 1/128) and np.all(hi <= .5 + 1/64)
            and np.all(uv*32768 == np.rint(uv*32768)))


def repeat_counts(uv, indices):
    """Return the smallest integer sheet fitting each primitive independently."""
    if uv.min() >= -.0625 and uv.max() <= 1.0625:
        return None
    triangles = uv[indices.reshape(-1,3)].astype(np.float64)
    span = triangles.max(1) - np.floor(triangles.min(1))
    return tuple(np.maximum(1, np.ceil(span.max(0))).astype(int).tolist())


def rebase(geometry, counts):
    """Translate an entire triangle by one lattice vector. Split shared vertices only at chart changes."""
    pos, normal, uv, indices = geometry
    tri = indices.reshape(-1,3)
    origin = np.floor(uv[tri].min(1)).astype(np.int32)
    keys = np.column_stack((tri.ravel(), np.repeat(origin, 3, axis=0)))
    records, remap = np.unique(keys, axis=0, return_inverse=True)
    v = records[:,0]
    local = (uv[v]-records[:,1:])/np.asarray(counts)
    if local.min() < 0 or local.max() > 1:
        raise ValueError('Invalid periodic chart')
    return pos[v], normal[v], local.astype('f4'), remap.ravel().astype('u4')


def periodic_image(im, counts, size):
    # Resample one period before tiling, so large footprints integrate the
    # source texels without ever allocating a hundreds-of-tiles source canvas.
    pixels = np.asarray(im)
    for axis,n in enumerate(counts):
        length = size[axis]
        step = max(1, length // n)
        target = list(pixels.shape[1::-1])
        target[axis] = step
        period = Image.fromarray(pixels).resize(target, Image.Resampling.BOX)
        pixels = np.concatenate([np.asarray(period)]*min(n,length), axis=1-axis)
    return Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS)


class InteriorAtlas:
    """Keep meter and cockpit artwork at source resolution when it fits."""
    def __init__(self, side=1024):
        self.side = side
        self.images = {}
        self.periods = {}

    def add(self, key, image, geometry):
        self.images.setdefault(key,image)
        counts = repeat_counts(geometry[2], geometry[3])
        if counts:
            old = self.periods.get(key,(1,1))
            self.periods[key] = tuple(map(max,zip(old,counts)))

    def finish(self):
        for divisor in (1,2,4,8):
            atlas = Image.new('RGBA',(self.side,self.side))
            x = y = row = 0
            self.rects = {}
            for key,im in sorted(self.images.items(),key=lambda item: (-item[1].height,-item[1].width)):
                w,h = (max(8, n//divisor) for n in im.size)
                if x+w+8 > atlas.width:
                    x,y,row = 0,y+row,0
                if y+h+8 > atlas.height or w+8 > atlas.width:
                    break
                if key in self.periods:
                    tile = periodic_image(im,self.periods[key],(w,h))
                    mode = 'wrap'
                else:
                    tile = im.resize((w,h),Image.Resampling.LANCZOS)
                    mode = 'edge'
                padded = np.pad(np.asarray(tile),((4,4),(4,4),(0,0)),mode=mode)
                atlas.paste(Image.fromarray(padded),(x,y))
                self.rects[key] = (x+4,y+4,w,h)
                x += w+8
                row = max(row,h+8)
            else:
                return atlas
        raise ValueError('Cockpit texture set exceeds atlas')

    def map(self, key, geometry):
        if key in self.periods:
            geometry = rebase(geometry,self.periods[key])
        pos, nrm, uv, idx = geometry
        x,y,w,h = self.rects[key]
        uv = ((np.clip(uv,0,1)*(w,h)+(x,y))/self.side).astype('f4')
        return pos,nrm,uv,idx
