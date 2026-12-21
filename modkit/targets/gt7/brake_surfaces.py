# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Carry GT5 disc geometry in wheel-local space, including the rotating LOD."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.txs3_ps3 import decode_txs3_entry, parse_txs3_entries
from modkit.targets.gt7 import source_surfaces as surfaces


CORNERS = ('FL','FR','RL','RR')


def wheel_origins(root, axles, chassis):
    """The SS_AUTOTIRE cylinders record body-local tyre extents and ride height."""
    from modkit.targets.gt7.ground_mask import stock_hq
    m = stock_hq(root)
    keys = [k for k,name in m.mesh_names.items() if '|GT_SS_AUTOTIRE|' in name.upper()]
    result = {}
    if len(keys) == 1:
        v = m.decode_mesh(keys[0]).positions
        for corner,tag in enumerate(CORNERS):
            axle,side = divmod(corner,2)
            parts = v[((v[:,0]>0)==side)&((v[:,2]>0)==axle)]
            if len(parts)<4:
                break
            lo,hi = parts.min(0),parts.max(0)
            if not (0 < hi[0]-lo[0] < 1 and .4 <= hi[1]-lo[1] <= 1.0):
                break
            center = (hi+lo)*.5
            center[0] = hi[0] if side else lo[0]
            result[tag] = center
    if len(result) == 4:
        return result
    return {t:fixed_origin('|GTM_SUSPENSION_'+t+'|',axles,*chassis) for t in CORNERS}


def fixed_origin(name, axles, front_z, rear_z, half_front, half_rear):
    # GT5 FL is negative world X. Its local inward axis is +X. Calipers
    # already carry the opposite sign on the right, unlike the instanced discs.
    tag, = [t[-2:] for t in name.split('|') if t.startswith('GTM_SUSPENSION_')]
    axle, side = divmod(CORNERS.index(tag), 2)
    _, _, width, diameter = axles[axle]
    x = (half_front,half_rear)[axle] + width/2000.
    return np.array([x if side else -x, diameter/2000., (front_z,rear_z)[axle]],'f4')


def _alpha_card(geometry, mask):
    """Tessellate a two-triangle cutout from its GT5 opacity samples."""
    pos,nrm,uv,idx = geometry
    if len(pos) != 4 or len(idx) != 6 or not np.array_equal(np.unique(uv,axis=0),[[0,0],[0,1],[1,0],[1,1]]):
        raise ValueError('Unexpected brake card')
    h,w = mask.shape
    y,x = np.mgrid[:h+1,:w+1]
    grid = np.column_stack((x.ravel()/w,y.ravel()/h))
    def interpolate(values):
        fit = np.linalg.lstsq(np.c_[uv,np.ones(len(uv))],values,rcond=None)[0]
        return (np.c_[grid,np.ones(len(grid))] @ fit).astype('f4')
    world = interpolate(pos)
    y,x = np.nonzero(mask > 0)
    v = y*(w+1)+x
    tri = (v[:,None]+np.array([0,1,w+2,0,w+2,w+1])).reshape(-1,3)
    if not len(tri):
        raise ValueError('Empty brake card')
    a,b,c = world[tri[0]]
    if np.dot(np.cross(b-a,c-a),nrm.mean(0)) < 0:
        tri = tri[:,::-1]
    use,local = np.unique(tri.ravel(),return_inverse=True)
    return world[use],interpolate(nrm)[use],grid[use].astype('f4'),local.ravel().astype('u4')


def disks(root, level, atlas, stats):
    from modkit.targets.gt7.mdl4_compiler import _merge_bucket_geometry
    root = Path(root)
    inv = json.loads((root/'source_inventory.json').read_text('utf8'))
    key = 'car/'+level+'/'+inv['model_code']
    raw = (root/'source'/key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != inv['files'][key]['sha256']:
        raise ValueError('Stale GT5 disc input')
    src = Mdl3ModelSet(raw,textured=True)
    src.source_uv = True
    mats = src._parse_materials_summary(all_shapes=True)
    textures = parse_txs3_entries(raw,src.p_txs3)
    groups = {t:{} for t in CORNERS}
    tiles = {}
    for k,name in sorted(src.mesh_names.items()):
        if not src.is_primary_mesh(k) or '|GTM_DISK_' not in name or '|OPTION_' in name:
            continue
        tag, = [t[-2:] for t in name.split('|') if t.startswith('GTM_DISK_')]
        d = src.decode_mesh(k)
        if d is None:
            raise ValueError('Missing GT5 disc mesh')
        shader = mats[d.mat_idx]['shader_ref']
        tid = shader.get('diffuse_texture')
        geom = d.positions,d.normals,d.uvs,d.indices.ravel()
        if tid is None:
            color = surfaces.constant_color(src,shader)
            # Untextured carriers get the neutral average of the axle's source
            # disc map if there is no recognized inline colour.
            tile = ('constant',tuple(color or ()))
            uv = np.full_like(d.uvs,.5)
        else:
            uv = d.uvs
            if surfaces.fixed_sheet(uv):
                uv = uv*2
            image = decode_txs3_entry(raw,textures[tid])
            if len(d.positions)==4 and 'alphaMapSampler' in shader['samplers']:
                mask = np.asarray(image.getchannel('A'))
                if mask.min()==0 and mask.max()>0:
                    geom = _alpha_card(geom, mask)
                    uv = geom[2]
                    image = image.getchannel('A').convert('RGB')
            counts = surfaces.repeat_counts(uv,geom[3])
            tile = ('texture',tid,counts)
            if counts:
                geom = surfaces.rebase((*geom[:2],uv,geom[3]),counts)
                uv = geom[2]
            if tile not in tiles:
                im = image.convert('RGB')
                if counts:
                    im = surfaces.periodic_image(im,counts,im.size)
                tiles[tile] = im
        groups[tag][k] = (geom[0],geom[1],uv,geom[3],tile)
    if not any(groups.values()):
        return {}
    if not all(groups.values()) or not tiles:
        raise ValueError('Incomplete disc set')
    # Wheel maps end at X=640. Reserve the remaining strip for brake hardware.
    rects = {}
    for n,(tile,im) in enumerate(tiles.items()):
        size = min(im.width,im.height,256 if len(tiles)==1 else 128)
        x,y = (672,24) if n==0 else (672+(n%2)*160,24+(n//2)*160)
        if x+size+8 > atlas.width or y+size+8 > atlas.height:
            raise ValueError('Disc atlas overflow')
        pad = np.pad(np.asarray(im.resize((size,size),Image.Resampling.LANCZOS)),((8,8),(8,8),(0,0)),mode='edge')
        atlas.paste(Image.fromarray(pad),(x-8,y-8))
        rects[tile] = x,y,size
    colors = {}
    result = {}
    for tag,items in groups.items():
        pieces = {}
        for k,(pos,nrm,uv,idx,tile) in items.items():
            if tile[0]=='constant':
                rgb = tile[1] or tiles[next(t for *_,t in items.values() if t in tiles)].resize((1,1),Image.Resampling.BOX).getpixel((0,0))
                x = colors.setdefault(rgb,672+32*len(colors))
                if x+32 > atlas.width:
                    raise ValueError('Too many disc colours')
                atlas.paste(rgb,(x,480,x+32,512))
                uv = np.full_like(uv,(x+16,496))
            else:
                x,y,size = rects[tile]
                uv = np.clip(uv,0,1)*size+(x,y)
            pieces[k] = pos,nrm,(uv/atlas.size).astype('f4'),idx
        result[tag] = _merge_bucket_geometry(pieces)
        stats.setdefault('discs',{})[tag] = dict(source=list(items),triangles=len(result[tag][-1])//3,
                                                 vertices=len(result[tag][0]),draws=[])
    return result
