# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Pair an STRB needle sheet with co-planar GT5 instrument artwork."""
import numpy as np
from PIL import Image

from modkit.frontends.gt5.txs3_ps3 import decode_txs3_entry


def chart_offsets(points, uv, faces, coords, size):
    """Recognise independently packed rectangular gauge cells by local UV agreement."""
    if len(points)%4 or len(points)<8:
        return None
    cells = []
    for quad, dst in zip(points.reshape(-1,4,3),uv.reshape(-1,4,2)):
        edges = quad[1:3]-quad[0]
        normal = np.cross(*edges)
        area = np.linalg.norm(normal)
        if area < 1e-10:
            return None
        delta = faces-quad.mean(0)
        xy = delta @ np.linalg.pinv(edges) @ (dst[1:3]-dst[0]) + dst.mean(0)
        inside = (np.abs(xy-dst.mean(0)) <= np.ptp(dst,axis=0)*.5).all(1)
        near = np.abs(delta @ normal) < area*.01
        offsets = (coords-xy)[inside & near]*size
        if len(offsets)<4:
            return None
        offset = np.median(offsets,axis=0)
        # Projected faces have a bevel and can include a handful of unrelated vertices.
        agree = np.max(np.abs(offsets-offset),axis=1) <= 2
        if agree.mean() < .8:
            return None
        lo,hi = np.rint([dst.min(0)*size,dst.max(0)*size]).astype(int)
        if np.any(hi<=lo) or np.any(lo<0) or np.any(hi>size):
            return None
        # Origins are snapped to the cell grid, only within texel tolerance.
        step = hi-lo
        # Allow the outermost row of a power-of-two sheet to leave a texel
        # for bilinear filtering without changing the stride of packed cells.
        stride = 2**np.rint(np.log2(step)).astype(int)
        step = np.where(abs(stride-step) <= 1,stride,step)
        shift = np.rint(offset/step).astype(int)*step
        if np.max(abs(shift-offset))>2 or np.any(lo+shift<0) or np.any(hi+shift>size):
            return None
        cells.append(dict(dst=[*lo.tolist(), *hi.tolist()], shift=shift.tolist(), samples=int(agree.sum())))
    return cells


def recover(src, materials, entries, screens, surfaces, bindings):
    if len(screens)!=1:
        return None
    points,_,uv,_ = next(iter(screens.values()))
    candidates = []
    for i,(pos,_,coords,_) in surfaces.items():
        item = bindings[i]
        tid = item['texture']
        if tid is None or 'emissionColor' not in item['parameters']:
            continue
        slot = src.decode_mesh(i).mat_idx
        samplers = materials[slot]['shader_ref']['samplers']
        if 'emissionMapSampler' not in samplers or 'diffuseMapSampler' not in samplers:
            continue
        entry = entries[tid]
        size = np.array([entry.width,entry.height])
        cells = chart_offsets(points,uv,pos,coords,size)
        if cells:
            candidates.append((i,tid,cells))
    if len(candidates)!=1:
        return None
    i,tid,cells = candidates[0]
    source = decode_txs3_entry(src.data,entries[tid]).convert('RGB')
    atlas = Image.new('RGBA',source.size,(0,0,0,255))
    occupied = np.zeros(source.size[::-1],bool)
    for cell in cells:
        x,y,r,b = cell['dst']
        dx,dy = cell['shift']
        if occupied[y:b,x:r].any():
            return None
        occupied[y:b,x:r] = True
        atlas.paste(source.crop((x+dx,y+dy,r+dx,b+dy)),(x,y))
    return atlas,dict(mesh=i,texture=tid,cells=cells,slot=46)
