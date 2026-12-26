# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Transfer GT5 contact shadows via their own plane UVs to the GT7 mirrored mask."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.txs3_ps3 import decode_txs3_entry, parse_txs3_entries
from modkit.targets.gt7.source_surfaces import fixed_sheet


def stock_hq(root):
    root = Path(root)
    inv = json.loads((root/'source_inventory.json').read_text('utf8'))
    key = 'car/hq/'+inv['model_code']
    raw = (root/'source'/key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != inv['files'][key]['sha256']:
        raise ValueError('Stale GT5 shadow input')
    m = Mdl3ModelSet(raw,textured=True)
    m.source_uv = True
    return m


def raster(points, uv, indices, opacity):
    # Evaluate the original triangles, including folded half-width source UVs.
    y,x = np.mgrid[0:512,0:256]
    xy = np.column_stack(((x.ravel()+.5)/256, (y.ravel()+.5)/512))
    local = (points-points.min(0))/np.ptp(points,axis=0)
    local[:,1] = 1-local[:,1]
    grid = np.full((len(xy),2),np.nan)
    for tri in indices.reshape(-1,3):
        basis = np.column_stack((local[tri],np.ones(3)))
        if abs(np.linalg.det(basis)) < 1e-10:
            continue
        w = np.column_stack((xy,np.ones(len(xy)))) @ np.linalg.inv(basis)
        valid = w.min(1) >= -1e-6
        grid[valid] = w[valid] @ uv[tri]
    if not np.isfinite(grid).all():
        raise ValueError('Incomplete source shadow plane')
    h,w = opacity.shape
    ix,iy = (np.clip(grid,0,1)*(w-1,h-1)).round().astype(int).T
    mask = opacity[iy,ix].reshape(y.shape)
    # GT7 stores linear transmittance and mirrors the centre column.
    gray = 255-np.maximum(mask[:,:128],mask[:,:127:-1])
    return Image.fromarray(gray).resize((128,256), Image.Resampling.BOX).convert('RGBA')


def source_plane(root, plane):
    m = stock_hq(root)
    slots = [i for i,n in m.mesh_names.items() if n.startswith('|GTBE_SHADOW_PLANE|')]
    if len(slots)!=1:
        return None
    mesh = m.decode_mesh(slots[0])
    shader = m._parse_materials_summary(all_shapes=True)[mesh.mat_idx]['shader_ref']
    tid = shader.get('diffuse_texture')
    if tid is None:
        return None
    source = np.asarray(decode_txs3_entry(m.data,parse_txs3_entries(m.data,m.p_txs3)[tid]))
    active = np.flatnonzero(np.ptp(source,axis=(0,1)))
    if len(active)==1:
        channel = int(active[0])
    elif np.array_equal(active,[0,1,2]) and np.ptp(source[:,:,:3],axis=2).max() <= 8:
        # BC1 RGB565 quantisation can shift either 5-bit channel by a code.
        channel = 1
    else:
        return None
    uv = mesh.uvs*2 if fixed_sheet(mesh.uvs) else mesh.uvs
    xz = mesh.positions[:,[0,2]]
    lo,hi = xz.min(0),xz.max(0)
    # Retain the engine's vertical offset and original winding.
    plane[:,0] = np.where(plane[:,0] > 0, hi[0], lo[0])
    plane[:,2] = np.where(plane[:,2] > 0, hi[1], lo[1])
    image = raster(xz,uv,mesh.indices,source[:,:,channel])
    return image,dict(mesh=slots[0],texture=tid,channel='RGBA'[channel],
                      corners=[lo.tolist(),hi.tolist()],triangles=mesh.indices.size//3)
