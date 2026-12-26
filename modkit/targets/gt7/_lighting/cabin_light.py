# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Approximate native cockpit ambient transfer from the GT5 window apertures."""
import hashlib
import json
import struct
import numpy as np


def source_apertures(root):
    from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
    inv = json.loads((root/'source_inventory.json').read_text('utf8'))
    path = 'car/interior/'+inv['model_code']
    raw = (root/'source'/path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != inv['files'][path]['sha256']:
        raise ValueError('Stale cockpit windows')
    src = Mdl3ModelSet(raw,textured=True)
    src.source_uv = True
    windows = []
    for i,name in sorted(src.mesh_names.items()):
        if {'GTBE_INTERIOR','GT_INTERIOR_WINDOW','WET'} <= set(name.upper().split('|')):
            mesh = src.decode_mesh(i)
            windows.append((mesh.positions,None,None,mesh.indices))
    return apertures(windows) if windows else []


def apertures(windows):
    """Area and centroid quadrature per pane. Keep individual side windows separate."""
    result = []
    for points, _, _, indices in windows:
        a,b,c = points[indices.reshape(-1,3)].transpose(1,0,2)
        areas = np.cross(b-a,c-a)*.5
        weights = np.linalg.norm(areas,axis=1)
        if weights.sum() <= 1e-9:
            continue
        center = np.average((a+b+c)/3,axis=0,weights=weights)
        # Fold opposite winding on duplicated pane faces into a common hemisphere.
        sign = np.sign(areas @ areas[weights.argmax()])
        result.append((center, (areas*sign[:,None]).sum(0)))
    if not result:
        raise ValueError('No GT5 aperture for cockpit transfer')
    return result


def transfer(points, normals, panes):
    """Estimate direct and diffuse sky access with a projected solid-angle integral.

    R1 carries exposure. OSH_NEXT and SSH_Y have an unsigned scalar and three
    signed direction components centred on 127.5. This is a geometric estimate,
    not a recovered Polyphony light baker.
    """
    p = np.asarray(points, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    dot = lambda a,b: np.einsum('ij,ij->i', a,b)
    sky = np.zeros_like(p)
    direct = np.zeros_like(p)
    energy = np.zeros(len(p))
    indirect = np.zeros(len(p))
    for center, area in panes:
        ray = center-p
        d2 = np.maximum(dot(ray,ray),1e-10)
        ray /= np.sqrt(d2[:,None])
        projected = np.abs(np.einsum('ij,j->i', ray,area))
        # Solid angle of a disk subtending the projected area of the aperture.
        omega = 2*np.pi*(1-1/np.sqrt(1+projected/(np.pi*d2)))
        weight = omega*np.maximum(0,dot(ray,n))
        energy += weight
        direct += ray*weight[:,None]
        hemi = omega*np.maximum(ray[:,1],0)
        sky += ray*hemi[:,None]
        indirect += hemi
    def pack(v, integral, divisor):
        direction = v/np.maximum(integral[:,None],1e-10)
        return np.column_stack((integral/divisor,(direction+1)/2))
    # Cosine-weighted hemisphere irradiance, incident and scattered moments.
    result = np.column_stack((energy/np.pi,pack(direct,energy,2*np.pi),
                              pack(sky,indirect,4*np.pi*np.pi)))
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite cockpit transfer')
    return np.rint(np.clip(result,0,1)*255).astype('u1')


def bind(out, mdl, slot, geometry, panes, *, low=False):
    entry = mdl._mesh_tbl+slot*128
    fmt, = struct.unpack_from('<I',out,entry+8)
    fvf = mdl.fvfs[fmt]
    p3, = struct.unpack_from('<Q',out,entry+112)
    nv, = struct.unpack_from('<I',out,p3)
    vb, = struct.unpack_from('<Q',out,p3+24)
    values = transfer(geometry[0], geometry[1], panes)
    if nv != len(values):
        raise ValueError('Mismatched transfer vertex count')
    for name,start,size in [('R1',0,1),('OSH_NEXT',1,4),('SSH_Y',5,4)]:
        if low and name != 'R1':
            continue
        attr, = [a for a in fvf.attrs if a.name == name]
        if name == 'R1' and (attr.dtype,attr.count,attr.stream) == (7,1,0):
            np.ndarray((nv,),'<f2',out,vb+attr.offset,(fvf.stride1,))[:] = values[:,0]/255.
            continue
        if (attr.dtype,attr.count,attr.norm,attr.stream) != (1,size,1,0):
            raise ValueError('Unknown native cockpit attribute')
        np.ndarray((nv,size),'u1',out,vb+attr.offset,(fvf.stride1,1))[:] = values[:,start:start+size]
    return dict(vertices=nv, mean=values.mean(0).round(3).tolist())
