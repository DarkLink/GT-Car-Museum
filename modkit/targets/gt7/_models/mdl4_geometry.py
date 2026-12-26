# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read source GLB geometry and route primitives to body draw roles."""
from __future__ import annotations

import json
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from modkit.formats.gt7 import lod as gt7_lod
from .mdl4_mesh import (
    _read_accessor, _compute_smooth_normals,
)


def _window_surface(name):
    parts = name.upper().split('|')
    return ('OUTSIDE_WINDOW_GLASS' in parts or 'GRASS' in parts
            or any(t.startswith(('FRONT_GRASS_', 'REAR_GRASS', 'SIDE_GRASS', 'WIN_OUT')) for t in parts)
            or ('GLASS' in parts and any(t.startswith(('FRONT_GLASS', 'LEFT_SIDE_DOOR', 'RIGHT_SIDE_DOOR'))
                                         for t in parts)))


def _atlas_uv(uv):
    # Preserve the edges of decals with a small UV bleed across the unit square.
    uv = np.where(np.isfinite(uv) & (np.abs(uv) < 4096), uv, 0.)
    # Some signed fixed-point islands encode the full rectangle at 0x4000.
    # Require both exact end codes on both axes, allowing only small seam bleed.
    if (np.all(uv >= -.015625) and np.all(uv <= .515625)
            and (uv == 0).any(axis=0).all() and (uv == .5).any(axis=0).all()
            and np.all(uv * 32768 == np.rint(uv * 32768))):
        uv = uv * 2.
    bounded = (uv.min(axis=0) >= -.0625) & (uv.max(axis=0) <= 1.0625)
    wrapped = np.where((uv >= 0) & (uv <= 1), uv, np.mod(uv, 1.))
    return np.where(bounded, np.clip(uv, 0., 1.), wrapped).astype(np.float32)


def _decal_uv(uv):
    if (uv.min() >= -.1 and .48 <= uv.max() <= .6
            and np.all(uv * 32768 == np.rint(uv * 32768))):
        return np.clip(uv * 2., 0., 1.)
    return _atlas_uv(uv)


def _classify_gt5_material(shader_name: str, base_color: Sequence[float]) -> str:
    sh = shader_name.lower()
    if 'decalalpha' in sh or 'glass' in sh or 'window' in sh:
        return 'glass'
    if base_color and len(base_color) >= 3 and base_color[0] > 0.8 and base_color[1] < 0.2 and base_color[2] < 0.2:
        return 'red_accent'
    if 'cadd' in sh or any(tok in sh for tok in ('tail_brake', 'tail_winker', 'headlight', 'taillight', 'lamp', 'illmi')):
        return 'light'
    if any(tok in sh for tok in ('shadow', 'carbon', 'cabon', 'black', 'rubber', 'gum', 'sponge', 'ami_nm')):
        return 'dark_trim'
    if 'clr_vari_' in sh or (sh.startswith('body_') and 'pin' not in sh and 'camera' not in sh):
        return 'paint'
    if any(tok in sh for tok in ('silver', 'metal', 'mekki', 'chrome', 'muffler', 'neji')):
        return 'metal_chrome'
    if 'cbaseenv' in sh:
        if (base_color and base_color[0] < 0.7) or any(tok in sh for tok in ('env5', 'env7')):
            return 'metal_chrome'
        return 'paint'
    if 'cbase' in sh:
        if base_color and max(base_color[:3]) < 0.25:
            return 'dark_trim'
        return 'paint'
    if 'env' in sh:
        if base_color and (base_color[0] < 0.7 or (len(base_color) >= 4 and base_color[3] < 0.9)):
            return 'metal_chrome'
        return 'glass'
    if 'flex' in sh or 'reflectcolorshift' in sh or sh == '' or 'steeringshader' in sh:
        if base_color and max(base_color[:3]) < 0.25:
            return 'dark_trim'
        return 'paint'
    return 'dark_trim'


def _suspension_corner_offset(
    mesh_name: str,
    pts: np.ndarray,
    front_z: float,
    rear_z: float,
    half_tread_f: float,
    half_tread_r: float,
    hub_y: float,
) -> Optional[np.ndarray]:
    if '|GTM_SUSPENSION_' not in mesh_name:
        return None
    cx = abs(float(pts[:, 0].mean()))
    if 'GTM_SUSPENSION_FL' in mesh_name:
        return np.array([max(0.0, half_tread_f - cx - 0.06), hub_y, front_z], dtype=np.float32)
    if 'GTM_SUSPENSION_FR' in mesh_name:
        return np.array([-max(0.0, half_tread_f - cx - 0.06), hub_y, front_z], dtype=np.float32)
    if 'GTM_SUSPENSION_RL' in mesh_name:
        return np.array([max(0.0, half_tread_r - cx - 0.06), hub_y, rear_z], dtype=np.float32)
    if 'GTM_SUSPENSION_RR' in mesh_name:
        return np.array([-max(0.0, half_tread_r - cx - 0.06), hub_y, rear_z], dtype=np.float32)
    return None


def load_glb_buckets(
    glb_path: str,
    materials_json_path: Optional[str] = None,
    front_z: float = -1.35,
    rear_z: float = 1.35,
    half_tread_f: float = 0.80,
    half_tread_r: float = 0.80,
    hub_y: float = 0.30,
    *,
    raw_uvs: bool = False,
    atlas=None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load glTF 2.0 .glb into merged material buckets:
    bucket_name -> (positions (N,3), normals (N,3), uvs (N,2), indices (M,)).
    """
    with open(glb_path, 'rb') as stream:
        raw = stream.read()
    jlen = struct.unpack_from('<I', raw, 12)[0]
    g = json.loads(raw[20 : 20 + jlen])
    bin_off = 20 + jlen + 8
    bin_data = raw[bin_off:]

    em_by_idx: Dict[int, dict] = {}
    if materials_json_path and os.path.exists(materials_json_path):
        with open(materials_json_path, encoding='utf-8') as stream:
            mj = json.load(stream)
        em_by_idx = {e['mat_index']: e for e in mj.get('exterior_materials', [])}

    g_mats = g.get('materials', [])
    wiper_base = None
    buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    if getattr(atlas, 'paired_tail', False):
        # Only use the emissive shader with an explicit matching release state.
        # A standalone ON overlay still uses the verified diffuse brake switch.
        modes = set()
        for mesh in g['meshes']:
            name = mesh.get('name', '')
            if ('GT5_CUSTOM_C_' in name or 'GT_WING_' in name.upper()
                    or ('|GT_NIGHT|' in name and not atlas.night)
                    or (atlas.night and ('|GT_DAY|' in name or '|GT_DAYTIME|' in name))):
                continue
            modes.update(k for k in ('ON', 'OFF') if f'|GT_BRAKE_{k}|' in name)
        atlas.native_tail = atlas.source_tail = modes == {'ON', 'OFF'}
    lighting = hasattr(atlas, 'source_root') or getattr(atlas, 'race_lamps', False)
    if lighting:
        from modkit.targets.gt7 import source_lights
        atlas.light_groups = {}
    if hasattr(atlas, 'routes') or hasattr(atlas, 'brake_states'):
        atlas.routes = []
    level0_prefixes = set()
    if materials_json_path is not None:
        level0_prefixes = gt7_lod.level0_prefixes(mesh.get('name', '') for mesh in g.get('meshes', []))
    for mesh in g.get('meshes', []):
        mname = mesh.get('name', '')
        record = {'path': mname, 'route': 'empty'}
        if hasattr(atlas, 'routes'):
            atlas.routes.append(record)
        if materials_json_path is not None:
            up_name = mname.upper()
            if hasattr(atlas, 'axles') and '|GTM_DISK_' in up_name:
                record['route'] = 'wheel_disc'
                continue
            if (getattr(atlas, 'defer_exterior_canopy', False)
                    and getattr(atlas, 'window_glass', None) is False
                    and 'WIN_OUT' in up_name):
                # Exterior canopy glass encloses the driver eye with outward
                # normals; drawing it in the cockpit creates a translucent
                # hourglass film. Keep showroom (HQ) glass, defer race body.
                if hasattr(atlas, 'deferred_windows'):
                    atlas.deferred_windows.add(mname)
                record['route'] = 'deferred_exterior_canopy'
                continue
            if (getattr(atlas, 'source_uv', False) and getattr(atlas, 'window_glass', None) is False
                    and _window_surface(up_name) and 'FRONT_GRASS_IN' in up_name):
                atlas.deferred_windows.add(mname)
                record['route'] = 'deferred_window'
                continue
            if getattr(atlas, 'source_uv', False) and '|GT_CUSTOM_' in up_name and '|OPTION_' in up_name:
                continue
            if 'GT5_CUSTOM_C_' in mname or 'GT_WING_' in up_name:
                record['route'] = 'custom'
                continue
            if gt7_lod.is_lower_lod(mname, level0_prefixes):
                record['route'] = 'duplicate_lod'
                continue
            if (getattr(atlas, 'separate_cabin', False)
                    and 'BACKMIRROR' in up_name and '|INTE|' in up_name):
                # The separate cockpit supplies the reflective room mirror;
                # drawing the body's interior-share copy too z-fights in cockpit.
                record['route'] = 'deferred_interior_mirror'
                continue
            if (lighting and '|GT_NIGHT|' in up_name and
                    ('|GT_BRAKE_' not in up_name or hasattr(atlas,'brake_states'))
                    and 'OC_ADD_' not in up_name):
                pass
            elif hasattr(atlas, 'brake_states'):
                if atlas.night and ('|GT_DAYTIME|' in mname or '|GT_DAY|' in mname):
                    record['route'] = 'day_only'
                    continue
                if not atlas.night and '|GT_NIGHT|' in mname:
                    record['route'] = 'night_only'
                    continue
            elif '|GT_NIGHT|' in mname or '|GT_BRAKE_ON|' in mname:
                record['route'] = 'night_only' if '|GT_NIGHT|' in mname else 'race_brake_only'
                continue
        for prim in mesh.get('primitives', []):
            attrs = prim['attributes']
            pos = _read_accessor(g, bin_data, attrs['POSITION']).astype(np.float32)
            idx = _read_accessor(g, bin_data, prim['indices']).astype(np.uint32).reshape(-1)
            tri_len = (len(idx) // 3) * 3
            idx = idx[:tri_len]
            if len(idx) < 3:
                continue

            if materials_json_path is None and hasattr(atlas, 'prepared_draw'):
                # Static assemblies carry final transforms and explicit local
                # diffuse bindings. They require no name-based part routing.
                if len(idx) != g['accessors'][prim['indices']]['count']:
                    raise ValueError('Incomplete static triangle list')
                geometry = atlas.prepared_draw(g, bin_data, prim, pos, idx)
                if geometry is not None:
                    buckets.setdefault('paint', []).append(geometry)
                continue

            # Reposition origin-local GTM_SUSPENSION_{FL,FR,RL,RR} calipers/discs into the 4 wheel wells
            shift = _suspension_corner_offset(mname, pos, front_z, rear_z, half_tread_f, half_tread_r, hub_y)
            mirror_x = False
            if shift is not None and hasattr(atlas, 'axles'):
                from modkit.targets.gt7.brake_surfaces import wheel_origins
                if not hasattr(atlas,'origins'):
                    atlas.origins = wheel_origins(atlas.source_root,atlas.axles,
                                                  (front_z,rear_z,half_tread_f,half_tread_r))
                tag, = {t[-2:] for t in mname.split('|') if t.startswith('GTM_SUSPENSION_')}
                shift = atlas.origins[tag]
                pos = pos + shift
                record['fixed_origin'] = shift.tolist()
            elif shift is not None:
                # GT5 right-side brake disc clones sometimes store +X vertices; mirror X onto -X side cleanly
                if ('GTM_SUSPENSION_FR' in mname or 'GTM_SUSPENSION_RR' in mname) and float(pos[:, 0].min()) >= 0.0:
                    pos[:, 0] = -pos[:, 0]
                    mirror_x = True
                pos = pos + shift[None, :]

            if 'NORMAL' in attrs:
                nrm = _read_accessor(g, bin_data, attrs['NORMAL']).astype(np.float32)
                if mirror_x:
                    nrm[:, 0] = -nrm[:, 0]
            else:
                nrm = _compute_smooth_normals(pos, idx)

            if mirror_x:
                tris = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
                idx = tris.astype(np.uint32)

            if 'TEXCOORD_0' in attrs:
                uv = _read_accessor(g, bin_data, attrs['TEXCOORD_0']).astype(np.float32)
                if getattr(atlas, 'source_uv', False):
                    from modkit.targets.gt7.source_surfaces import fixed_sheet
                    if fixed_sheet(uv):
                        uv = np.clip(uv * 2, 0, 1).astype(np.float32)
                    original_uv = uv
                elif not raw_uvs:
                    uv = np.where(np.isfinite(uv) & (np.abs(uv) <= 8.0), uv, 0.0).astype(np.float32)
                    uv = np.mod(uv, 1.0).astype(np.float32)
            else:
                uv = np.zeros((len(pos), 2), dtype=np.float32)

            if materials_json_path is None:
                bucket = 'all'
            else:
                gi = prim.get('material', -1)
                gm_name = g_mats[gi].get('name', '') if 0 <= gi < len(g_mats) else ''
                orig_mi = int(gm_name.split('_')[1]) if gm_name.startswith('mat_') and gm_name.split('_')[1].isdigit() else -1
                em = em_by_idx.get(orig_mi, {})
                sh_name = (em.get('shader_ref') or {}).get('name', gm_name)
                bcol = em.get('base_color', [1.0, 1.0, 1.0, 1.0])
                record.update(material=orig_mi, shader=sh_name, triangles=len(idx)//3)
                if (orig_mi in getattr(atlas, 'reverse_sources', {})
                        and mname.startswith('|GTBE_BODY|') and pos[:, 2].min() > 0):
                    record['reverse_source'] = atlas.reverse_sources[orig_mi]
                    if mname in getattr(atlas, 'textured_reverse_paths', ()):
                        # This exact MDL3 draw goes directly to the emitter.
                        # A second opaque draw at the same depth masks its light.
                        record.update(route='textured_reverse', emitted_triangles=0)
                        continue
                    if atlas.reverse_driver:
                        record.update(route='reverse', emitted_triangles=len(idx)//3)
                        buckets.setdefault('reverse', []).append((pos, nrm, uv, idx))
                        continue
                    record['lamp_unresolved'] = 'no compatible paired reverse emitter on donor'
                bucket = _classify_gt5_material(sh_name, bcol)
                if ((em.get('shader_ref') or {}).get('lamp_reflector') and pos[:, 2].max() < 0
                        and '|LIGHT|LIGHT_IN|' in up_name):
                    # Preserve the separate outer lens. A controlled beam below
                    # still takes precedence over the passive metallic finish.
                    bucket = 'metal_chrome'
                    record['reflector'] = 'environment-normal-sphere'
                if getattr(atlas, 'source_uv', False) and 0 <= gi < len(g_mats):
                    # GT5 decal sheets also use half-scale islands without exact
                    # endpoints. Include sticker surfaces using diffuse only.
                    if ('TEXCOORD_0' in attrs and (
                            (em.get('shader_ref') or {}).get('source_decal')
                            or '_STK_' in sh_name.upper() or '|DECAL|' in up_name)):
                        if (original_uv.min() >= -.12 and .48 <= original_uv.max() <= .7
                                and np.all(original_uv * 32768 == np.rint(original_uv * 32768))):
                            uv = np.clip(original_uv * 2.0, 0.0, 1.0).astype(np.float32)
                            original_uv = uv
                    # Preserve actual diffuse bindings even on named carbon or trim shaders.
                    if g_mats[gi].get('extras', {}).get('gt5_diffuse') is not None and bucket != 'glass':
                        bucket = 'paint'
                if getattr(atlas, 'window_glass', False) and any(
                        token in {'GLASS', 'GRASS', 'TRANSPARENCY_GLASS', 'OUTSIDE_WINDOW_GLASS'}
                        or token.startswith(('FRONT_GRASS_OUT', 'FRONT_GRASS_IN'))
                        for token in up_name.split('|')):
                    bucket = 'glass'

                if getattr(atlas, 'source_uv', False) and _window_surface(up_name):
                    bucket = 'glass'
                # Untextured GT6 exterior lamp covers & HUD combiner glass use shader names with GRASS.
                if (getattr(atlas, 'source_uv', False) and 'GRASS' in sh_name.upper()
                        and (em.get('shader_ref') or {}).get('diffuse_texture') is None):
                    toks = up_name.split('|')
                    if any(t.startswith(('LIT_COVER', 'LENS_LOW', 'LENS_HI')) for t in toks):
                        bucket = 'lens'
                    elif any('HUD' in t for t in toks):
                        if getattr(atlas, 'separate_cabin', False):
                            record['route'] = 'deferred_hud_glass'
                            continue
                        bucket = 'glass'
                # The lower LOD may flatten Transparency_Glass into the
                # shape name instead of retaining a parent group.
                if getattr(atlas, 'source_uv', False) and ('|LIGHT|GLASS|' in up_name or (
                        '|TRANSPARENCY_GLASS_' in up_name and pos[:,2].min()>0
                        and not (em.get('shader_ref') or {}).get('samplers'))):
                    bucket = 'lens'
                if (hasattr(atlas,'axles') and bucket == 'metal_chrome' and sh_name.lower().startswith('cbaseenv')
                        and g_mats[gi].get('extras',{}).get('gt5_diffuse') is not None
                        and 'alphaMapSampler' in em.get('shader_ref',{}).get('samplers',{})
                        and atlas._read(g_mats[gi]['extras']['gt5_diffuse']).height > 4):
                    bucket = 'paint'
                if hasattr(atlas, 'brake_states') and ('|GT_BRAKE_ON|' in mname or '|GT_BRAKE_OFF|' in mname):
                    branch = int('|GT_BRAKE_ON|' in mname)
                    if lighting and '|GT_NIGHT|' in up_name:
                        tid = g_mats[gi]['extras']['gt5_diffuse']
                        if not hasattr(atlas,'night_tail'):
                            atlas.night_tail = {}
                        if branch in atlas.night_tail:
                            raise ValueError('Multiple night brake cards')
                        atlas.night_tail[branch] = (tid,(pos,nrm,uv,idx))
                        record.update(route='night_brake' if branch else 'night_marker',texture=tid)
                        continue
                    if branch in atlas.brake_states:
                        raise ValueError('Multiple brake surfaces need an explicit merge')
                    tid = g_mats[gi]['extras']['gt5_diffuse']
                    samplers = (em.get('shader_ref') or {}).get('samplers', {})
                    if (lighting and getattr(atlas, 'source_tail', False)
                            and 'emissionMapSampler' in samplers
                            and samplers['emissionMapSampler'] == samplers.get('diffuseMapSampler')):
                        # Keep the original UVs before mapping the unlit body atlas.
                        if not hasattr(atlas, 'tail_cards'):
                            atlas.tail_cards = {}
                        atlas.tail_cards[branch] = (tid, (pos, nrm, uv, idx))
                    if branch and getattr(atlas, 'source_tail', False):
                        atlas.tail_image = atlas._read(tid)
                        record['texture'] = tid
                    else:
                        uv, idx = atlas.map_mesh(tid, pos, uv, idx, front_z)
                    record['route'] = 'brake_on' if branch else 'brake_off'
                    atlas.brake_states[branch] = (pos, nrm, uv, idx)
                    continue
                if atlas and atlas.canopy and orig_mi in (15, 16):
                    if bucket != 'glass' or g_mats[gi]['extras']['gt5_diffuse'] != 12:
                        raise ValueError('Unexpected canopy material')
                    bucket = 'paint'
                # The GT_DAY glow is an additive overlay on top of the
                # carbon splitter. An opaque GT7 lamp turns it into a white
                # panel. Leave the actual splitter and other lights intact.
                glow = getattr(atlas, 'splitter_glow_path', None)
                if glow and glow in mname:
                    if (sh_name != 'CAdd' or g_mats[gi]['extras']['gt5_diffuse'] != 5
                            or len(idx) != 48 * 3 or pos[:, 1].max() > .10 or pos[:, 2].max() > -2):
                        raise ValueError('Unexpected splitter glow geometry')
                    record['route'] = 'unresolved_additive'
                    continue
                if atlas and atlas.finishing and atlas.dome and orig_mi == 22:
                    if len(idx) != 15 or g_mats[gi]['extras']['gt5_diffuse'] != 12:
                        raise ValueError('Unexpected wiper base decal')
                    record['route'] = 'baked_decal'
                    wiper_base = (pos, uv, idx)
                    continue
                if orig_mi in getattr(atlas,'panel_slots',()):
                    if bucket != 'paint':
                        raise ValueError('Solid paint material in non-opaque pass')
                    bucket = 'factory'
                if atlas is not None and bucket == 'paint':
                    tid = g_mats[gi].get('extras', {}).get('gt5_diffuse') if 0 <= gi < len(g_mats) else None
                    cabin = getattr(atlas, 'separate_cabin', False) and atlas.cabin_surface(mname)
                    sh_ref = em.get('shader_ref') or {}
                    samplers_map = sh_ref.get('samplers', {})
                    up_toks = up_name.split('|')
                    if 'TO_DELETE' in sh_name.upper() and any(t.startswith(('DEC_H_', 'DEC_L_', 'DEC_LINE_')) for t in up_toks):
                        record['route'] = 'deleted_decal'
                        continue
                    is_cutout_window_frame = (
                        tid is not None and 'TEXCOORD_0' in attrs
                        and 'alphaMapSampler' in samplers_map
                        and any(t.startswith('WIN_WAKU') for t in up_toks)
                    )
                    decal_segments = [seg for seg in up_name.split('/') if seg]
                    material_decal = bool(sh_ref.get('source_decal'))
                    is_body_decal = (
                        tid is not None and 'TEXCOORD_0' in attrs
                        and 'alphaMapSampler' in samplers_map
                        and (material_decal or (
                            bool(decal_segments)
                            and all(
                                any(t.split(':')[-1].startswith(('DEC_H_', 'DEC_L_', 'DEC_RB_', 'DEC_LINE_'))
                                    for t in seg.split('|'))
                                for seg in decal_segments
                            )
                        ))
                    )
                    if is_body_decal:
                        try:
                            d_img = atlas._read(tid)
                        except FileNotFoundError:
                            d_img = None
                        if d_img is not None and d_img.mode == 'RGBA':
                            d_alpha = np.asarray(d_img.getchannel('A'))
                            a_min, a_max = int(d_alpha.min()), int(d_alpha.max())
                            if a_min < 128:
                                ah, aw = d_alpha.shape
                                faces = idx.reshape(-1, 3)
                                uv_c = original_uv[faces].mean(axis=1)
                                cx = np.floor(uv_c[:, 0] * aw).astype(int) % aw
                                cy = np.floor(uv_c[:, 1] * ah).astype(int) % ah
                                ca = d_alpha[cy, cx]
                                if a_max < 128:
                                    keep = ca >= 8
                                else:
                                    vx = np.floor(original_uv[:, 0] * aw).astype(int) % aw
                                    vy = np.floor(original_uv[:, 1] * ah).astype(int) % ah
                                    va = d_alpha[vy, vx][faces]
                                    keep = ~((ca < 64) & (va.max(axis=1) < 128))
                                if not keep.any():
                                    record['route'] = 'clear_decal'
                                    continue
                                if not keep.all():
                                    ids, remap = np.unique(faces[keep].ravel(), return_inverse=True)
                                    pos, nrm, uv, original_uv, idx = (
                                        pos[ids], nrm[ids], uv[ids], original_uv[ids], remap.astype(np.uint32))
                        # Bias coplanar decals slightly outward along normals to prevent Z-fighting.
                        n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
                        unit_n = np.divide(nrm, np.maximum(n_len, 1e-6))
                        pos = (pos + unit_n * 0.0010).astype(np.float32)
                    elif (tid is not None and 'TEXCOORD_0' in attrs
                          and 'CARBON' in sh_name.upper() and 'alphaMapSampler' in samplers_map):
                        # Carbon overlays share exact triangles with painted
                        # body/fender layers in X2014; a tiny outward offset
                        # avoids depth fighting without changing source mesh.
                        n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
                        unit_n = np.divide(nrm, np.maximum(n_len, 1e-6))
                        pos = (pos + unit_n * 0.0005).astype(np.float32)
                    if is_cutout_window_frame:
                        w_img = atlas._read(tid)
                        if w_img.mode == 'RGBA' and int(np.asarray(w_img.getchannel('A')).min()) < 128:
                            alpha_ch = np.asarray(w_img.getchannel('A'))
                            ah, aw = alpha_ch.shape
                            faces = idx.reshape(-1, 3)
                            vx = np.floor(original_uv[:, 0] * aw).astype(int) % aw
                            vy = np.floor(original_uv[:, 1] * ah).astype(int) % ah
                            clear = alpha_ch[vy, vx][faces].min(axis=1) < 128
                            if clear.any():
                                # Transparent window-frame triangles are holes in the
                                # frame. Rendering them as an extra glass/lens layer
                                # produced a translucent window-shaped mask on top of
                                # the real cabin glass; drop them and keep only frame.
                                record['window_cutout_dropped'] = int(clear.sum())
                                if clear.all():
                                    record.update(route='clear_cutout', emitted_triangles=0)
                                    continue
                                ids, remap = np.unique(faces[~clear].ravel(), return_inverse=True)
                                pos, nrm, uv, original_uv, idx = (
                                    pos[ids], nrm[ids], uv[ids], original_uv[ids], remap.astype(np.uint32))
                    if (lighting and tid is not None and 'TEXCOORD_0' in attrs
                            and ((sh_ref.get('front_lamp_alpha') and pos[:,2].max()<0)
                                 or (sh_ref.get('rear_cover') and pos[:,2].min()>0))):
                        faces = idx.reshape(-1,3)
                        clear = source_lights.cover_faces(atlas._read(tid),original_uv,idx,
                                                          trim=bool(em['shader_ref'].get('rear_cover')))
                        if clear.any():
                            ids, remap = np.unique(faces[clear].ravel(),return_inverse=True)
                            buckets.setdefault('lens',[]).append(
                                (pos[ids],nrm[ids],original_uv[ids],remap.astype(np.uint32)))
                            record['lens_triangles'] = int(clear.sum())
                            record.update(route='lens',emitted_triangles=int(clear.sum()))
                            if clear.all():
                                continue
                            ids, remap = np.unique(faces[~clear].ravel(),return_inverse=True)
                            pos,nrm,uv,original_uv,idx = (pos[ids],nrm[ids],uv[ids],original_uv[ids],
                                                         remap.astype(np.uint32))
                    if (not cabin and tid is not None and tid == getattr(atlas, 'weave_id', None)
                            and 'TEXCOORD_0' in attrs):
                        if not np.isfinite(original_uv).all():
                            raise ValueError('Invalid repeat coordinates')
                        bucket, uv = 'weave', original_uv
                    else:
                        if getattr(atlas,'source_uv',False) and tid is not None:
                            pos,nrm,uv,idx = atlas.chart(tid,(pos,nrm,uv,idx))
                            uv = np.clip(uv,0.,1.)
                            record['texture'] = tid
                        uv, idx = atlas.map_mesh(tid, pos, uv, idx, front_z)
                    if not len(idx):
                        continue

            if lighting:
                shader = em.get('shader_ref') or {}
                targets = shader.get('lamp_controls', [])
                if targets:
                    record.update(lamp_slot=shader['slot_word'] >> 16, lamp_controls=targets)
                if (not getattr(atlas, 'window_glass', False)
                        and shader.get('tail_control') and pos[:,2].min()>0 and bucket=='paint'):
                    bucket = 'stop' if any(t.get('brake_only') for t in targets) else 'tail'
                elif (not getattr(atlas, 'window_glass', False) and targets
                        and pos[:,2].min()>0 and bucket=='paint'
                        and all(t.get('channel') == 'position'
                                and t.get('parameter') == 'emissionColor' for t in targets)):
                    # Rear position-light emitters share the tail cluster;
                    # sending them through the unlit paint atlas made the
                    # outer ring vanish when the brake lamp was off.
                    bucket = 'tail'
                    record['lamp_role'] = 'position_tail'
                elif (getattr(atlas,'window_glass',False) and shader.get('tail_control')
                        and pos[:,2].min()>0 and bucket=='paint'):
                    # HQ template has no verified controlled-tail draw path yet.
                    record['lamp_unresolved'] = 'hq_tail'
                role = source_lights.classify(mname, shader, pos)
                if role == 'projector_lens':
                    bucket, role = 'lens', None
                if targets and not role and bucket not in ('tail', 'stop'):
                    record['lamp_unresolved'] = 'no matching single emitter in this pass'
                if role in source_lights.BEAMS and targets[0]['modes'][1]:
                    record['lamp_unresolved'] = 'position-only mode has no separate native bulb pair'
                if role == 'projector' and 'lamp_controls' in shader:
                    record['lamp_unresolved'] = 'projector fallback without an authored beam target'
                if role:
                    if bucket not in ('paint','factory'):
                        uv,idx = atlas.map_mesh(None,pos,uv,idx,front_z)
                    if bucket == 'factory':
                        raise ValueError('Lamp requires body colour')
                    record['route'] = 'light_'+role
                    atlas.light_groups.setdefault(role,{})[len(atlas.routes)] = (pos,nrm,uv,idx)
                    continue
            if (getattr(atlas, 'separate_cabin', False) and atlas.cabin_surface(mname)
                    and bucket not in ('glass','weave','lens','factory','tail','stop')):
                if bucket != 'paint':
                    uv, idx = atlas.map_mesh(None, pos, uv, idx, front_z)
                bucket = 'cabin'
            record.update(route=bucket, emitted_triangles=len(idx)//3+record.get('lens_triangles',0))
            buckets.setdefault(bucket, []).append((pos, nrm, uv, idx))

    merged: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for bname, parts in buckets.items():
        all_p, all_n, all_u, all_i = [], [], [], []
        vbase = 0
        for p, n, u, i in parts:
            all_p.append(p)
            all_n.append(n)
            all_u.append(u)
            all_i.append(i + vbase)
            vbase += len(p)
        merged[bname] = (
            np.concatenate(all_p, axis=0).astype(np.float32),
            np.concatenate(all_n, axis=0).astype(np.float32),
            np.concatenate(all_u, axis=0).astype(np.float32),
            np.concatenate(all_i, axis=0).astype(np.uint32),
        )
    if wiper_base is not None:
        atlas.bake_wiper_base(merged['paint'], wiper_base)
    if getattr(atlas, 'tail_geometry_mapped', None) is not None and not getattr(atlas, 'collecting', False):
        merged['tail'] = tuple(
            np.asarray(arr, dtype=np.uint32 if i == 3 else np.float32)
            for i, arr in enumerate(atlas.tail_geometry_mapped)
        )
    return merged
