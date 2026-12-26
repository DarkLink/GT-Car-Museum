# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Compile verified inputs to loose GT7 models. Never writes a game overlay."""
import argparse
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from modkit.frontends.gt5 import factory_paint, lamp_controls, signal_surfaces
from modkit.targets.gt7 import surface_routes, source_surfaces as surfaces
from modkit.targets.gt7 import compile_gt7 as gt
from modkit.targets.gt7.stock_import import wheel_specs
from modkit.targets.gt7.vehicle_input import load_vehicle, chassis_offsets, physics_gaps

compiler = gt.mdl4_compiler


class AutomaticAtlas(gt.BodyAtlas):
    """Collect diffuse bindings, then pack a padded atlas without per-car texture IDs."""
    canopy = dome = omit_splitter_glow = False
    finishing = mirrored_ground = True

    def __init__(self, args, groups, *, source_uv=False, source_root=None, panel_slots=(), race_lamps=False):
        self.panel_slots = set(panel_slots)
        self.race_lamps = race_lamps
        if source_root is not None:
            self.source_root = source_root
            self.axles = wheel_specs(source_root)
        self.deferred_windows = set()
        self.periods = {}
        self.routes = []
        self.cabin_surface = surface_routes.cabin_surface
        self.weave_id = None
        self.separate_cabin = False
        if source_uv:
            info = json.loads(Path(args[1]).read_text('utf8'))
            self.weave_id = info.get('weave_id')
            self.separate_cabin = info.get('separate_cabin', False)
        self.source_uv = source_uv
        self.directory = Path(args[0]).parent / 'textures'
        self.rects = {}
        self.primary_mapped = self.sealed = False
        self.collecting = True
        self.ids = set()
        compiler.load_glb_buckets(*args, atlas=self)
        self.collecting = False
        if not self.ids or set(groups) - self.ids:
            raise ValueError('Missing diffuse bindings for source paint')
        images = {tid: self._read(tid).convert('RGB') for tid in sorted(self.ids)}
        # A shader with no diffuse binding can expose a ramp as its first sampler.
        textures = json.loads(Path(args[1]).read_text(encoding='utf-8'))['textures']
        self.deferred = sorted(t['index'] for t in textures if t['index'] in self.ids
                               and t['cell_gcm_fmt'] == '0x85' and images[t['index']].size == (64, 4))
        for t in self.deferred:
            del images[t]
        if not images:
            raise ValueError('No surface textures')
        for tid, inputs in groups.items():
            if not np.array_equal(inputs[0][:, :, :3], np.asarray(images[tid])):
                raise ValueError(f'Diffuse {tid} does not match the exported UV source')
            images[tid] = Image.fromarray(factory_paint.bake(inputs))
        for tid, counts in self.periods.items():
            if tid in images:
                images[tid] = surfaces.periodic_image(images[tid],counts,images[tid].size)
        self.primary = max(groups or images, key=lambda t: images[t].width * images[t].height)
        self.image = Image.new('RGBA', (2048, 1024), 'white')
        x = y = row = 0
        for tid, im in sorted(images.items(), key=lambda pair: (-pair[1].height, -pair[1].width, pair[0])):
            w, h = im.size
            if (w, h) == (64, 4):
                raise ValueError('Color lookup used as diffuse')
            pad = min(8, (1024-h)//2)
            if pad < 0 or w + 2*pad > 2048:
                raise ValueError('Texture exceeds the native atlas')
            if x + w + 2*pad > 2048:
                x, y, row = 0, y+row, 0
            if y + h + 2*pad > 1024:
                raise ValueError('Texture set exceeds the native atlas')
            pixels = np.pad(np.asarray(im), ((pad,pad),(pad,pad),(0,0)), mode='wrap' if tid in self.periods else 'edge')
            self.image.paste(Image.fromarray(pixels), (x,y))
            self.rects[tid] = x+pad, y+pad, w, h
            x += w + 2*pad
            row = max(row, h + 2*pad)
        if any(x+w > 2040 and y+h > 1016 for x,y,w,h in self.rects.values()):
            raise ValueError('No free pixel for untextured materials')

    def chart(self, tid, geometry):
        if self.collecting:
            counts = surfaces.repeat_counts(geometry[2],geometry[3])
            if counts:
                self.periods[tid] = tuple(map(max,zip(counts,self.periods.get(tid,(1,1)))))
        elif tid in self.periods:
            return surfaces.rebase(geometry,self.periods[tid])
        return geometry

    def map_mesh(self, tid, pos, uv, idx, front_z):
        if tid is None or (not self.collecting and tid in self.deferred):
            return np.full_like(uv, (2047.5/2048, 1023.5/1024)), idx
        if self.collecting:
            self.ids.add(tid)
            return uv, idx
        self.primary_mapped |= tid == self.primary
        x, y, w, h = self.rects[tid]
        return ((uv * (w, h) + (x, y)) / self.image.size).astype(np.float32), idx


def audit_scenes(spec):
    """Check all exported scene positions, including variants outside the stock build."""
    root = Path(spec['ir_dir'])
    selected = {'geometry/exterior_textured.glb', 'geometry/wheel_hq.glb',
                f"geometry/states/wheel/race/{spec['phys']['model_code']}.glb"}
    issues = []
    for name in sorted(spec['man']['file_sha256']):
        if not name.endswith('.glb'):
            continue
        raw = (root / name).read_bytes()
        length = struct.unpack_from('<I', raw, 12)[0]
        doc = json.loads(raw[20:20+length])
        binary = raw[28+length:]
        for i, mesh in enumerate(doc['meshes']):
            for j, prim in enumerate(mesh['primitives']):
                pos = compiler._read_accessor(doc, binary, prim['attributes']['POSITION'])
                if np.isfinite(pos).all() and np.max(np.abs(pos)) <= 1000:
                    continue
                if name in selected:
                    raise ValueError(f'Invalid stock positions in {name} mesh {i}')
                issues.append(dict(file=name, mesh=i, primitive=j, reason='nonfinite or outside 1 km'))
    return issues


def _decal_layers(model, images, tex):
    """Bind GT5 alpha-only signage and flatten shared colour/alpha decals for opaque combined0."""
    raw = model.data
    p3, = struct.unpack_from('>I', raw, model.p_mats_hdr+20)
    handled, masks = set(), {}
    for material in model.materials:
        shader = material['shader_ref']
        sid = shader['samplers'].get('alphaMapSampler')
        if sid is None:
            continue
        entry = p3+68*sid
        offset, = struct.unpack_from('>I', raw, entry+64)
        name = raw[offset:offset+512].split(bytes(1), 1)[0].lower().split(b'/')[-1]
        if not name.startswith((b'decal_', b'alpha_tex_')):
            continue
        tid, = struct.unpack_from('>H', raw, entry+58)
        if shader.get('diffuse_texture') not in (None, tid):
            continue
        if tid not in masks:
            with Image.open(tex/images[tid]['file']) as source:
                rgba = source.convert('RGBA')
            # Monochrome fonts also exist in RGB with independent artwork in A.
            if name.startswith(b'alpha_tex_') or rgba.getchannel('A').getextrema() == (255,255):
                masks[tid] = tid
            else:
                out = Image.new('RGB', rgba.size)
                out.paste(rgba, mask=rgba.getchannel('A'))
                new = len(images)
                file = f'tex_{new:03d}.png'
                out.save(tex/file)
                images.append(dict(index=new, file=file, width=out.width, height=out.height, cell_gcm_fmt='decal'))
                masks[tid] = new
        shader['diffuse_texture'] = masks[tid]
        shader['source_decal'] = True
        handled.add(tid)
    return sorted(handled)


def native_geometry(root, mode, paint, folder, *, reverse_lamps=False):
    """Build a temporary view of the verified GT5 LOD with its own texture bindings."""
    code = json.loads((root/'source_inventory.json').read_text('utf8'))['model_code']
    raw = (root/'source/car'/mode/code).read_bytes()
    if hashlib.sha256(raw).hexdigest() != paint['source_sha256']:
        raise ValueError('Source changed during conversion')
    model = factory_paint.Mdl3ModelSet(raw, textured=True)
    model.source_uv = True
    tex = folder/'textures'
    images = model.extract_textures(tex)
    model.materials = model._parse_materials_summary(all_shapes=True)
    # The two-channel carbon map carries separate diffuse and specular data.
    # Keep both in the source export. Use only the dark R channel for RGB preview.
    p3, = struct.unpack_from('>I', raw, model.p_mats_hdr + 20)
    packed = {}
    channels = {}
    palettes = set()
    controls = lamp_controls.read_controls(model)
    back = lamp_controls.reverse_emission_slots(model) if reverse_lamps else {}
    signals, rejected = signal_surfaces.collect(model, controls, back) if reverse_lamps else ({}, [])
    reverse_sources = {}
    for material in model.materials:
        shader = material['shader_ref']
        slot = shader['slot_word'] >> 16
        if slot in back:
            reverse_sources[shader['index']] = dict(parameter=slot, components=back[slot])
        samplers = shader['samplers']
        targets = controls.get(shader['slot_word'] >> 16, [])
        if signal_surfaces.reflector(shader):
            shader['lamp_reflector'] = True
        tail = any(t['channel'] == 'basicTail' and t['parameter'] == 'emissionColor' for t in targets)
        if mode == 'race':
            shader['lamp_controls'] = targets
        sid = samplers.get('colorMapSampler')
        if sid is not None and b'rear_light' in surface_routes.texture_name(model,sid):
            shader['lamp_color'] = sid
        elif tail and 'diffuseMapSampler' not in samplers and 'emissionMapSampler' in samplers:
            shader['lamp_color'] = samplers['emissionMapSampler']
        if 'lamp_color' in shader:
            shader['diffuse_texture'], = struct.unpack_from('>H',raw,p3+68*shader['lamp_color']+58)
        if tail and 'diffuse_texture' in shader:
            shader['tail_control'] = True
    solids = dict(paint.get('solid_slots', {}))
    constants = {}
    for slot, material in enumerate(model.materials):
        shader = material['shader_ref']
        if slot in solids or shader.get('diffuse_texture') is not None:
            continue
        rgb = factory_paint.body_constant(model, shader) or surfaces.constant_color(model,shader)
        samplers = shader['samplers']
        if (rgb is None and 'reflectColorShiftMapSampler' in samplers
                and set(samplers) <= {'reflectColorShiftMapSampler','dirtLayerMapSampler'}):
            sid = samplers['reflectColorShiftMapSampler']
            if sid < struct.unpack_from('>H', raw, model.p_mats_hdr+6)[0]:
                ramp, = struct.unpack_from('>H', raw, p3+68*sid+58)
                entry = images[ramp]
                if (entry['width'],entry['height'],entry['cell_gcm_fmt']) == (64,4,'0x85'):
                    with Image.open(tex/entry['file']) as im:
                        rows = np.asarray(im)[:,32][:,[1,0,3]]
                    if np.all(rows == rows[0]):
                        rgb = rows[0].tolist()
        if rgb is not None:
            constants[slot] = solids[slot] = rgb
    for material in model.materials:
        shader = material['shader_ref']
        tid = shader.get('diffuse_texture')
        if tid is None:
            continue
        if 'lamp_color' in shader:
            continue
        sid = shader['samplers']['diffuseMapSampler']
        pointer, = struct.unpack_from('>I', raw, p3+sid*68+64)
        basename = raw[pointer:pointer+512].split(bytes(1),1)[0].lower().split(b'/')[-1]
        if images[tid]['cell_gcm_fmt'] == '0x85' and b'colors_' in basename:
            palettes.add(tid)
        if b'backlight_cover' in basename and shader['samplers'].get('alphaMapSampler') == sid:
            shader['rear_cover'] = True
        if (b'front_light' in basename and
                shader['samplers'].get('alphaMapSampler') == sid):
            shader['front_lamp_alpha'] = True
        if shader.get('tail_control') and b'brake_winker' in basename:
            # Only carry the red base layer. The other channels are
            # independent masks, not green and blue lamp colours.
            with Image.open(tex/images[tid]['file']) as im:
                red = im.getchannel('R')
            black = Image.new('L',red.size)
            Image.merge('RGB',(red,black,black)).save(tex/images[tid]['file'])
        channel = surface_routes.weave(model, shader)
        role = surfaces.base_channel(model, shader)
        if role and role != 'GRA':
            channels[tid] = role
        if channel:
            packed[tid] = channel
    for tid, channel in channels.items():
        file = tex / images[tid]['file']
        with Image.open(file) as im:
            converted = surface_routes.base_image(im, channel)
        converted.save(file)
    # Select the dominant repeat map by source triangle count, independent of ID.
    usage = dict.fromkeys(packed, 0)
    for i,name in model.mesh_names.items():
        if not model.is_primary_mesh(i) or surface_routes.cabin_surface(name):
            continue
        mesh = model.decode_mesh(i)
        if mesh:
            tid = model.materials[mesh.mat_idx]['shader_ref'].get('diffuse_texture')
            if tid in usage:
                usage[tid] += mesh.indices.size//3
    repeat = max(usage, key=usage.get) if any(usage.values()) else None
    for tid in palettes:
        file = tex / images[tid]['file']
        with Image.open(file) as im:
            rgba = np.asarray(im)
        if np.all(rgba[:,:,2] == 0):
            Image.fromarray(rgba[:,:,[1,0,3]]).save(file)
    for slot, rgb in solids.items():
        shader = model.materials[slot]['shader_ref']
        if shader.get('diffuse_texture') is not None:
            raise ValueError('Cannot replace a bound diffuse surface')
        tid = len(images)
        name = f'tex_{tid:03d}.png'
        Image.new('RGB', (8, 8), tuple(rgb)).save(tex/name)
        images.append(dict(index=tid, file=name, width=8, height=8, cell_gcm_fmt='ramp'))
        shader['diffuse_texture'] = tid
    decals = _decal_layers(model, images, tex)
    glb, meta = folder/'body.glb', folder/'materials.json'
    details = model.export_glb(glb, filter_primary=True)
    meta.write_text(json.dumps(dict(textures=images, exterior_materials=model.materials,
                                          weave_id=repeat, separate_cabin=(root/'source/car/interior'/code).is_file())), encoding='utf8')
    details['constant_rgb'] = constants
    details['reverse_sources'] = reverse_sources
    details['signal_sources'] = signals
    details['signal_rejected'] = rejected
    details['base_channels'] = channels
    details['source_decals'] = decals
    details['packed_carbon_r_preview'] = [t for t,c in packed.items() if c=='R']
    details['weave_channels'] = packed
    return glb, meta, details


def solid_palette(root, level, slots):
    palette = json.loads((root/'variations.json').read_text('utf8'))
    indices = sorted(x['var_index'] for x in palette['items'])
    if indices != list(range(1,len(indices)+1)) or len(indices) < 2:
        raise ValueError('Ambiguous solid paint indices')
    result = []
    for index in indices:
        rows = factory_paint.load_groups(root,index,level)[1]['solid_slots']
        if rows.keys() != slots.keys() or len(set(map(tuple,rows.values()))) != 1:
            raise ValueError('Multiple independent paint channels require separate geometry')
        result.append(next(iter(rows.values())))
    return result


def compile_loose_body(source, inputs, atlas, hq):
    """Use the same HQ/race writers for loose models of every source."""
    if hq:
        data, stats = compiler.compile_body_mdl4(source, *inputs, collapse_interior=True, atlas=atlas)
    else:
        data, stats = compiler.compile_race_body_mdl4(source, *inputs, suppress_race_patches=True, atlas=atlas, offline_preview=True)
    return data, stats


def derive_lamp_boxes_from_body(data: bytes, stats: dict) -> dict[str, tuple[list[float], list[float]]]:
    """Derive bilateral head/tail/reverse lamp boxes from active compiled body draws."""
    model = compiler.gt7_mdl4.parse_mdl4(data, None)
    boxes: dict[str, tuple[list[float], list[float]]] = {}

    def _add_split(prefix: str, points):
        if points is None or not len(points):
            return
        left = points[points[:, 0] < 0]
        right = points[points[:, 0] > 0]
        if len(left):
            boxes[f'{prefix}_left'] = (left.min(axis=0).tolist(), left.max(axis=0).tolist())
        if len(right):
            boxes[f'{prefix}_right'] = (right.min(axis=0).tolist(), right.max(axis=0).tolist())
        if not len(left) and not len(right):
            boxes[f'{prefix}_left'] = (points.min(axis=0).tolist(), points.max(axis=0).tolist())

    draws = (stats.get('light_states') or {}).get('draws') or {}
    front_pts = []
    for key in ('lit', 'basicLight2', 'basicLight', 'day'):
        if key in draws:
            mesh = model.decode_mesh(draws[key])
            if mesh is not None and len(mesh.positions):
                front_pts.append(mesh.positions)
    if front_pts:
        _add_split('head', np.concatenate(front_pts, axis=0))

    tail_pts = []
    tail_info = ((stats.get('diffuse_atlas') or {}).get('controlled_tail') or {})
    if tail_info.get('draw') is not None:
        mesh = model.decode_mesh(tail_info['draw'])
        if mesh is not None and len(mesh.positions):
            tail_pts.append(mesh.positions)
    brake = stats.get('brake') or {}
    if brake.get('braking') is not None:
        mesh = model.decode_mesh(brake['braking'])
        if mesh is not None and len(mesh.positions):
            tail_pts.append(mesh.positions)
    if tail_pts:
        _add_split('tail', np.concatenate(tail_pts, axis=0))

    rev_boxes = stats.get('reverse_lamp_boxes') or {}
    for k in ('reverse_left', 'reverse_right'):
        if k in rev_boxes:
            boxes[k] = rev_boxes[k]
    return boxes


def finish_loose_body(source, data, stats, start, resource, *, hq, runtime, native, panel_slots, root,
                      patch_lights: bool | None = None, shadow_caster=None):
    """Retire template ranges and streaming resources before surface checks."""
    prof = stats.get('donor_profile')
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    sh_slot = int((prof['hq'] if hq else prof['race'])['shadow_plane_slot']) if non_legacy else None
    if runtime:
        if native and root is not None:
            stats['proxy_ceiling'] = min(row[3] for row in wheel_specs(root)) / 2000.
        data = compiler.build_body_proxies(data, stats, hq, root=root, shadow_caster=shadow_caster)
        if stats.get('ground_shadow_y') is not None:
            data = compiler.set_shadow_plane_y(data, float(stats['ground_shadow_y']), hq=hq, slot=sh_slot)
    data, stats['geometry_cleanup'] = compiler.retire_body_geometry(
        source, data, start, hq=hq, repack=native and not hq and not non_legacy,
        donor_profile=prof, generated_proxies=stats.get('generated_proxies'))
    # install_factory_rows reclaims the original p150 target spans.
    if runtime and not panel_slots and not non_legacy:
        data, stats['live_materials'] = compiler.retain_live_bindings(data, stats)
    data, stream = compiler.retire_body_streams(data, resource, hq=hq, donor_profile=prof)
    stats.update(stream)
    if non_legacy:
        data = compiler.rebuild_body_vm(data, prof, hq=hq, stats=stats)
    if patch_lights is True or (patch_lights is None and non_legacy):
        from modkit.targets.gt7 import light_projection
        boxes = derive_lamp_boxes_from_body(data, stats)
        data = light_projection.finalize(data, stats, hq=hq, root=root, boxes=boxes)
    if non_legacy:
        stats['aux_passes'] = compiler.verify_aux_passes(
            data, hq=hq, bbox_min=stats.get('bbox_min'), bbox_max=stats.get('bbox_max'),
            label=resource, cabin_floor=stats.get('cabin_floor'),
            proxy_box=stats.get('proxy_box'), caster_digest=stats.get('caster_digest'),
        )
    return data


def check_loose_model(data, stats, suffix, *, native):
    """Read back final relocated meshes and bindings, including the race lamps."""
    model = compiler.gt7_mdl4.parse_mdl4(data, None)
    if model.img_sep or model.mesh_sep:
        raise ValueError('Unexpected external resource')
    if stats.get('reverse_emitter'):
        from modkit.targets.gt7 import reverse_lights
        reverse_lights.verify(model, stats, projected='mdl4_lights' in stats, hq=suffix == 'hq/body')
    if stats.get('mdl4_lights', {}).get('projection_sha256'):
        from modkit.targets.gt7 import light_projection
        light_projection.verify(data, stats, hq=suffix == 'hq/body')
    if suffix == 'hq/body' and stats.get('signal_emitters'):
        from modkit.targets.gt7 import source_lights
        source_lights.verify(model, stats, donor_profile=stats.get('donor_profile'))
    for i in stats['geometry_cleanup']['live']:
        if suffix.endswith('/body'):
            ptr, = struct.unpack_from('<Q', data, model._mesh_tbl + i*128 + 112)
            nv, _, ni, _, _, size = struct.unpack_from('<6I', data, ptr)
            if nv > 65535 or size != ni*2:
                raise ValueError(f'Expected 16-bit body draw {suffix}/{i}')
        mesh = model.decode_mesh(i)
        if mesh is None or not np.isfinite(mesh.positions).all() or mesh.indices.max() >= len(mesh.positions):
            raise ValueError(f'Invalid {suffix} mesh {i}')
    if suffix == 'race/body':
        from modkit.targets.gt7.surface_audit import lamps
        lamps(model, stats, race=True)
        if native:
            for key in ('diffuse_atlas', 'ground_shadow'):
                image = stats[key]
                img_idx = model.txs3.descs[image['slot']].img_idx
                off, size, *_ = model.txs3.img_entries[img_idx]
                if hashlib.sha256(data[off:off+size]).hexdigest() != image['bc7_sha256']:
                    raise ValueError(f'Changed race image after relocation: {key}')
        stats['output_size'] = len(data)
        stats['over_project_budget'] = len(data) >= compiler.PROJECT_RACE_BODY_BUDGET
    return model


def compile_models(spec, index, vfs, runtime=None, *, suffixes=None, patch_lights: bool = True,
                   allow_unaudited_body: bool = False):
    root = Path(spec['ir_dir'])
    geom = root / 'geometry'
    args = (geom / 'exterior_textured.glb', geom / 'materials.json', *chassis_offsets(spec['phys']))
    wheel = geom / 'wheel_hq.glb'
    state = geom / 'states/wheel/race' / (spec['phys']['model_code'] + '.glb')
    prof = runtime.get('donor_profile') if runtime else None
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    if non_legacy and not allow_unaudited_body:
        from modkit.targets.gt7 import donor_profiles
        if prof.get('name') not in donor_profiles.BODY_REBUILD_AUDITED:
            raise ValueError(
                f"Donor body template {prof.get('name')!r} has unaudited material/FVF roles; "
                "use legacy_787b for body compilation (donor-matched runtime is valid only for "
                "CAR5/lamp metadata) or pass allow_unaudited_body=True for diagnostics"
            )
    for suffix in suffixes or ('hq/body', 'race/body', 'hq/wheel', 'race/wheel'):
        source = runtime[suffix] if runtime else vfs.read_node(vfs.lookup('car/0001/0102/' + suffix)[2])
        start = gt.mdl4_builder.extract_shader_runtime(source)['old_gpu_code_start']
        hq = suffix.startswith('hq/')
        if suffix.endswith('/body'):
            groups, paint = factory_paint.load_groups(root, index, suffix.split('/')[0])
            native = bool(paint.get('solid_slots')) or (spec['man']['quality_tier'] == 'premium')
            with tempfile.TemporaryDirectory() as tmp:
                inputs = args
                if native:
                    glb, meta, details = native_geometry(
                        root, suffix.split('/')[0], paint, Path(tmp),
                        reverse_lamps=non_legacy and spec['man'].get('source_gen') == 'gt5')
                    inputs = (glb, meta, *args[2:])
                panel_slots = paint.get('solid_slots',{}) if runtime and spec.get('dealer_colors') else {}
                atlas = AutomaticAtlas(inputs, groups, source_uv=native, source_root=root if runtime else None,
                                       panel_slots=panel_slots, race_lamps=native and not hq)
                atlas.native_lod = native
                if native:
                    atlas.reverse_sources = details['reverse_sources']
                    atlas.signal_sources = details['signal_sources']
                atlas.short_indices = True
                atlas.window_glass = hq
                if prof is not None:
                    atlas.donor_profile = prof
                data, stats = compile_loose_body(source, inputs, atlas, hq)
                if native:
                    if details['signal_rejected']:
                        stats['signal_rejected'] = details['signal_rejected']
                    stats['native_lod'] = dict(source=paint['source_sha256'], triangles=details['triangles_total'],
                                               base_channels=details['base_channels'], periods=atlas.periods,
                                               constant_rgb=details['constant_rgb'], weave_channels=details['weave_channels'],
                                               source_decals=details['source_decals'],
                                               packed_carbon_r_preview=details['packed_carbon_r_preview'],
                                               solid_slots=paint.get('solid_slots', {}))
            stats['paint_groups'] = paint.get('groups', [])
            stats['deferred_windows'] = sorted(atlas.deferred_windows)
            stats['deferred_ramps_as_diffuse'] = atlas.deferred
            if prof is not None:
                stats['donor_profile'] = prof
            data = finish_loose_body(source, data, stats, start, spec['label'] + '/' + suffix,
                                     hq=hq, runtime=runtime, native=native, panel_slots=panel_slots, root=root,
                                     patch_lights=False if non_legacy else None)
            if panel_slots:
                colors = solid_palette(root,suffix.split('/')[0],panel_slots)
                data = compiler.install_factory_rows(data,stats,colors,hq, donor_profile=prof)
                stats['dealer_indices'] = list(range(1,len(colors)+1))
            ctail = stats['diffuse_atlas'].get('controlled_tail', {})
            if ctail.get('stop'):
                from modkit.targets.gt7.stock_states import install_switch
                data, stats['brake'] = install_switch(
                    data, hq, donor_profile=prof,
                    released_slot=ctail.get('stop_released'),
                    braking_slot=ctail.get('stop_braking'),
                )
            if non_legacy:
                data = compiler.rebuild_body_vm(data, prof, hq=hq, stats=stats)
                if patch_lights:
                    from modkit.targets.gt7 import light_projection
                    boxes = derive_lamp_boxes_from_body(data, stats)
                    data = light_projection.finalize(data, stats, hq=hq, root=root, boxes=boxes)
        else:
            if hq:
                data, stats = compiler.compile_wheel_mdl4(source, wheel, source_shadows=True)
            else:
                data = compiler.compile_race_wheel_mdl4(source, wheel, state_path=state)
                stats = {}
            data, stats['geometry_cleanup'] = compiler.retire_wheel_geometry(source, data, start)
        data = compiler.retire_unused_car_images(data, spec['label'] + '/' + suffix, stats)
        if runtime and suffix.endswith('/wheel'):
            from modkit.targets.gt7.wheel_surfaces import bind
            data = bind(data, root, suffix.split('/')[0], stats, include_discs=True)
        check_loose_model(data, stats, suffix, native=native if suffix.endswith('/body') else False)
        yield suffix, data, stats




def main(argv: list[str] | None = None) -> None:
    from modkit.config import get_config
    from modkit.paths import binding_hashes, open_plaintext_vfs, resolve_output, sha256_file
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ir', type=Path)
    parser.add_argument('--color', type=int)
    parser.add_argument('--static-source', choices=['gt4'],
                        help='compile experimental static assemblies only, without vehicle allocation')
    parser.add_argument('--split-parts', action='store_true', help='probe separate body, wheel and CAR5 resources')
    parser.add_argument('--runtime-pack', type=Path)
    parser.add_argument('--plaintext-archive', type=Path,
                        help='plaintext PVFS input when --runtime-pack is not used')
    parser.add_argument('--out', type=Path, help='output directory')
    args = parser.parse_args(argv)
    if args.split_parts and not args.static_source:
        parser.error('--split-parts requires --static-source')
    if args.static_source:
        from modkit.targets.gt7.static_models import build_static
        runtime = args.runtime_pack or cfg.runtime.pack
        if not args.out or not runtime or args.color is not None or (args.plaintext_archive and not args.split_parts):
            parser.error('Use --out and a runtime pack without --color. Table probes require --split-parts.')
        tables = open_plaintext_vfs(cfg, args.plaintext_archive) if args.plaintext_archive else None
        build_static(args.ir, args.out, runtime, cfg, parts=args.split_parts, table_vfs=tables)
        print('Static inspection only, no vehicle allocation:', args.out)
        return
    registry = json.loads((cfg.registry.dir / 'id_allocations.json').read_text(encoding='utf-8'))
    spec = load_vehicle(args.ir, registry)
    index = spec['default_color'] if args.color is None else args.color
    if args.out is not None:
        out = resolve_output(args.out, args.out, cfg, label='single output')
    else:
        out = cfg.build.dir / 'single' / spec['ir_key'] / str(index)
        out = cfg.ensure_output_path(out, label='single output')
        if args.runtime_pack or args.plaintext_archive:
            out = out / 'shared-runtime'
    report = dict(uid=spec['man']['museum_uid'], color=index, wheels=wheel_specs(args.ir.resolve()),
                  scope='loose models only', physics_gaps=physics_gaps(spec['phys']), files={})
    report['deferred_scene_issues'] = audit_scenes(spec)
    print('Unresolved physics:', report['physics_gaps'], 'Deferred mesh issues:', len(report['deferred_scene_issues']))
    if args.runtime_pack:
        from modkit.targets.gt7 import runtime_pack
        runtime = runtime_pack.load(args.runtime_pack, *binding_hashes(cfg))
        report['runtime_pack_sha256'] = sha256_file(args.runtime_pack)
        models = list(compile_models(spec, index, None, runtime))
    else:
        vfs = open_plaintext_vfs(cfg, args.plaintext_archive)
        models = list(compile_models(spec, index, vfs))
    for suffix, data, stats in models:
        path = out / suffix
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise IOError(path)
        report['files'][suffix] = dict(sha256=digest, size=len(data), stats=stats)
        print(suffix, len(data), digest[:12])
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
