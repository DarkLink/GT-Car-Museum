# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Build an inline GT5 cockpit using the GT7 interior rendering program."""
import hashlib
import json
import struct

import numpy as np
from PIL import Image

from modkit.frontends.gt5.mdl3 import Mdl3ModelSet
from modkit.frontends.gt5.txs3_ps3 import parse_txs3_entries, decode_txs3_entry
from modkit.targets.gt7 import compile_gt7 as gt, surface_routes
from modkit.targets.gt7.body_textures import _append_bc7

compiler = gt.mdl4_compiler


def _axis_quaternion(axis):
    # GT7 steering rotates around local +X. Align it with the CAR5 column.
    axis = np.asarray(axis, dtype=float)
    if not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1.) > .01 or axis[2] <= 0:
        raise ValueError('Invalid steering column')
    x, y, z = axis / np.linalg.norm(axis)
    q = np.array([0., -z, y, 1.+x])
    return q / np.linalg.norm(q)


def _bone_pose_offset(mdl, name):
    """Address the named bone in its own skeleton. Slot numbers are model-local."""
    data = mdl.data
    skel, = struct.unpack_from('<Q', data, 0x120)
    table, = struct.unpack_from('<Q', data, skel+0x10)
    bone = mdl.bones_by_name[name]
    row = table+0x80*bone.index
    if (not 0 < skel < table <= row < struct.unpack_from('<I', data, 8)[0]-0x7f
            or struct.unpack_from('<h', data, row+4)[0] != bone.parent
            or any(struct.unpack_from('<h', data, row+k)[0] != bone.draw_slot for k in (10,106))
            or struct.unpack_from('<7f', data, row+64) != (*bone.quat, *bone.pivot)):
        raise ValueError(f'Unexpected skeleton layout for {name}')
    return row+64


def _shared_bones(body, cabin):
    for name, parent in (('steering', 0), ('PELVIS', -1)):
        if name == 'PELVIS' and name not in body.bones_by_name:
            continue
        src = cabin.bones_by_name[name]
        dst = body.bones_by_name[name]
        if src.parent != parent or dst.parent != parent or src.kind != dst.kind:
            raise ValueError(f'Incompatible {name} bone spaces')
        yield name, src, dst


def validate_body_pose(body, cabin):
    for name, src, dst in _shared_bones(body, cabin):
        if src.pivot != dst.pivot or src.quat != dst.quat:
            raise ValueError(f'Body and cockpit disagree on {name} bind pose')


def pose_mismatch(body, cabin, *, tolerance=1e-5):
    """Return shared steering/pelvis bones whose bind poses differ."""
    body_bones = getattr(body, 'bones_by_name', {})
    cabin_bones = getattr(cabin, 'bones_by_name', {})
    result = {}
    for name in ('steering', 'PELVIS'):
        src, dst = cabin_bones.get(name), body_bones.get(name)
        if src is None or dst is None:
            continue
        dp = float(np.linalg.norm(np.subtract(src.pivot, dst.pivot)))
        dq = float(np.max(np.abs(np.subtract(src.quat, dst.quat))))
        if dp > tolerance or dq > tolerance:
            result[name] = dict(pivot_delta_mm=round(dp * 1000, 3),
                                quat_delta=round(dq, 6))
    return result


def _align_steering_bone_index(buf: bytearray, target_index: int) -> dict | None:
    """Move ``steering`` bone to ``target_index`` so body and interior indices agree.

    GT7's cockpit view resolves the steering pivot from ``race/body`` by bone
    index (e.g. 787B-based ``interior`` expects ``steering`` at index 1, whereas
    ``m4_14`` stores ``wiper_L`` at index 1 and ``steering`` at index 11).
    Rotating ``[target_index .. src_index]`` keeps strict topological order
    (``parent < index``) when ``steering`` is a direct child of ``bone_0``.
    """
    mdl = compiler.gt7_mdl4.parse_mdl4(bytes(buf))
    src_bone = mdl.bones_by_name.get('steering')
    if src_bone is None or src_bone.index == target_index:
        return None
    src_idx = int(src_bone.index)
    target_index = int(target_index)
    if not (0 < target_index < src_idx) or src_bone.parent != 0:
        raise ValueError(
            f'Cannot safely reindex steering bone {src_idx} (parent={src_bone.parent}) to {target_index}'
        )
    skel_off = struct.unpack_from('<Q', buf, 0x120)[0]
    p128_off = struct.unpack_from('<Q', buf, 0x128)[0]
    bc, _nc = struct.unpack_from('<II', buf, skel_off + 8)
    p_bones = struct.unpack_from('<Q', buf, skel_off + 0x10)[0]
    p_names = struct.unpack_from('<Q', buf, skel_off + 0x20)[0]
    if p128_off - p_names != bc * 8:
        raise ValueError(
            f'Unexpected skeleton name table span: {p128_off - p_names} != {bc * 8}'
        )
    if not (0 < skel_off < p_bones < p_names < p128_off <= len(buf)):
        raise ValueError('Invalid skeleton table bounds')

    old_to_new = {i: i for i in range(bc)}
    old_to_new[src_idx] = target_index
    for i in range(target_index, src_idx):
        old_to_new[i] = i + 1

    orig_records = [bytes(buf[p_bones + i * 0x80 : p_bones + (i + 1) * 0x80]) for i in range(bc)]
    for old_i, rec in enumerate(orig_records):
        new_i = old_to_new[old_i]
        dst = p_bones + new_i * 0x80
        buf[dst : dst + 0x80] = rec
        # Remap signed int16 parent / first_child / next_sibling links.
        for field_off in (4, 6, 8):
            val = struct.unpack_from('<h', buf, dst + field_off)[0]
            if val >= 0:
                if val >= bc:
                    raise ValueError(f'Bone link out of range: bone {new_i}+{field_off}={val}')
                struct.pack_into('<h', buf, dst + field_off, old_to_new[val])

    # Remap all bc (str_off, bone_idx) name entries while preserving string order.
    for k in range(bc):
        bi_off = p_names + k * 8 + 4
        old_bi = struct.unpack_from('<I', buf, bi_off)[0]
        if old_bi >= bc:
            raise ValueError(f'Bone name entry {k} index {old_bi} out of range ({bc})')
        struct.pack_into('<I', buf, bi_off, old_to_new[old_bi])

    check = compiler.gt7_mdl4.parse_mdl4(bytes(buf))
    if check.bones[target_index].name != 'steering':
        raise ValueError(f'Steering bone reindex failed: bones[{target_index}]={check.bones[target_index].name!r}')
    if not all(b.parent < b.index for b in check.bones):
        raise ValueError('Steering bone reindex violated topological parent ordering')
    return {'from': src_idx, 'to': target_index}


def bind_body_pose(data, cabin):
    """Keep race/body, hq/body and interior in the same bind space and bone index."""
    out = bytearray(data)
    changes = {}
    cabin_steer = cabin.bones_by_name.get('steering')
    if cabin_steer is not None:
        reindexed = _align_steering_bone_index(out, cabin_steer.index)
        if reindexed is not None:
            changes['steering_reindexed'] = reindexed
    body = compiler.gt7_mdl4.parse_mdl4(bytes(out))
    for name, src, dst in _shared_bones(body, cabin):
        off = _bone_pose_offset(body, name)
        struct.pack_into('<7f', out, off, *src.quat, *src.pivot)
        changes[name] = dict(slot=dst.draw_slot, offset=off,
                             delta_mm=round(float(np.linalg.norm(np.subtract(src.pivot, dst.pivot))*1000), 3))
    result = bytes(out)
    validate_body_pose(compiler.gt7_mdl4.parse_mdl4(result), cabin)
    return result, changes


def _find_source_asset(root, inv, rel_gt5, suffix_gt6):
    """Locate a source asset in either GT5 nested layout or GT6 flat ``__`` layout."""
    gt5_path = root/'source'/rel_gt5
    if gt5_path.is_file():
        return gt5_path, rel_gt5
    for name in sorted(inv.get('files', ())):
        if name.endswith(suffix_gt6):
            cand = root/'source'/name
            if cand.is_file():
                return cand, name
    raise FileNotFoundError(f'Missing cockpit source asset ({rel_gt5} / *{suffix_gt6})')


def _source_pose(root, inv):
    rel = 'car/info/' + str(inv.get('model_code', ''))
    path, key = _find_source_asset(root, inv, rel, '__info')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != inv['files'][key]['sha256']:
        raise ValueError('Stale cockpit driver data')
    offset, = struct.unpack_from('>I', raw, 104)
    return struct.unpack_from('>43f', raw, offset)


def _bind_pose(out, mdl, pose):
    for name, slot, xyz in [('steering', 22, pose[:3]), ('PELVIS', 3, pose[13:16])]:
        bone = mdl.bones_by_name[name]
        if bone.draw_slot != slot:
            raise ValueError('Unexpected cockpit bone slot')
        at = _bone_pose_offset(mdl, name)+16
        struct.pack_into('<3f', out, at, *xyz)
        if name == 'steering':
            struct.pack_into('<4f', out, at-16, *_axis_quaternion(pose[3:6]))


# GT5's mirror surfaces are local to their own translation commands. Group,
# VM selector, destination slot and the corresponding CAR5 anchor stay paired.
_MIRRORS = {'GTBE_ROOM_MIRROR': (0x43, 75, 34),
            'GTBE_LEFT_SIDE_MIRROR': (0x44, 79, 37),
            'GTBE_RIGHT_SIDE_MIRROR': (0x45, 80, 40)}


def _mirror_program(code, selector):
    if code == b'\0':
        return None
    if (len(code) >= 25 and (len(code) - 1) % 24 == 0 and code[-1] == 0
            and code[:2] == b'\x0e\x12'
            and code[14:19] == bytes((14, 6, selector, 0x3c, 0))
            and code[22:24] == b'\x0f\x0f'):
        shift = np.array(struct.unpack_from('>3f', code, 2), dtype=np.float32)
        if not np.isfinite(shift).all():
            raise ValueError('Invalid GT6 mirror position')
        return code[19], shift
    if (len(code) != 23 or code[:2] != b'\x0e\x12'
            or code[14:18] != bytes((14, 6, selector, 59)) or code[20:] != b'\x0f\x0f\0'):
        raise ValueError('Unsupported GT5 mirror draw program')
    shift = np.array(struct.unpack_from('>3f', code, 2), dtype=np.float32)
    if not np.isfinite(shift).all():
        raise ValueError('Invalid GT5 mirror position')
    return code[18], shift


def _source_mirrors(src, pose, *, pmsh_map=None, stream_packs=None):
    mirrors = {}
    for k in range(src.model_cnt):
        p, index = struct.unpack_from('>II', src.data, src.p_mnames+k*8)
        group = src.data[p:src.data.index(b'\0', p)].decode('ascii')
        if group not in _MIRRORS:
            continue
        selector, slot, anchor = _MIRRORS[group]
        row = src.p_models+index*48
        count, box, vm, length = struct.unpack_from('>4I', src.data, row+16)
        draw = _mirror_program(src.data[vm:vm+length], selector)
        if draw is None:
            continue
        i, shift = draw
        if (count != 8 or slot in mirrors or not box
                or not np.allclose(shift, pose[anchor:anchor+3], atol=.001)):
            raise ValueError(f'Inconsistent GT5 mirror placement in {group}')
        mesh = (pmsh_map.get(i) if pmsh_map else None) or src.decode_mesh(i)
        if mesh is None:
            raise ValueError('Missing GT5 mirror surface')
        xyz = mesh.positions+shift
        sphere = np.frombuffer(src.data, '>f4', 4, row).astype('<f4')
        corners = np.frombuffer(src.data, '>f4', 24, box).astype('<f4').reshape(8, 3)
        if (not np.isfinite(corners).all() or not np.isfinite(sphere).all()
                or np.max(np.linalg.norm(xyz-sphere[1:], axis=1)) > sphere[0]+.001):
            raise ValueError(f'Mirror outside source bounds in {group}')
        fvf = src.fvfs[mesh.fvf_idx]
        color = fvf.get_attr(('colorSet1',))
        red = None
        if color:
            nv, vb = struct.unpack_from('>II', src.data, src.p_meshes+i*48+8)
            buf = src.data
            if not vb and stream_packs:
                pb = stream_packs[0]
                pn, pp = struct.unpack_from('>H2xI', pb, 0x14)
                for ei in range(pn):
                    mi, vb_off, *_ = struct.unpack_from('>8I', pb, pp + ei * 32)
                    if mi == i:
                        vb = vb_off
                        buf = pb
                        break
            if color.dtype != 4 or color.count != 4 or nv != len(xyz) or not vb:
                raise ValueError('Unsupported GT5 mirror color stream')
            red = np.ndarray((nv,), 'u1', buffer=buf, offset=vb+color.offset, strides=(fvf.stride,))
        mirrors[slot] = (i, (xyz, mesh.normals, mesh.uvs, mesh.indices.reshape(-1)), sphere, corners, red)
    return mirrors


def _model_row(mdl, group):
    table, = struct.unpack_from('<Q', mdl.data, 0xd8)
    return table+88*mdl.models[group]


def _room_program(template, mdl):
    """Put draw 80 in the empty room pass. No renumbering of subsequent draws."""
    room = _model_row(mdl, 'GTBE_ROOM_MIRROR')
    side = _model_row(mdl, 'GTBE_LEFT_SIDE_MIRROR')
    shadow = _model_row(mdl, 'GTBE_INTERIOR_SHADOW')
    vm, box = struct.unpack_from('<QQ', template, room+64)
    side_vm, = struct.unpack_from('<Q', template, side+64)
    start, = struct.unpack_from('<Q', template, shadow+64)
    size, = struct.unpack_from('<I', template, shadow+24)
    tail = bytes.fromhex('3e 19 00 3b 4b 00 50 00 0f 47 00')
    dst, src = (mdl._mesh_tbl+slot*128 for slot in (75, 79))
    bounds, = struct.unpack_from('<Q', template, dst+88)
    if (box or not bounds or not start+size <= vm <= side_vm-6
            or any(template[vm:side_vm]) or size != 66
            or template[start+size-len(tail):start+size] != tail
            or template[side_vm:side_vm+6] != bytes.fromhex('3b 4f 00 51 00 00')
            or struct.unpack_from('<I', template, src+8)[0] != 17):
        raise ValueError('Unknown room mirror runtime')
    out = bytearray(template)
    # Slot 75 held an unused template wiper shadow. The GT5 shadow is
    # supplied separately. Preserve all per-mesh pointers and model hashes.
    out[start+size-len(tail):start+size] = b'\x47'+bytes(len(tail)-1)
    struct.pack_into('<I', out, shadow+24, size-9)
    struct.pack_into('<f', out, shadow+48, 5.)
    out[dst:dst+40] = template[src:src+40]
    out[room:room+56] = template[side:side+56]
    struct.pack_into('<Q', out, room+72, bounds)
    out[vm:vm+6] = bytes.fromhex('3b 4b 00 50 00 00')
    return bytes(out)


def _live_programs(out, mdl, live):
    """Skip disabled draws entirely. A zero-sized draw still binds resources."""
    declared = set()
    ids = set()
    for group in mdl.models:
        row = _model_row(mdl, group)
        size, = struct.unpack_from('<I', out, row+24)
        vm, _, aux = struct.unpack_from('<QQQ', out, row+64)
        if size == 1:
            continue
        draws = [d for d in mdl.walk_model_vm(group) if d.mesh_idx in live]
        for d in draws:
            if d.mesh_idx in declared or d.mat_idx in ids:
                raise ValueError('Ambiguous cockpit draw')
            declared.add(d.mesh_idx)
            ids.add(d.mat_idx)
        if not draws:
            # Native absent-model record. Keep its name/hash and command address.
            if aux:
                raise ValueError('Cannot drop a cockpit entry table')
            struct.pack_into('<I4f', out, row, 0xc0, 0., 0., 0., 0.)
            struct.pack_into('<IIf', out, row+40, 0, 0, 0.)
            struct.pack_into('<Q', out, row+72, 0)
            code = b'\0'
        else:
            code = _draw_stream(draws, group)
            if group == 'GTBE_INTERIOR':
                # The fourth pass is addressed relative to the start of the VM.
                if not aux or struct.unpack_from('<I', out, row+40)[0] != 4:
                    raise ValueError('Missing cockpit entry table')
                first, a, b, fourth = struct.unpack_from('<4i', out, aux)
                tail = out[vm+fourth:vm+size]
                if ((first, a, b) != (0,-1,-1)
                        or tail != bytes.fromhex('46 5c0000 5c0100 5c0200 5c0300 47 00')
                        or not out[vm:vm+size].startswith(b'\x46\x55'+compiler.gt7_mdl4.COCKPIT_SETUP_PAYLOAD)):
                    raise ValueError('Unknown cockpit passes')
                struct.pack_into('<I', out, aux+12, len(code))
                code += tail
            elif aux:
                raise ValueError('Unexpected auxiliary pass table')
            struct.pack_into('<f', out, row+48, float(len(draws)))
        if len(code) > size:
            raise ValueError(f'Insufficient VM capacity for {group}')
        out[vm:vm+size] = code+bytes(size-len(code))
        struct.pack_into('<I', out, row+24, len(code))
    if declared != set(live):
        raise ValueError('Missing cockpit draw')


def _draw_stream(draws, group):
    # 0x3B's second operand is the original draw ID. Keep IDs stable across
    # passes, including runs with no moving display or no outer mirrors.
    scoped = group in ('GTBE_INTERIOR', 'GTBE_INTERIOR_SHADOW')
    main = group == 'GTBE_INTERIOR'
    code = bytearray(b'\x46' if scoped else b'')
    if main:
        code.extend(b'\x55'+compiler.gt7_mdl4.COCKPIT_SETUP_PAYLOAD)
    active = -1
    for d in draws:
        if d.bone_slot != active:
            if active >= 0:
                code.append(0x0f)
            active = d.bone_slot
            if active >= 0:
                if not scoped or active != 22:
                    raise ValueError('Unexpected moving cockpit group')
                if main:
                    code.extend(b'\x35\x1c\x00')
                code.extend(struct.pack('<BH', 0x3e, active))
        code.extend(struct.pack('<BHH', 0x3b, d.mesh_idx, d.mat_idx))
    if active >= 0:
        code.append(0x0f)
    if scoped:
        code.append(0x47)
    code.append(0)
    return bytes(code)


def validate_programs(mdl, live):
    """Verify reachable slots, original pass dispatch and bounds after packing."""
    slots = set()
    draw_ids = set()
    for group in mdl.models:
        row = _model_row(mdl, group)
        data = mdl.data
        vm, bb, aux = struct.unpack_from('<QQQ', data, row+64)
        size, = struct.unpack_from('<I', data, row+24)
        if size == 1:
            if data[vm] or bb or aux or struct.unpack_from('<I', data, row)[0] != 0xc0:
                raise ValueError('Invalid empty model '+group)
            continue
        draws = mdl.walk_model_vm(group)
        if not draws or struct.unpack_from('<f', data, row+48)[0] != len(draws):
            raise ValueError('Invalid cockpit draw count '+group)
        prefix = _draw_stream(draws, group)
        if aux:
            start, = struct.unpack_from('<I', data, aux+12)
            if start != len(prefix) or data[vm+start:vm+size] != bytes.fromhex('46 5c0000 5c0100 5c0200 5c0300 47 00'):
                raise ValueError('Invalid fourth pass')
        elif size != len(prefix):
            raise ValueError('Invalid cockpit program length')
        if data[vm:vm+len(prefix)] != prefix:
            raise ValueError('Unexpected cockpit program')
        radius, *center = struct.unpack_from('<4f', data, row+4)
        corners = np.frombuffer(data, '<f4', 24, bb).reshape(8,3)
        for d in draws:
            i = d.mesh_idx
            if i in slots or i not in live or d.mat_idx in draw_ids:
                raise ValueError('Stale or repeated cockpit draw')
            slots.add(i)
            draw_ids.add(d.mat_idx)
            p = mdl.decode_mesh(i).positions
            if (not np.all(np.linalg.norm(p-center, axis=1) <= radius+.001)
                    or not np.all((corners.min(0)-.001 <= p) & (p <= corners.max(0)+.001))):
                raise ValueError(f'Cockpit outside {group} bounds')
    if slots != set(live):
        raise ValueError('Unreachable cockpit draw')


def _write_model_bounds(out, mdl, group, points=None, *, bounds=None):
    """Replace the model-level sphere and eight corners, separately from mesh bounds."""
    row = _model_row(mdl, group)
    ptr, = struct.unpack_from('<Q', out, row+72)
    if not 0 < ptr <= struct.unpack_from('<I', out, 8)[0]-96:
        raise ValueError(f'Missing model bounds for {group}')
    if bounds is None:
        lo, hi = points.min(0), points.max(0)
        center = (lo+hi)*.5
        radius = np.linalg.norm(points-center, axis=1).max()
        sphere = np.r_[radius, center]
        corners = np.array([(x,y,z) for x in (hi[0],lo[0])
                            for y,z in ((lo[1],hi[2]), (lo[1],lo[2]),
                                        (hi[1],lo[2]), (hi[1],hi[2]))])
    else:
        sphere, corners = bounds
    struct.pack_into('<4f', out, row+4, *sphere)
    out[ptr:ptr+96] = corners.astype('<f4').tobytes()


def _finish_groups(out, mdl, geometry, passes, mirrors):
    grouped = {}
    for i, chunk in geometry.items():
        group = passes[i][0] if i in passes else 'GTBE_INTERIOR'
        grouped.setdefault(group, []).append(chunk[0])
        if group == 'CAR_WINDOW_STENCILS':
            grouped['GTBE_INTERIOR'].append(chunk[0])
    for group, points in grouped.items():
        if group not in _MIRRORS:
            if group == 'CAR_WINDOW_STENCILS':
                points = grouped['GTBE_INTERIOR']
            _write_model_bounds(out, mdl, group, np.vstack(points))
            continue
        slot = _MIRRORS[group][1]
        _, _, sphere, corners, red = mirrors[slot]
        _write_model_bounds(out, mdl, group, bounds=(sphere, corners))
        if red is not None:
            off = mdl._mesh_tbl+128*slot
            fmt, = struct.unpack_from('<I', out, off+8)
            fvf = mdl.fvfs[fmt]
            if fvf.stride1 != 20 or not any(a.name == 'R1' and a.offset == 12
                                            and a.dtype == 1 and a.norm for a in fvf.attrs):
                raise ValueError('Unexpected mirror vertex layout')
            desc, = struct.unpack_from('<Q', out, off+112)
            vb, = struct.unpack_from('<Q', out, desc+24)
            np.ndarray((len(red),), 'u1', buffer=out, offset=vb+12, strides=(20,))[:] = red


def _window_slot(xyz):
    # GT5 WET panes have complete contours, even when dry glass is not drawn.
    # Only the windscreen crosses the centre line ahead of the driver.
    lo, hi = xyz.min(0), xyz.max(0)
    return 96 if lo[0] < 0 < hi[0] and hi[2] < 0 else 21


def _occlusion_storage(out, mdl, vs, size):
    """Grow CPU storage into a retired GPU vertex span without moving shaders or images."""
    vb, ib, old_vs, old_size = _cpu_buffers(mdl, 81)
    if vs <= old_vs and size <= old_size:
        return vb, ib
    gpu, = struct.unpack_from('<I', out, 8)
    txs, shs = struct.unpack_from('<QQ', out, 0x108)
    bases = (24, txs+48, shs+24)
    if (out[txs:txs+4] != b'3SXT' or out[shs:shs+4] != b'2SHS'
            or any(struct.unpack_from('<Q', out, k)[0] != gpu for k in bases)):
        raise ValueError('Inconsistent cockpit GPU bases')
    # Preserve alignment of all GPU resources relative to the split.
    ib = compiler.align_up(gpu+vs, 16)
    split = gpu + compiler.align_up(ib+size-gpu, 16384)
    if split >= len(out) or any(out[gpu:split]):
        raise ValueError('No unused prefix for cockpit CPU storage')
    # Only the disabled first VB may refer to the prefix. Reject new runtimes
    # with unknown aliases instead of guessing at relocation fields.
    pointers = np.frombuffer(out, '<u8', count=gpu//8)
    refs = set(np.flatnonzero((pointers >= gpu) & (pointers < split))*8)
    p3, = struct.unpack_from('<Q', out, mdl._mesh_tbl+112)
    count, count2, ni, _, capacity, _, start, end = struct.unpack_from('<6IQQ', out, p3)
    if (refs != {*bases, p3+24} or count or count2 or ni or start != gpu
            or not split < start+capacity <= end):
        raise ValueError('Unsafe cockpit CPU expansion')
    struct.pack_into('<I', out, p3+16, capacity-(split-gpu))
    struct.pack_into('<Q', out, p3+24, split)
    for addr in bases:
        struct.pack_into('<Q', out, addr, split)
    struct.pack_into('<II', out, 8, split, len(out)-split)
    return gpu, ib


def steering_bounds(points):
    """Use the actual rotating assembly, including a moving display if present."""
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3
            or not np.isfinite(points).all() or np.any(np.ptp(points, axis=0) <= 0)):
        raise ValueError('Invalid steering geometry')
    return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]


def bind_steering_box(info, bounds):
    out = bytearray(info)
    compiler._write_part_box(out, b'STEERING_BB', *bounds)
    return bytes(out)


def validate_layout(mdl, live):
    """Audit the final binary independently of the source bucket sizes."""
    split, gpu_size = struct.unpack_from('<II', mdl.data, 8)
    txs, shs = struct.unpack_from('<QQ', mdl.data, 0x108)
    if (split+gpu_size != len(mdl.data)
            or any(struct.unpack_from('<Q', mdl.data, k)[0] != split
                   for k in (24, txs+48, shs+24))):
        raise ValueError('Incorrect cockpit split')
    for i in range(mdl._mesh_cnt):
        off = mdl._mesh_tbl + 128*i
        desc, ranges = struct.unpack_from('<QQ', mdl.data, off+112)
        a, b = struct.unpack_from('<HH', mdl.data, off+56)
        if i not in live:
            if (desc and any(struct.unpack_from('<3I', mdl.data, desc))) or (
                    ranges and any(mdl.data[ranges:ranges+16*max(1,a+b)])):
                raise ValueError(f'Stale cockpit draw {i}')
            continue
        fmt, = struct.unpack_from('<I', mdl.data, off+8)
        fvf = mdl.fvfs[fmt]
        n, n2, ni, _, vs, size, vb, ib = struct.unpack_from('<6IQQ', mdl.data, desc)
        if (not n or n != n2 or n > 65535 or not ni or ni % 3
                or (vs, size) != (n*fvf.stride1, ni*2)
                or {attr.stream for attr in fvf.attrs} != {0}
                or struct.unpack_from('<II', mdl.data, off+24) != (0,0)
                or struct.unpack_from('<6I', mdl.data, off+40) != (4,65536,ni,4,65536,ni)
                or struct.unpack_from('<4I', mdl.data, ranges) != (0,0,ni,0)):
            raise ValueError(f'Inconsistent single-stream draw {i}')
        if i == 81:
            _cpu_buffers(mdl, i)
        elif not split <= vb < vb+vs <= ib < ib+size <= len(mdl.data):
            raise ValueError(f'Invalid cockpit GPU buffer {i}')
    if 81 in live:
        cpu, depth = (mdl.decode_mesh(i) for i in (81,82))
        if not (np.array_equal(cpu.positions, depth.positions)
                and np.array_equal(cpu.indices, depth.indices)):
            raise ValueError('CPU occlusion and GPU depth differ')


def _cpu_buffers(mdl, slot):
    base = mdl._mesh_tbl + 128*slot
    flags, _, fvf = struct.unpack_from('<3I', mdl.data, base)
    p3, = struct.unpack_from('<Q', mdl.data, base+112)
    vs, size, vb, ib = struct.unpack_from('<IIQQ', mdl.data, p3+16)
    gpu, = struct.unpack_from('<I', mdl.data, 8)
    if (flags != 0x1000000 or mdl.fvfs[fvf].stride1 != 12
            or vs % 12 or size % 6 or not 0 < vb < vb+vs <= ib < ib+size <= gpu):
        raise ValueError('Unknown CPU occluder layout')
    return vb, ib, vs, size


def _decode_interior_tex(raw, entries, tid, packs):
    """Decode a texture from split GT6 ``interior_s`` packs by explicit ``tid``, else inline."""
    if packs:
        entry = entries[tid]
        for dec in packs:
            if len(dec) < 0x20:
                continue
            n_tex_dir = struct.unpack_from('>H', dec, 0x16)[0]
            p_tex_tbl = struct.unpack_from('>I', dec, 0x1C)[0]
            if n_tex_dir <= 0 or p_tex_tbl <= 0 or p_tex_tbl + n_tex_dir * 16 > len(dec):
                continue
            for di in range(n_tex_dir):
                entry_tid, data_off = struct.unpack_from('>II', dec, p_tex_tbl + di * 16)
                if entry_tid == entry.index and 0 < data_off and data_off + entry.data_size <= len(dec):
                    from dataclasses import replace as dc_replace
                    return decode_txs3_entry(dec, dc_replace(entry, data_off=data_off))
    return decode_txs3_entry(raw, entries[tid])


def build(root, template, *, display=None, window_panes=None):
    screens_by_slot = {}
    auxiliary = {}
    passes = {21: ('CAR_WINDOW_STENCILS', -1), 96: ('CAR_WINDOW_STENCILS', -1),
              81: ('GTBE_OCCLUSION_MAIN', -1), 82: ('GTBE_INTERIOR_DEPTH', -1), 74: ('GTBE_INTERIOR_SHADOW', -1),
              78: ('GTBE_INTERIOR_SHADOW', 22)}
    inv = json.loads((root/'source_inventory.json').read_text('utf8'))
    rel = 'car/interior/' + str(inv.get('model_code', ''))
    asset_path, path = _find_source_asset(root, inv, rel, '__interior')
    raw = asset_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != inv['files'][path]['sha256']:
        raise ValueError('Stale source cockpit')
    src = Mdl3ModelSet(raw, textured=True)
    src.source_uv = True
    is_pmsh = b'PMSH' in raw
    pmsh_map = {}
    stream_packs = []
    if is_pmsh:
        try:
            int_s_path, int_s_key = _find_source_asset(
                root, inv, 'car/interior_s/' + str(inv.get('model_code', '')), '__interior_s'
            )
        except FileNotFoundError:
            int_s_path = int_s_key = None
        if int_s_path is not None:
            raw_s = int_s_path.read_bytes()
            if hashlib.sha256(raw_s).hexdigest() != inv['files'][int_s_key]['sha256']:
                raise ValueError('Stale source cockpit stream')
            from modkit.frontends.gt6.mdl3_gt6 import decode_body_s_meshes, decompress_body_s_packs
            stream_packs = [buf for _, buf in decompress_body_s_packs(raw, raw_s)]
            _pm, _pms, _ = decode_body_s_meshes(
                raw, stream_packs[0], exclude_proxies=False, extra_packs=stream_packs[1:]
            )
            pmsh_map = {dm.mesh_idx: dm for dm in _pms}
            for mi in range(src.mesh_cnt):
                if mi not in pmsh_map:
                    dm = src.decode_mesh(mi)
                    if dm is not None:
                        pmsh_map[mi] = dm
            # GT6 split interior_s packs store explicit (n_sub==0) depth/shadow/mirror meshes
            # as (mesh_idx, vb_off, ib_off, bbox_off, ..., n_sub=0) in pack[0].
            if stream_packs and len(stream_packs[0]) >= 0x20:
                from modkit.frontends.gt5.mdl3 import DecodedMesh, _compute_smooth_normals
                pb = stream_packs[0]
                pn, pp = struct.unpack_from('>H2xI', pb, 0x14)
                if 0 < pn and 0 < pp and pp + pn * 32 <= len(pb):
                    for ei in range(pn):
                        mi, vb_off, ib_off, _bb, _lod, p_spu, _nxt, n_sub = struct.unpack_from('>8I', pb, pp + ei * 32)
                        if n_sub or p_spu or mi in pmsh_map or mi >= src.mesh_cnt:
                            continue
                        mv = struct.unpack_from('>12I', raw, src.p_meshes + mi * 0x30)
                        fvf_i, mat_i = mv[0] & 0xFFFF, (mv[1] >> 16) & 0xFFFF
                        nv, ni = mv[2], mv[5]
                        if not (nv and ni and fvf_i < len(src.fvfs)):
                            continue
                        fvf = src.fvfs[fvf_i]
                        if not (0 < vb_off and vb_off + nv * fvf.stride <= len(pb) and 0 < ib_off and ib_off + ni * 2 <= len(pb)):
                            continue
                        pos_attr = fvf.get_attr(('position',))
                        if pos_attr is None or pos_attr.dtype != 2:
                            continue
                        vbytes = np.frombuffer(pb, dtype=np.uint8, count=nv * fvf.stride, offset=vb_off).reshape(nv, fvf.stride)
                        pos = np.ascontiguousarray(vbytes[:, pos_attr.offset : pos_attr.offset + 12]).view('>f4').reshape(nv, 3).astype(np.float32)
                        idx = np.frombuffer(pb, dtype='>u2', count=ni, offset=ib_off).astype(np.uint32)
                        if not np.isfinite(pos).all() or (len(idx) and idx.max() >= nv):
                            continue
                        pmsh_map[mi] = DecodedMesh(
                            mesh_idx=mi,
                            name=src.mesh_names.get(mi, f'mesh_{mi}'),
                            mat_idx=mat_i,
                            fvf_idx=fvf_i,
                            positions=pos,
                            normals=_compute_smooth_normals(pos, idx),
                            uvs=np.zeros((nv, 2), dtype=np.float32),
                            indices=idx,
                            bbox_min=tuple(float(x) for x in pos.min(0)),
                            bbox_max=tuple(float(x) for x in pos.max(0)),
                        )
        else:
            from modkit.frontends.gt6.mdl3_gt6 import decode_inline_pmsh_mdl3
            _pm, _pms, _ = decode_inline_pmsh_mdl3(raw, exclude_proxies=False)
            pmsh_map = {dm.mesh_idx: dm for dm in _pms}
    materials = src._parse_materials_summary(all_shapes=True)
    entries = parse_txs3_entries(raw, src.p_txs3)
    draws, deferred, gauges, steering = {}, {}, [], {}
    from modkit.targets.gt7 import source_surfaces as surfaces, cabin_light
    flat = surfaces.InteriorAtlas()
    relief = surfaces.InteriorAtlas(512)
    normals = surfaces.InteriorAtlas(512)
    mapped = {}
    normal_maps = {}
    keys, bindings = {}, {}
    lighting = {}

    def _is_explicit_display(mi, parts):
        return bool(display and (mi == display.get('face') or 'LCD' in parts
                                 or 'METER_INTERIOR_FLASH' in parts
                                 or 'SHIFT_LUMP' in parts
                                 or 'FL_SPEED_DIGIT_STR_' in parts
                                 or any(t.startswith('GT_EXT_METER') for t in parts)))

    display_mats = set()
    display_uv_bounds = {}
    display_uv_scales = {}
    if display:
        for _i, _name in sorted(src.mesh_names.items()):
            _parts = _name.upper().split('|')
            if _parts[1] != 'GTBE_INTERIOR':
                continue
            if _i in display.get('mask_meshes', []):
                continue
            if any(t in _parts for t in ('GT_INTERIOR_WINDOW', 'GT_NIGHT', 'GT_BRAKE_ON', 'WET')):
                continue
            if compiler._window_surface(_name):
                continue
            if any(t.startswith(('GTM_SUSPENSION_', 'GTM_DISK_', 'GT_CUSTOM_CALIPER_')) for t in _parts):
                continue
            if _is_explicit_display(_i, _parts):
                _dm = pmsh_map.get(_i) or src.decode_mesh(_i)
                if _dm is not None:
                    display_mats.add(_dm.mat_idx)
        if display_mats:
            for _i, _name in sorted(src.mesh_names.items()):
                _parts = _name.upper().split('|')
                if _parts[1] != 'GTBE_INTERIOR':
                    continue
                if any(t in _parts for t in ('GT_INTERIOR_WINDOW', 'GT_NIGHT', 'GT_BRAKE_ON', 'WET')):
                    continue
                if _i in display.get('mask_meshes', []) or compiler._window_surface(_name):
                    continue
                _dm = pmsh_map.get(_i) or src.decode_mesh(_i)
                if _dm is not None and _dm.mat_idx in display_mats and len(_dm.uvs):
                    lo, hi = _dm.uvs.min(0), _dm.uvs.max(0)
                    display_uv_bounds[_i] = (lo, hi)

    for i, name in sorted(src.mesh_names.items()):
        parts = name.upper().split('|')
        if parts[1] in ('GTBE_INTERIOR_DEPTH', 'GTBE_INTERIOR_SHADOW'):
            slot = 82 if parts[1] == 'GTBE_INTERIOR_DEPTH' else (78 if 'STEERING' in parts else 74)
            mesh = pmsh_map.get(i) or src.decode_mesh(i)
            if mesh is None:
                raise ValueError('Cannot decode cockpit auxiliary geometry')
            auxiliary.setdefault(slot, {})[i] = (mesh.positions, mesh.normals, mesh.uvs, mesh.indices.reshape(-1))
            continue
        if parts[1] != 'GTBE_INTERIOR':
            deferred[i] = parts[1]
            continue
        if display and i in display.get('mask_meshes',[]):
            deferred[i] = 'analog face mask'
            continue
        if 'GT_INTERIOR_WINDOW' in parts and 'WET' in parts:
            mesh = pmsh_map.get(i) or src.decode_mesh(i)
            if mesh is None:
                raise ValueError('Cannot decode GT5 window stencil')
            slot = _window_slot(mesh.positions)
            auxiliary.setdefault(slot, {})[i] = (mesh.positions, mesh.normals, mesh.uvs, mesh.indices.reshape(-1))
            continue
        if compiler._window_surface(name):
            deferred[i] = 'transparent pane'
            continue
        if any(t.startswith(('GTM_SUSPENSION_', 'GTM_DISK_', 'GT_CUSTOM_CALIPER_')) for t in parts):
            deferred[i] = 'local suspension/brake'
            continue
        if any(t in parts for t in ('GT_INTERIOR_WINDOW','GT_NIGHT','GT_BRAKE_ON','WET')):
            deferred[i] = 'conditional'
            continue
        mesh = pmsh_map.get(i) or src.decode_mesh(i)
        if mesh is None:
            deferred[i] = 'undecoded'
            continue
        if 'GTAOROTATE' in name.upper() and np.linalg.norm(mesh.positions.mean(0)) < .1:
            deferred[i] = 'local pivot'
            continue
        shader = materials[mesh.mat_idx]['shader_ref']
        tid = shader.get('diffuse_texture')
        sh_upper = (shader.get('name') or '').upper()
        if tid is None and (
            ('GLASS' in parts and any(k in sh_upper for k in ('WINDOW', 'GLASS')))
            or ('GRASS' in sh_upper and any('HUD' in p for p in parts))
        ):
            deferred[i] = 'transparent pane'
            continue
        moving = any(t in parts for t in ('STEERING','STEER_ROTATE','ROTATE_STEER','STEER_YTANI_INNER','INNER_STEER'))
        is_display = bool(display and (_is_explicit_display(i, parts) or mesh.mat_idx in display_mats))
        if 'METER' in name.upper() or 'LCD' in parts or 'FL_SPEED_DIGIT_STR_' in parts or 'SHIFT_LUMP' in parts:
            gauges.append(i)
        if is_display:
            slot = 49 if (moving or 'STEERING' in parts) else 61
            uv = mesh.uvs
            if i == display.get('face'):
                uv = uv / uv.max(0)
            else:
                scale = 1.0
                if is_pmsh and i in display_uv_bounds:
                    lo, hi = display_uv_bounds[i]
                    if np.all(lo >= -0.02) and np.all(hi <= 0.52):
                        uv = uv * 2.0
                        scale = 2.0
                display_uv_scales[i] = scale
                uv = np.clip(uv, 0, 1)
            screens_by_slot.setdefault(slot, {})[i] = mesh.positions, mesh.normals, uv, mesh.indices.reshape(-1)
            continue
        # Dashboard annunciators are conditional emissive alpha cards.
        # The opaque static atlas cannot represent their inactive state.
        if (any(t.split(':')[-1].startswith('DISPLAY_ICONS') for t in parts)
                and {'alphaMapSampler','emissionMapSampler'} <= shader['samplers'].keys()):
            deferred[i] = 'conditional dashboard indicator'
            continue
        tid = shader.get('diffuse_texture')
        if tid is not None and entries[tid].height <= 4:
            tid = None
        channel = surfaces.base_channel(src, shader) if tid is not None else None
        rgb = surfaces.constant_color(src, shader) if tid is None else None
        mesh_pos, mesh_nrm, mesh_uv, mesh_idx = mesh.positions, mesh.normals, mesh.uvs, mesh.indices.reshape(-1)
        alpha_composited_im = None
        if tid is not None and 'alphaMapSampler' in shader.get('samplers', {}):
            raw_rgba = _decode_interior_tex(raw, entries, tid, stream_packs).convert('RGBA')
            alpha_ch = np.asarray(raw_rgba.getchannel('A'))
            a_min, a_max = int(alpha_ch.min()), int(alpha_ch.max())
            if a_max < 128:
                deferred[i] = 'translucent overlay'
                continue
            if a_min < 128:
                ah, aw = alpha_ch.shape
                faces = mesh_idx.reshape(-1, 3)
                uv_c = mesh_uv[faces].mean(axis=1)
                cx = np.floor(uv_c[:, 0] * aw).astype(int) % aw
                cy = np.floor(uv_c[:, 1] * ah).astype(int) % ah
                keep = alpha_ch[cy, cx] >= 128
                if not keep.any():
                    deferred[i] = 'cutout empty'
                    continue
                if not keep.all():
                    ids, remap = np.unique(faces[keep].ravel(), return_inverse=True)
                    mesh_pos, mesh_nrm, mesh_uv, mesh_idx = (
                        mesh_pos[ids], mesh_nrm[ids], mesh_uv[ids], remap.astype(np.uint32))
                undercoat = Image.new('RGBA', raw_rgba.size, (24, 26, 28, 255))
                alpha_composited_im = Image.alpha_composite(undercoat, raw_rgba).convert('RGB')
        normal_id = surfaces.normal_texture(src, shader, entries)
        normal = None
        if not moving and normal_id is not None:
            if normal_id not in normal_maps:
                normal_maps[normal_id] = surfaces.normal_xy(_decode_interior_tex(raw, entries, normal_id, stream_packs))
            normal = normal_maps[normal_id]
        layout = relief if normal else flat
        key = (tid,channel,tuple(rgb or ()),normal_id if normal else None)
        if key not in layout.images:
            if alpha_composited_im is not None:
                im = alpha_composited_im
            elif tid is not None:
                im = surfaces.diffuse(_decode_interior_tex(raw, entries, tid, stream_packs), channel)
            else:
                im = Image.new('RGB',(8,8),tuple(rgb or (96,96,96)))
        else:
            im = layout.images[key]
        attr = src.fvfs[mesh.fvf_idx].get_attr(('map12','map1')) if (not is_pmsh and 0 <= mesh.fvf_idx < len(src.fvfs)) else None
        half = bool(attr and attr.dtype == 1 and surfaces.fixed_sheet(mesh_uv))
        uv = mesh_uv * (2 if half else 1) if tid is not None or normal else np.full_like(mesh_uv,.5)
        target = steering if moving else mapped if normal else draws
        target[i] = mesh_pos, mesh_nrm, uv, mesh_idx
        if normal:
            bump,xy = normal
            size = tuple(map(max,zip(im.size,bump.size)))
            normals.add(key,bump.resize(size),target[i])
            im = im.resize(size)
        layout.add(key,im,target[i])
        keys[i] = key
        bindings[i] = dict(texture=tid, channel=channel, constant=rgb, scale=2 if half else 1,
                           normal=normal_id, xy=normal[1] if normal else None,
                           parameters=surfaces.parameter_colors(src,shader))

    backing = None
    if 61 in screens_by_slot and 'face' not in display:
        from modkit.targets.gt7.dial_backing import recover
        backing = recover(src,materials,entries,screens_by_slot[61],draws,bindings)
    screen_reference = 13 if backing else 61
    active_screen_slots = sorted(screens_by_slot)
    primary_screen_slot = 61 if 61 in screens_by_slot else (active_screen_slots[0] if active_screen_slots else None)
    all_screen_meshes = sorted(i for grp in screens_by_slot.values() for i in grp)
    atlas = flat.finish()
    if mapped:
        color, normal_image = relief.finish(), normals.finish()
        if relief.rects != normals.rects or relief.periods != normals.periods:
            raise ValueError('Misregistered normal atlas')
    for group,layout in ((draws,flat),(steering,flat),(mapped,relief)):
        for i,geometry in group.items():
            group[i] = layout.map(keys[i],geometry)
            bindings[i].update(rect=layout.rects[keys[i]], periods=layout.periods.get(keys[i]))
    windows = [g for index in (21,96) for g in auxiliary.get(index,{}).values()]
    if not windows and window_panes:
        windows = list(window_panes)
    panes = cabin_light.apertures(windows) if windows else []

    mdl = compiler.gt7_mdl4.parse_mdl4(template)
    pose = _source_pose(root, inv)
    mirrors = _source_mirrors(src, pose, pmsh_map=pmsh_map, stream_packs=stream_packs)
    if 75 in mirrors:
        template = _room_program(template, mdl)
        mdl = compiler.gt7_mdl4.parse_mdl4(template)
    out = bytearray(template)
    _bind_pose(out, mdl, pose)
    for group, (_, slot, _) in _MIRRORS.items():
        if slot in mirrors:
            i, geometry, *_ = mirrors[slot]
            if i not in deferred:
                raise ValueError('Duplicate cockpit mirror surface')
            del deferred[i]
            auxiliary[slot] = {i: geometry}
            passes[slot] = group, -1
    slots = (35,16,65,67)
    static = {x.mesh_idx for x in mdl.walk_model_vm('GTBE_INTERIOR') if x.bone_slot < 0}
    if not set(slots) <= static or mdl.mesh_sep or mdl.img_sep:
        raise ValueError('Unknown cockpit runtime')
    geom = compiler._merge_bucket_geometry(draws)
    chunks = list(compiler._short_draws(*geom))
    first_mapped = len(chunks)
    if mapped:
        chunks.extend(compiler._short_draws(*compiler._merge_bucket_geometry(mapped)))
    normal_slots = slots[first_mapped:len(chunks)]
    if len(chunks) > len(slots) or not gauges:
        raise ValueError('Unsupported cockpit or missing instrument surfaces')
    live = slots[:len(chunks)]
    if steering:
        if not any(x.mesh_idx == 48 and x.bone_slot == 22 for x in mdl.walk_model_vm('GTBE_INTERIOR')):
            raise ValueError('Missing rotating draw')
        wheel = compiler._merge_bucket_geometry(steering)
        if len(wheel[0]) > 65535 or np.linalg.norm(np.mean(wheel[0],axis=0)-pose[:3]) > pose[6]:
            raise ValueError('Steering mesh inconsistent with CAR5')
        chunks.append(wheel)
        live += (48,)
    if display:
        if not active_screen_slots:
            raise ValueError('Missing dynamic meter draw')
        if mdl.materials[mdl.resolve_mesh_material(screen_reference)[0]].tex_ids != ([46,33] if backing else [33]):
            raise ValueError('Unknown display sampler')
        for slot in active_screen_slots:
            if not any(x.mesh_idx == slot and
                       (x.bone_slot == 22 if slot == 49 else x.bone_slot < 0)
                       for x in mdl.walk_model_vm('GTBE_INTERIOR')):
                raise ValueError('Missing dynamic meter draw')
            live += (slot,)
            chunks.append(compiler._merge_bucket_geometry(screens_by_slot[slot]))
    if 82 in auxiliary:
        auxiliary[81] = auxiliary[82]
    for slot, parts in auxiliary.items():
        group, bone = passes[slot]
        if not any(x.mesh_idx == slot and x.bone_slot == bone for x in mdl.walk_model_vm(group)):
            raise ValueError('Unexpected cockpit auxiliary slot')
        chunk = compiler._merge_bucket_geometry(parts)
        if len(chunk[0]) > 65535:
            raise ValueError('Oversized cockpit auxiliary draw')
        chunks.append(chunk)
        live += (slot,)
    for i in range(mdl._mesh_cnt):
        base = mdl._mesh_tbl + i*128
        p3, = struct.unpack_from('<Q', template, base+112)
        if p3:
            vs, size, vb, ib = struct.unpack_from('<IIQQ', template, p3+16)
            for start, length in ((vb,vs),(ib,size)):
                if not start or start+length > len(template):
                    raise ValueError('Invalid cockpit geometry span')
                out[start:start+length] = bytes(length)
        if i not in live:
            compiler._collapse_mesh_ranges(out, mdl._mesh_tbl, i)
            compiler._collapse_mesh_ranges_r2(out, mdl._mesh_tbl, i)
    for i, chunk in zip(live, chunks):
        ref = screen_reference if i in screens_by_slot else 36 if i in normal_slots else 35
        src_off, dst = (mdl._mesh_tbl + j*128 for j in (ref, i))
        if i not in auxiliary:
            # The old 48/49 two-stream flags are incompatible with inline FVF 3.
            out[dst:dst+12] = template[src_off:src_off+12]
            out[dst+20:dst+22] = template[src_off+20:src_off+22]
        reuse = None
        if i == 81:
            xyz = chunk[0].astype('<f4').tobytes()
            indices = chunk[-1].astype('<u2').tobytes()
            vb, ib = _occlusion_storage(out, mdl, len(xyz), len(indices))
            out[vb:vb+len(xyz)] = xyz
            out[ib:ib+len(indices)] = indices
            reuse = vb, ib, len(xyz), len(indices)
        compiler._patch_mesh_entry_with_buffers(out, mdl._mesh_tbl, i, mdl.fvfs, *chunk,
                                               patch_lod_and_bbox=True, existing_vb_ib=reuse)
        if i not in auxiliary and panes:
            lighting[i] = cabin_light.bind(out, mdl, i, chunk, panes)
    _live_programs(out, mdl, live)
    _finish_groups(out, mdl, dict(zip(live, chunks)), passes, mirrors)
    if mdl.materials[mdl.resolve_mesh_material(35)[0]].tex_ids != [47]:
        raise ValueError('Unknown interior sampler')
    def install(tid, image, srgb):
        start, length, *_ = mdl.txs3.img_entries[tid]
        out[start:start+length] = bytes(length)
        return _append_bc7(out,mdl,tid,image,srgb=srgb)
    texture = install(47,atlas,True)
    if backing:
        backing[1]['sha256'] = install(46,backing[0],True)
    if mapped:
        if mdl.materials[mdl.resolve_mesh_material(36)[0]].tex_ids != [49,29]:
            raise ValueError('Unknown normal mapped interior sampler')
        relief_stats = dict(slots=list(normal_slots), meshes=list(mapped),
                            albedo=install(49,color,True), normal=install(29,normal_image,False))
    out.extend(bytes(-len(out)%256))
    struct.pack_into('<I', out, 12, len(out)-struct.unpack_from('<I',out,8)[0])
    stats = dict(source=digest, geometry_cleanup=dict(live=list(live)), deferred=deferred,
                 auxiliary={k:dict(group=passes[k][0], bone=passes[k][1], source=list(v),
                                   source_triangles=sum(len(x[3])//3 for x in v.values()),
                                   triangles=len(chunks[live.index(k)][3])//3)
                            for k,v in auxiliary.items()},
                 gauges=gauges, meshes=sorted([*draws, *mapped, *steering, *all_screen_meshes]), steering=list(steering),
                 display_slot=primary_screen_slot, display_slots=active_screen_slots,
                 display_meshes=all_screen_meshes, display_uv_scales=display_uv_scales,
                 triangles=sum(len(chunk[-1])//3 for chunk in chunks), texture=texture)
    if mapped:
        stats['normal_atlas'] = relief_stats
    if backing:
        stats['dial_backing'] = backing[1]
    stats.update(layout_version=4, surface_bindings=bindings, ambient_transfer=lighting)
    stats['cpu_bytes'] = struct.unpack_from('<I', out, 8)[0]
    if steering:
        stats['steering_bounds'] = steering_bounds(np.vstack(
            [chunks[live.index(i)][0] for i in (48,49) if i in live]))
    data = compiler.retire_unused_car_images(bytes(out), path, stats)
    check = compiler.gt7_mdl4.parse_mdl4(data)
    validate_layout(check, live)
    validate_programs(check, live)
    if not (np.allclose(check.bones_by_name['steering'].pivot, pose[:3])
            and np.allclose(check.bones_by_name['PELVIS'].pivot, pose[13:16])):
        raise ValueError('Cockpit pose changed')
    for i in range(check._mesh_cnt):
        mesh = check.decode_mesh(i)
        if (mesh is not None) != (i in live):
            raise ValueError(f'Unexpected cockpit draw {i}')
        if mesh is not None:
            expected = chunks[live.index(i)]
            if not (np.allclose(mesh.positions, expected[0], atol=.001) and
                    np.array_equal(mesh.indices.reshape(-1), expected[-1])):
                raise ValueError('Cockpit geometry changed')
    return data, stats
