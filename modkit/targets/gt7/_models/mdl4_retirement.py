# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Retire unused body geometry, stream descriptors and images."""
from __future__ import annotations

import hashlib
import struct

import numpy as np

from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.formats.gt7 import txs3 as gt7_txs3
from .mdl4_mesh import (
    align_up, _collapse_mesh_ranges_r2, _HIDDEN_MIN, _HIDDEN_MAX,
)


def _reuse_retired_buffers(out, model, active, mask, template_size):
    """Repack only the contiguous appended VB/IB tail into retired race storage."""
    spans = {}
    for i in active:
        p3, = struct.unpack_from('<Q', out, model._mesh_tbl + 128*i + 112)
        vs, size, vb, ib = struct.unpack_from('<IIQQ', out, p3+16)
        for offset, length, field in ((vb, vs, p3+24), (ib, size, p3+32)):
            if offset >= template_size:
                spans.setdefault((offset, length), []).append(field)
    if not spans:
        return 0
    # A repeat texture may sit between the atlas and geometry chains.
    txs, = struct.unpack_from('<Q', out, 0x108)
    images, = struct.unpack_from('<Q', out, txs+40)
    for slot in (36, 37):
        record = images+slot*48
        tex, size = struct.unpack_from('<QI', out, record)
        if tex >= template_size and size:
            spans.setdefault((tex, size), []).append(record)
    original = len(out)
    first = cursor = min(spans)[0]
    for start, length in sorted(spans):
        if start != cursor or start % 256 or length <= 0:
            raise ValueError(f'Unexpected appended mesh layout {start=} {length=} {cursor=} {spans=}')
        cursor = align_up(start + length, 256)
    txs, = struct.unpack_from('<Q', out, 0x108)
    images, = struct.unpack_from('<Q', out, txs+40)
    ground = images + 8*48
    offset, length = struct.unpack_from('<QI', out, ground)
    if offset != cursor or align_up(offset+length, 256) != original:
        raise ValueError('Expected only the ground BC7 chain after race geometry')
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    holes = [(align_up(int(a), 256), int(b)) for a, b in runs]
    tail = bytearray()
    for (start, length), fields in sorted(spans.items(), key=lambda item: -item[0][1]):
        payload = out[start:start+length]
        choices = [(b-a, a, b) for a, b in holes if b-a >= length]
        if choices:
            _, dest, end = min(choices)
            holes.remove((dest, end))
            holes.append((align_up(dest+length, 256), end))
            out[dest:dest+length] = payload
        else:
            dest = first + len(tail)
            tail.extend(payload)
            tail.extend(bytes(-len(tail) % 256))
        for field in fields:
            struct.pack_into('<Q', out, field, dest)
    struct.pack_into('<Q', out, ground, first+len(tail))
    tail.extend(out[cursor:])
    out[first:] = tail
    struct.pack_into('<I', out, 12, len(out)-struct.unpack_from('<I', out, 8)[0])
    return original-len(out)


def retire_body_geometry(template, compiled, shader_start, *, hq, repack=False, donor_profile=None, generated_proxies=None):
    """Discard legacy geometry while protecting shared buffers and proxy passes."""
    mdl = gt7_mdl4.parse_mdl4(compiled, None)
    gpu = struct.unpack_from('<I', template, 8)[0]
    if not gpu < shader_start < len(template) or mdl._mesh_tbl != struct.unpack_from('<Q', template, 0xe8)[0]:
        raise ValueError('Unknown body geometry layout')
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if non_legacy:
        tier_prof = donor_profile['hq'] if hq else donor_profile['race']
        aux_slots = {
            int(entry['slot']) for entry in (tier_prof.get('aux_proxies') or {}).values()
            if isinstance(entry, dict) and entry.get('slot') is not None
        }
        proxies = ({int(tier_prof['shadow_plane_slot'])}
                   | {int(s) for s in (generated_proxies or ())} | aux_slots)
    else:
        proxies = {165, 171, 190, 191, 192, 193} if hq else {123, 131, 132, 134}
    out = bytearray(compiled)
    mask = np.zeros(shader_start, dtype=bool)
    protected, patches, hidden, active = [], [], [], []
    for i in range(mdl._mesh_cnt):
        base = mdl._mesh_tbl + i * 128
        p3, p4 = struct.unpack_from('<QQ', template, base + 112)
        if not p3 or not p4 or (p3, p4) != struct.unpack_from('<QQ', compiled, base + 112):
            raise ValueError('Body mesh pointers changed')
        nv, _, _, _, vs, size, vb, ib = struct.unpack_from('<6IQQ', template, p3)
        if not (non_legacy and i in mdl.mesh_sep):
            for start, length in ((vb, vs), (ib, size)):
                if start < gpu and (i in proxies or non_legacy):
                    continue
                if non_legacy and (start == 0 or length == 0):
                    continue
                if not gpu <= start < start + length <= shader_start:
                    raise ValueError(f'Unexpected body GPU span {i}')
                mask[start:start+length] = True
        mesh = mdl.decode_mesh(i)
        if mesh is not None and i not in proxies:
            if (hq and np.all(mesh.positions >= np.asarray(_HIDDEN_MIN) - 1e-5)
                    and np.all(mesh.positions <= np.asarray(_HIDDEN_MAX) + 1e-5)):
                hidden.append(i)
                mesh = None
        if mesh is not None:
            active.append(i)
            vs2, size2, vb2, ib2 = struct.unpack_from('<IIQQ', compiled, p3 + 16)
            if i not in proxies and min(vb2, ib2) < len(template):
                if non_legacy:
                    # Unused donor mesh survived collapse; retire it explicitly.
                    _collapse_mesh_ranges_r2(out, mdl._mesh_tbl, i)
                    struct.pack_into('<3I', out, p3, 0, 0, 0)
                    for delta in (48, 60):
                        struct.pack_into('<I', out, base + delta, 0)
                    active.pop()
                    continue
                raise ValueError(f'Unclassified template draw {i}')
            protected.extend(((vb2, vs2), (ib2, size2)))
            continue
        if i in proxies:
            raise ValueError(f'Missing proxy {i}')
        _collapse_mesh_ranges_r2(out, mdl._mesh_tbl, i)
        struct.pack_into('<3I', out, p3, 0, 0, 0)
        for delta in (48, 60):
            struct.pack_into('<I', out, base + delta, 0)
        # Race subdivision can read control points even with an empty draw.
        if not non_legacy:
            a, b = struct.unpack_from('<HH', template, base + 56)
            if not hq and any(flags or count for flags, _, _, count in struct.iter_unpack(
                    '<4I', template[p4:p4 + 16 * max(1, a+b)])):
                stride = mdl.fvfs[struct.unpack_from('<I', template, base+8)[0]].stride1
                if nv * stride > vs or stride < 12:
                    raise ValueError('Invalid control point stride')
                patches.append((vb, nv, stride))
    if repack and not hq and not non_legacy:
        # Adjacent GPU allocations have 16-byte alignment padding. Never
        # bridge a live proxy, patch or any nonzero bytes.
        spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        for end, start in zip(spans[:-1, 1], spans[1:, 0]):
            if start == align_up(int(end), 16) and not any(out[end:start]):
                mask[end:start] = True
    for start, length in protected:
        mask[start:start+length] = False
    np.frombuffer(out, dtype=np.uint8, count=shader_start)[mask] = 0
    for start, count, stride in patches:
        if not mask[start:start + count*stride].all():
            raise ValueError('Shared patch and proxy storage')
        np.ndarray((count, 3), '<f4', out, start, (stride, 4))[:] = (0, .27, .55)
    saved = 0
    if repack and not hq and not non_legacy:
        for start, count, stride in patches:
            mask[start:start+count*stride] = False
        saved = _reuse_retired_buffers(out, mdl, active, mask, len(template))
    if hq:
        from modkit.targets.gt7.cockpit import _write_model_bounds
        for group in ('GTBE_BODY','GTBE_MENU_INTERIOR','GTBE_SHADOW_BOX','GTBE_SHADOW_PLANE',
                      'GTBE_SS_SHADOW_BOX','GTBE_OCCLUSION','GTBE_OCCLUSION_MAIN'):
            slots = {v.mesh_idx for v in mdl.walk_model_vm(group)} & set(active)
            if slots:
                points = np.vstack([mdl.decode_mesh(i).positions for i in sorted(slots)])
                _write_model_bounds(out, mdl, group, points)
    result = bytes(out)
    check = gt7_mdl4.parse_mdl4(result, None)
    for i in range(mdl._mesh_cnt):
        after = check.decode_mesh(i)
        if i in active:
            before = mdl.decode_mesh(i)
            if after is None or not np.array_equal(before.positions, after.positions) or not np.array_equal(before.indices, after.indices):
                raise ValueError(f'Live body geometry changed at {i}')
        elif after is not None:
            raise ValueError(f'Legacy draw remains at {i}')
    return result, dict(live=active, hidden=hidden, retired_bytes=int(mask.sum()), patches=len(patches), saved=saved)


def retire_unused_car_images(raw, resource, stats):
    """Keep named engine effects and every live binding. Blank dormant ct_ BC7 slots."""
    import hashlib
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    cpu = struct.unpack_from('<I', raw, 8)[0]
    txs = struct.unpack_from('<Q', raw, 0x108)[0]
    descs = struct.unpack_from('<Q', raw, txs + 32)[0]
    prof = stats.get('donor_profile')
    non_legacy = prof is not None and prof.get('name') != 'legacy_787b'
    used = set(stats.get('retired_images', []))
    used_img_idxs = set()
    for i in stats['geometry_cleanup']['live']:
        for tid in mdl.materials[mdl.resolve_mesh_material(i)[0]].tex_ids:
            used.add(tid)
            if 0 <= tid < len(mdl.txs3.descs):
                used_img_idxs.add(mdl.txs3.descs[tid].img_idx)
    out = bytearray(raw)
    removed = []
    # Transparent black BC7 mode 6 block. Fill all tiled mip levels and padding.
    block = bytes([0x40]) + bytes(15)
    for i, td in enumerate(mdl.txs3.descs):
        if i in used or not td.name.startswith('ct_'):
            continue
        start, length, *_ = mdl.txs3.img_entries[td.img_idx]
        if non_legacy:
            if (td.img_idx in used_img_idxs or td.img_idx in mdl.img_sep
                    or td.dfmt != gt7_txs3.DFMT_BC7 or not start or not length
                    or not cpu <= start < start + length <= len(raw) or length % 16):
                continue
            key = struct.unpack_from('<Q', raw, descs + 72 * i + 64)[0]
            if len(td.name) >= 51 and key + 51 < cpu and out[key:key + 51] == td.name.encode():
                tag = hashlib.sha256(f'{resource}/{i}/unused'.encode()).hexdigest()[:48]
                out[key:key + 51] = ('ct_' + tag).encode()
            out[start:start + length] = block * (length // 16)
            removed.append(i)
            continue
        key = struct.unpack_from('<Q', raw, descs + 72*i + 64)[0]
        if (td.img_idx != i or td.dfmt != gt7_txs3.DFMT_BC7 or len(td.name) != 51
                or not cpu <= start < start+length <= len(raw) or length % 16
                or key+51 >= cpu or out[key:key+51] != td.name.encode()):
            raise ValueError(f'Unsupported inactive texture {resource}/{i}')
        for j, other in enumerate(mdl.txs3.descs):
            if i == j:
                continue
            off, size, *_ = mdl.txs3.img_entries[other.img_idx]
            if off < start+length and start < off+size:
                raise ValueError('Aliased texture storage')
        tag = hashlib.sha256(f'{resource}/{i}/unused'.encode()).hexdigest()[:48]
        out[key:key+51] = ('ct_' + tag).encode()
        out[start:start+length] = block * (length//16)
        removed.append(i)
    stats['inactive_images'] = removed
    return bytes(out)


def retire_body_streams(raw, resource, *, hq, donor_profile=None):
    """Retire the compatibility body's unneeded external images without moving CPU pointers."""
    from modkit.targets.gt7.body_textures import _bc7_mips
    import hashlib
    from PIL import Image

    mdl = gt7_mdl4.parse_mdl4(raw)
    non_legacy = donor_profile is not None and donor_profile.get('name') != 'legacy_787b'
    if not non_legacy and (mdl.mesh_sep or not mdl.img_sep):
        raise ValueError('Only image-only manifests can be retired')
    if non_legacy and not mdl.img_sep and not mdl.mesh_sep:
        return raw, {'retired_images': [], 'retired_meshes': [], 'hidden_consumers': [], 'output_size': len(raw)}
    # Reject a new active texture consumer. The compatibility HQ body keeps
    # several old draws inside the documented hidden bounds.
    hidden = []
    for mi in range(mdl._mesh_cnt):
        mesh = mdl.decode_mesh(mi)
        if mesh is None:
            continue
        material = mdl.materials[mdl.resolve_mesh_material(mi)[0]]
        mat_img_idxs = {
            mdl.txs3.descs[tid].img_idx
            for tid in material.tex_ids
            if 0 <= tid < len(mdl.txs3.descs)
        }
        if not mat_img_idxs.intersection(mdl.img_sep):
            continue
        if (not hq or not np.isfinite(mesh.positions).all()
                or np.any(mesh.positions < np.asarray(_HIDDEN_MIN) - 1e-5)
                or np.any(mesh.positions > np.asarray(_HIDDEN_MAX) + 1e-5)):
            raise ValueError(f'Visible mesh {mi} still uses streamed images')
        hidden.append(mi)

    buf = bytearray(raw)
    cpu = struct.unpack_from('<I', raw, 8)[0]
    txs = struct.unpack_from('<Q', raw, 0x108)[0]
    descs, images = struct.unpack_from('<QQ', raw, txs + 32)
    # Keep texture indices and color space stable for dormant shader layouts.
    # Each 32x32 BC7 binding receives six complete padded mip levels.
    blank = _bc7_mips(Image.new('RGBA', (32, 32), (0, 0, 0, 0)))
    retired_imgs = []
    if non_legacy:
        handled_img_idxs = set()
        for tid, td in enumerate(mdl.txs3.descs):
            if td.img_idx not in mdl.img_sep or td.img_idx in handled_img_idxs:
                continue
            if td.dfmt != gt7_txs3.DFMT_BC7 or td.tile_mode != 13:
                continue
            desc = descs + tid * 72
            key = struct.unpack_from('<Q', raw, desc + 64)[0]
            if len(td.name) >= 51 and key + 51 < cpu and raw[key:key + 51] == td.name.encode('ascii'):
                tag = hashlib.sha256(f'{resource}/{tid}/inline-bc7'.encode()).hexdigest()[:48]
                buf[key:key + 51] = ('ct_' + tag).encode()
            buf.extend(bytes(-len(buf) % 256))
            struct.pack_into('<3I', buf, desc + 8, 0x7007C01F, 0x96D50FAC, 31 << 13)
            struct.pack_into('<I', buf, desc + 28, len(blank))
            struct.pack_into('<QIIHHI', buf, images + 48 * td.img_idx, len(buf), len(blank), 0x01060700, 32, 32, 1)
            buf.extend(blank)
            handled_img_idxs.add(td.img_idx)
            retired_imgs.append(tid)
        start = struct.unpack_from('<Q', raw, 0x188)[0]
        end_arena = struct.unpack_from('<Q', raw, 0x1a8)[0]
        if start and start + 256 <= end_arena <= cpu:
            buf[start:end_arena] = bytes(end_arena - start)
            struct.pack_into('<5I', buf, start, 0, 1, 1, 1, 0)
            struct.pack_into('<4Q', buf, start + 32, start + 96, start + 112, start + 128, 0)
            struct.pack_into('<II', buf, start + 96, 0, 1)
        elif start and start + 64 <= cpu:
            a, b, chunks, _entries = struct.unpack_from('<4Q', raw, start + 32)
            struct.pack_into('<5I', buf, start, 0, 1, 1, 1, 0)
            struct.pack_into('<4Q', buf, start + 32, a, b, chunks, 0)
            if a and a + 8 <= cpu:
                struct.pack_into('<II', buf, a, 0, 1)
        struct.pack_into('<I', buf, 12, len(buf) - cpu)
        return bytes(buf), {'retired_images': sorted(retired_imgs),
                            'retired_meshes': sorted(mdl.mesh_sep),
                            'hidden_consumers': hidden, 'output_size': len(buf)}
    for tid in sorted(mdl.img_sep):
        td = mdl.txs3.descs[tid]
        if (td.img_idx != tid or td.dfmt != gt7_txs3.DFMT_BC7 or td.tile_mode != 13
                or mdl.txs3.img_entries[tid][0] or len(td.name) < 51):
            raise ValueError(f'Unexpected streamed image {tid}')
        desc = descs + tid * 72
        key = struct.unpack_from('<Q', raw, desc + 64)[0]
        if key + len(td.name) >= cpu or raw[key:key+len(td.name)] != td.name.encode('ascii'):
            raise ValueError('Invalid texture name range')
        tag = hashlib.sha256(f'{resource}/{tid}/inline-bc7'.encode()).hexdigest()[:48]
        buf[key:key+len(td.name)] = ('ct_' + tag).encode().ljust(len(td.name), b'\0')
        buf.extend(bytes(-len(buf) % 256))
        struct.pack_into('<3I', buf, desc + 8, 0x7007C01F, 0x96D50FAC, 31 << 13)
        struct.pack_into('<I', buf, desc + 28, len(blank))
        struct.pack_into('<QIIHHI', buf, images + 48 * tid, len(buf), len(blank), 0x01060700, 32, 32, 1)
        buf.extend(blank)
    start = struct.unpack_from('<Q', raw, 0x188)[0]
    a, b, chunks, entries = struct.unpack_from('<4Q', raw, start + 32)
    end = entries + len(mdl.img_sep) * 16
    if ((a, b, chunks, entries) != (start+96, start+112, start+128, start+256)
            or end > cpu or struct.unpack_from('<5I', raw, start) != (0, 1, 1, 5, len(mdl.img_sep))):
        raise ValueError('Unsupported body stream directory')
    buf[start:end] = bytes(end - start)
    struct.pack_into('<5I', buf, start, 0, 1, 1, 1, 0)
    struct.pack_into('<3Q', buf, start + 32, a, b, chunks)
    struct.pack_into('<II', buf, a, 0, 1)
    struct.pack_into('<I', buf, 12, len(buf) - cpu)
    return bytes(buf), {'retired_images': sorted(mdl.img_sep), 'hidden_consumers': hidden,
                        'output_size': len(buf)}
