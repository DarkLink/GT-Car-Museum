# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Pack GT5 exterior diffuse maps for the two GT7 compatibility body templates."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from modkit.formats.gt7 import bc7, txs3


def _bc7_mips(image: Image.Image) -> bytes:
    """GCN 1D Thin BC7, including all 8x8-block padded levels down to 1x1."""
    w, h = image.size
    data = bytearray()
    while True:
        mip = image if (w, h) == image.size else image.resize((w, h), Image.Resampling.LANCZOS)
        # Extend edge texels for the sub-block mips instead of encoding transparent black.
        rgba = np.pad(np.asarray(mip), ((0, -h % 4), (0, -w % 4), (0, 0)), mode='edge')
        linear = bc7.encode_bc7_mode6_linear(rgba)
        data.extend(bc7.swizzle_1d_thin_elements(linear, (w + 3) // 4, (h + 3) // 4, 16))
        if w == h == 1:
            return bytes(data)
        w, h = max(1, w // 2), max(1, h // 2)


class BodyAtlas:
    """One opaque material. The original glass, lights and trim keep their own draws."""

    def __init__(self, geometry: Path, car: str, *, profile: str = 'textured', factory=None):
        self.finishing = profile != 'textured'
        self.mirrored_ground = profile in ('ground-v2', 'canopy')
        self.omit_splitter_glow = self.mirrored_ground and car == 'furai_concept_08__gt5'
        self.splitter_glow_path = '|GT_DAY|Furai_H1_OC_Add_pPlane23|' if self.omit_splitter_glow else None
        self.canopy = profile == 'canopy' and car == 'furai_concept_08__gt5'
        self.directory = geometry / 'textures'
        self.dome = car == 'dome_zero_78__gt5'
        if not self.dome and car != 'furai_concept_08__gt5':
            raise ValueError(f'No GT5 body map configured for {car}')
        self.primary = 4 if self.dome else 8
        self.image = Image.new('RGBA', (2048, 1024), (209, 213, 220) if self.dome else (66, 68, 72))
        self.rects = {}
        self.primary_mapped = False
        self.sealed = False
        main = self._read(self.primary)
        if main.size != ((1024, 512) if self.dome else (1024, 1024)):
            raise ValueError(f'Unexpected {car} diffuse map size {main.size}')
        self.alpha = np.asarray(main.getchannel('A'))
        # GT5's Furai map is a light grayscale paint multiplier. Bake a
        # charcoal tint for the single GT7 combined0 texture.
        rgb = np.asarray(main.convert('RGB'))
        if factory is not None:
            from modkit.frontends.gt5.factory_paint import bake
            if factory[0].shape[:2] != rgb.shape[:2]:
                raise ValueError('Factory diffuse and atlas dimensions differ')
            rgb = bake(factory)
        elif not self.dome:
            rgb = np.rint(rgb * [0.46, 0.48, 0.51]).astype(np.uint8)
        self.image.paste(Image.fromarray(rgb), (0, 0))
        self.rects[self.primary] = (0, 0, *main.size)

    def _read(self, tid: int) -> Image.Image:
        with Image.open(self.directory / f'tex_{tid:03d}.png') as im:
            return im.convert('RGBA')

    def _add_detail(self, tid: int) -> None:
        # Preserve native resolution. Edge extension prevents adjacent maps
        # from bleeding into the smaller mip levels. Reserve the last tile.
        source = self._read(tid)
        if self.canopy and tid == 12:
            # The GT5 roof and rear vents have their own tinted map. Bake
            # the decal over charcoal, leaving the windscreen transparent.
            if source.size != (256, 128):
                raise ValueError('Unexpected Furai canopy map size')
            undercoat = Image.new('RGBA', source.size, (66, 68, 72, 255))
            source = Image.alpha_composite(undercoat, source)
        im = source.convert('RGB')
        slot = len(self.rects) - 1
        if im.width > 256 or im.height > 224 or slot >= 15 or self.sealed:
            raise ValueError(f'Unexpected GT5 detail texture {tid} ({im.size})')
        x, y = 1024 + slot % 4 * 256, slot // 4 * 256
        w, h = im.size
        pad_x = min(16, (256 - w) // 2)
        padded = np.pad(np.asarray(im), ((16, 240 - h), (pad_x, 256 - w - pad_x), (0, 0)), mode='edge')
        self.image.paste(Image.fromarray(padded), (x, y))
        self.rects[tid] = (x + pad_x, y + 16, w, h)

    def map_mesh(self, tid, pos, uv, idx, front_z):
        # Furai #0 is a 64x4 colour ramp, not a surface map.
        if tid is None or (not self.dome and tid == 0):
            return np.full_like(uv, (0.9375, 0.875)), idx
        if tid not in self.rects:
            self._add_detail(tid)
        x, y, w, h = self.rects[tid]
        if tid == self.primary:
            self.primary_mapped = True
        if self.dome and tid == self.primary:
            # Opaque GT7 paint cannot alpha-test the GT5 wheel cutout. Only
            # omit faces inside the front arch in BOTH model and texture space.
            tris = idx.reshape(-1, 3)
            center = pos[tris].mean(axis=1)
            u, v = (uv[tris].mean(axis=1) * (w, h)).astype(int).T
            arch = (np.abs(center[:, 0]) > 0.65) & (np.abs(center[:, 2] - front_z) < 0.39)
            clear = (u >= 94) & (u < 184) & (v < 137) & (self.alpha[v, u] < 64)
            idx = tris[~(arch & clear)].reshape(-1)
        mapped = (uv * (w, h) + (x, y)) / self.image.size
        return mapped.astype(np.float32), idx

    def bind(self, buf, mdl, mats, mesh_idx, hq):
        """Use stock combined0 shader/FVF and an inline sRGB slot, never a streamed image."""
        prof = getattr(self, 'donor_profile', None)
        if prof is not None:
            tier_prof = prof['hq'] if hq else prof['race']
            comb = tier_prof['combined0']
            source_mesh = int(comb['source_mesh'])
            tex_off = int(comb['sampler_tex_offset'])
            old_tid = int(comb['old_tid'])
            tid = int(tier_prof['diffuse_tex_slot'])
            layout = int(comb['layout'])
            expected_flags2 = int(comb['flags2'])
            map_attr = str(comb.get('map_attr') or 'map1map2')
            flip_srgb = not bool(tier_prof.get('diffuse_slot_is_srgb', True))
        else:
            source_mesh, old_tid, tid, layout = (135, 74, 60, 0x65) if hq else (79, 44, 37, 0x35)
            tex_off = 8
            expected_flags2 = 0x01030000
            map_attr = 'map1map2'
            flip_srgb = False
        rm, flags = mdl.resolve_mesh_material(source_mesh)
        src_off = mats + rm * 48
        slot, fvf = struct.unpack_from('<II', buf, mdl._mesh_tbl + source_mesh * 128 + 4)
        table = struct.unpack_from('<Q', buf, src_off + 16)[0]
        if (struct.unpack_from('<II', buf, src_off + 8) != (layout, expected_flags2)
                or struct.unpack_from('<i', buf, table + tex_off)[0] != old_tid
                or not any(a.name == map_attr for a in mdl.fvfs[fvf].attrs)):
            raise ValueError('Unrecognized GT7 combined0 material or vertex format')
        if prof is None and (flags != mdl.resolve_mesh_material(mesh_idx)[1]
                             or struct.unpack_from('<3i', buf, table) != (-1, -1, old_tid)):
            raise ValueError('Unrecognized GT7 combined0 material or vertex format')
        # Reuse the complete native material and sampler. The other meshes
        # referencing this binding or the new image are collapsed in compat.
        # No new CPU pointers or changes to the .sepdat streaming manifest.
        struct.pack_into('<II', buf, mdl._mesh_tbl + mesh_idx * 128 + 4, slot, fvf)
        struct.pack_into('<I', buf, table + tex_off, tid)
        self.sealed = True
        if not self.primary_mapped:
            raise ValueError('Missing GT5 texture bindings in the exterior GLB')
        # The track pool cannot hold the full HQ mip chain plus the Furai VB.
        image = self.image if hq else self.image.resize((1024, 512), Image.Resampling.LANCZOS)
        digest = _append_bc7(buf, mdl, tid, image, srgb=True, force_srgb=flip_srgb)
        return rm, {'slot': tid, 'primary': self.primary, 'rects': self.rects,
                    'size': list(image.size), 'bc7_sha256': digest}

    def bake_wiper_base(self, paint, decal):
        """Composite DOME's five translucent contact-shadow faces onto the hood."""
        if self.sealed:  # the race build reuses the same atlas
            return
        dp, du, di = decal
        patch = np.asarray(self._read(12))
        pos, _, uv, indices = paint
        faces = indices.reshape(-1, 3)
        # Project only onto nearby triangles of the main diffuse map.
        near = ((pos[faces].max(axis=1) >= dp.min(axis=0) - .015)
                & (pos[faces].min(axis=1) <= dp.max(axis=0) + .015)).all(axis=1)
        near &= (uv[faces, 0] < .5).all(axis=1)
        pixels = np.array(self.image)
        changed = np.zeros(pixels.shape[:2], dtype=bool)
        for face in faces[near]:
            xy = uv[face] * self.image.size
            x0, y0 = np.floor(xy.min(axis=0)).astype(int)
            x1, y1 = np.ceil(xy.max(axis=0)).astype(int)
            y, x = np.mgrid[y0:y1, x0:x1].reshape(2, -1)
            bary = _barycentric(xy, np.column_stack((x, y)) + .5)
            valid = (bary >= 0).all(axis=1)
            world = bary[valid] @ pos[face]
            for tri in di.reshape(-1, 3):
                weights = _barycentric(dp[tri][:, [0, 2]], world[:, [0, 2]])
                mask = (weights >= 0).all(axis=1) & (np.abs(weights @ dp[tri, 1] - world[:, 1]) < .015)
                ix, iy = x[valid][mask], y[valid][mask]
                u, v = (weights[mask] @ du[tri] * patch.shape[1::-1]).astype(int).T
                ink = patch[v, u].astype(float)
                a = ink[:, 3:] / 255
                pixels[iy, ix, :3] = (1 - a) * pixels[iy, ix, :3] + a * ink[:, :3]
                changed[iy, ix] = True
        if not changed.any():
            raise ValueError('DOME wiper decal missed the hood')
        self.image = Image.fromarray(pixels)

    def bind_ground(self, buf, mdl, mats, hq, positions, indices):
        """Bind a linear, inline underbody shadow to the native ground pass."""
        prof = getattr(self, 'donor_profile', None)
        if prof is not None:
            tier_prof = prof['hq'] if hq else prof['race']
            mi = int(tier_prof['shadow_plane_slot'])
            expected_tid = int(tier_prof['shadow_orig_tid'])
            ground_slot = int(tier_prof['ground_tex_slot'])
        else:
            mi = 171 if hq else 123
            expected_tid = 6
            ground_slot = 8
        rm, _ = mdl.resolve_mesh_material(mi)
        table = struct.unpack_from('<Q', buf, mats + rm * 48 + 16)[0]
        p3 = struct.unpack_from('<Q', buf, mdl._mesh_tbl + mi * 128 + 112)[0]
        nv, _, ni, _, size, _, vb = struct.unpack_from('<6IQ', buf, p3)
        if (nv, ni, size) != (4, 6, 80) or struct.unpack_from('<I', buf, table)[0] != expected_tid:
            raise ValueError('Unrecognized GTBE_SHADOW_PLANE layout')
        plane = np.frombuffer(buf, '<f4', 20, vb).reshape(4, 5).copy()
        xz = plane[:, [0, 2]]
        if self.mirrored_ground:
            # Native pdi_textureMap samples a half-width mask twice. The
            # centerline at U=1 must be dark, even in lower mip levels.
            if not np.allclose(plane[:, 3:], [[2, 0], [2, 1], [0, 1], [0, 0]]):
                raise ValueError('Expected the stock mirrored ShadowPlane UVs')
        else:
            # Reproduce the first ground build for comparison.
            uv = (xz - xz.min(axis=0)) / np.ptp(xz, axis=0)
            uv[:, 1] = 1 - uv[:, 1]
            plane[:, 3:] = uv
            buf[vb:vb + 80] = plane.tobytes()
        source = None
        if self.mirrored_ground and hasattr(self,'source_root'):
            from modkit.targets.gt7.ground_mask import source_plane
            source = source_plane(self.source_root,plane)
        if source is not None:
            image, report = source
            buf[vb:vb+80] = plane.tobytes()
        else:
            report = None
            strength = float(getattr(self, 'ground_shadow_strength', 0.83))
            max_y = float(getattr(self, 'ground_shadow_max_y', 0.50))
            image = _footprint(positions, indices, xz, mirrored=self.mirrored_ground,
                               strength=strength, max_y=max_y)
        digest = _append_bc7(buf, mdl, ground_slot, image, srgb=False)
        struct.pack_into('<I', buf, table, ground_slot)
        return {'slot': ground_slot, 'size': list(image.size), 'bc7_sha256': digest,
                'source': report, 'strength': float(getattr(self, 'ground_shadow_strength', 0.83))}


def _barycentric(tri, points):
    basis = tri[1:] - tri[0]
    if abs(np.linalg.det(basis)) < 1e-10:
        return np.full((len(points), 3), -1.0)
    uv = (points - tri[0]) @ np.linalg.inv(basis)
    return np.column_stack((1 - uv.sum(axis=1), uv))


def _footprint(positions, indices, plane, *, mirrored, strength=0.83, max_y=0.50):
    """Rasterize the GT5 underbody and feather to white at the plane perimeter."""
    top = (positions[:, [0, 2]] - plane.min(axis=0)) / np.ptp(plane, axis=0)
    top[:, 1] = 1 - top[:, 1]
    mask = Image.new('L', (256, 512))
    draw = ImageDraw.Draw(mask)
    xy = np.rint(top * mask.size).astype(int)
    tris = indices.reshape(-1, 3)
    for tri in tris[positions[tris, 1].min(axis=1) < float(max_y)]:
        draw.polygon(xy[tri].ravel().tolist(), fill=255)
    # This shader reads linear grayscale (white transmits all light), not alpha.
    soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(14)), dtype=float)
    y, x = np.mgrid[0:mask.height, 0:mask.width]
    edge = np.minimum.reduce((x, y, mask.width - 1 - x, mask.height - 1 - y))
    fade = np.clip((edge - 6) / 28, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    gray = np.rint(255 - float(strength) * soft * fade).astype(np.uint8)
    if mirrored:
        # Combine the port and starboard silhouettes *after* feathering
        # the perimeter, so there is no second fade at the mirror seam.
        gray = np.minimum(gray[:, :128], gray[:, :127:-1])
    return Image.fromarray(gray).resize((128, 256), Image.Resampling.BOX).convert('RGBA')


def _append_bc7(buf, mdl, tid, image, *, srgb, force_srgb=False):
    desc = mdl.txs3.descs[tid]
    img_idx = desc.img_idx
    if (desc.dfmt != txs3.DFMT_BC7
            or (desc.is_srgb != srgb and not (srgb and force_srgb))
            or img_idx >= len(mdl.txs3.img_entries)
            or not mdl.txs3.img_entries[img_idx][0]
            or img_idx in txs3.parse_sepdat_map(buf)[1]):
        raise ValueError(f'Expected inline BC7 slot {tid}')

    payload = _bc7_mips(image)
    w, h = image.size
    levels = max(w, h).bit_length()
    txs = struct.unpack_from('<Q', buf, 0x108)[0]
    descs, images = struct.unpack_from('<QQ', buf, txs + 32)
    d = descs + tid * 72
    if force_srgb and srgb and not desc.is_srgb:
        dw1 = struct.unpack_from('<I', buf, d + 4)[0]
        dw1 = (dw1 & ~(0xF << 26)) | (9 << 26)
        struct.pack_into('<I', buf, d + 4, dw1)
    # Each car needs its own resource key even with both cars loaded.
    digest = hashlib.sha256(payload).hexdigest()
    key = struct.unpack_from('<Q', buf, d + 64)[0]
    if desc.name.startswith('ct_') and len(desc.name) >= 51:
        buf[key + 3:key + 51] = digest[:48].encode('ascii')
    elif not desc.name.startswith('ct_'):
        raise ValueError(f'Unexpected texture name {desc.name!r}')
    buf.extend(bytes(-len(buf) % 256))
    struct.pack_into('<3I', buf, d + 8, 0x70000000 | ((h - 1) << 14) | (w - 1),
                     0x96D00FAC | ((levels - 1) << 16), (w - 1) << 13)
    struct.pack_into('<I', buf, d + 28, len(payload))
    struct.pack_into('<QIIHHI', buf, images + img_idx * 48, len(buf), len(payload),
                     0x01000700 | (levels << 16), w, h, 1)
    buf.extend(payload)
    return digest
