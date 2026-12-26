#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
Compile real GT5 manufacturer PNG logos (e.g. dome_L.png) into GT7 brand_logo_* assets:
- brand_logo_l_b / l_w / m_b / m_w: BC7 Mode 6 swizzled IDP0+TXS3 containers
- brand_logo_mono: Monochrome SVG traced directly from the source alpha silhouette
"""

from __future__ import annotations

import struct
from typing import Dict

import numpy as np
from PIL import Image

from modkit.formats.gt7 import bc7 as gt7_logo_gen, txs3 as gt7_txs3


def _extract_orange_only_rgba(im: Image.Image) -> Image.Image:
    """Keep only orange strokes/fills (R > 150 and R - B > 70), clearing black borders/shadows."""
    arr = np.array(im.convert('RGBA'), dtype=np.uint8)
    r = arr[:, :, 0].astype(np.int32)
    b = arr[:, :, 2].astype(np.int32)
    a = arr[:, :, 3]
    mask = (a > 32) & (r > 150) & ((r - b) > 70)
    out = np.zeros_like(arr)
    out[mask] = arr[mask]
    return Image.fromarray(out, 'RGBA')


def _crop_to_alpha(im: Image.Image, alpha_thresh: int = 8) -> Image.Image:
    rgba = im.convert('RGBA')
    arr = np.array(rgba)
    ys, xs = np.where(arr[:, :, 3] > alpha_thresh)
    if len(xs) == 0:
        return rgba
    x0 = max(0, int(xs.min()) - 2)
    y0 = max(0, int(ys.min()) - 2)
    x1 = min(rgba.width, int(xs.max()) + 3)
    y1 = min(rgba.height, int(ys.max()) + 3)
    return rgba.crop((x0, y0, x1, y1))


def _adapt_for_background(cropped: Image.Image, dark_bg: bool) -> Image.Image:
    """Ensure dark-bg variants (_b) invert neutral dark strokes to light white while keeping color accents."""
    arr = np.array(cropped.convert('RGBA'), dtype=np.float32)
    if not dark_bg:
        return cropped.convert('RGBA')

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    # Neutral dark pixels (black lettering / dark borders) invert to crisp light foreground
    neutral_dark = (alpha > 8) & (chroma < 42.0) & (lum < 140.0)
    out = arr.copy()
    inv = np.clip(255.0 - lum, 185.0, 255.0)
    out[neutral_dark, 0] = inv[neutral_dark]
    out[neutral_dark, 1] = inv[neutral_dark]
    out[neutral_dark, 2] = inv[neutral_dark]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGBA')


def fit_logo_on_canvas(
    src_png_path: str,
    width: int,
    height: int,
    dark_bg: bool,
    fill_ratio: float = 0.68,
    orange_only: bool = False,
) -> Image.Image:
    """Crop transparent margins, adapt contrast for dark/light UI, and center cleanly."""
    im = Image.open(src_png_path).convert('RGBA')
    if orange_only:
        im = _extract_orange_only_rgba(im)
        adapted = _crop_to_alpha(im)
    else:
        cropped = _crop_to_alpha(im)
        adapted = _adapt_for_background(cropped, dark_bg=dark_bg)

    max_w = max(8, int(round(width * fill_ratio)))
    max_h = max(8, int(round(height * fill_ratio)))
    scale = min(max_w / max(1, adapted.width), max_h / max(1, adapted.height))
    tw = max(1, int(round(adapted.width * scale)))
    th = max(1, int(round(adapted.height * scale)))

    resized = adapted.resize((tw, th), Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    canvas.alpha_composite(resized, dest=((width - tw) // 2, (height - th) // 2))
    return canvas


def build_mono_svg_from_png(
    src_png_path: str,
    view_w: int = 960,
    view_h: int = 480,
    alpha_thresh: int = 96,
    detailed: bool = False,
    orange_only: bool = False,
) -> bytes:
    """Trace the alpha silhouette of src_png_path into a crisp white RLE SVG for GT7 Brand Central."""
    im = Image.open(src_png_path).convert('RGBA')
    if orange_only:
        im = _extract_orange_only_rgba(im)
    cropped = _crop_to_alpha(im)

    # Fit cropped silhouette to 180x90 tracing grid mapped cleanly inside view_w x view_h
    grid_w, grid_h = (360, 180) if detailed else (180, 90)
    scale = min((grid_w * 0.80) / max(1, cropped.width), (grid_h * 0.80) / max(1, cropped.height))
    tw = max(1, int(round(cropped.width * scale)))
    th = max(1, int(round(cropped.height * scale)))
    mask_img = cropped.resize((tw, th), Image.Resampling.LANCZOS)
    canvas = Image.new('RGBA', (grid_w, grid_h), (0, 0, 0, 0))
    canvas.alpha_composite(mask_img, dest=((grid_w - tw) // 2, (grid_h - th) // 2))
    alpha = np.array(canvas)[:, :, 3] >= alpha_thresh

    if detailed:
        from PIL import ImageFilter
        inner = np.asarray(canvas.getchannel('A').filter(ImageFilter.MinFilter(7))) >= alpha_thresh
        alpha &= ~inner | (np.asarray(canvas.convert('L')) < 130)

    sx = view_w / grid_w
    sy = view_h / grid_h
    cmds = []
    for y in range(grid_h):
        row = alpha[y]
        x = 0
        while x < grid_w:
            if row[x]:
                x1 = x + 1
                while x1 < grid_w and row[x1]:
                    x1 += 1
                rx = round(x * sx, 1)
                ry = round(y * sy, 1)
                rw = round((x1 - x) * sx, 1)
                rh = round(sy + 0.15, 1)
                cmds.append(f'M{rx} {ry}h{rw}v{rh}h-{rw}z')
                x = x1
            else:
                x += 1

    path_d = ''.join(cmds)
    svg = (
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{view_w}px" height="{view_h}px" viewBox="0 0 {view_w} {view_h}">\n'
        f'  <path fill="#FFFFFF" d="{path_d}"/>\n'
        f'</svg>\n'
    )
    return svg.encode('utf-8')


def _fit_cover_rgba(im: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize and center-crop RGBA image to cover exact (target_w, target_h) without bars."""
    src_w, src_h = max(1, im.width), max(1, im.height)
    scale = max(target_w / src_w, target_h / src_h)
    nw = max(target_w, int(round(src_w * scale)))
    nh = max(target_h, int(round(src_h * scale)))
    resized = im.convert('RGBA').resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def compile_thumbnail_73_img(orig_img_bytes: bytes, src_png_path: str) -> bytes:
    """Compile a Brand Central 800x450 BC7 IDP0+TXS3 thumbnail (thumbnail/73_00.img) from src_png_path."""
    txs_off = orig_img_bytes.find(b'3SXT')
    if txs_off == -1:
        raise ValueError('Not an IDP0+TXS3 container')

    buf = bytearray(orig_img_bytes)
    foff, bsz, _flg, iw, ih = struct.unpack_from('<QIIHH', buf, txs_off + 0xB8)
    abs_data = txs_off + foff

    im = _fit_cover_rgba(Image.open(src_png_path), iw, ih)
    bw, bh = max(1, (iw + 3) // 4), max(1, (ih + 3) // 4)
    lin = gt7_logo_gen.encode_bc7_mode6_linear(np.array(im, dtype=np.uint8))
    swiz = gt7_logo_gen.swizzle_1d_thin_elements(lin, bw, bh, 16)
    if len(swiz) < bsz:
        swiz = swiz + b'\x00' * (bsz - len(swiz))
    buf[abs_data : abs_data + bsz] = swiz[:bsz]
    return bytes(buf)


def patch_idp0_txs3_with_png(
    orig_img_bytes: bytes,
    src_png_path: str,
    dark_bg: bool,
    orange_only: bool = False,
) -> bytes:
    """Replace IDP0+TXS3 BC7 texture payload with resized real manufacturer logo mipmaps."""
    txs_off = orig_img_bytes.find(b'3SXT')
    if txs_off == -1:
        raise ValueError('Not an IDP0+TXS3 container')

    buf = bytearray(orig_img_bytes)
    foff, bsz, _flg, iw, ih = struct.unpack_from('<QIIHH', buf, txs_off + 0xB8)
    w0 = struct.unpack_from('<I', buf, txs_off + 0x80)[0]
    pitch_px = ((w0 >> 13) & 0x3FFF) + 1
    pitch_bw0 = max(1, pitch_px // 4)
    abs_data = txs_off + foff

    pil_mip0 = fit_logo_on_canvas(src_png_path, iw, ih, dark_bg=dark_bg, orange_only=orange_only)
    data_buf = bytearray(bsz)

    cw, ch = iw, ih
    pos = 0
    for mip_idx in range(9):
        if cw < 1 or ch < 1:
            break
        bw, bh = max(1, (cw + 3) // 4), max(1, (ch + 3) // 4)
        if mip_idx == 0:
            mbw = max(bw, pitch_bw0)
            mbh = 1 << (bh - 1).bit_length() if (mbw != bw and bh > 1) else bh
        else:
            mbw = 1 << (bw - 1).bit_length() if bw > 1 else 1
            mbh = 1 << (bh - 1).bit_length() if bh > 1 else 1
        pbw = max(8, ((mbw + 7) // 8) * 8)
        pbh = max(8, ((mbh + 7) // 8) * 8)
        mip_sz = pbw * pbh * 16
        if pos + mip_sz > bsz:
            break
        mip_img = pil_mip0 if mip_idx == 0 else pil_mip0.resize((cw, ch), Image.Resampling.LANCZOS)
        lin = gt7_logo_gen.encode_bc7_mode6_linear(np.array(mip_img, dtype=np.uint8))
        if mbw != bw or mbh != bh:
            lin_arr = np.frombuffer(lin, dtype=np.uint8).reshape(bh, bw, 16)
            pad_lin = np.zeros((mbh, mbw, 16), dtype=np.uint8)
            pad_lin[:bh, :bw, :] = lin_arr
            swiz = gt7_logo_gen.swizzle_1d_thin_elements(pad_lin.tobytes(), mbw, mbh, 16)
        else:
            swiz = gt7_logo_gen.swizzle_1d_thin_elements(lin, bw, bh, 16)
        data_buf[pos : pos + len(swiz)] = swiz[: min(len(swiz), bsz - pos)]
        pos += mip_sz
        cw = max(1, cw // 2)
        ch = max(1, ch // 2)

    buf[abs_data : abs_data + bsz] = data_buf
    return bytes(buf)


def compile_brand_logos_from_png(
    vfs,
    slug: str,
    src_png_path: str,
    template_slug: str = 'mazda',
    include_2k: bool = False,
    orange_only: bool = False,
    detailed: bool = False,
) -> Dict[str, bytes]:
    """Compile all 4K (and optionally 2K) brand_logo_* payloads from a real RGBA PNG logo."""
    sizes = ('4k', '2k') if include_2k else ('4k',)
    out: Dict[str, bytes] = {}
    mono_svg = build_mono_svg_from_png(src_png_path, orange_only=orange_only, detailed=detailed)
    for sz in sizes:
        out[f'piece/{sz}/brand_logo_mono/{slug}.img'] = mono_svg
        for variant, dark_bg in (
            ('brand_logo_l_b', True),
            ('brand_logo_l_w', False),
            ('brand_logo_m_b', True),
            ('brand_logo_m_w', False),
        ):
            tmpl_path = f'piece/{sz}/{variant}/{template_slug}.img'
            raw_tmpl = vfs.read_node(vfs.lookup(tmpl_path)[2])
            out[f'piece/{sz}/{variant}/{slug}.img'] = patch_idp0_txs3_with_png(
                raw_tmpl, src_png_path, dark_bg=dark_bg and not detailed, orange_only=orange_only
            )
    return out
