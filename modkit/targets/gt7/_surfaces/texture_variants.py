# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Texture-driven factory rows on the existing stock material switch."""
from __future__ import annotations

from collections import Counter
import struct

from PIL import Image

from modkit.formats.gt7 import mdl4, txs3
from . import body_textures, mdl4_compiler as compiler, source_surfaces


def substitute(charts, replacements, key_for):
    """Rebuild identical UV charts and gutters, including periodic maps."""
    other = source_surfaces.InteriorAtlas(side=charts.side)
    other.periods.update(charts.periods)
    hits = 0
    for key, image in charts.images.items():
        alt = replacements.get(key_for(image))
        if alt is not None:
            if alt.size != image.size:
                raise ValueError("Variant changes source chart dimensions")
            hits += 1
        other.images[key] = image if alt is None else alt
    if not hits:
        raise ValueError("No matching source textures in this geometry tier")
    image = other.finish()
    if other.rects != charts.rects:
        raise ValueError("Factory paint changed atlas UV layout")
    return image, hits


def _spares(template, model, stats):
    # Use only retired, privately addressed, originally inline images.
    original = mdl4.parse_mdl4(template)
    counts = Counter(d.img_idx for d in model.txs3.descs)
    for tid in stats["inactive_images"]:
        d = model.txs3.descs[tid]
        if (d.is_srgb and d.dfmt == txs3.DFMT_BC7 and len(d.name) == 51
                and counts[d.img_idx] == 1 and d.img_idx not in original.img_sep
                and original.txs3.descs[tid].img_idx == d.img_idx):
            yield tid


def install(template, raw, stats, charts, variants, key_for):
    model = mdl4.parse_mdl4(raw)
    out = bytearray(raw)
    live = stats["geometry_cleanup"]["live"]
    panel, = stats["body_geometry_slots"]
    desc = model.t4_tables[1]
    if not desc.n_rows or not desc.cnt or any(compiler._mesh_t4_col(raw, model, i)[0] == 1 for i in live):
        raise ValueError("Expected an unoccupied factory switch")
    material = model.resolve_mesh_material(panel)[0]
    atlas = stats["diffuse_atlas"]
    tex_ids = model.materials[material].tex_ids
    if tex_ids.count(atlas["slot"]) != 1:
        raise ValueError("Ambiguous body sampler")
    sampler = tex_ids.index(atlas["slot"])
    protected = {model.resolve_mesh_material(i)[0] for i in live}
    allocator = compiler._RoleMaterialAllocator(out, model, protected)
    ids = [material]
    textures = [atlas["slot"]]
    digests = [atlas["bc7_sha256"]]
    spares = list(_spares(template, model, stats))
    hits = []
    if len(spares) < len(variants["replacements"]):
        raise ValueError("Insufficient private texture slots for factory colors")
    for tid, replacements in zip(spares, variants["replacements"]):
        image, count = substitute(charts, replacements, key_for)
        hits.append(count)
        if list(image.size) != atlas["size"]:
            image = image.resize(tuple(atlas["size"]), Image.Resampling.LANCZOS)
        digests.append(body_textures._append_bc7(out, model, tid, image, srgb=True))
        textures.append(tid)
        ids.append(allocator.clone_combined0(material, len(tex_ids), 4 * sampler, tid))
    # No other live user of table 1. Column 0 is private to this draw.
    mesh = model._mesh_tbl + 128 * panel
    struct.pack_into("<I", out, mesh + 4, 0)
    struct.pack_into("<H", out, mesh + 20, 1)
    compiler.bind_factory_rows(raw, out, model, stats, 0, ids)
    struct.pack_into("<I", out, 12, len(out) - struct.unpack_from("<I", out, 8)[0])
    entry = dict(mesh=panel, materials=ids, sampler=sampler, textures=textures, digests=digests,
                 chips=variants["chips"], matched_charts=hits,
                 unresolved_material_records=variants["unresolved_material_records"])
    verify(mdl4.parse_mdl4(bytes(out)), entry)
    stats["texture_variants"] = entry
    stats["inactive_images"] = [i for i in stats["inactive_images"] if i not in textures]
    stats["paint_style"] = "factory diffuse variants"
    return bytes(out)


def verify(model, entry):
    from .surface_audit import _texture
    slot = entry["mesh"]
    ids, textures, digests = (entry[k] for k in ("materials", "textures", "digests"))
    count = len(entry["chips"])
    table = model.t4_tables[1]
    if (count < 2 or table.n_rows != count + 2
            or any(len(items) != count or len(set(items)) != count for items in (ids, textures, digests))
            or compiler._mesh_t4_col(model.data, model, slot) != (1, 0)
            or model.decode_mesh(slot) is None):
        raise ValueError("Incomplete textured factory table")
    ms, = struct.unpack_from("<Q", model.data, 0x100)
    pool, = struct.unpack_from("<Q", model.data, ms + 64)
    tables, = struct.unpack_from("<Q", model.data, ms + 96)
    base, = struct.unpack_from("<I", model.data, tables + 24 + 12)
    names, = struct.unpack_from("<Q", model.data, ms + 112)
    expected = [f"extColor{i}" for i in range(count)] + ["patternPaint", "paint"]
    for i, key in enumerate(sorted(expected)):
        off, row = struct.unpack_from("<II", model.data, names + 8 * (base + i))
        if row != expected.index(key) or not model.data.startswith(key.encode() + b"\0", pool + off):
            raise ValueError("Incorrect factory row name")
    for i in range(count + 2):
        row = i if i < count else 0
        actual = model.resolve_mesh_material(slot, variant_row=i)[0]
        if actual != ids[row] or model.materials[actual].tex_ids[entry["sampler"]] != textures[row]:
            raise ValueError("Factory color sampler mismatch")
        if i < count:
            _texture(model, textures[row], digests[row], True)
