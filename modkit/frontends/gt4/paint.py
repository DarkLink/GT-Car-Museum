# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Decode GT4 Pat0 changes into exact source image substitutions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from PIL import Image

from modkit.paths import sha256_file
from .car4 import read_car4, read_mdls
from .model_tool import tex1


def image_key(image):
    return (*image.size, hashlib.sha256(image.tobytes()).digest())


def patch_banks(data, model_size):
    """Pat0 offsets are local to the patch. Each record targets the unpatched MDLS."""
    if len(data) < 32 or data[:4] != b"Pat0":
        raise ValueError("Invalid GT4 paint patch")
    count, width = struct.unpack_from("<HH", data, 16)
    directory_end = 32 + 4 * count * width
    if not 1 <= count <= 128 or directory_end > len(data) or (count > 1 and not width):
        raise ValueError("Invalid GT4 paint directory")
    banks = []
    for index in range(count):
        records = {}
        for ptr in struct.unpack_from(f"<{width}I", data, 32 + 4 * index * width):
            if not directory_end <= ptr <= len(data) - 8:
                raise ValueError("Invalid GT4 paint pointer")
            at, size = struct.unpack_from("<II", data, ptr)
            end = at + size
            if not size or end > model_size or ptr + 8 + size > len(data) or at in records:
                raise ValueError("Invalid GT4 paint span")
            records[at] = data[ptr + 8:ptr + 8 + size]
        spans = sorted((at, len(value)) for at, value in records.items())
        if any(a + n > b for (a, n), (b, _) in zip(spans, spans[1:])):
            raise ValueError("Overlapping GT4 paint patches")
        if index and spans != layout:
            raise ValueError("GT4 paint banks disagree on layout")
        layout = spans
        banks.append(records)
    return banks


def _png(path):
    with Image.open(path) as image:
        return image.convert("RGBA")


def load_variants(root, manifest, code, tool):
    """Match the menu palette to each tier by pixels, never by texture number."""
    raw = (root / "source/car/menu" / code).read_bytes()
    sections = read_car4(raw)["sections"]
    patch = sections.get("body_patch")
    if not patch or not patch["span"]:
        return {"unresolved": "no body Pat0"}
    body = sections["body"]
    start, size = body["offset"], body["mdls_bytes"]
    model = raw[start:start + size]
    banks = patch_banks(raw[patch["offset"]:][:patch["span"]], len(model))
    if len(banks) == 1:
        return None
    if tool is None:
        return {"unresolved": "Pat0 requires the original texture decoder"}
    if sha256_file(tool) != manifest["model_tool_sha256"]:
        raise ValueError("GT4 paint decoder differs from archived decoder")
    items = json.loads((root / "variations.json").read_text(encoding="utf-8"))["items"]
    rows = sorted(items, key=lambda r: r["VarOrder"])
    if [r["VarOrder"] for r in rows] != list(range(1, len(banks) + 1)):
        raise ValueError("GT4 paint order does not match Pat0")
    sets = [s for s in read_mdls(model)["texture_sets"] if s["count"]]
    affected = [s for s in sets if any(at < s["offset"] + s["size"] and at + len(value) > s["offset"]
                                       for at, value in banks[0].items())]
    if len(affected) != 1 or affected[0]["slot"] or affected[0]["color"]:
        return {"unresolved": "multi-set Pat0"}
    desc = affected[0]
    start, end = desc["offset"], desc["offset"] + desc["size"]
    if any(at < end and at + len(value) > start and not start <= at <= end - len(value)
           for at, value in banks[0].items()):
        raise ValueError("GT4 paint patch crosses texture boundary")
    offsets = [at for at in banks[0] if start <= at < end]
    if not offsets:
        return {"unresolved": "no texture changes in Pat0"}
    if any(model[at:at + len(banks[0][at])] != banks[0][at] for at in offsets):
        raise ValueError("GT4 base texture is not the first Pat0 bank")
    original = [_png(root / "textures/menu/body/color0_set0" / f"{i}.png")
                for i in range(desc["count"])]
    variants = []
    for bank in banks[1:]:
        tex = bytearray(model[start:end])
        for at in offsets:
            tex[at - start:at - start + len(bank[at])] = bank[at]
        mapped = {}
        with TemporaryDirectory() as tmp:
            tex1(tool, bytes(tex), desc["count"], Path(tmp))
            for i, old in enumerate(original):
                new = _png(Path(tmp) / f"{i}.png")
                if old.size != new.size or old.getchannel("A").tobytes() != new.getchannel("A").tobytes():
                    raise ValueError("GT4 paint changes layout or opacity")
                key = image_key(old)
                if key in mapped and image_key(mapped[key]) != image_key(new):
                    raise ValueError("Ambiguous GT4 paint texture alias")
                mapped[key] = new
        variants.append({k: im for k, im in mapped.items() if image_key(im) != k})
    return dict(chips=[r["ColorChip0"] for r in rows], replacements=variants,
                unresolved_material_records=len(banks[0]) - len(offsets))
