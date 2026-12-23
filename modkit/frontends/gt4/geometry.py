# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Write inspection GLBs from the complete shape table, independent of draw visibility."""

from __future__ import annotations

from collections import defaultdict
import json
import struct

import numpy as np

from . import model_tool
from .car4 import read_mdls
from .commands import draw_table
from .vif import decode_shape


class ShapeScene:
    def __init__(self):
        self.data = bytearray()
        self.doc = dict(asset={"version": "2.0", "generator": "gt-car-museum-gt4"},
                        scene=0, scenes=[], nodes=[], meshes=[], bufferViews=[], accessors=[],
                        images=[], textures=[], materials=[])
        self.image_ids = {}
        self.material_ids = {}
        self.views = defaultdict(list)

    def view(self, data):
        start = len(self.data)
        self.data.extend(data)
        self.data.extend(bytes(-len(self.data) % 4))
        views = self.doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=start, byteLength=len(data)))
        return len(views) - 1

    def accessor(self, arr, position=False):
        scalar = arr.ndim == 1
        data = np.ascontiguousarray(arr, dtype="<u2" if scalar else "<f4")
        item = dict(bufferView=self.view(data.tobytes()), count=len(data),
                    componentType=5123 if scalar else 5126, type="SCALAR" if scalar else f"VEC{arr.shape[1]}")
        if position:
            item.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        self.doc["accessors"].append(item)
        return len(self.doc["accessors"]) - 1

    def material(self, mat, tex, source, slot, png):
        key = mat, tex, source, slot, png
        if key in self.material_ids:
            return self.material_ids[key]
        pbr = {"metallicFactor": 0}
        if png:
            if png not in self.image_ids:
                self.image_ids[png] = len(self.doc["images"])
                self.doc["images"].append(dict(bufferView=self.view(png.read_bytes()), mimeType="image/png",
                                               name=f"{png.parent.name}/{png.name}"))
                self.doc["textures"].append(dict(source=self.image_ids[png]))
            pbr["baseColorTexture"] = {"index": self.image_ids[png]}
        idx = self.material_ids[key] = len(self.doc["materials"])
        self.doc["materials"].append(dict(
            name=f"Mat{mat}_Tex{tex}_Set{slot}", pbrMetallicRoughness=pbr, doubleSided=True,
            extras=dict(gt4_material=mat, gt4_texture=tex, slot=slot, inspection_only=True,
                        alpha_policy="unresolved", texture_source=source, png_bound=bool(png))))
        return idx

    def add(self, name, info, primitives):
        idx = len(self.doc["nodes"])
        self.doc["meshes"].append(dict(name=name, primitives=primitives, extras=info))
        self.doc["nodes"].append(dict(name=name, mesh=idx))
        for hint in info["draw_hints"]:
            self.views[hint["view"]].append(idx)

    def save(self, path, *, all_shapes=True):
        # Model views are inspection selections. The full table includes inactive
        # and local-space shapes and cannot be treated as a simultaneous draw.
        nodes = self.doc["nodes"]
        if not nodes:
            raise ValueError("No decoded shapes")
        scenes = self.doc["scenes"]
        for view, indices in sorted(self.views.items()):
            scenes.append(dict(name=view, nodes=list(dict.fromkeys(indices))))
        if all_shapes:
            scenes.append(dict(name="All source shapes", nodes=list(range(len(nodes)))))
        if not scenes:
            raise ValueError("Missing scene selection")
        if not self.doc["images"]:
            del self.doc["images"], self.doc["textures"]
        self.doc["buffers"] = [dict(byteLength=len(self.data))]
        doc = json.dumps(self.doc, allow_nan=False, separators=(",", ":")).encode()
        doc += b" " * (-len(doc) % 4)
        header = struct.pack("<4sIIII", b"glTF", 2, 28 + len(doc) + len(self.data), len(doc), 0x4E4F534A)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(header + doc + struct.pack("<I4s", len(self.data), b"BIN\0") + self.data)


def export_model(data, path, texture_dir, tier, role, tool=None):
    meta = read_mdls(data)
    draws, issues = draw_table(data, meta)
    images, image_issues = model_tool.extract(tool, data, meta, texture_dir)
    issues.extend(image_issues)
    scene = ShapeScene()
    coverage = dict(shapes_expected=len(meta["shapes"]), shapes_decoded=0,
                    triangles_expected=sum(s["triangles"] for s in meta["shapes"]),
                    triangles_decoded=0, vertices_decoded=0, packets_decoded=0,
                    textures_expected=sum(s["count"] for s in meta["texture_sets"]), textures_decoded=len(images),
                    uv_packets=0, bound_packets=0, external_uv_packets=0, zero_normals=0,
                    second_banks=0, shapes_without_draw_hints=0)
    for number, shape in enumerate(meta["shapes"]):
        try:
            packets = decode_shape(data, shape)
            if any(mat >= len(meta["materials"]) for mat, _, _, _ in packets):
                raise ValueError("Material outside model set")
        except ValueError as exc:
            issues.append(f"Shape {number}: {exc}")
            continue
        hints = draws.get(number, [])
        bindings = {(hint["texture_source"], hint["slot"]) for hint in hints}
        source, slot = next(iter(bindings)) if len(bindings) == 1 else ("unresolved", None)
        info = dict(shape=number, role=role, tier=tier, draw_hints=hints,
                    motion="unresolved", active_state="unresolved", light_channel="unresolved")
        if not hints:
            coverage["shapes_without_draw_hints"] += 1
        primitives = []
        for packet, (mat, tex, banks, idx) in enumerate(packets):
            attrs = {}
            for bank, streams in enumerate(banks):
                for attr, arr in streams.items():
                    name = attr
                    if bank:
                        name = "_GT4_SECOND_" + attr
                    if attr == "NORMAL":
                        zeros = int(np.count_nonzero(~arr.any(axis=1)))
                        coverage["zero_normals"] += zeros
                        if zeros and not bank:
                            name = "_GT4_NORMAL"
                    attrs[name] = scene.accessor(arr, position=attr == "POSITION")
            png = None
            if "TEXCOORD_0" in attrs:
                coverage["uv_packets"] += 1
                if source == "local":
                    png = images.get((0, slot, tex))
                elif source == "external":
                    coverage["external_uv_packets"] += 1
                if png:
                    coverage["bound_packets"] += 1
            coverage["second_banks"] += len(banks) - 1
            material = scene.material(mat, tex, source, slot, png)
            primitives.append(dict(attributes=attrs, indices=scene.accessor(idx), material=material,
                                   extras={"gt4_packet": packet}))
        scene.add(f"{tier}/{role}/shape{number}", info, primitives)
        coverage["shapes_decoded"] += 1
        coverage["packets_decoded"] += len(packets)
        coverage["vertices_decoded"] += shape["vertices"]
        coverage["triangles_decoded"] += shape["triangles"]
    if coverage["zero_normals"]:
        issues.append("Authored zero normals retained in custom attributes")
    if coverage["second_banks"]:
        issues.append("Secondary vertex banks retained, selection unresolved")
    if coverage["shapes_without_draw_hints"]:
        issues.append("Some shapes have no statically resolved draw")
    if coverage["external_uv_packets"]:
        issues.append("External texture sets require runtime bindings")
    if coverage["uv_packets"] != coverage["bound_packets"] + coverage["external_uv_packets"]:
        issues.append("Some textured packets lack a unique local binding")
    if coverage["shapes_decoded"]:
        scene.save(path)
    return dict(mdls=meta, coverage=coverage, issues=issues, tier=tier, role=role,
                draws={str(k): v for k, v in draws.items()})
