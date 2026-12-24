# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Build a static, inspectable source scene. No registry, GT7 vehicle or live allocation."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np
from PIL import Image

from .car4 import read_car4, read_mdls
from .commands import draw_table
from .cutouts import clip_cards, is_card
from .export_ir import verify_archive
from .geometry import ShapeScene
from .pose import axle_dimensions, scale, static_path, tire_profile, transform, translation
from .specdb import identifier, normalized_physics, read_record
from .vif import decode_shape


def verified_input(root):
    """Recheck identity and primary links against the archived database."""
    manifest = verify_archive(root)
    label = identifier(root.name)
    if (manifest.get("ir_version") != "gt4-inspection-1" or manifest.get("source_gen") != "gt4"
            or manifest.get("museum_uid") != "gt4:" + label or manifest.get("orig_label") != label
            or manifest.get("export_status") != "partial" or not manifest.get("model_tool_sha256")):
        raise ValueError("Expected a GT4 inspection bundle with decoded textures")
    record = read_record(root / "source/specdb.sqlite", label)
    physics = normalized_physics(record)
    if (physics != json.loads((root / "physics.json").read_text(encoding="utf8"))
            or manifest["orig_car_id"] != physics["car_id"] or record["build"] != manifest["source_build"]
            or manifest["orig_model_code"] != record["model_code"]):
        raise ValueError("Mismatched GT4 source identity or physics")
    code = identifier(record["model_code"])
    tiers = [tier for tier in ("menu", "lod", "open") if (root / "source/car" / tier / code).is_file()]
    if tiers[:2] != ["menu", "lod"] or (record["car"]["OpenModel"] and "open" not in tiers):
        raise ValueError("Missing GT4 model tier")
    return manifest, physics, tiers


def wheel_layout(wheels, topology):
    keys = set(wheels)
    if topology == "four_wheels" and keys == {0, 1, 2, 3}:
        return "individual"
    if keys == {0, 2, 3} and abs(wheels[0][0, 3]) < 1e-5:
        if topology == "single_front":
            return "single_front"
        if topology == "four_wheels":
            return "paired_front"
    raise ValueError("Wheel callbacks disagree with chassis topology")


def paired_centres(packets):
    """Require two disconnected rim halves before instancing two front tires."""
    positions = []
    for _, _, _, _, streams, indices in packets:
        v = streams["POSITION"]
        x = v[indices.reshape(-1, 3), 0]
        if np.any((x.min(1) <= 0) & (x.max(1) >= 0)):
            raise ValueError("Front rim geometry crosses the paired axle midpoint")
        positions.append(v)
    points = np.concatenate(positions)
    centres = []
    for sign in (-1, 1):
        half = points[points[:, 0] * sign > 0]
        if not len(half) or np.min(half[:, 0] * sign) <= 0:
            raise ValueError("Incomplete paired front wheel")
        # Take the plane of the outer ring, independent of hub protrusions.
        radial = np.linalg.norm(half[:, 1:], axis=1)
        ring = half[np.isclose(radial, radial.max(), atol=1e-4), 0]
        centres.append(float((ring.min() + ring.max()) / 2))
    return centres


def local_rims(mounts, callback, geometry):
    """Convert world-space triangles to outer-edge, inward-positive rim space."""
    pos, nrm, uv, idx = geometry
    faces = idx.reshape(-1, 3)
    selected = [m for m in mounts if m["callback"] == callback]
    paired = len(selected) == 2
    if (len(selected) not in (1, 2) or any(m["shared_rim"] != paired for m in selected)
            or paired and {m["corner"] for m in selected} != {0, 1}):
        raise ValueError("Ambiguous rim callback")
    if paired:
        x = pos[faces, 0]
        if np.any((x.min(1) <= 0) & (x.max(1) >= 0)):
            raise ValueError("Paired rim crosses center")
    for mount in selected:
        corner = mount["corner"]
        sign = -1 if corner % 2 else 1
        subset = faces[x[:, 0] * sign < 0] if paired else faces
        if not len(subset):
            continue
        used, local = np.unique(subset[:, ::sign].ravel(), return_inverse=True)
        p = pos[used] - np.asarray(mount["position"], dtype="f4")
        p[:, 0] = p[:, 0] * sign + mount["tire_width"] / 2
        n = nrm[used].copy()
        n[:, 0] *= sign
        yield corner, (p, n, uv[used], local.ravel().astype("u4"))


class Assembly:
    def __init__(self, root, physics, tier):
        self.root, self.tier = root, tier
        self.data = (root / "source/car" / tier / identifier(physics["model_code"])).read_bytes()
        self.car = read_car4(self.data)
        self.axles, self.hubs = axle_dimensions(physics, self.car["flags"])
        self.chassis = physics["chassis"]
        self.scene = ShapeScene()
        self.cache = {}
        self.counts = Counter()
        self.programs, self.deferred, self.mounts = {}, [], []

    def packets(self, role, model, matrix, part):
        if role not in self.cache:
            section = self.car["sections"][role]
            off = section["offset"]
            mdls = self.data[off:off + section["mdls_bytes"]]
            meta = read_mdls(mdls)
            _, issues = draw_table(mdls, meta)
            if issues:
                raise ValueError(f"{self.tier}/{role} invalid static command graph: {issues}")
            self.cache[role] = mdls, meta
        mdls, meta = self.cache[role]
        info = self.programs[part] = dict(role=role, model=model)
        shapes, wheels = static_path(meta["models"][model], matrix, info,
                                     hubs=self.hubs if role == "body" else None)
        if not shapes:
            raise ValueError(f"Empty {part} draw path")
        info["shapes"] = [s.shape for s in shapes]
        packets = []
        for draw in shapes:
            shape = meta["shapes"][draw.shape]
            for number, (mat, tex, banks, indices) in enumerate(decode_shape(mdls, shape)):
                if draw.texture != "local" or "TEXCOORD_0" not in banks[0]:
                    reason = "external_pass" if draw.texture == "external" else "missing_local_uv"
                    self.deferred.append(dict(part=part, shape=draw.shape, packet=number,
                                              reason=reason, triangles=len(indices) // 3))
                    continue
                # -1 means no material row on a vertex-coloured textured draw.
                if not (-1 <= mat < len(meta["materials"])) or tex < 0:
                    raise ValueError("Invalid GT4 material or texture")
                if len(banks) > 1:
                    self.counts["first_bank_only"] += 1
                packets.append((draw, number, mat, tex, banks[0], indices))
        if not packets:
            raise ValueError(f"No locally textured geometry for {part}")
        return packets, wheels

    def emit(self, part, packets, placement=None):
        role = self.programs[part]["role"]
        texdir = self.root / "textures" / self.tier / role
        primitives = []
        seen_body_centroids = set()
        for draw, number, mat, tex, streams, idx in packets:
            matrix = draw.matrix if placement is None else placement @ draw.matrix
            attrs, idx = transform(matrix, streams, idx)
            if "NORMAL" not in attrs:
                self.counts["packets_without_normals"] += 1
            elif not attrs["NORMAL"].any(axis=1).all():
                attrs["_SOURCE_NORMAL"] = attrs.pop("NORMAL")
                self.counts["packets_with_zero_normals"] += 1
            if "COLOR_0" in attrs:
                # Preserve source modulation for later PS2 blend/alpha analysis.
                attrs["_GT4_COLOR"] = attrs.pop("COLOR_0")
                self.counts["unresolved_vertex_modulation"] += 1
            png = texdir / f"color0_set{draw.slot}" / f"{tex}.png"
            if not png.is_file():
                raise ValueError(f"Missing local texture for {role} slot {draw.slot} image {tex}")
            cut = False
            if (draw.alpha_test is not False and (draw.alpha_function is None or draw.alpha_function[0] == 6)
                    and is_card(attrs["TEXCOORD_0"], idx)):
                with Image.open(png) as image:
                    mask = np.asarray(image.convert("RGBA"))[:, :, 3] > 0
                before = idx
                attrs, idx = clip_cards(attrs, idx, mask)
                cut = idx is not before
                if cut:
                    self.counts["cutout_packets"] += 1
                    self.counts["cutout_triangle_delta"] += (len(idx) - len(before)) // 3
                    if draw.alpha_test is None or draw.alpha_function is None:
                        self.counts["cutouts_unspecified_state"] += 1
            if role == "body":
                if draw.alpha_test is True and not cut:
                    with Image.open(png) as image:
                        rgba = np.asarray(image.convert("RGBA"))
                    zero_frac = float((rgba[:, :, 3] == 0).mean())
                    rgb_max = int(rgba[:, :, :3].max())
                    if zero_frac >= 0.40 and rgb_max <= 8:
                        self.deferred.append(dict(part=part, shape=draw.shape, packet=number,
                                                  reason="unclipped_black_alpha_mask",
                                                  triangles=len(idx) // 3))
                        self.counts["unclipped_black_alpha_masks"] += 1
                        continue
                tris = idx.reshape(-1, 3)
                tri_cents = (
                    set(map(tuple, np.round(attrs["POSITION"][tris].mean(axis=1) * 1000.0).astype(np.int64)))
                    if len(tris) else set()
                )
                if tri_cents and len(tri_cents & seen_body_centroids) / len(tri_cents) >= 0.90:
                    self.deferred.append(dict(part=part, shape=draw.shape, packet=number,
                                              reason="duplicate_multipass",
                                              triangles=len(idx) // 3))
                    self.counts["duplicate_multipass_packets"] += 1
                    continue
                seen_body_centroids.update(tri_cents)
            mid = self.scene.material(mat, tex, "local", draw.slot, png)
            prim = dict(material=mid, indices=self.scene.accessor(idx),
                        attributes={k: self.scene.accessor(v, k == "POSITION") for k, v in attrs.items()},
                        extras=dict(shape=draw.shape, packet=number, command=draw.offset,
                                    transform=matrix.T.ravel().tolist(), zero_alpha_cutout=cut,
                                    alpha_test=draw.alpha_test, alpha_function=draw.alpha_function))
            primitives.append(prim)
            self.counts["triangles"] += len(idx) // 3
            self.counts["packets"] += 1
        self.scene.add(part, dict(role=role, draw_hints=[dict(view="Static assembly")]), primitives)
        self.programs[part]["source_triangles"] = sum(len(p[-1]) // 3 for p in packets)
        self.programs[part]["triangles"] = sum(self.scene.doc["accessors"][p["indices"]]["count"] // 3
                                                for p in primitives)

    def build(self, output, *, rim_path=None, lift_body: bool = True):
        initial = translation(0, self.axles[0]["ride"], 0) if lift_body else np.eye(4)
        body, wheels = self.packets("body", 0, initial, "body")
        self.emit("body", body)
        layout = wheel_layout(wheels, self.chassis["topology"])
        if rim_path is not None:
            self.scene.doc["extras"] = dict(scope="static-inspection", source_tier=self.tier, layout=layout)
            self.scene.save(output, all_shapes=False)
            self.scene = ShapeScene()
            tire_scene = ShapeScene()
        for index, hub in sorted(wheels.items()):
            axle = self.axles[index // 2]
            mirror = 1 if index % 2 == 0 else -1
            pair = layout == "paired_front" and index == 0
            part = f"wheel{index}"
            rims, _ = self.packets("wheel", index, np.eye(4), part)
            radius, width = axle["rim_radius"], axle["width"]
            mount = hub @ scale(mirror, 1, 1) @ translation(-width / 2, 0, 0)
            rim_matrix = mount @ scale(radius, radius, radius)
            self.emit(part, rims, rim_matrix)
            if rim_path is not None:
                for prim in self.scene.doc["meshes"][-1]["primitives"]:
                    prim["extras"]["wheel_callback"] = index
            if pair:
                centres = paired_centres(rims)
                origins = [(i, rim_matrix @ translation(x, 0, 0)) for i, x in enumerate(centres)]
            else:
                origins = [(index, hub)]
            for corner, centre in origins:
                name = f"tire{corner}"
                tires, _ = self.packets(f"tire_{corner // 2}", corner % 2, np.eye(4), name)
                vertices = np.concatenate([p[-2]["POSITION"] for p in tires])
                radial = np.linalg.norm(vertices[:, 1:], axis=1)
                inner, outer = float(radial.min()), float(radial.max())
                self.programs[name]["section_radii"] = [inner, outer]
                tires = [(draw, number, mat, tex, tire_profile(streams, inner, outer, radius, axle["radius"]), idx)
                         for draw, number, mat, tex, streams, idx in tires]
                base = translation(*centre[:3, 3]) if pair else centre
                side = 1 if corner % 2 == 0 else -1
                pose = base @ scale(width * side, 1, 1) @ translation(-.5, 0, 0)
                if rim_path is not None:
                    self.scene, tire_scene = tire_scene, self.scene
                self.emit(name, tires, pose)
                if rim_path is not None:
                    self.scene, tire_scene = tire_scene, self.scene
                self.mounts.append(dict(corner=corner, callback=index, position=base[:3, 3].tolist(),
                                        tire_radius=axle["radius"], tire_width=width, shared_rim=pair))
        self.scene.doc["extras"] = dict(scope="static-inspection", source_tier=self.tier, layout=layout)
        self.scene.save(output if rim_path is None else rim_path, all_shapes=False)
        if rim_path is not None:
            tire_scene.doc["extras"] = dict(self.scene.doc["extras"])
            tire_scene.save(rim_path.with_name("tires.glb"), all_shapes=False)
        return dict(tier=self.tier, layout=layout, axles=self.axles, mounts=self.mounts,
                    programs=self.programs, counts=dict(self.counts), deferred=self.deferred,
                    limitations=["First branch, first vertex bank, neutral VM and color bank zero",
                                 "Tire dimensions and mount transforms are offline interpretations",
                                 "Card cutouts approximate zero alpha, including unspecified initial state",
                                 "Local diffuse only; external passes, blending, modulation and lights unresolved",
                                 "Static wheels, no steering, simulation, driver or runtime LOD switching"])
