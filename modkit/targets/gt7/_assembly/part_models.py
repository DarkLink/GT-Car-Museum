# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Offline articulated resource probes. Never publish these as vehicle payloads."""

import struct

import numpy as np

from modkit.paths import sha256_file
from . import mdl4_builder, mdl4_compiler as compiler, single_vehicle, surface_audit, wheel_surfaces
from .static_models import StaticAtlas


class RimAtlas(StaticAtlas):
    def prepared_draw(self, doc, blob, prim, pos, idx):
        geometry = super().prepared_draw(doc, blob, prim, pos, idx)
        if not self.collecting:
            callback = prim["extras"]["wheel_callback"]
            for corner, piece in self.localize(self.mounts, callback, geometry):
                group = self.groups.setdefault(corner, {})
                group[len(group)] = piece
        return geometry

    def corners(self, path, assembly, localize):
        self.groups, self.mounts, self.localize = {}, assembly["mounts"], localize
        compiler.load_glb_buckets(path, atlas=self)
        expected = {"single_front": {0, 2, 3}, "paired_front": set(range(4)),
                    "individual": set(range(4))}[assembly["layout"]]
        if set(self.groups) != expected or len(self.mounts) != len(expected):
            raise ValueError("Unexpected wheel topology")
        result = {i: compiler._merge_bucket_geometry(g) for i, g in self.groups.items()}
        if (sum(len(g[3]) for g in result.values()) != self.source_triangles * 3
                or any(len(g[0]) > 65535 for g in result.values())):
            raise ValueError("Invalid rim partition or oversized wheel")
        return result


def wheel_probe(template, folder, assembly, suffix, resource, localize):
    path = folder / "rims.glb"
    atlas = RimAtlas(path)
    corners = atlas.corners(path, assembly, localize)
    race = suffix == "race/wheel"
    slots = (((8, 3, 9), (16, 11, 17), (24, 20, 25), (32, 28, 33)) if race
             else ((1, 0, 27), (7, 6, 28), (13, 12, 29), (18, 17, 30)))
    model = compiler.gt7_mdl4.parse_mdl4(template, None)
    out = bytearray(template)
    live = {slot: i for i in corners for slot in slots[i]}
    for slot in range(model._mesh_cnt):
        if slot in live:
            compiler._patch_mesh_entry_with_buffers(out, model._mesh_tbl, slot, model.fvfs,
                                                    *corners[live[slot]])
        else:
            compiler._collapse_mesh_ranges(out, model._mesh_tbl, slot, clear_patches=True)
    out.extend(bytes(-len(out) % 256))
    struct.pack_into("<I", out, 12, len(out) - struct.unpack_from("<I", out, 8)[0])
    start = mdl4_builder.extract_shader_runtime(template)["old_gpu_code_start"]
    # Single-front probes cannot satisfy the production twelve-draw contract.
    retire = compiler._retire_wheel_buffers if len(corners) == 3 else compiler.retire_wheel_geometry
    raw, cleanup = retire(template, bytes(out), start)
    if sorted(live) != cleanup["live"]:
        raise ValueError("Wrong active wheel slots")
    stats = dict(geometry_cleanup=cleanup, triangles=atlas.source_triangles,
                 corner_triangles={i: len(g[3]) // 3 for i, g in corners.items()})
    raw = compiler.retire_unused_car_images(raw, resource, stats)
    data = wheel_surfaces.install_maps(bytearray(raw), model, atlas.image, race, stats)
    target = folder / "wheel.mdl4"
    target.write_bytes(data)
    raw = target.read_bytes()
    if raw != data:
        raise ValueError("Changed wheel output")
    checked = single_vehicle.check_loose_model(raw, stats, suffix, native=False)
    color = 6 if race else 4
    for tid, digest in stats["wheel_maps"].items():
        surface_audit._texture(checked, int(tid), digest, int(tid) == color)
    for slot, i in live.items():
        mesh = checked.decode_mesh(slot)
        p, _, uv, idx = corners[i]
        if (not np.array_equal(mesh.indices.ravel(), idx)
                or not np.allclose(mesh.positions, p, atol=.0005, rtol=0)):
            raise ValueError(f"Changed wheel draw {slot}")
        if slot == slots[i][0]:
            mat = checked.materials[checked.resolve_mesh_material(slot)[0]]
            if color not in mat.tex_ids or not np.array_equal(mesh.uvs, uv):
                raise ValueError(f"Changed wheel map {slot}")
    stats.update(sha256=sha256_file(target), source_sha256=sha256_file(path))
    return stats


def info_probe(template, folder, bounds, axles):
    front, rear = axles
    values = [*bounds["bbox_min"], *bounds["bbox_max"], front["z"], rear["z"], 2 * front["radius"]]
    data = compiler.compile_car5_info(template, bounds["bbox_min"], bounds["bbox_max"], *values[6:])
    target = folder / "info.car5"
    target.write_bytes(data)
    parsed = compiler.gt7_mdl4.parse_car5_info(target.read_bytes())
    if not parsed or not np.array_equal(np.asarray(values, dtype="f4"), [
            *parsed.bbox_min, *parsed.bbox_max, parsed.front_axle_z, parsed.rear_axle_z, parsed.tire_diameter]):
        raise ValueError("CAR5 bounds, axle or diameter mismatch")
    return dict(sha256=sha256_file(target), bounds=values[:6], axle_z=values[6:8], front_diameter=values[8],
                unresolved=["driver", "cameras", "steering", "effects", "runtime chassis"])
