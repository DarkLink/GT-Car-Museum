# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Static inspection GLBs through the loose-model compiler. No vehicle or VFS output."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import shutil
import struct
from uuid import uuid4

import numpy as np
from PIL import Image

from modkit.paths import binding_hashes, sha256_file
from . import audit_overlay, mdl4_builder, mdl4_compiler as compiler
from . import runtime_pack, single_vehicle, source_surfaces, surface_audit
from .body_textures import BodyAtlas


def high_open_layout(axles):
    """Existing GT4 high-ride policy shared by the body, wheel and CAR5 writers."""
    return float(axles[0].get("ride", 0.0)) >= 0.25


def _opaque_caster(parts):
    """Weld opaque source faces for the position-only HQ shadow pass."""
    if not parts:
        raise ValueError("No opaque source surfaces for shadow casting")
    triangles = np.concatenate(parts).reshape(-1, 3, 3)
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area).all() or not (area > 0).any():
        raise ValueError("Invalid opaque shadow triangles")
    points, indices = np.unique(triangles[area > 0].reshape(-1, 3), axis=0, return_inverse=True)
    if len(points) > 65535:
        raise ValueError("Oversized shadow caster")
    return points.astype('<f4'), indices.ravel().astype('<u2')


class StaticAtlas(BodyAtlas):
    """Single local diffuse pass with embedded PNGs and pre-transformed positions."""
    finishing = mirrored_ground = short_indices = native_lod = True

    def __init__(self, glb, *, light_shapes=None, tail_geometry=None):
        self.charts = source_surfaces.InteriorAtlas(side=1024)
        self.sealed = self.primary_mapped = False
        self.derived = 0
        self.light_shapes = set(light_shapes or ())
        self.light_groups = {}
        self.light_day_tris = 0
        self.opaque_faces = []
        self.tail_geometry = tail_geometry
        self.tail_geometry_mapped = None
        self.tail_tris = 0
        self._prim_seq = 0
        self.collecting = True
        pos, _, _, idx = compiler.load_glb_buckets(glb, atlas=self)["paint"]
        self.triangles = pos[idx]
        self.source_triangles = idx.size // 3
        if self.tail_geometry is not None:
            red_swatch = Image.new("RGBA", (16, 16), (235, 36, 24, 255))
            self.charts.images["__tail_red__"] = red_swatch
            self.charts.add("__tail_red__", red_swatch, self.tail_geometry)
            self.tail_tris = len(self.tail_geometry[3]) // 3
        self.image = self.charts.finish()
        self.rects = self.charts.rects
        self.primary = next(iter(self.rects))
        if self.tail_geometry is not None:
            self.tail_geometry_mapped = self.charts.map("__tail_red__", self.tail_geometry)
        self.collecting = False
        self._prim_seq = 0

    def prepared_draw(self, doc, blob, prim, pos, idx):
        if (doc.get("extras", {}).get("scope") != "static-inspection" or prim.get("mode", 4) != 4
                or idx.max() >= len(pos) or not np.isfinite(pos).all()):
            raise ValueError("Invalid static source geometry")
        mat = doc["materials"][prim["material"]]
        texture = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        key = doc["textures"][texture]["source"]
        attrs = prim["attributes"]
        uv = compiler._read_accessor(doc, blob, attrs["TEXCOORD_0"])
        if uv.shape != (len(pos), 2) or not np.isfinite(uv).all():
            raise ValueError("Invalid static texture coordinates")
        normal = attrs.get("NORMAL", attrs.get("_SOURCE_NORMAL"))
        if normal is None:
            nrm = compiler._compute_smooth_normals(pos, idx)
            missing = len(pos)
        else:
            nrm = compiler._read_accessor(doc, blob, normal)
            if nrm.shape != pos.shape or not np.isfinite(nrm).all():
                raise ValueError("Invalid static normals")
            zero = ~nrm.any(axis=1)
            missing = int(zero.sum())
            if missing:
                nrm[zero] = compiler._compute_smooth_normals(pos, idx)[zero]
        geom = (pos, nrm, uv, idx)
        seq = self._prim_seq
        self._prim_seq += 1
        if self.collecting:
            self.derived += missing
            if key not in self.charts.images:
                image = doc["images"][key]
                view = doc["bufferViews"][image["bufferView"]]
                start = view["byteOffset"]
                with Image.open(BytesIO(blob[start:start + view["byteLength"]])) as im:
                    if im.format != "PNG":
                        raise ValueError("Expected embedded PNG")
                    self.charts.images[key] = im.convert("RGBA")
            self.charts.add(key, self.charts.images[key], geom)
            # A texture card can project a solid rectangle even if its visible
            # pixels are just a chain. Require an entirely opaque source map.
            if (prim.get("extras", {}).get("shape") not in self.light_shapes
                    and self.charts.images[key].getextrema()[3] == (255, 255)):
                self.opaque_faces.append(pos[idx])
            if prim.get("extras", {}).get("shape") in self.light_shapes:
                self.light_day_tris += len(idx) // 3
            return geom
        self.primary_mapped = True
        mapped = self.charts.map(key, geom)
        if prim.get("extras", {}).get("shape") in self.light_shapes:
            self.light_groups.setdefault("day", {})[seq] = mapped
            self.light_groups.setdefault("lit", {})[seq] = geom
            return None
        return mapped


def compile_snapshot(source, glb, suffix, resource, axles, *,
                     light_shapes=None, tail_geometry=None, donor_profile=None,
                     patch_lights: bool | None = None, variants=None, image_key=None):
    hq = suffix == "hq/body"
    if not hq and suffix != "race/body":
        raise ValueError("Expected a body layout")
    atlas = StaticAtlas(glb, light_shapes=light_shapes, tail_geometry=tail_geometry)
    if donor_profile is not None:
        atlas.donor_profile = donor_profile
    start = mdl4_builder.extract_shader_runtime(source)["old_gpu_code_start"]
    front, rear = axles
    if high_open_layout(axles):
        atlas.ground_shadow_strength = 0.22
        atlas.ground_shadow_max_y = 0.45
    inputs = (glb, None, front["z"], rear["z"], front["track"] / 2, rear["track"] / 2)
    data, stats = single_vehicle.compile_loose_body(source, inputs, atlas, hq)
    expected_tris = atlas.source_triangles - atlas.light_day_tris + atlas.tail_tris
    if stats["total_tris"] != expected_tris or stats["total_verts"] > 65535:
        raise ValueError("Static assembly requires one complete 16-bit draw")
    stats["ground_shadow_y"] = -(front["ride"] + 0.015)
    if front["ride"] >= 0.25:
        verts = atlas.triangles.reshape(-1, 3)
        lo_y = float(verts[:, 1].min())
        height = float(verts[:, 1].max()) - lo_y
        core = verts[
            (np.abs(verts[:, 0]) <= 0.25)
            & (verts[:, 1] >= lo_y + 0.35 * height)
            & (verts[:, 1] <= lo_y + 0.65 * height)
        ]
        if len(core) == 0:
            core = verts
        cx, cy, cz = [float(v) for v in np.median(core, axis=0)]
        stats["proxy_box"] = (
            [cx - 0.04, cy - 0.02, cz - 0.04],
            [cx + 0.04, cy + 0.02, cz + 0.04],
        )
    else:
        stats["proxy_ceiling"] = min(front["radius"], rear["radius"])
    stats["derived_normals"] = atlas.derived
    caster = None
    if hq and "proxy_box" in stats and donor_profile and donor_profile["name"] != "legacy_787b":
        caster = _opaque_caster(atlas.opaque_faces)
    stats["paint_style"] = "embedded diffuse snapshot"
    data = single_vehicle.finish_loose_body(source, data, stats, start, resource, hq=hq,
                                           runtime=True, native=True, panel_slots={}, root=None,
                                           patch_lights=patch_lights, shadow_caster=caster)
    data = compiler.retire_unused_car_images(data, resource, stats)
    if variants:
        if "unresolved" in variants or not donor_profile or donor_profile["name"] == "legacy_787b":
            stats["unresolved_paint"] = variants.get("unresolved", "no audited texture switch")
        else:
            from . import texture_variants
            data = texture_variants.install(source, data, stats, atlas.charts, variants, image_key)
    stats["output_size"] = len(data)
    return data, stats


def readback(path, glb, suffix, stats):
    """Compare the actual visible draw, sampler, inline images and assembly topology."""
    data = path.read_bytes()
    if len(data) != stats["output_size"] or data[:4] != b"4LDM":
        raise ValueError("Unexpected static MDL4 size or signature")
    model = single_vehicle.check_loose_model(data, stats, suffix, native=True)
    if stats.get("texture_variants"):
        from . import texture_variants
        texture_variants.verify(model, stats["texture_variants"])
    live = set(stats["geometry_cleanup"]["live"])
    if set(audit_overlay.geometry(data)) != live:
        raise ValueError("Unexpected visible or missing draw after relocation")
    for key, srgb in (("diffuse_atlas", True), ("ground_shadow", False)):
        entry = stats[key]
        surface_audit._texture(model, entry["slot"], entry["bc7_sha256"], srgb)
    atlas = StaticAtlas(glb)
    pos, nrm, uv, idx = compiler.load_glb_buckets(glb, atlas=atlas)["paint"]
    tid = stats["diffuse_atlas"]["slot"]
    slots = [i for i in live if tid in model.materials[model.resolve_mesh_material(i)[0]].tex_ids]
    if len(slots) != 1 or not np.array_equal(pos[idx], atlas.triangles):
        raise ValueError("Expected one unaltered static body draw with the assembled atlas")
    ground = stats["ground_shadow"]["slot"]
    if not any(ground in model.materials[model.resolve_mesh_material(i)[0]].tex_ids for i in live):
        raise ValueError("Missing live ground shadow binding")
    image = model.txs3.decode_texture(tid)
    if image is None or list(image.size) != stats["diffuse_atlas"]["size"]:
        raise ValueError("Missing or resized static BC7 atlas")
    expected = atlas.image.resize(image.size, Image.Resampling.LANCZOS)
    error = np.abs(np.asarray(image, dtype=float) - np.asarray(expected)).mean((0, 1))
    slot = slots[0]
    if slot not in {draw.mesh_idx for draw in model.walk_model_vm("GTBE_BODY")}:
        raise ValueError("Static surface has no body program draw")
    mesh = model.decode_mesh(slot)
    if (len(idx) != 3 * stats["total_tris"] or len(pos) != stats["total_verts"]
            or not np.array_equal(mesh.indices.ravel(), idx)):
        raise ValueError("Static model index readback mismatch")
    fvf = model.fvfs[struct.unpack_from("<I", data, model._mesh_tbl + 128 * slot + 8)[0]]
    attrs = {a.name: a for a in fvf.attrs}
    dtype = {6: "<f4", 7: "<f2"}[attrs["position"].dtype]
    if (not np.array_equal(mesh.positions, pos.astype(dtype))
            or not np.array_equal(mesh.uvs, uv)
            or not np.allclose(mesh.normals, nrm, atol=2 / 511, rtol=0)):
        raise ValueError("Static model position, UV or normal readback mismatch")
    return dict(draw=slot, vertices=len(pos), triangles=len(idx) // 3, textures=len(atlas.rects),
                atlas_size=list(image.size), bc7_mean_absolute_error_rgba=error.tolist(),
                derived_normals=atlas.derived, live_slots=sorted(live),
                min=mesh.positions.min(0).tolist(), max=mesh.positions.max(0).tolist())


def build_static(root: Path, output: Path, runtime_path: Path, cfg, *, parts=False, table_vfs=None):
    """Diagnostic branch of single-model compilation, distinct from vehicle admission."""
    from modkit.frontends.gt4.assembly import Assembly, verified_input

    root = root.resolve(strict=True)
    output = cfg.ensure_output_path(output.resolve(), label="static inspection output")
    if (output.is_relative_to(root) or output.exists() or output.is_symlink()
            or any(output.is_relative_to(p.resolve()) for p in cfg.ir.roots)
            or (cfg.gt7.game_dir and output.is_relative_to(cfg.gt7.game_dir.resolve()))):
        raise ValueError("Use a fresh inspection folder outside game, input and production IR directories")
    source_hash = sha256_file(root / "manifest.json")
    manifest, physics, tiers = verified_input(root)
    runtime = runtime_pack.load(runtime_path, *binding_hashes(cfg))
    report = dict(uid=manifest["museum_uid"], scope="static-models-only", admissible=False,
                  source_manifest_sha256=source_hash,
                  runtime_sha256=sha256_file(runtime_path), models={})
    if parts:
        from modkit.frontends.gt4.assembly import local_rims
        from .part_models import info_probe, wheel_probe
        report.update(scope="loose-parts-only", unresolved=[
            "GT7 tire and suspension rig", "brakes and wheel blur", "driver and cameras",
            "audio", "physics and DMSB", "media", "vehicle admission and final readback"])
    staging = output.parent / f".static-{uuid4().hex}.tmp"
    staging.mkdir(parents=True)
    try:
        if table_vfs is not None:
            if not parts:
                raise ValueError("Table probes require split models")
            from modkit.frontends.gt4.running_gear import samples
            from .part_tables import probe
            axles = Assembly(root, physics, "menu").axles
            report["numeric_probes"] = probe(table_vfs, staging / "fields", *samples(physics, axles))
        for tier in tiers:
            suffix = "hq/body" if tier == "menu" else "race/body"
            folder = staging / tier
            glb, target = folder / "assembled.glb", folder / "static.mdl4"
            if parts:
                glb, target = folder / "body.glb", folder / "body.mdl4"
            assembly = Assembly(root, physics, tier).build(glb, rim_path=folder / "rims.glb" if parts else None)
            data, stats = compile_snapshot(runtime[suffix], glb, suffix, f"{root.name}/{tier}/{suffix}",
                                           assembly["axles"])
            target.write_bytes(data)
            check = readback(target, glb, suffix, stats)
            expected = assembly["programs"]["body"] if parts else assembly["counts"]
            if check["triangles"] != expected["triangles"] or target.read_bytes() != data:
                raise ValueError("Assembly did not survive model compilation")
            report["models"][tier] = dict(layout=suffix, assembly=assembly, stats=stats, readback=check,
                                          glb_sha256=sha256_file(glb), mdl4_sha256=sha256_file(target))
            if parts:
                wheel = suffix.replace("/body", "/wheel")
                report["models"][tier]["wheel"] = wheel_probe(
                    runtime[wheel], folder, assembly, wheel, f"{root.name}/{tier}/{wheel}", local_rims)
                tires = folder / "tires.glb"
                report["models"][tier]["tire_glb_sha256"] = sha256_file(tires)
                if tier == "menu":
                    # Open-wheel bodies can be narrower and shorter than the full car.
                    points = np.concatenate([StaticAtlas(p).triangles for p in (glb, folder / "rims.glb", tires)])
                    bounds = dict(bbox_min=points.min(0).tolist(), bbox_max=points.max(0).tolist())
                    report["info"] = info_probe(runtime["info"], staging, bounds, assembly["axles"])
            print(tier, suffix, check["triangles"], "triangles,", len(data), "bytes verified", flush=True)
        if verified_input(root)[0] != manifest or sha256_file(root / "manifest.json") != source_hash:
            raise ValueError("Source changed during assembly")
        (staging / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                              encoding="utf8", newline="\n")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report
