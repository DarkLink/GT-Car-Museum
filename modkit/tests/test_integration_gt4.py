# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Opt-in GT4 source readback and GT7 vertex layout interoperability tests."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import struct
import unittest

import numpy as np

from modkit.config import get_config
from modkit.formats.gt7.mdl4 import parse_mdl4
from modkit.frontends.gt4.car4 import read_car4, read_mdls
from modkit.frontends.gt4.export_ir import verify_archive
from modkit.frontends.gt4.vif import decode_shape
from modkit.paths import binding_hashes
from modkit.targets.gt7 import mdl4_compiler, runtime_pack
from modkit.targets.gt7.vehicle_input import load_vehicle

INTEGRATION = True


def read_glb(path):
    raw = path.read_bytes()
    magic, version, length, size, chunk = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, length, chunk) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("Invalid GLB header")
    doc = json.loads(raw[20:20 + size])
    payload = raw[28 + size:]
    if struct.unpack_from("<I4s", raw, 20 + size) != (len(payload), b"BIN\0"):
        raise ValueError("Invalid GLB binary chunk")
    for view in doc["bufferViews"]:
        if view["byteOffset"] % 4 or view["byteOffset"] + view["byteLength"] > len(payload):
            raise ValueError("Invalid GLB view")
    return doc, payload


def attributes(doc, payload, primitive):
    read = mdl4_compiler._read_accessor
    streams = {name: read(doc, payload, idx) for name, idx in primitive["attributes"].items()}
    indices = read(doc, payload, primitive["indices"])
    count = len(streams["POSITION"])
    if any(len(s) != count or not np.isfinite(s).all() for s in streams.values()):
        raise ValueError("Invalid vertex attribute")
    if not len(indices) or len(indices) % 3 or int(indices.max()) >= count:
        raise ValueError("Invalid triangle list")
    return streams, indices


def layout_probe(layout, streams, indices):
    """Exercise the shared packer without creating or admitting any target model."""
    if not len(indices) or len(indices) % 3 or indices.min() < 0 or indices.max() >= len(streams["POSITION"]):
        raise ValueError("Invalid source draw")
    fields = {a.name: a for a in layout.attrs}
    vertices = 0
    for pos, nrm, uv, local in mdl4_compiler._short_draws(
            streams["POSITION"], streams["NORMAL"], streams["TEXCOORD_0"], indices):
        raw = mdl4_compiler.pack_vertices_for_fvf(layout, pos, nrm, uv, local)
        if len(raw) != len(pos) * layout.stride1 or int(local.max()) >= len(pos):
            raise ValueError("Invalid GT7 draw size")
        for key, values in (("position", pos), ("map1", uv)):
            field = fields[key]
            dtype = {6: "<f4", 7: "<f2"}[field.dtype]
            array = np.ndarray(values.shape, dtype, raw, field.offset,
                               strides=(layout.stride1, np.dtype(dtype).itemsize))
            if not np.isfinite(array).all() or not np.array_equal(values.astype(dtype), array):
                raise ValueError(f"GT7 {key} round trip mismatch")
        packed = np.ndarray((len(pos),), "<u4", raw, fields["normal"].offset, strides=(layout.stride1,))
        xyz = np.stack([(packed >> shift) & 1023 for shift in (0, 10, 20)], axis=1).astype(np.int32)
        xyz[xyz >= 512] -= 1024
        if np.abs(xyz / 511 - nrm).max() > 1 / 511:
            raise ValueError("GT7 packed normal mismatch")
        vertices += len(pos)
    return vertices


class TestGt4Integration(unittest.TestCase):
    def setUp(self):
        path = os.environ.get("GTCM_GT4_BUNDLES")
        if not path or not Path(path).is_dir():
            self.skipTest("Set GTCM_GT4_BUNDLES to a local GT4 inspection root")
        self.roots = sorted(m.parent for m in Path(path).glob("*/manifest.json"))
        self.assertTrue(self.roots)

    def test_archive_and_source_geometry(self):
        for root in self.roots:
            manifest = verify_archive(root)
            self.assertEqual(manifest["museum_uid"], "gt4:" + root.name)
            with self.assertRaisesRegex(ValueError, "not admissible"):
                load_vehicle(root, {}, gen="gt4")
            inventory = json.loads((root / "source_inventory.json").read_text(encoding="utf-8"))
            totals = Counter()
            for tier in inventory["car4"]:
                data = (root / "source" / "car" / tier / manifest["orig_model_code"]).read_bytes()
                for role, section in read_car4(data)["sections"].items():
                    if "mdls_bytes" not in section:
                        continue
                    with self.subTest(vehicle=root.name, tier=tier, role=role):
                        offset = section["offset"]
                        model = data[offset:offset + section["mdls_bytes"]]
                        meta = read_mdls(model)
                        doc, payload = read_glb(root / "geometry" / tier / f"{role}.glb")
                        self.assertEqual(len(doc["meshes"]), len(meta["shapes"]))
                        for number, (shape, mesh) in enumerate(zip(meta["shapes"], doc["meshes"], strict=True)):
                            self.assertEqual(mesh["extras"]["shape"], number)
                            self.assertTrue(mesh["extras"]["draw_hints"])
                            totals["shapes_decoded"] += 1
                            for packet, prim in zip(decode_shape(model, shape), mesh["primitives"], strict=True):
                                mat, tex, banks, expected = packet
                                attrs, indices = attributes(doc, payload, prim)
                                self.assertTrue(np.array_equal(indices, expected))
                                for bank, streams in enumerate(banks):
                                    for name, values in streams.items():
                                        key = "_GT4_SECOND_" + name if bank else name
                                        if key == "NORMAL" and key not in attrs:
                                            key = "_GT4_NORMAL"
                                        self.assertTrue(np.array_equal(attrs[key], values))
                                totals["vertices_decoded"] += len(attrs["POSITION"])
                                totals["triangles_decoded"] += len(indices) // 3
                                totals["packets_decoded"] += 1
                                material = doc["materials"][prim["material"]]
                                ref = material["extras"]
                                self.assertEqual((ref["gt4_material"], ref["gt4_texture"]), (mat, tex))
                                if "TEXCOORD_0" in attrs and ref["texture_source"] == "local" and manifest["model_tool_sha256"]:
                                    tid = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                                    img = doc["images"][doc["textures"][tid]["source"]]
                                    view = doc["bufferViews"][img["bufferView"]]
                                    start = view["byteOffset"]
                                    path = root / "textures" / tier / role / f"color0_set{ref['slot']}" / f"{tex}.png"
                                    self.assertEqual(payload[start:start + view["byteLength"]], path.read_bytes())
                                    totals["bound_packets"] += 1
            self.assertGreater(totals["triangles_decoded"], 0)
            for key, count in totals.items():
                self.assertEqual(count, manifest["geometry_summary"][key])

    def test_static_models_from_disk(self):
        from tempfile import TemporaryDirectory
        from modkit.frontends.gt4.assembly import Assembly, verified_input
        from modkit.paths import sha256_file
        from modkit.targets.gt7.static_models import readback

        output = os.environ.get("GTCM_GT4_STATIC")
        if not output or not Path(output).is_dir():
            self.skipTest("Set GTCM_GT4_STATIC to local compiled GT4 inspection models")
        for root in self.roots:
            folder = Path(output) / root.name
            manifest, physics, tiers = verified_input(root)
            report = json.loads((folder / "report.json").read_text(encoding="utf8"))
            self.assertIs(report["admissible"], False)
            self.assertEqual(report["scope"], "static-models-only")
            self.assertEqual(report["uid"], manifest["museum_uid"])
            self.assertEqual(report["source_manifest_sha256"], sha256_file(root / "manifest.json"))
            self.assertEqual(set(report["models"]), set(tiers))
            for tier in tiers:
                with self.subTest(vehicle=root.name, tier=tier), TemporaryDirectory() as tmp:
                    entry = report["models"][tier]
                    glb = folder / tier / "assembled.glb"
                    mdl = folder / tier / "static.mdl4"
                    self.assertEqual(sha256_file(mdl), entry["mdl4_sha256"])
                    self.assertEqual(sha256_file(glb), entry["glb_sha256"])
                    reference = Path(tmp) / "assembled.glb"
                    details = Assembly(root, physics, tier).build(reference)
                    self.assertEqual(sha256_file(reference), sha256_file(glb))
                    self.assertEqual(details, entry["assembly"])
                    single = physics["chassis"]["topology"] == "single_front"
                    mounts = {m["corner"]: m for m in details["mounts"]}
                    self.assertEqual(set(mounts), {0, 2, 3} if single else set(range(4)))
                    self.assertEqual(len(mounts), len(details["mounts"]))
                    if single:
                        self.assertAlmostEqual(mounts[0]["position"][0], 0)
                    suffix = "hq/body" if tier == "menu" else "race/body"
                    self.assertEqual(entry["layout"], suffix)
                    stats = entry["stats"]
                    measured = readback(mdl, reference, suffix, stats)
                    self.assertEqual(measured, entry["readback"])
                    self.assertEqual(measured["triangles"], details["counts"]["triangles"])
                    self.assertEqual(measured["triangles"], sum(v["triangles"] for v in details["programs"].values()))
                    if tier != "menu":
                        self.assertLess(mdl.stat().st_size, mdl4_compiler.PROJECT_RACE_BODY_BUDGET)

    def test_split_resources(self):
        from modkit.formats.gt7.dmsb_writer import DmsbEditor
        from modkit.formats.gt7.mdl4 import parse_car5_info
        from modkit.frontends.gt4.assembly import verified_input
        from modkit.paths import sha256_file
        from modkit.targets.gt7 import audit_overlay

        output = os.environ.get("GTCM_GT4_PARTS")
        if not output or not Path(output).is_dir():
            self.skipTest("Set GTCM_GT4_PARTS to split model probes")
        for root in self.roots:
            folder = Path(output) / root.name
            manifest, physics, tiers = verified_input(root)
            report = json.loads((folder / "report.json").read_text("utf8"))
            self.assertEqual(report["uid"], manifest["museum_uid"])
            self.assertEqual(report["scope"], "loose-parts-only")
            self.assertFalse(report["admissible"])
            info = parse_car5_info((folder / "info.car5").read_bytes())
            self.assertAlmostEqual(info.rear_axle_z - info.front_axle_z,
                                   physics["chassis"]["wheelbase_mm"] / 1000, places=5)
            single = physics["chassis"]["topology"] == "single_front"
            for tier in tiers:
                entry = report["models"][tier]
                wheel = entry["wheel"]
                path = folder / tier
                self.assertEqual(sha256_file(path / "wheel.mdl4"), wheel["sha256"])
                self.assertEqual(sha256_file(path / "body.mdl4"), entry["mdl4_sha256"])
                live = set(audit_overlay.geometry((path / "wheel.mdl4").read_bytes()))
                self.assertEqual(live, set(wheel["geometry_cleanup"]["live"]))
                self.assertEqual(len(live), 9 if single else 12)
                if single:
                    self.assertFalse(live.intersection({6, 7, 28} if tier == "menu" else {11, 16, 17}))
                total = 0
                for part in ("body", "rims", "tires"):
                    doc, blob = read_glb(path / (part + ".glb"))
                    for mesh in doc["meshes"]:
                        for prim in mesh["primitives"]:
                            streams, idx = attributes(doc, blob, prim)
                            total += idx.size // 3
                            if tier == "menu":
                                p = streams["POSITION"][idx]
                                self.assertTrue((p >= info.bbox_min).all() and (p <= info.bbox_max).all())
                self.assertEqual(total, entry["assembly"]["counts"]["triangles"])
            for key, details in report.get("numeric_probes", {}).items():
                path = folder / "fields" / (key + ".probe")
                self.assertEqual(sha256_file(path), details["sha256"])
                row, = DmsbEditor(path.read_bytes(), key + ".dmsb").rows
                for field in details["fields"]:
                    self.assertEqual(list(struct.unpack_from("<" + field["format"], row, field["offset"])),
                                     field["values"])

    def test_engine_sound_and_target_physics(self):
        from modkit.frontends.gt4.engn import read_engn
        from modkit.frontends.gt4.specdb import read_record
        from modkit.frontends.gt4.target_physics import target_physics

        for root in self.roots:
            record = read_record(root / "source/specdb.sqlite", root.name)
            physics = target_physics(record)
            sound = record["parts"]["ENGINE"]["soundNum"]
            self.assertEqual(physics["engine"]["sound_id"], sound)
            self.assertEqual(physics["car_id"], record["car"]["RowId"])
            inventory = json.loads((root / "source_inventory.json").read_text(encoding="utf-8"))
            archived = sorted(key for key in inventory["files"] if key.startswith("sound/"))
            self.assertIn(f"sound/engine/{sound:05d}", archived)
            self.assertIn(f"sound/normal0/{sound:05d}", archived)
            for rel in archived:
                bank = read_engn((root / "source" / rel).read_bytes())
                self.assertGreaterEqual(bank.count, 3)
                self.assertEqual(bank.layers[0].lo_rpm, 0)
                self.assertEqual(bank.layers[-1].hi_rpm, 32767)

    def test_gt7_vertex_layouts(self):
        cfg = get_config()
        if not all(p and p.is_file() for p in (cfg.runtime.pack, cfg.gt7.index, cfg.gt7.eboot)):
            self.skipTest("Missing local GT7 runtime pack or binding inputs")
        runtime = runtime_pack.load(cfg.runtime.pack, *binding_hashes(cfg))
        layouts = {}
        for name in runtime_pack.MODELS:
            model = parse_mdl4(runtime[name], None)
            candidates = []
            for fvf in model.fvfs:
                types = {a.name: a.dtype for a in fvf.attrs}
                if (not any(a.stream for a in fvf.attrs) and types.get("position") in (6, 7)
                        and types.get("normal") == 9 and types.get("map1") == 6 and "blendIndices" not in types):
                    candidates.append(fvf)
            self.assertTrue(candidates)
            layouts[name] = min(candidates, key=lambda f: f.stride1)
        for root in self.roots:
            counts = Counter()
            for path in sorted((root / "geometry").glob("*/*.glb")):
                if path.stem not in ("body", "wheel"):
                    continue
                tier = "hq" if path.parent.name == "menu" else "race"
                name = tier + "/" + path.stem
                doc, payload = read_glb(path)
                for mesh in doc["meshes"]:
                    for prim in mesh["primitives"]:
                        streams, indices = attributes(doc, payload, prim)
                        counts["packets"] += 1
                        if not {"NORMAL", "TEXCOORD_0"} <= streams.keys():
                            counts["missing_normal_or_uv"] += 1
                            continue
                        counts["vertices"] += layout_probe(layouts[name], streams, indices)
                        counts["packed"] += 1
                        counts[name] += 1
            for key in runtime_pack.MODELS:
                self.assertGreater(counts[key], 0)
            self.assertEqual(counts["packed"] + counts["missing_normal_or_uv"], counts["packets"])
            print(root.name, json.dumps(counts, sort_keys=True))
