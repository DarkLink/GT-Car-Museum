# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic GT4 target-import helper tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from modkit.frontends.gt4.vehicle import _rgb_from_word, _variants
from modkit.registry.build_registry import allocate_gt4_targets
from modkit.targets.gt7.gt4_vehicle import wheel_slot_map
from modkit.targets.gt7.stock_import import wheel_specs
from modkit.targets.gt7.vehicle_input import chassis_offsets, load_vehicle


class TestGt4TargetVehicle(unittest.TestCase):
    def test_color_words_are_little_endian_rgb(self):
        self.assertEqual(_rgb_from_word(0x013F2E11), "#112E3F")
        self.assertEqual(_rgb_from_word(0x000000D5), "#D50000")

    def test_variation_rows_become_target_swatches(self):
        rows = [
            dict(RowId=10, Label="m0", ModelCode="test0001", VarOrder=2, Name="Red",
                 ColorChip0=0x01000067, ColorChip1=0, ColorChip2=0, ColorChip3=0),
            dict(RowId=10, Label="m0", ModelCode="test0001", VarOrder=1, Name="Blue",
                 ColorChip0=0x013F2E11, ColorChip1=0, ColorChip2=0, ColorChip3=0),
        ]
        record = dict(variants={"american": rows,
                                "japanese": [dict(VarOrder=1, Name="青"),
                                             dict(VarOrder=2, Name="赤")]},
                      variation_links={})
        result = _variants(record)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["default_var_index"], 1)
        first, second = result["items"]
        self.assertEqual((first["var_index"], first["name_en"], first["name_ja"]),
                         (1, "Blue", "青"))
        self.assertEqual(first["rgb_hex"], "#112E3F")
        self.assertEqual(first["color_chip_int"], 0x013F2E11)
        self.assertTrue(first["is_default"])
        self.assertEqual(second["rgb_hex"], "#670000")

    def test_gt4_wheel_sizes_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tire = dict(Label="sz172", flatness=14, diameter=140, width=33)
            phys = dict(gt4_raw=dict(car=dict(GeneralFlags=0, NoChangeWheel=0),
                                     tires={"FRONTTIRE": {"tiresize": tire},
                                            "REARTIRE": {"tiresize": tire}}))
            (root / "physics.json").write_text(json.dumps(phys), encoding="utf-8")
            self.assertEqual(wheel_specs(root),
                             [(14.0, 70.0, 165.0, 586.6), (14.0, 70.0, 165.0, 586.6)])
            bad = json.loads(json.dumps(phys))
            bad["gt4_raw"]["tires"]["REARTIRE"]["tiresize"].update(diameter=160, width=100, flatness=50)
            (root / "physics.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                wheel_specs(root)

    def test_fixed_wheel_short_diameters_and_single_front_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            front = dict(Label="sz306", flatness=16, diameter=26, width=10)
            rear = dict(Label="sz307", flatness=16, diameter=41, width=10)
            phys = dict(gt4_raw=dict(
                car=dict(GeneralFlags=5, NoChangeWheel=1),
                tires={"FRONTTIRE": {"tiresize": front},
                       "REARTIRE": {"tiresize": rear}}),
                chassis=dict(wheelbase_mm=1450, tread_front_mm=0, tread_rear_mm=1190,
                             wheel_layout_raw=2, topology="single_front"))
            (root / "physics.json").write_text(json.dumps(phys), encoding="utf-8")
            self.assertEqual(wheel_specs(root),
                             [(26.0, 80.0, 50.0, 740.4), (41.0, 80.0, 50.0, 1121.4)])
            self.assertEqual(chassis_offsets(phys), (-0.725, 0.725, 0.0, 0.595))
            bad = json.loads(json.dumps(phys))
            bad["chassis"].update(topology="four_wheels", wheel_layout_raw=0)
            with self.assertRaisesRegex(ValueError, "track"):
                chassis_offsets(bad)

    def test_wheel_slot_map_for_single_front(self):
        hq_single = wheel_slot_map({0, 2, 3}, race=False)
        race_single = wheel_slot_map({0, 2, 3}, race=True)
        self.assertEqual(sorted(hq_single), [1, 13, 18, 27, 29, 30])
        self.assertEqual(sorted(race_single), [3, 8, 20, 24, 28, 32])
        self.assertEqual(sorted(wheel_slot_map({0, 1, 2, 3}, race=False)),
                         [1, 7, 13, 18, 27, 28, 29, 30])
        self.assertEqual(sorted(wheel_slot_map({0, 1, 2, 3}, race=True)),
                         [3, 8, 11, 16, 20, 24, 28, 32])
        with self.assertRaises(ValueError):
            wheel_slot_map({0, 1}, race=False)


def _make_target_ir(root: Path, *, label: str = "test_car", slug: str = "isuzu") -> dict:
    payloads = {
        "physics.json": dict(
            car_id=1, orig_label=label, model_code="test0001", year=1968, price_cr=1200,
            maker_id=5, maker_code=None, engine={"sound_id": 55201}, chassis={"mass_kg": 900}),
        "localization.json": dict(names={"american": {"Name": "Test Car"},
                                        "japanese": {"Name": "テストカー"}}),
        "source_inventory.json": dict(orig_label=label, model_code="test0001", files={}),
        "variations.json": dict(count=1, default_status="unresolved_var_order_assumed",
                                items=[dict(var_index=1, is_default=True, name_en="Blue")]),
        "brand.json": dict(slug=slug, display_names={"en": "Test Brand"}),
        "audio/engine.engn": b"ENGN_ENGINE",
        "audio/exhaust.engn": b"ENGN_EXHAUST",
        "media/brand_logo.png": b"PNG_LOGO",
        "media/thumbnail_gt7_1200x776.png": b"PNG_THUMB",
        "models/menu/body.mdl4": b"MDL4_BODY",
        "models/menu/wheel.mdl4": b"MDL4_WHEEL",
        "models/menu/info": b"CAR5",
        "models/lod/body.mdl4": b"MDL4_RACE_BODY",
        "models/lod/wheel.mdl4": b"MDL4_RACE_WHEEL",
    }
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for rel, value in payloads.items():
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        hashes[rel] = hashlib.sha256(data).hexdigest()
    manifest = {
        "ir_version": "gt4-target-1", "source_gen": "gt4", "source_build": "GT4_US2560",
        "museum_uid": f"gt4:{label}", "orig_car_id": 1, "orig_label": label,
        "orig_model_code": "test0001", "export_status": "target-import", "admissible": True,
        "source_manifest_sha256": "0" * 64, "brand": {"slug": slug, "display_names": {"en": "Test Brand"}},
        "audio_files": ["sound/engine/55201", "sound/normal0/55201"],
        "audio_sources": {
            "engine": {"source": "sound/engine/55201", "format": "ENGN", "sha256": hashes["audio/engine.engn"]},
            "exhaust": {"source": "sound/normal0/55201", "format": "ENGN", "sha256": hashes["audio/exhaust.engn"]},
        },
        "models": {
            "menu": {"body": {}, "wheel": {}, "bounds": [0, 0, 0, 1, 1, 1]},
            "lod": {"body": {}, "wheel": {}},
        },
        "variations": {"count": 1, "default_status": "unresolved_var_order_assumed"},
        "unresolved": [],
        "file_sha256": hashes,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class TestGt4TargetAdmission(unittest.TestCase):
    def test_registry_allocation_and_load_vehicle(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _make_target_ir(base / "test_car")
            records = allocate_gt4_targets(
                [base], allocated_ids={1, 2}, allocated_labels=set(),
                allocated_mcs=set(), gt7_brands_norm={"isuzu"})
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["target_car_id"], 20000)
            self.assertEqual(record["target_car_label"], "test_car__gt4")
            self.assertEqual(record["target_model_code"], "94000001")
            allocation = {record["museum_uid"]: {
                **{k: record[k] for k in (
                    "orig_car_id", "orig_label", "orig_model_code", "target_car_id",
                    "target_car_label", "target_model_code", "quality_tier",
                    "variant_category")},
                "maker_code": "isuzu",
            }}
            spec = load_vehicle(base / "test_car", allocation, gen="gt4")
            self.assertEqual(spec["label"], "test_car__gt4")
            self.assertEqual(spec["car_id"], 20000)
            self.assertEqual(spec["model_code"], "94000001")
            self.assertEqual(spec["default_color"], 1)
            with self.assertRaisesRegex(ValueError, "identity"):
                load_vehicle(base / "test_car", allocation, gen="gt5")
            with self.assertRaisesRegex(ValueError, "Missing registry allocation"):
                load_vehicle(base / "test_car", {}, gen="gt4")
            # Stale model bytes fail the hash ledger.
            (base / "test_car/models/menu/body.mdl4").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "stale IR file"):
                load_vehicle(base / "test_car", allocation, gen="gt4")

    def test_partial_inspection_bundle_stays_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "inspection_car"
            root.mkdir()
            (root / "manifest.json").write_text(json.dumps({
                "ir_version": "gt4-inspection-1", "source_gen": "gt4",
                "museum_uid": "gt4:inspection_car", "admissible": False,
            }), encoding="utf-8")
            for gen in ("gt4", "gt5", "gt6"):
                with self.assertRaisesRegex(ValueError, "not admissible"):
                    load_vehicle(root, {}, gen=gen)
