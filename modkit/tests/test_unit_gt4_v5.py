# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for GT4 wheel slot deduplication, A-pillar multipass filter, tucked native tires, and single-front stabilization."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from modkit.frontends.gt4.assembly import Assembly
from modkit.frontends.gt4.pose import Draw
from modkit.targets.gt7 import admission, compile_gt7, gt4_vehicle, performance, stock_import
from modkit.tests.test_unit_admission import CARS, _table, valid_tables


def _make_mock_assembly(tmp: Path, packets, *, role: str = "body"):
    asm = object.__new__(Assembly)
    asm.root = tmp
    asm.tier = "menu"
    asm.programs = {"body": {"role": role}}
    asm.counts = {}
    asm.deferred = []
    from collections import Counter
    asm.counts = Counter()
    from modkit.frontends.gt4.geometry import ShapeScene
    asm.scene = ShapeScene()
    return asm


class TestGt4V5Fixes(unittest.TestCase):
    def test_wheel_slot_map_omits_chrome_slots(self):
        hq_4 = set(gt4_vehicle.wheel_slot_map({0, 1, 2, 3}, race=False))
        race_4 = set(gt4_vehicle.wheel_slot_map({0, 1, 2, 3}, race=True))
        hq_3 = set(gt4_vehicle.wheel_slot_map({0, 2, 3}, race=False))
        race_3 = set(gt4_vehicle.wheel_slot_map({0, 2, 3}, race=True))
        self.assertTrue(hq_4.isdisjoint({0, 6, 12, 17}))
        self.assertTrue(hq_3.isdisjoint({0, 6, 12, 17}))
        self.assertTrue(race_4.isdisjoint({9, 17, 25, 33}))
        self.assertTrue(race_3.isdisjoint({9, 17, 25, 33}))
        self.assertEqual(len(hq_4), 8)
        self.assertEqual(len(hq_3), 6)
        self.assertEqual(len(race_4), 8)
        self.assertEqual(len(race_3), 6)

    def test_assembly_filters_unclipped_black_alpha_and_duplicate_multipass(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            texdir = tmp / "textures/menu/body/color0_set0"
            texdir.mkdir(parents=True)
            # Tex 0: opaque dark glass
            Image.new("RGBA", (8, 8), (20, 30, 30, 240)).save(texdir / "0.png")
            # Tex 1: pure-black alpha cutout mask (>=40% alpha==0, rgb<=8)
            mask = np.zeros((8, 8, 4), dtype=np.uint8)
            mask[:2, :, 3] = 255
            Image.fromarray(mask, "RGBA").save(texdir / "1.png")
            # Tex 2: semi-transparent overlay glass
            Image.new("RGBA", (8, 8), (40, 50, 50, 120)).save(texdir / "2.png")

            pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
            nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
            # Non-unit UV so is_card() returns False (simulating unclipped mesh).
            uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
            idx = np.array([0, 1, 2], dtype=np.uint32)
            streams = {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv}
            mat = np.eye(4)
            packets = [
                (Draw(8, 10, mat, "local", 0, True, (6, 0)), 0, 5, 1, streams, idx),
                (Draw(24, 20, mat, "local", 0, False, (6, 0)), 0, 5, 0, streams, idx),
                (Draw(26, 30, mat, "local", 0, False, (6, 0)), 0, -1, 2, streams, idx),
            ]
            asm = _make_mock_assembly(tmp, packets)
            asm.emit("body", packets)
            self.assertEqual(asm.counts["packets"], 1)
            self.assertEqual(asm.counts["unclipped_black_alpha_masks"], 1)
            self.assertEqual(asm.counts["duplicate_multipass_packets"], 1)
            reasons = {d["shape"]: d["reason"] for d in asm.deferred}
            self.assertEqual(reasons, {8: "unclipped_black_alpha_mask", 26: "duplicate_multipass"})

    def test_gt4_tucked_tire_lips_and_ids(self):
        # Isuzu 14" / 586.6 mm stays tucked; oversized fixed wheels collapse the
        # procedural tire at the axle while retaining the explicit diameter.
        self.assertEqual(stock_import.gt4_tucked_tire_lip_mm(14.0, 586.6), 104)
        self.assertEqual(stock_import.gt4_tucked_tire_ids(14.0, 586.6), (104, 1044, 9504))
        self.assertEqual(stock_import.gt4_wheel_bead_mm(14.0, 586.6), 104)
        for rim, diameter in ((34, 883.6), (45, 1173.0), (26, 740.4), (41, 1121.4)):
            lip, ts, tm = stock_import.gt4_tucked_tire_ids(rim, diameter)
            self.assertEqual((lip, ts, tm), (3, 943, 9403))
            self.assertEqual(stock_import.gt4_wheel_bead_mm(rim, diameter), 0)
            profile = stock_import.gt4_tire_profile(rim, diameter)
            self.assertEqual(profile[:2], (3.0, -0.92))
            self.assertEqual(profile[2:], stock_import.GT4_COLLAPSED_TIRE_SHAPE)

    def test_make_wheel_sets_tucked_tire_set_only_for_gt4(self):
        ed = _table("NormalWHEEL", 616, [{0: 1, 8: "dummy"}])
        axles = [(14.0, 70.0, 165.0, 586.6), (14.0, 70.0, 165.0, 586.6)]
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            (tmp / "physics.json").write_text(json.dumps({"gt4_raw": {}}), encoding="utf-8")
            spec_gt4 = {"ir_dir": str(tmp)}
            with mock.patch.object(stock_import, "wheel_specs", return_value=axles):
                row_gt4 = stock_import.make_wheel(ed, spec_gt4, {165.0: 5.5})
            self.assertEqual(struct.unpack_from("<2I", row_gt4, 0x68), (1044, 1044))
            self.assertEqual(spec_gt4["tire_shape_ids"], [1044, 1044])
            self.assertEqual(spec_gt4["gt4_tire_lips_mm"], [104, 104])

            (tmp / "physics.json").write_text(json.dumps({"gt6_raw": {}}), encoding="utf-8")
            spec_gt6 = {"ir_dir": str(tmp)}
            with mock.patch.object(stock_import, "wheel_specs", return_value=axles):
                row_gt6 = stock_import.make_wheel(ed, spec_gt6, {165.0: 5.5})
            self.assertEqual(struct.unpack_from("<2I", row_gt6, 0x68), (24, 24))
            self.assertEqual(spec_gt6["tire_shape_ids"], [24, 24])

    def test_ensure_tucked_tire_rows_and_admission(self):
        ts = _table("TIRE_SET", 64, [{0: 17, 8: "simple_test", 0x20: 125, 0x24: 125, 0x28: 125, 0x2C: 125, 0x30: 125, 0x34: 125}])
        tm = _table("TIRE_MATERIAL", 120, [{0: 125, 0x04: 27, 0x10: 23}])
        editors = {"TIRE_SET.dmsb": ts, "TIRE_MATERIAL.dmsb": tm}
        saved = []
        info = stock_import.ensure_tucked_tire_rows(editors.__getitem__, lambda e: saved.append(e.name), [3, 104, 41, 104])
        self.assertEqual(info, [
            {"lip_mm": 3, "tire_set_id": 943, "tire_material_id": 9403, "model_id": 23,
             "profile": "collapsed_profile"},
            {"lip_mm": 41, "tire_set_id": 981, "tire_material_id": 9441, "model_id": 23,
             "profile": "tucked"},
            {"lip_mm": 104, "tire_set_id": 1044, "tire_material_id": 9504, "model_id": 23,
             "profile": "tucked"},
        ])
        self.assertEqual(saved, ["TIRE_MATERIAL.dmsb", "TIRE_SET.dmsb"])
        self.assertEqual([tm.u32(r, 0) for r in tm.rows], [125, 9403, 9441, 9504])
        self.assertEqual([ts.u32(r, 0) for r in ts.rows], [17, 943, 981, 1044])
        tm_row = next(r for r in tm.rows if tm.u32(r, 0) == 9504)
        self.assertEqual((tm.u32(tm_row, 0x04), tm.u32(tm_row, 0x10)), (27, 23))
        self.assertEqual((tm_row[0x5D], tm_row[0x5E]), (0, 0))
        floats = struct.unpack_from("<5f", tm_row, 0x18)
        self.assertAlmostEqual(floats[0], 104.0, places=4)
        self.assertAlmostEqual(floats[1], -0.92, places=4)
        self.assertAlmostEqual(floats[2], 0.92, places=4)
        self.assertAlmostEqual(floats[3], 0.80, places=4)
        self.assertAlmostEqual(floats[4], 0.85, places=4)
        collapsed = next(r for r in tm.rows if tm.u32(r, 0) == 9403)
        self.assertEqual((tm.u32(collapsed, 0x04), tm.u32(collapsed, 0x10)), (27, 23))
        actual_profile = struct.unpack_from("<9f", collapsed, 0x18)
        for actual, expected in zip(actual_profile,
                                    (3.0, -0.92) + stock_import.GT4_COLLAPSED_TIRE_SHAPE):
            self.assertAlmostEqual(actual, expected, places=6)
        ts_row = next(r for r in ts.rows if ts.u32(r, 0) == 1044)
        self.assertEqual(ts.get_str(ts_row, 8), "gt4_tucked_tire_104")
        self.assertEqual([ts.u32(ts_row, o) for o in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34)], [9504] * 6)
        collapsed_ts = next(r for r in ts.rows if ts.u32(r, 0) == 943)
        self.assertEqual(ts.get_str(collapsed_ts, 8), "gt4_collapsed_tire")
        # Idempotent re-run
        stock_import.ensure_tucked_tire_rows(editors.__getitem__, lambda e: None, [3, 104, 41])
        self.assertEqual(len(ts.rows), 4)
        self.assertEqual(len(tm.rows), 4)

        # Admission rejects tire_shape=0 and accepts 1044 when TIRE_SET/TIRE_MATERIAL exist
        tables = valid_tables()
        tables["NormalWHEEL"] = _table("NormalWHEEL", 0x70, [{
            0: 800, 8: "test_car__gt6", 0x10: 19001, 0x14: 96000001, 0x58: "test_car__gt6",
            0x68: 0, 0x6C: 0,
        }])
        tables["TIRE_SET"] = ts
        tables["TIRE_MATERIAL"] = tm
        with self.assertRaisesRegex(ValueError, "missing from TIRE_SET"):
            admission.verify_car_links(tables.__getitem__, CARS)
        tables["NormalWHEEL"].set_u32(tables["NormalWHEEL"].rows[0], 0x68, 1044)
        tables["NormalWHEEL"].set_u32(tables["NormalWHEEL"].rows[0], 0x6C, 1044)
        self.assertEqual(admission.verify_car_links(tables.__getitem__, CARS)["cars"], 1)

    def test_patch_wheel_bead_offset_roundtrip(self):
        buf = bytearray(0x300)
        struct.pack_into("<I", buf, 0x50, 1)
        struct.pack_into("<Q", buf, 0x118, 0x200)
        struct.pack_into("<Q", buf, 0x200, 0x220)
        struct.pack_into("<Q", buf, 0x220, 0x260)
        name = b"beadOffset\x00"
        buf[0x260:0x260 + len(name)] = name
        self.assertEqual(gt4_vehicle.read_wheel_bead_offset(buf), (0.0, 0.0))
        patched = gt4_vehicle._patch_wheel_bead_offset(buf, 112.0, 257.0)
        self.assertEqual(patched, (112.0, 257.0))
        self.assertEqual(gt4_vehicle.read_wheel_bead_offset(buf), (112.0, 257.0))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            gt4_vehicle._patch_wheel_bead_offset(buf, float("nan"), 0.0)

    def test_admission_rejects_oversized_custom_tire_model(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            # Construct a minimal fake preview with an oversized tire/hq/m9404 (cpu=51968 > 26624).
            import hashlib
            from modkit.formats.gt7 import vfs_writer
            bad_tire = bytearray(0x280)
            bad_tire[:4] = b"4LDM"
            struct.pack_into("<II", bad_tire, 8, 51968, 1024)
            prev_dir = tmp / "preview"
            prev_dir.mkdir()
            idx_path = prev_dir / "gt.pvfs"
            vol_path = prev_dir / "gt98.raw"
            arc = vfs_writer.create_archive(idx_path, {"tire/hq/m9404": bytes(bad_tire)}, volume=vol_path.name)
            slot = arc.index.slot("tire/hq/m9404")
            man = {
                "pvfs": {
                    "index": "preview/gt.pvfs",
                    "index_sha256": hashlib.sha256(idx_path.read_bytes()).hexdigest(),
                    "volume_sha256": {vol_path.name: hashlib.sha256(vol_path.read_bytes()).hexdigest()},
                },
                "inserted_vfs_slots": {"tire/hq/m9404": slot},
                "cars": {},
            }
            (tmp / "deploy_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeds pool ceiling"):
                admission.verify_preview(tmp)

    def test_disable_outer_wheel_plane_cull(self):
        def _plane(nx: float, skip: int) -> bytes:
            return b"\x4e" + struct.pack("<I7fH", 0xFFFFFFFF, 0.0, 0.0, 0.0, nx, 0.0, 0.0, 0.2334, skip)

        chunk = _plane(-1.0, 5) + _plane(1.0, 30) + b"\x3b\x01\x00\x01\x00\x00"
        buf = bytearray(chunk * 4)
        ranges = {i: (i * len(chunk), (i + 1) * len(chunk)) for i in range(4)}

        class _FakeModel:
            model_vm_ranges = ranges

        patched = gt4_vehicle._disable_outer_wheel_plane_cull(buf, _FakeModel(), race=False)
        self.assertEqual(patched, 4)
        for i in range(4):
            base = i * len(chunk)
            neg_skip = struct.unpack_from("<H", buf, base + 1 + 32)[0]
            pos_skip = struct.unpack_from("<H", buf, base + 35 + 1 + 32)[0]
            self.assertEqual(neg_skip, 5)
            self.assertEqual(pos_skip, 0)

    def test_fixed_geometry_requires_passive_source_on_both_axles(self):
        ch = _table("CHASSIS", 464, [{0: i, 16: "road", 24: 4000, 0x194: 25} for i in (1, 2)])
        for row in ch.rows:
            ch.set_f64(row, 0x1A8, 10.0)
        su = {"ActiveSuspensionType": 0}
        for axle in "FR":
            for name in ("limr", "strokecamber", "stabilizerMIN", "stabilizerMAX"):
                su[name + axle] = 0
            su["stabilizer" + axle + "level"] = 1
            su["rideheightMIN" + axle] = su["rideheightMAX" + axle] = 200
        for changes in ({}, {"strokecamberR": 1}, {"ActiveSuspensionType": 1},
                        {"rideheightMAXF": 220}, {"limrF": None}, {"stabilizerRlevel": 2}):
            raw = {"car": {"NoChangeWheel": 1}, "parts": {"SUSPENSION": dict(su, **changes)}}
            spec = {"phys": {"gt4_raw": raw}}
            row = stock_import.chassis_base(ch, spec, {0: {"road"}})
            self.assertEqual(spec.get("gt4_basic_kinematics", False), not changes)
            self.assertEqual(ch.u32(row, 0x194), 25 if changes else 0)
            if not changes:
                self.assertEqual(bytes(row[0x194:0x1CC]), stock_import.GT4_BASIC_KINEMATICS)
                self.assertAlmostEqual(struct.unpack_from("<f", row, 0x1AC)[0], 2.71875, places=5)
        raw["car"]["NoChangeWheel"] = 0
        raw["parts"]["SUSPENSION"] = su
        self.assertFalse(stock_import._passive_fixed_geometry(raw))
        row = stock_import.chassis_base(ch, {"phys": {"gt6_raw": {}}}, {0: {"road"}})
        self.assertEqual(ch.u32(row, 0x194), 25)

    def test_effective_tread_front_and_single_front_calibration(self):
        ch_single = {
            "topology": "single_front", "length_mm": 2700, "height_mm": 1450,
            "wheelbase_mm": 1450, "mass_kg": 265, "tread_front_mm": 0,
            "tread_rear_mm": 1190, "width_mm": 1400, "front_weight_pct": 40.0,
        }
        self.assertEqual(stock_import.effective_tread_front_mm(ch_single), 20.0)
        ch_ed = _table("CHASSIS", 464, [{0: 1, 8: "ch_x_a"}])
        compile_gt7.write_chassis_dimensions(ch_ed, ch_ed.rows[0], ch_single)
        self.assertEqual(ch_ed.f64(ch_ed.rows[0], 0x0E0), 20.0)
        self.assertEqual(ch_ed.f64(ch_ed.rows[0], 0x0E8), 1190.0)
        # Four-wheel car stays unmodified
        ch_4 = dict(ch_single, topology="four_wheels", tread_front_mm=1160)
        self.assertEqual(stock_import.effective_tread_front_mm(ch_4), 1160.0)

        # Single-front lightweight carriage unsprung cap (15%) and bumpstop alignment
        labels = [f"ref_{i}" for i in range(62)]
        ch_rows = [{0: i, 8: f"ch_{l}_a", 16: l} for i, l in enumerate(labels)] + [
            {0: 99, 8: "ch_sf_a", 16: "single_front"}
        ]
        dt_rows = [{0: i, 8: f"dt_{l}_a", 16: l, 32: 3} for i, l in enumerate(labels)] + [
            {0: 99, 8: "dt_sf_a", 16: "single_front", 32: 3}
        ]
        su_rows = [{0: i, 8: f"su_{l}_a", 16: l, 24: 9000} for i, l in enumerate(labels)] + [
            {0: 99, 8: "su_sf_a", 16: "single_front", 24: 9000}
        ]
        ch = _table("CHASSIS", 464, ch_rows)
        dt = _table("DRIVETRAIN", 152, dt_rows)
        su = _table("SUSPENSION", 1000, su_rows)
        for r in ch.rows[:-1]:
            ch.set_f64(r, 56, 1000.0)
        ch.set_f64(ch.rows[-1], 56, 265.0)
        for r in su.rows:
            su.set_f64(r, 0xA8, 370.0)
            for off in (0x120, 0x128, 0x130, 0x140, 0x148, 0x150):
                su.set_f64(r, off, 1.5)
            su.set_f64(r, 0xE0, 73.0)
            su.set_f64(r, 0xF0, 120.0)
            su.set_f64(r, 0x2C8, 35.0)
            su.set_f64(r, 0x2D0, 35.0)
            su.set_f64(r, 0x2D8, 1.0)
            su.set_f64(r, 0x2F8, 1.0)
            su.set_f64(r, 0x2E0, 0.0)
            su.set_f64(r, 0x2E8, 0.0)
            su.set_f64(r, 0x300, 0.0)
            su.set_f64(r, 0x308, 0.0)
        rows = {l: (ch.rows[i], None, dt.rows[i], None, su.rows[i]) for i, l in enumerate(labels)}
        rows["single_front"] = (ch.rows[-1], None, dt.rows[-1], None, su.rows[-1])
        features = {l: [0.1] * 4 for l in rows}
        phys = {
            "chassis": {"topology": "single_front", "front_weight_pct": 40.0},
            "suspension": {
                "front_motion_ratio": 0.9, "rear_motion_ratio": 0.9,
                "front_spring_kgf_per_mm": [1.5, 1.5, 1.5],
                "rear_spring_kgf_per_mm": [1.5, 1.5, 1.5],
                "front_anti_roll_bar": {"levels": 1, "bands": [{"min_raw": 0, "max_raw": 0, "setting": 1}]},
                "rear_anti_roll_bar": {"levels": 1, "bands": [{"min_raw": 0, "max_raw": 0, "setting": 1}]},
                "damper_adjusters": [{"levels": 1, "bands": [{"setting": 1}]} for _ in range(4)],
            },
        }
        res = performance._calibrate("single_front", phys, rows, labels, features)
        self.assertAlmostEqual(su.f64(su.rows[-1], 0x2C8), 265.0 * 0.40 / 2 * 0.35, places=3)
        self.assertAlmostEqual(su.f64(su.rows[-1], 0x2D0), 265.0 * 0.60 / 2 * 0.35, places=3)
        self.assertEqual(su.f64(su.rows[-1], 0xE0), 73.0)
        self.assertEqual(su.f64(su.rows[-1], 0xF0), 120.0)
        self.assertNotIn("bumpstop_adjusted", res["front"])
        self.assertEqual([su.f64(su.rows[-1], o) for o in (0x120, 0x128, 0x130)], [3.5, 3.5, 3.5])
        self.assertEqual([su.f64(su.rows[-1], o) for o in (0x140, 0x148, 0x150)], [1.5, 1.5, 1.5])
        self.assertEqual(res["front"]["single_front_stability"]["written_spring_kgf_per_mm"], [3.5, 3.5, 3.5])
        self.assertEqual(res["front"]["frequency_hz"][0], 4.5)
        self.assertEqual(res["rear"]["frequency_hz"][0], su.f64(su.rows[-1], 0x3C8))

        raw = dict(brmarginF=73, brmarginR=70, brtouchF=110, brtouchR=105)
        stops = stock_import._gt4_fixed_bumpstops(raw)
        self.assertEqual(stops, [73, 70, 110, 105])
        for changes in ({"brtouchR": None}, {"brtouchF": 73}, {"brmarginR": -1}):
            with self.assertRaisesRegex(ValueError, "bumpstop"):
                stock_import._gt4_fixed_bumpstops(dict(raw, **changes))
        struct.pack_into("<4d", su.rows[-1], 0xE0, *stops)
        phys["gt4_fixed_bumpstops"] = stops
        performance._calibrate("single_front", phys, rows, labels, features)
        self.assertEqual(list(struct.unpack_from("<4d", su.rows[-1], 0xE0)), stops)


if __name__ == "__main__":
    unittest.main()
