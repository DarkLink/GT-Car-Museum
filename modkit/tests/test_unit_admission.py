# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic table-graph tests for generation-neutral preview admission."""

from __future__ import annotations

import struct
import unittest

from modkit.formats.gt7 import dmsb_writer as db
from modkit.targets.gt7 import admission, stock_import

UNSET = 0xFFFFFFFF


def _table(name: str, row_size: int, rows: list[dict[int, int | str]]) -> db.DmsbEditor:
    strings = bytearray()
    offsets: dict[str, int] = {}

    def intern(value: str) -> int:
        if value not in offsets:
            offsets[value] = len(strings)
            strings.extend(value.encode("utf-8") + b"\x00")
        return offsets[value]

    raw_rows = bytearray()
    for spec in rows:
        row = bytearray(row_size)
        for off, value in spec.items():
            if isinstance(value, str):
                struct.pack_into("<Q", row, off, intern(value))
            else:
                struct.pack_into("<I", row, off, int(value))
        raw_rows.extend(row)
    header = bytearray(0x20)
    header[0:4] = b"dmsb"
    struct.pack_into("<I", header, 4, 1)
    struct.pack_into("<QQQ", header, 8, len(rows), 0x20, 0x20 + len(raw_rows))
    return db.DmsbEditor(bytes(header) + bytes(raw_rows) + bytes(strings), name + ".dmsb")


def valid_tables() -> dict[str, db.DmsbEditor]:
    car_id, model_code = 19001, "96000001"
    return {
        "CarCodeList": _table("CarCodeList", 0x60, [{0: car_id, 8: "test_car__gt6", 0x10: 100, 0x14: 200}]),
        "MODEL_INFO": _table("MODEL_INFO", 496, [{0: 900, 8: model_code, 0x10: car_id}]),
        "VARIATION_CARLIST": _table("VARIATION_CARLIST", 0x2A8, [
            {0: car_id, 8: "test_car__gt6", 0x10: model_code, 0x18: 1, 0x1C: 500},
        ]),
        "VARIATION": _table("VARIATION", 0x30, [{0: 500, 8: "Test Red", 0x10: 0xA0}]),
        "PerformanceInfo": _table("PerformanceInfo", 200, [{0: 1000, 8: f"{car_id}_1_1", 0x10: car_id, 0x18: "test_car__gt6"}]),
        "NormalWHEEL": _table("NormalWHEEL", 0x60, [
            {0: 800, 8: "test_car__gt6", 0x10: car_id, 0x14: int(model_code), 0x58: "test_car__gt6"},
        ]),
        "ENGINE": _table("ENGINE", 648, [{0: 300, 0x10: "test_car__gt6", 0x28: UNSET, 0x244: 1234}]),
        "EngineList": _table("EngineList", 72, [{0: 100, 8: "el_test", 0x10: 300, 0x14: 400, 0x28: 17001, 0x2C: 14000}]),
        "EnginePartsList": _table("EnginePartsList", 200, [
            {0: 101, 8: "epl_test", 0x10: 100, 0x14: 300, 0x18: 400,
             0x64: UNSET, 0x68: 17001, 0x6C: UNSET, 0x70: UNSET},
        ]),
        "PartsList": _table("PartsList", 112, [
            {0: 100, 8: "dt_pt_test", 0x20: 600, 0x24: 400, 0x2C: 500, 0x30: 700,
             0x34: UNSET, 0x48: 800, 0x68: UNSET},
        ]),
        "PartsCategoryList": _table("PartsCategoryList", 248, [
            {0: 200, 8: "pcl_test", 0x40: 600, 0x48: 400, 0x4C: 101, 0x60: 500,
             0x74: 700, 0x78: UNSET, 0x7C: UNSET, 0x80: UNSET, 0x84: UNSET, 0xF0: UNSET},
        ]),
        "GEAR": _table("GEAR", 304, [{0: 500, 8: "ge_test"}]),
        "CHASSIS": _table("CHASSIS", 464, [{0: 400, 8: "ch_test"}]),
        "STEER": _table("STEER", 456, [{0: 600, 8: "st_test"}]),
        "SUSPENSION": _table("SUSPENSION", 1000, [{0: 700, 0x18: 9000}]),
        "TURBINEKIT": _table("TURBINEKIT", 112, [{0: 17001, 0x18: 17001}]),
        "ACTIVEWING": _table("ACTIVEWING", 408, []),
    }


CARS = {
    "test_car__gt6": {
        "car_id": 19001,
        "model_code": "96000001",
        "engine_refs": {"sound_bank_id": 1234},
        "controls": {"steering_id": 600},
    },
}


class TestAdmissionGraph(unittest.TestCase):
    def test_installed_fixed_gear_and_kinematics(self):
        tables = valid_tables()
        fixed = dict(gear_count=1, ratios=[1.5], reverse_ratio=3.0, final_drive_min=5.0,
                     final_drive_max=5.0, final_drive=5.0)
        cars = {k: dict(v, gt4_fixed_short_gear=fixed, gt4_basic_kinematics=True) for k, v in CARS.items()}
        gear, ch = (tables[t].rows[0] for t in ("GEAR", "CHASSIS"))
        struct.pack_into("<3I", gear, 0x18, 8000, 0, 1)
        struct.pack_into("<d", gear, 0x28, 1.5)
        struct.pack_into("<4d", gear, 0x80, 3, 5, 5, 5)
        struct.pack_into("<I", ch, 0xA4, 80)
        ch[0x194:0x1CC] = stock_import.GT4_BASIC_KINEMATICS
        admission.verify_car_links(tables.__getitem__, cars)
        for target, off, why in ((gear, 0x1C, "short gearbox"), (gear, 0xD8, "short gearbox"),
                                 (gear, 0x20, "short gearbox"), (gear, 0x28, "fixed ratios"),
                                 (ch, 0x194, "kinematics"), (ch, 0x1A8, "kinematics"),
                                 (ch, 0xA4, "fuel tank")):
            before = target[off]
            target[off] = 0 if before else 4
            with self.assertRaisesRegex(ValueError, why):
                admission.verify_car_links(tables.__getitem__, cars)
            target[off] = before

    def test_installed_explicit_profile_checks_both_axles_and_all_compounds(self):
        tables = valid_tables()
        cars = {k: dict(v, gt4_invisible_tire=True, gt4_invisible_tire_model_id=9404,
                        gt4_tire_lips_mm=[18, 18], stock_axles=[[30, 40, 50, 802]] * 2)
                for k, v in CARS.items()}
        tables["NormalWHEEL"] = _table("NormalWHEEL", 616, [{
            0: 800, 8: "test_car__gt6", 0x10: 19001, 0x14: 96000001, 0x58: "test_car__gt6",
            0x34: 1, 0x38: 1, 0x54: 0, 0x68: 940, 0x6C: 940,
        }])
        tables["TIRE_SET"] = _table("TIRE_SET", 64, [{0: 940, **{o: 9400 for o in range(32, 56, 4)}}])
        tables["TIRE_MATERIAL"] = _table("TIRE_MATERIAL", 120, [{
            0: 9400, 4: stock_import.GT4_TIRE_MATERIAL_DONOR_FAMILY, 16: 9404,
        }])
        wheel, ts, tm = (tables[t].rows[0] for t in ("NormalWHEEL", "TIRE_SET", "TIRE_MATERIAL"))
        struct.pack_into("<6f", wheel, 0x1C, 25, 0, 50, 25, 0, 50)
        struct.pack_into("<2f", wheel, 0x3C, 802, 802)
        struct.pack_into("<9f", tm, 0x18, *stock_import.GT4_INVISIBLE_TIRE_PROFILE)
        admission.verify_car_links(tables.__getitem__, cars)
        for target, off, fmt, value in ((wheel, 0x38, "I", 0), (wheel, 0x3C, "f", 635),
                                        (wheel, 0x54, "I", 0x101),
                                        (tm, 0x18, "f", 231), (tm, 0x1C, "f", -1),
                                        (tm, 0x20, "f", 0.02), (tm, 0x10, "I", 0),
                                        (tm, 0x04, "I", 23), (ts, 0x34, "I", 0)):
            original = target[off:off+4]
            struct.pack_into("<" + fmt, target, off, value)
            with self.assertRaisesRegex(ValueError, "GT4"):
                admission.verify_car_links(tables.__getitem__, cars)
            target[off:off+4] = original

    def test_installed_limits_readback(self):
        tables = valid_tables()
        cars = {k: dict(v, gt4_limr={"written": [18, 24]}) for k, v in CARS.items()}
        row = tables["SUSPENSION"].rows[0]
        struct.pack_into("<2d", row, 0x100, 18, 24)
        stops = [45, 50, 78, 82]
        for spec in cars.values():
            spec["gt4_fixed_bumpstops"] = stops
        struct.pack_into("<4d", row, 0xE0, *stops)
        admission.verify_car_links(tables.__getitem__, cars)
        struct.pack_into("<d", row, 0xF8, 99)
        with self.assertRaisesRegex(ValueError, "bumpstop readback"):
            admission.verify_car_links(tables.__getitem__, cars)
        struct.pack_into("<d", row, 0xF8, stops[-1])
        for front, rear in ((0, 24), (18, 25), (24, 18)):
            struct.pack_into("<2d", row, 0x100, front, rear)
            with self.assertRaisesRegex(ValueError, "limr readback"):
                admission.verify_car_links(tables.__getitem__, cars)

    def test_single_front_camber_gain_readback(self):
        tables = valid_tables()
        cars = {k: dict(v, gt4_single_front_camber_gain=0.01) for k, v in CARS.items()}
        row = tables["SUSPENSION"].rows[0]
        struct.pack_into("<d", row, 0x60, 0.01)
        admission.verify_car_links(tables.__getitem__, cars)
        for bad in (0.0, 0.05):
            struct.pack_into("<d", row, 0x60, bad)
            with self.assertRaisesRegex(ValueError, "camber gain override readback"):
                admission.verify_car_links(tables.__getitem__, cars)

    def test_valid_graph_passes(self) -> None:
        tables = valid_tables()
        report = admission.verify_car_links(tables.__getitem__, CARS)
        self.assertEqual(report["cars"], 1)

    def test_dangling_variation_color_fails(self) -> None:
        tables = valid_tables()
        tables["VARIATION"] = _table("VARIATION", 0x30, [])
        with self.assertRaisesRegex(ValueError, "color id 500 missing"):
            admission.verify_car_links(tables.__getitem__, CARS)

    def test_suspension_category_corruption_fails(self) -> None:
        tables = valid_tables()
        tables["SUSPENSION"] = _table("SUSPENSION", 1000, [{0: 700, 0x18: 81475}])
        with self.assertRaisesRegex(ValueError, "category 81475 out of range"):
            admission.verify_car_links(tables.__getitem__, CARS)

    def test_turbine_double_link_mismatch_fails(self) -> None:
        tables = valid_tables()
        tables["EnginePartsList"] = _table("EnginePartsList", 200, [
            {0: 101, 8: "epl_test", 0x10: 100, 0x14: 300, 0x18: 400,
             0x64: UNSET, 0x68: UNSET, 0x6C: UNSET, 0x70: UNSET},
        ])
        with self.assertRaisesRegex(ValueError, "turbine link mismatch"):
            admission.verify_car_links(tables.__getitem__, CARS)

    def test_active_wing_double_link_mismatch_fails(self) -> None:
        tables = valid_tables()
        tables["ACTIVEWING"] = _table("ACTIVEWING", 408, [{0: 400, 8: "aw_test", 0x10: "test_car__gt6", 0x1C: 9}])
        tables["PartsList"] = _table("PartsList", 112, [
            {0: 100, 8: "dt_pt_test", 0x20: 600, 0x24: 400, 0x2C: 500, 0x30: 700,
             0x34: UNSET, 0x48: 800, 0x68: 400},
        ])
        with self.assertRaisesRegex(ValueError, "ACTIVEWING double link mismatch"):
            admission.verify_car_links(tables.__getitem__, CARS)

    def test_model_info_custom_reference_must_resolve(self) -> None:
        tables = valid_tables()
        row = bytearray(tables["MODEL_INFO"].rows[0])
        struct.pack_into("<I", row, 160, 19001001)
        tables["MODEL_INFO"].rows[0] = row
        tables["CARCUSTOM_INFO"] = _table("CARCUSTOM_INFO", 24, [])
        with self.assertRaisesRegex(ValueError, "CARCUSTOM_INFO 19001001 missing"):
            admission.verify_car_links(tables.__getitem__, CARS)

    def test_side_brake_link_must_match_car_label(self) -> None:
        tables = valid_tables()
        tables["PartsCategoryList"] = _table("PartsCategoryList", 248, [
            {0: 200, 8: "pcl_test", 0x34: 900, 0x40: 600, 0x48: 400, 0x4C: 101,
             0x60: 500, 0x74: 700, 0x78: UNSET, 0x7C: UNSET, 0x80: UNSET,
             0x84: UNSET, 0xF0: UNSET},
        ])
        tables["SIDE_BRAKE"] = _table("SIDE_BRAKE", 40, [{0: 900, 16: "test_car__gt6"}])
        self.assertEqual(admission.verify_car_links(tables.__getitem__, CARS)["cars"], 1)
        tables["SIDE_BRAKE"] = _table("SIDE_BRAKE", 40, [{0: 900, 16: "other_car__gt5"}])
        with self.assertRaisesRegex(ValueError, "SIDE_BRAKE 900 label mismatch"):
            admission.verify_car_links(tables.__getitem__, CARS)
        tables["SIDE_BRAKE"] = _table("SIDE_BRAKE", 40, [])
        with self.assertRaisesRegex(ValueError, "SIDE_BRAKE 900 missing"):
            admission.verify_car_links(tables.__getitem__, CARS)


if __name__ == "__main__":
    unittest.main()
