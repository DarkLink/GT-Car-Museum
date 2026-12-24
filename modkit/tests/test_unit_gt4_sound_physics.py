# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic GT4 ENGN and target-physics arithmetic tests."""

from __future__ import annotations

import struct
import unittest

import numpy as np
from modkit.frontends.gt4.engn import PITCH_BASE, SOURCE_RATE, decode_layer, playback_rate, read_engn
from modkit.frontends.gt4.target_physics import target_physics
from modkit.targets.gt7.stock_import import _vehicle_kind, transmission


def _frame(predictor_shift=0x12, flags=2, payload=b""):
    block = bytes([predictor_shift, flags]) + payload.ljust(14, b"\x00")
    return block[:16]


def make_engn(layers):
    """Build a synthetic ENGN bank.

    ``layers`` is a list of ``(base_rpm, pitch, storage_index)`` triples. The
    storage index permutes sample placement independently of the table order.
    """
    count = len(layers)
    data_offset = 0x30 + 16 * count
    samples = {}
    for index, (base_rpm, pitch, storage) in enumerate(layers):
        body = b"".join([
            _frame(0x00, 0, bytes(14)),
            _frame(0x12, 6, bytes(14)),
            _frame(0x22, 2, bytes([storage]) * 14),
            _frame(0x32, 3, bytes([0xF0 + storage]) * 14),
        ])
        samples[storage] = body
    data = bytearray()
    offsets = {}
    for storage in sorted(samples):
        offsets[storage] = len(data)
        data.extend(samples[storage])
    header = bytearray(data_offset)
    header[:4] = b"ENGN"
    struct.pack_into("<I", header, 0x08, data_offset)
    struct.pack_into("<I", header, 0x10, len(data))
    struct.pack_into("<I", header, 0x14, data_offset)
    struct.pack_into("<I", header, 0x18, count)
    struct.pack_into("<I", header, 0x1C, 0x30)
    struct.pack_into("<II", header, 0x28, 127, 127)
    for i, (base_rpm, pitch, storage) in enumerate(layers):
        lo = 0 if i == 0 else base_rpm
        hi = 32767 if i == count - 1 else base_rpm
        struct.pack_into("<HhhhII", header, 0x30 + 16 * i,
                         base_rpm, lo, hi, 4096, pitch, offsets[storage])
    return bytes(header + data)


def _record():
    columns = dict(
        RowId=3556, Label="ge_test",
        Gear1st=3467, Gear2nd=1989, Gear3rd=1356, Gear4th=1000,
        Gear5th=0, Gear6th=0, Gear7th=0, Gear8th=0, Gear9th=0, Gear10th=0, Gear11th=0,
        GearReverse=3592, finalgearMIN=4100, finalgearMAX=4100, finalgearDF=4100,
        geartype=0, Nshift=4, gearflag=0, maxspeedMIN=0, maxspeedMAX=0, maxspeedDF=0,
        LowGearPos=0, ReverseGearPos=0, GearPattern=0,
    )
    susp = dict(
        RowId=3711, rideheightMINF=180, rideheightMAXF=180, rideheightDFF=180,
        rideheightMINR=180, rideheightMAXR=180, rideheightMDFR=180,
        camberMINF=0, camberMAXF=30, camberDFF=0,
        camberMINR=0, camberMAXR=20, camberDFR=10,
        toeMINF=124, toeMAXF=128, toeDFF=128,
        toeMINR=128, toeMAXR=132, toeDFR=128,
        springrateMINF=22, springrateMAXF=22, springrateDFF=22,
        springrateMINR=20, springrateMAXR=20, springrateDFR=20,
        leverratioDFF=75, leverratioDFR=90,
        damplevelBF=1, dampF1BMINF=34, dampF1BMAXF=34, dampF1BDFF=1,
        dampF2BMINF=66, dampF2BMAXF=66, dampF2BDFF=1,
        damplevelRF=1, damplevelF1RMINF=54, damplevelF1RMAXF=54, damplevelF1RDFF=1,
        damplevelF2RMINF=104, damplevelF2RMAXF=104, damplevelF2RDFF=1,
        damplevelBR=1, damplevelF1BMINR=30, damplevelF1BMAXR=30, damplevelF1BDFF=1,
        damplevelF2BMINR=56, damplevelF2BMAXR=56, damplevelF2BDFR=1,
        damplevelRR=1, damplevelF1RMINR=50, damplevelF1RMAXR=50, damplevelF1RDFF_1=1,
        damplevelF2RMINR=100, damplevelF2RMAXR=100, damplevelF2BRFR=1,
        stabilizerFlevel=1, stabilizerMINF=110, stabilizerMAXF=110, stabilizerDFF=1,
        stabilizerRlevel=1, stabilizerMINR=85, stabilizerMAXR=85, stabilizerDFR=1,
    )
    parts = {
        "CHASSIS": dict(RowId=1403, length=4280, height=1320, wheelbase=2500, mass=1050,
                        percentageF=55, Year=1968),
        "RACINGMODIFY": dict(RowId=1403, chassisTreadF=1325, chassisThreadR=1310,
                             chassisWidth=1600, cd=35,
                             clMINF=0, clMAXF=0, clDFF=0, clMINR=0, clMAXR=0, clDFR=0,
                             susarmF=20, susarmR=20),
        "ENGINE": dict(RowId=1403, discplacement="1584cc", enginetype="L4", cam="DOHC",
                       aspiration="NA", soundNum=55201, psvalue=120,
                       RedLine=70, revlimit=75, shiftlimit=70, clutchmeetrpm=250,
                       torquevol=100, torquepoint=2,
                       rpmA=10, torqueA=969, rpmB=15, torqueB=1050),
        "GEAR": columns,
        "SUSPENSION": susp,
        "LSD": dict(RowId=4111, category=0, difftypeF=102, difftypeR=110,
                    LSDparamFMIN=0, LSDparamFMAX=0, LSDparamFDF=0,
                    LSDparam2FMIN=0, LSDparam2FMAX=0, LSDparam2FDF=0,
                    LSDparam3FMIN=0, LSDparam3FMAX=0, LSDparam3FDF=0,
                    LSDparamRMIN=0, LSDparamRMAX=0, LSDparamRDF=0,
                    LSDparam2RMIN=0, LSDparam2RMAX=0, LSDparam2RDF=0,
                    LSDparam3RMIN=0, LSDparam3RMAX=0, LSDparam3RDF=0),
        "DRIVETRAIN": dict(RowId=1599, iflywheel=101, enginebrake=62, iwheelF=525,
                           iwheelR=595, ipropF=0, ipropR=340, drivetype=0),
        "BRAKE": dict(RowId=2071, BraketorqueF=28, BraketorqueR=18, Sidebraketorque=50),
    }
    return dict(car=dict(RowId=21, Label="_117_coupe_68", Year=1968, Price=38900, Maker=56),
                model_code="isuz0001", parts=parts)


class TestGt4Engn(unittest.TestCase):
    def test_parse_layers_and_loop_flags(self):
        raw = make_engn([(800, 0x668, 0), (2000, 0x6e6, 1), (3000, 0x735, 2)])
        bank = read_engn(raw)
        self.assertEqual(bank.count, 3)
        self.assertEqual([layer.rpm for layer in bank.layers], [800, 2000, 3000])
        for layer in bank.layers:
            self.assertEqual(layer.rate, SOURCE_RATE)
            self.assertEqual((layer.frames, layer.loop_start_frame), (4, 1))
            self.assertEqual((layer.count, layer.start), (112, 28))
            self.assertEqual(layer.payload[-15], 2)
            self.assertEqual(layer.payload[-16] & 0x0F, 2)
        self.assertEqual(playback_rate(bank.layers[0]), round(SOURCE_RATE * 0x668 / PITCH_BASE))
        pcm = decode_layer(bank.layers[0])
        self.assertEqual((len(pcm), pcm.dtype), (112, np.dtype("<i2")))
        self.assertTrue(np.any(pcm))
        self.assertLessEqual(int(np.abs(pcm.astype(np.int32)).max()), 32768)

    def test_out_of_order_sample_storage(self):
        raw = make_engn([(800, 0x668, 2), (2000, 0x6e6, 0), (3000, 0x735, 1)])
        bank = read_engn(raw)
        self.assertEqual([layer.payload[-14] for layer in bank.layers],
                         [0xF0 + 2, 0xF0 + 0, 0xF0 + 1])

    def test_rejects_invalid_header_and_streams(self):
        raw = bytearray(make_engn([(800, 0x668, 0), (2000, 0x6e6, 1), (3000, 0x735, 2)]))
        doff = 0x30 + 16 * 3
        bad = bytearray(raw)
        bad[0] = ord("X")
        with self.assertRaises(ValueError):
            read_engn(bytes(bad))
        bad = bytearray(raw)
        struct.pack_into("<I", bad, 0x10, 0)
        with self.assertRaises(ValueError):
            read_engn(bytes(bad))
        bad = bytearray(raw)
        bad[doff + 16] = 0x60
        with self.assertRaises(ValueError):
            read_engn(bytes(bad))
        bad = bytearray(raw)
        bad[doff + 3 * 16 + 1] = 2
        with self.assertRaises(ValueError):
            read_engn(bytes(bad))


class TestGt4TargetPhysics(unittest.TestCase):
    def test_normalized_units_and_layout(self):
        phys = target_physics(_record())
        self.assertEqual(phys["engine"]["displacement"], "1584cc")
        self.assertEqual(phys["engine"]["redline_rpm"], 7000)
        self.assertEqual(phys["engine"]["limiter_rpm"], 7500)
        self.assertEqual(phys["engine"]["shift_rpm"], 7000)
        self.assertEqual(phys["engine"]["clutch_meet_rpm"], 2500)
        self.assertEqual([p["rpm"] for p in phys["engine"]["torque_curve"]], [1000, 1500])
        self.assertEqual(phys["engine"]["torque_curve"][0]["torque_kgfm"], 9.69)
        self.assertEqual(phys["gear"]["ratios"], [3.467, 1.989, 1.356, 1.0])
        self.assertFalse(phys["gear"]["auto_set"])
        self.assertEqual(phys["suspension"]["front_camber_deg"], [0.0, 3.0, 0.0])
        self.assertEqual(phys["suspension"]["rear_camber_deg"], [0.0, 2.0, 1.0])
        self.assertEqual(phys["suspension"]["front_toe_deg"], [-0.04, 0.0, 0.0])
        self.assertEqual(phys["suspension"]["rear_toe_deg"], [0.0, 0.04, 0.0])
        self.assertEqual(phys["suspension"]["front_spring_kgf_per_mm"], [2.2, 2.2, 2.2])
        self.assertEqual(phys["suspension"]["front_motion_ratio"], 0.75)
        self.assertEqual(phys["suspension"]["damper_adjusters"][0]["bands"][1]["min_raw"], 66)
        self.assertEqual(phys["suspension"]["front_anti_roll_bar"]["bands"][0]["min_raw"], 110)
        self.assertEqual(phys["lsd"]["category"], 0)
        self.assertEqual(phys["lsd"]["rear"]["type_code"], 110)
        self.assertEqual(phys["drivetrain"]["layout"], 0)
        self.assertEqual(phys["drivetrain"]["layout_name"], "FR")
        self.assertEqual(phys["drivetrain"]["type4wd"], 254)
        self.assertIsNone(phys["gear"]["shift_pattern"])
        self.assertEqual(phys["gear"]["shift_code"], [0, 0, 0])
        self.assertEqual(phys["drivetrain"]["inertia"], 0.101)
        self.assertEqual(phys["brake"]["front_raw"], 28)
        self.assertEqual(phys["chassis"]["front_weight_pct"], 55.0)
        self.assertEqual(phys["chassis"]["drag_coefficient"], 0.35)
        self.assertEqual(phys["chassis"]["ride_height_mm"], [180, 180])

    def test_rejects_unresolved_damper_range(self):
        record = _record()
        record["parts"]["SUSPENSION"]["dampF1BMAXF"] = 0
        with self.assertRaises(ValueError):
            target_physics(record)
        record = _record()
        record["parts"]["SUSPENSION"]["stabilizerMAXF"] = 4
        with self.assertRaises(ValueError):
            target_physics(record)

    def test_category_100_maps_to_road_with_audit(self):
        record = _record()
        record["car"]["Category"] = 100
        phys = target_physics(record)
        self.assertEqual(phys["vehicle_category"], {
            "source_raw": 100, "target_kind": 0,
            "status": "special_to_road_fallback"})
        self.assertEqual(_vehicle_kind(phys), 0)
        self.assertEqual(phys["enum_audit"]["vehicle_category"]["status"],
                         "special_to_road_fallback")
        record["car"]["Category"] = 101
        self.assertEqual(target_physics(record)["vehicle_category"]["status"], "unresolved")
        with self.assertRaisesRegex(ValueError, "category 101"):
            _vehicle_kind(target_physics(record))


class _GearEditor:
    row_size = 304

    def __init__(self, rows):
        self.rows = rows

    @staticmethod
    def u32(row, off):
        return struct.unpack_from("<I", row, off)[0]

    @staticmethod
    def set_u32(row, off, value):
        struct.pack_into("<I", row, off, value)


class TestGt4GearTransmission(unittest.TestCase):
    def _row(self, gear_type, count, pattern):
        row = bytearray(304)
        struct.pack_into("<III", row, 24, 8000, gear_type, count)
        struct.pack_into("<3I", row, 208, *pattern)
        return bytes(row)

    def _gear(self, count):
        return dict(gear_count=count, ratios=[1.31] * count, reverse_ratio=3.0,
                    final_drive_min=5.92, final_drive_max=5.92, final_drive=5.92,
                    auto_set=False, gear_type=0, shift_pattern=None)

    def test_gt4_short_fixed_preserves_combustion_type(self):
        for count in (1, 2):
            editor = _GearEditor([self._row(4, count, (0, 0, 4)), self._row(0, 3, (0, 0, 0))])
            gear = dict(self._gear(count), shift_code=[0, 0, 0])
            raw = dict(geartype=0, Nshift=count, gearflag=0, LowGearPos=0,
                       ReverseGearPos=0, GearPattern=0)
            row = transmission(editor, gear, gt4_raw={"parts": {"GEAR": raw}})
            self.assertEqual(gear["gear_type"], 0)
            self.assertNotIn("shift_pattern_fallback", gear)
            self.assertEqual(row[208:220], bytes(12))
            for key in ("gearflag", "geartype", "Nshift", "GearPattern"):
                with self.assertRaisesRegex(ValueError, "short gearbox"):
                    transmission(editor, gear, gt4_raw={"parts": {"GEAR": dict(raw, **{key: 3})}})
            with self.assertRaisesRegex(ValueError, "unassigned gate"):
                transmission(_GearEditor(editor.rows[:1]), gear, gt4_raw={"parts": {"GEAR": raw}})

    def test_without_gt4_source_preserves_native_family_fallback(self):
        editor = _GearEditor([self._row(4, 1, (0, 0, 4)),
                              self._row(4, 2, (0, 0, 4)),
                              self._row(0, 4, (1, 0xFFFFFFFF, 1))])
        for count in (1, 2):
            gear = self._gear(count)
            row = transmission(editor, gear)
            self.assertEqual(editor.u32(row, 28), 4)
            self.assertEqual(struct.unpack_from("<3I", row, 208), (0, 0, 4))
            self.assertEqual(gear["gear_type"], 4)
            self.assertEqual(gear["shift_pattern_fallback"]["target_type"], 4)
            self.assertEqual(gear["shift_pattern_fallback"]["source_type"], 0)
        gear = self._gear(4)
        row = transmission(editor, gear)
        self.assertEqual(editor.u32(row, 28), 0)
        self.assertNotIn("shift_pattern_fallback", gear)


if __name__ == "__main__":
    unittest.main()
