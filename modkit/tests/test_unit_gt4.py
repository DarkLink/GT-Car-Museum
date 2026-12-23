# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic GT4 disc, database, shape, command and non-admission contracts."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from modkit import cli
from modkit.formats.gt7.mdl4 import FvfAttr, FvfFormat
from modkit.frontends.gt4.car4 import read_car4, read_mdls
from modkit.frontends.gt4.commands import trace_model
from modkit.frontends.gt4.disc import SECTOR, extract_volumes, volume_extents
from modkit.frontends.gt4.export_ir import export_vehicle, verify_archive
from modkit.frontends.gt4.specdb import identifier, link, normalized_physics, parts_list, read_record
from modkit.frontends.gt4.vif import decode_packet, decode_shape, strip_indices
from modkit.generations import GENERATIONS
from modkit.targets.gt7.vehicle_input import load_vehicle
from modkit.tests.test_integration_gt4 import attributes, layout_probe, read_glb


def _disc():
    data = bytearray(64 * SECTOR)
    for i, name in enumerate((b"GT4.VOL;1", b"GT4L1.VOL;1")):
        base = i * 32
        pvd = (base + 16) * SECTOR
        data[pvd:pvd + 7] = b"\x01CD001\x01"
        struct.pack_into("<I", data, pvd + 80, 48 if not i else 32)
        struct.pack_into("<H", data, pvd + 128, SECTOR)
        struct.pack_into("<I", data, pvd + 158, 19)
        struct.pack_into("<I", data, pvd + 166, SECTOR)
        entry = (base + 19) * SECTOR
        data[entry] = 33 + len(name)
        data[entry + 32] = len(name)
        data[entry + 33:entry + 33 + len(name)] = name
        struct.pack_into("<I", data, entry + 2, 20)
        struct.pack_into("<I", data, entry + 10, 3)
        data[(base + 20) * SECTOR:(base + 20) * SECTOR + 3] = bytes([1, 2, i])
    return data


def _command(addr, n, cmd, payload=b""):
    return struct.pack("<HBB", addr, n, cmd) + payload + bytes(-len(payload) % 4)


def _packet(differential=False):
    raw = _command(0xC0C0, 1, 0x68, struct.pack("<QI", (4 << 47) | 3, 0))
    if differential:
        raw += _command(2, 0, 5) + _command(0, 0, 0x30, struct.pack("<4i", 2, 0, 0, 0))
        raw += _command(0x8000, 1, 0x69, struct.pack("<3h", -2, 0, 0))
        raw += _command(0x8001, 2, 0x6A, struct.pack("<6b", 2, 0, 0, -2, 2, 0)) + _command(0, 0, 5)
        raw += _command(0x8080, 3, 0x6A, bytes([0, 0, 127]) * 3)
        raw += _command(0x8040, 3, 0x65, struct.pack("<6h", 0, 0, 4096, 0, 0, 4096))
    else:
        raw += _command(0xC000, 3, 0x68, struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0))
        raw += _command(0xC080, 3, 0x68, struct.pack("<3f", 0, 0, 1) * 3)
        raw += _command(0xC040, 3, 0x64, struct.pack("<6f", 0, 0, 1, 0, 0, 1))
    raw += _command(0xC040, 2, 0x72, bytes([1, 3]))
    return raw + bytes(-len(raw) % 16)


def _model():
    packet = _packet()
    data = bytearray(0x100) + packet
    data[:4] = b"MDLS"
    struct.pack_into("<I", data, 16, len(data))
    struct.pack_into("<HH", data, 0x16, 1, 1)
    struct.pack_into("<II", data, 0x38, 0x80, 0xB0)
    struct.pack_into("<I", data, 0x98, 0xB8)
    struct.pack_into("<I", data, 0xB0, 0xE0)
    data[0xB8:0xBD] = bytes([43, 0, 4, 0, 0])
    struct.pack_into("<3HIHH", data, 0xEA, 1, 3, 1, 32, len(packet) // 16, 0)
    return data


def _car():
    data = bytearray(0x100) + _model()
    data[:4] = b"CAR4"
    struct.pack_into("<I", data, 8, len(data))
    struct.pack_into("<III", data, 16, 0x40, 0, 0x100)
    struct.pack_into("<II", data, 0x80, 1, 0xC0)
    struct.pack_into("<I", data, 0xD8, 0x7F800000)
    return data


def _database(path):
    db = sqlite3.connect(path)
    try:
        def table(name, number, **values):
            db.execute("INSERT INTO _DatabaseTableInfo VALUES (?,?)", (name, number))
            db.execute(f'CREATE TABLE "{name}" ({",".join(values)})')
            db.execute(f'INSERT INTO "{name}" VALUES ({",".join("?" for _ in values)})', tuple(values.values()))

        db.executescript("""
            CREATE TABLE _DatabaseInfo (SpecDBName);
            INSERT INTO _DatabaseInfo VALUES ('GT4_US2560');
            CREATE TABLE _DatabaseTableInfo (TableName,TableID);
        """)
        table("GENERIC_CAR", 0, RowId=1, Label="mock", Year=1900, Maker=1, Price=0, Category=0,
              OpenModel=1, DefaultParts="Table36:3")
        table("CAR_NAME_american", 39, RowId=1, Label="mock", Name="Synthetic")
        table("CAR_VARIATION_american", 41, RowId=1, Label="mock", VariationID="Table42:9")
        table("VARIATIONamerican", 42, RowId=9, Label="x", ModelCode="test0001", VarOrder=2,
              ColorPatchFileName="test0001")
        db.execute("INSERT INTO VARIATIONamerican VALUES (9,'x','test0001',1,'test0001')")
        table("DEFAULT_PARTS", 36, RowId=3, Label="stock", Engine="Table12:1", Gear="Table11:1",
              Chassis="Table6:1", RacingModify="Table7:1", F_Tire_G="Table25:1", R_Tire_G="Table26:1")
        table("CHASSIS", 6, RowId=1, WheelLayout=2, length=2000, height=1200, wheelbase=1300, mass=150)
        table("RACINGMODIFY", 7, RowId=1, chassisTreadF=0, chassisThreadR=1150, chassisWidth=1400)
        table("ENGINE", 12, RowId=1, soundNum=1, psvalue=0, torquepoint=1, torqueA=10, rpmA=1)
        table("GEAR", 11, RowId=1, Nshift=1, Gear1st=2000, GearReverse=3000, gearflag=0,
              finalgearMIN=2400, finalgearMAX=2400, finalgearDF=2400)
        for i, name in enumerate(("TIRESIZE", "TIRECOMPOUND", "TIREFORCEVOL"), 31):
            table(name, i, RowId=1)
        for i, name in enumerate(("FRONTTIRE", "REARTIRE"), 25):
            table(name, i, RowId=1, tiresize="Table31:1", **{f"tirecompound{k}": "Table32:1" for k in range(3)},
                  **{f"tireforcevol{k}": "Table33:1" for k in range(3)})
        db.commit()
    finally:
        db.close()


class TestGt4(unittest.TestCase):
    def test_two_volume_extents_and_exclusive_copy(self):
        raw = _disc()
        with TemporaryDirectory() as tmp:
            iso, out = Path(tmp) / "test.iso", Path(tmp) / "volumes"
            iso.write_bytes(raw)
            extract_volumes(iso, out)
            self.assertEqual(iso.read_bytes(), raw)
            self.assertEqual((out / "GT4.VOL").read_bytes(), bytes([1, 2, 0]))
            self.assertEqual((out / "GT4L1.VOL").read_bytes(), bytes([1, 2, 1]))
            with self.assertRaises(FileExistsError):
                extract_volumes(iso, out)
        with self.assertRaises(ValueError):
            volume_extents(io.BytesIO(raw[:48 * SECTOR]))
        struct.pack_into("<I", raw, 19 * SECTOR + 10, len(raw))
        with self.assertRaises(ValueError):
            volume_extents(io.BytesIO(raw))

    def test_vif_types_and_bad_packets(self):
        for compressed in (True, False):
            banks, indices = decode_packet(_packet(compressed), 0.5)
            np.testing.assert_array_equal(banks[0]["POSITION"], [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
            np.testing.assert_array_equal(banks[0]["TEXCOORD_0"], [[0, 0], [1, 0], [0, 1]])
            np.testing.assert_array_equal(banks[0]["NORMAL"], [[0, 0, 1]] * 3)
            np.testing.assert_array_equal(indices, [0, 1, 2])
        np.testing.assert_array_equal(strip_indices([2, 6, 3], 7), [0, 1, 2, 2, 1, 3, 4, 5, 6])
        for bad in (bytes(16), _packet()[:-16], _command(0, 0, 0x7F), _packet(True)):
            with self.assertRaises(ValueError):
                decode_packet(bad, 0)
        with self.assertRaises(ValueError):
            strip_indices([1, 4], 3)

    def test_second_bank_and_zero_normal(self):
        raw = _packet()
        bank = _command(0xC020, 3, 0x68, bytes(36)) + _command(0xC0A0, 3, 0x68, bytes(36))
        bank += _command(0xC060, 3, 0x64, bytes(24))
        banks, _ = decode_packet(raw[:124] + bank + raw[124:], 0)
        self.assertEqual(len(banks), 2)
        self.assertFalse(banks[1]["NORMAL"].any())
        self.assertTrue(banks[0]["NORMAL"].any())

    def test_metadata_and_malformed_counts(self):
        car = _car()
        camera = read_car4(car)["controls"]["cameras"]["mounts"][0]
        self.assertEqual(camera["parameter_bits"], 0x7F800000)
        for at, value in ((8, 0), (0x18, 0x40), (0x84, len(car)), (0x110, len(car))):
            broken = bytearray(car)
            struct.pack_into("<I", broken, at, value)
            with self.assertRaises(ValueError):
                read_car4(broken)
        model = _model()
        shape = read_mdls(model)["shapes"][0]
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            decode_shape(model, dict(shape, triangles=2))
        with self.assertRaises(ValueError):
            read_mdls(model[:-1])

    def test_static_branches_and_unknown_opcode(self):
        # Two LOD targets, the first jumps past the second. Each offset
        # is relative to its own operand. Both targets must be boundaries.
        seq = bytes([7]) + bytes(16) + bytes([2, 4, 0, 8, 0, 43, 1, 4, 0, 8, 5, 80, 2, 4, 1, 0])
        _, calls = trace_model(seq, 0, len(seq), 0, 2)
        self.assertEqual([(d["lod"], d["texture_source"], d["slot"]) for _, d in calls],
                         [(0, "local", 1), (1, "external", 2)])
        control = bytes([84]) + bytes(8) + bytes([4, 0, 0])
        self.assertEqual(trace_model(control, 0, len(control), 0, 1)[1][0][1]["instruction"], 9)
        for bad in (bytes([255, 0]), bytes([8, 255, 0]), bytes([4, 2, 0]), bytes([8, 2, 4, 0, 0])):
            with self.assertRaises(ValueError):
                trace_model(bad, 0, len(bad), 0, 1)

    def test_database_links_and_wheel_layouts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.sqlite"
            _database(path)
            rec = read_record(path, "mock")
            self.assertEqual([v["VarOrder"] for v in rec["variants"]["american"]], [2, 1])
            self.assertEqual(normalized_physics(rec)["gear"]["ratios"], [2])
            for layout, track, expected in ((2, 0, "single_front"), (0, 1100, "four_wheels"),
                                            (2, 1100, "unresolved"), (99, 1100, "unresolved")):
                rec["parts"]["CHASSIS"]["WheelLayout"] = layout
                rec["parts"]["RACINGMODIFY"]["chassisTreadF"] = track
                self.assertEqual(normalized_physics(rec)["chassis"]["topology"], expected)
            db = sqlite3.connect(path)
            try:
                db.execute("UPDATE VARIATIONamerican SET VarOrder=1")
                db.commit()
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    read_record(path, "mock")
            finally:
                db.close()
        for bad in ("../a", "a/b", "x.y", "x:foo", ""):
            with self.assertRaises(ValueError):
                identifier(bad)
        for bad in ("Table41:3", "Table-1:-1", "garbage", "Table42:-1"):
            with self.assertRaises(ValueError):
                link(bad, 42)
        with self.assertRaises(ValueError):
            parts_list(bytes(16))

    @patch("modkit.cli.set_config")
    @patch("modkit.cli.load_config")
    def test_cli_generation_routing(self, _load, _set):
        self.assertEqual(GENERATIONS["gt4"].status, "experimental-source")
        for gen in ("gt4", "gt5", "gt6"):
            for args in (["--gen", gen], ["--gen=" + gen]):
                with patch(f"modkit.frontends.{gen}.export_ir.main", return_value=0) as entry:
                    self.assertEqual(cli.main(["ir", "export", *args]), 0)
                    entry.assert_called_once_with(args)

    @patch("modkit.frontends.gt4.export_ir.get_config")
    def test_keep_experiments_out_of_active_ir(self, get_config):
        from modkit.frontends.gt4.export_ir import main

        with TemporaryDirectory() as tmp:
            active = Path(tmp).resolve() / "ir"
            config = get_config.return_value
            config.ir.roots = [active]
            config.ensure_output_path.side_effect = lambda path, **kw: path
            for folder in (active, active / "gt5", active / "gt6" / "nested"):
                with self.assertRaisesRegex(ValueError, "separate GT4"):
                    main(["--ir-root", str(folder), "--source-root", tmp,
                          "--specdb", "test.sqlite", "--cars", "mock"])
            self.assertFalse(active.exists())

    def test_export_readback_and_block_partial_target(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            db, src, out = base / "test.sqlite", base / "volume", base / "output"
            _database(db)
            (src / "sound").mkdir(parents=True)
            cars = src / "specdb/GT4_US2560/CARS"
            cars.mkdir(parents=True)
            refs = b"".join(struct.pack("<IIII", 1, table, 0, 0) for table in (6, 7, 11, 12, 25, 26))
            (cars / "0000000000000001").write_bytes(struct.pack("<II", 6, 0) + refs)
            with self.assertRaisesRegex(FileNotFoundError, "Missing required GT4 source"):
                export_vehicle(src, db, "mock", out)
            self.assertEqual(list(out.iterdir()), [])
            for tier in ("menu", "open", "lod"):
                path = src / "car" / tier / "test0001"
                path.parent.mkdir(parents=True)
                path.write_bytes(_car())
            manifest = export_vehicle(src, db, "mock", out)
            self.assertFalse(manifest["admissible"])
            self.assertEqual(manifest["geometry_summary"]["triangles_decoded"], 3)
            self.assertTrue(manifest["conversion_issues"])
            folder = out / "mock"
            for gen in ("gt4", "gt5", "gt6"):
                with self.assertRaisesRegex(ValueError, "not admissible"):
                    load_vehicle(folder, {}, gen=gen)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                export_vehicle(src, db, "mock", out)
            with self.assertRaisesRegex(ValueError, "outside"):
                export_vehicle(src, db, "mock", src / "output")
            doc, payload = read_glb(folder / "geometry/menu/body.glb")
            prim = doc["meshes"][0]["primitives"][0]
            streams, indices = attributes(doc, payload, prim)
            fmt = FvfFormat([FvfAttr("position", 0, 24, 6, 3, 0, 0), FvfAttr("normal", 12, 24, 9, 3, 0, 0),
                             FvfAttr("map1", 16, 24, 6, 2, 0, 0)], 0, 24)
            self.assertEqual(layout_probe(fmt, streams, indices), 3)
            with self.assertRaises(ValueError):
                layout_probe(fmt, streams, np.array([0, 1, 3]))
            self.assertEqual(json.loads((folder / "variations.json").read_text())["count"], 2)
            (folder / "source/car/menu/test0001").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Invalid GT4"):
                verify_archive(folder)
