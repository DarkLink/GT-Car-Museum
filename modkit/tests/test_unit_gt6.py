# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Synthetic unit tests for the GT6 frontend modules (no game assets)."""

from __future__ import annotations

import sqlite3
import struct
import unittest
import zlib

import numpy as np

from modkit.config import load_config
from modkit.frontends.gt5 import lamp_controls
from modkit.frontends.gt6.mdl3_gt6 import (
    decode_gt6_compressed_indices,
    decompress_body_s,
    parse_pmsh_global_quant,
    unpack_pmsh_positions,
)
from modkit.frontends.gt6.rtext_rt04 import Gt6RtextReader, lookup_rt04_text
from modkit.frontends.gt6.specdb import UNSET_PART_ID, Gt6SpecDb


def _raw_deflate(payload: bytes) -> bytes:
    comp = zlib.compressobj(level=6, wbits=-15)
    return comp.compress(payload) + comp.flush()


class TestGt6Mdl3(unittest.TestCase):
    def test_decompress_body_s_concatenated_chunks(self) -> None:
        chunk_a = b"ALPHA" * 16
        chunk_b = b"BETA_" * 12
        blob = _raw_deflate(chunk_a) + _raw_deflate(chunk_b)
        self.assertEqual(decompress_body_s(blob), chunk_a + chunk_b)

    def test_parse_pmsh_global_quant_and_unpack(self) -> None:
        buf = bytearray(0x80)
        # Place PMSH header at offset 0x00, qlist at 0x30, quant block at 0x40.
        buf[0x00:0x04] = b"PMSH"
        struct.pack_into(">H", buf, 0x14, 1)  # qcnt
        struct.pack_into(">I", buf, 0x20, 0x30)  # p_qlist
        struct.pack_into(">II", buf, 0x30, 1, 0x40)  # count, pb
        struct.pack_into(">I4B", buf, 0x40, 48, 16, 16, 16, 0)
        f0 = np.array([1.0, 0.5, 2.0], dtype=np.float32)
        f1 = np.array([-3.0, -1.0, -6.0], dtype=np.float32)
        struct.pack_into(">3f", buf, 0x50, *f0)
        struct.pack_into(">3f", buf, 0x60, *f1)

        qinfo = parse_pmsh_global_quant(bytes(buf))
        self.assertIsNotNone(qinfo)
        assert qinfo is not None
        self.assertEqual((qinfo["bx"], qinfo["by"], qinfo["bz"]), (16, 16, 16))
        self.assertEqual(qinfo["dims"], [2.0, 1.0, 4.0])

        # Tightly packed 6B/vertex (q=0 and q=32768).
        raw6 = struct.pack(">3H3H", 0, 0, 0, 32768, 32768, 32768)
        pts = unpack_pmsh_positions(raw6, 0, 2, qinfo, has_extra_u32=False)
        assert pts is not None
        np.testing.assert_allclose(pts[0], 2.0 * f0 + f1, atol=1e-5)
        np.testing.assert_allclose(pts[1], 3.0 * f0 + f1, atol=1e-4)

        # Strided 10B/vertex (4 trailing extra bytes ignored for position).
        raw10 = struct.pack(">3HI3HI", 0, 0, 0, 0xDEADBEEF, 32768, 32768, 32768, 0xCAFEBABE)
        pts_s = unpack_pmsh_positions(raw10, 0, 2, qinfo, has_extra_u32=True)
        assert pts_s is not None
        np.testing.assert_allclose(pts_s, pts, atol=1e-5)

    def test_unpack_pmsh_positions_13_13_14(self) -> None:
        qinfo = {
            "bx": 13,
            "by": 13,
            "bz": 14,
            "f0": np.array([1.0, 1.0, 2.0], dtype=np.float32),
            "f1": np.array([-2.0, -2.0, -4.0], dtype=np.float32),
        }
        w0 = (0 << 27) | (0 << 14) | 0
        w1 = (4096 << 27) | (4096 << 14) | 8192
        packed5 = w0.to_bytes(5, "big") + w1.to_bytes(5, "big")
        pts = unpack_pmsh_positions(packed5, 0, 2, qinfo, has_extra_u32=False)
        assert pts is not None
        np.testing.assert_allclose(pts[0], [0.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(pts[1], [1.0, 1.0, 2.0], atol=1e-5)

        packed9 = w0.to_bytes(5, "big") + b"\x01\x02\x03\x04" + w1.to_bytes(5, "big") + b"\x05\x06\x07\x08"
        pts_s = unpack_pmsh_positions(packed9, 0, 2, qinfo, has_extra_u32=True)
        assert pts_s is not None
        np.testing.assert_allclose(pts_s, pts, atol=1e-5)

    def test_decode_gt6_compressed_indices_two_tris(self) -> None:
        # 4 vertices -> 2 bits per index; n1=4 indices [0,1,2,3]; codes: 3 (new tri 0,1,2), 1 (c,b,d -> 2,1,3).
        n1 = 4
        idx_byte = (0 << 6) | (1 << 4) | (2 << 2) | 3
        code_byte = (3 << 6) | (1 << 4)
        buf = b"\x00\x00\x00\x00" + struct.pack(">II", n1, 2) + bytes([idx_byte, 0x00, code_byte])
        tris = decode_gt6_compressed_indices(buf, 4, 4)
        np.testing.assert_array_equal(tris, np.array([0, 1, 2, 2, 1, 3], dtype=np.uint32))


class TestGt6RtextRt04(unittest.TestCase):
    def test_lookup_and_reader(self) -> None:
        blob = b"RT04" + b"\x00" * 12 + b"sample_car_01\x00\x00\x00Hello \xe4\xb8\x96\xe7\x95\x8c\x00"
        self.assertEqual(lookup_rt04_text(blob, "sample_car_01"), "Hello 世界")
        self.assertEqual(lookup_rt04_text(blob, "missing"), "")
        self.assertEqual(lookup_rt04_text(b"NOPE" + b"\x00" * 20, "sample_car_01"), "")

        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "US.rt2"
            p.write_bytes(blob)
            reader = Gt6RtextReader(tmp)
            self.assertEqual(reader.get_description("us", "sample_car_01"), "Hello 世界")
            self.assertEqual(reader.get_description("jp", "sample_car_01"), "")


class TestGt6SpecDb(unittest.TestCase):
    def test_from_connection_normalizes_units(self) -> None:
        con = sqlite3.connect(":memory:")
        con.executescript(
            """
            CREATE TABLE MAKER (ID INTEGER PRIMARY KEY, Label TEXT);
            CREATE TABLE GENERIC_CAR (CarLabel TEXT PRIMARY KEY, Maker INTEGER, Defaultparts INTEGER);
            CREATE TABLE DEFAULT_PARTS (ID INTEGER PRIMARY KEY, CHASSIS INTEGER, ENGINE INTEGER, BRAKE INTEGER);
            CREATE TABLE CHASSIS (ID INTEGER PRIMARY KEY, cd INTEGER);
            CREATE TABLE ENGINE (ID INTEGER PRIMARY KEY, soundNum INTEGER);
            CREATE TABLE BRAKE (ID INTEGER PRIMARY KEY, power INTEGER);
            CREATE TABLE VARIATION (
                Label TEXT, VarOrder INTEGER, NameEng TEXT, NameJpn TEXT,
                Flag INTEGER, ColorChip INTEGER, CarColorID INTEGER, AllPaintID INTEGER
            );
            INSERT INTO MAKER VALUES (10, 'example_maker');
            INSERT INTO GENERIC_CAR VALUES ('sample_car_01', 10, 5);
            INSERT INTO DEFAULT_PARTS VALUES (5, 100, 200, 4294967295);
            INSERT INTO CHASSIS VALUES (100, 310);
            INSERT INTO ENGINE VALUES (200, 42);
            INSERT INTO BRAKE VALUES (999, 50);
            INSERT INTO VARIATION VALUES ('sample_car_01', 0, 'Test White', '白', 1, 16777215, 1, 2);
            """
        )
        with Gt6SpecDb.from_connection(con) as db:
            self.assertEqual(db.list_car_labels(), ["sample_car_01"])
            rec = db.get_car_record("sample_car_01")
        self.assertEqual(rec["MAKER"]["Label"], "example_maker")
        self.assertNotIn("BRAKE", rec)
        self.assertEqual(rec["DEFAULT_PARTS"]["BRAKE"], UNSET_PART_ID)
        self.assertAlmostEqual(rec["normalized"]["drag_cd"], 0.310, places=6)
        self.assertEqual(rec["normalized"]["sound_id"], 42)
        self.assertTrue(rec["VARIATIONS"][0]["is_default"])
        self.assertEqual(rec["VARIATIONS"][0]["color_chip_hex"], "#FFFFFF")


class TestGt6LampCurveKindZero(unittest.TestCase):
    def test_curve_accepts_kind_zero_and_one(self) -> None:
        points = struct.pack(">4f", 0.0, 0.0, 1.0, 1.0)
        for kind in (0, 1):
            blob = b"\x00" * 8 + struct.pack(">HHI", kind, 2, 16) + points
            arr = lamp_controls._curve(blob, 8, 0)
            np.testing.assert_allclose(arr, np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32))
        bad = b"\x00" * 8 + struct.pack(">HHI", 2, 2, 16) + points
        with self.assertRaises(ValueError):
            lamp_controls._curve(bad, 8, 0)


class TestGt6Config(unittest.TestCase):
    def test_load_config_gt6_env(self) -> None:
        import os
        from unittest.mock import patch

        with patch.dict(
            os.environ,
            {
                "GTCM_GT6_PDIPFS": "/tmp/gt6/pdipfs",
                "GTCM_GT6_SPECDB": "/tmp/gt6/specdb.sqlite",
            },
            clear=False,
        ):
            cfg = load_config()
        self.assertTrue(str(cfg.gt6.pdipfs_dir).replace("\\", "/").lower().endswith("/tmp/gt6/pdipfs"))
        self.assertTrue(str(cfg.gt6.specdb_path).replace("\\", "/").lower().endswith("/tmp/gt6/specdb.sqlite"))


class TestGt6IrExport(unittest.TestCase):
    def test_export_car_ir_from_dir_synthetic(self) -> None:
        import json
        from pathlib import Path
        import tempfile
        from modkit.frontends.gt6.export_ir import export_car_ir_from_dir

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            ir_root = Path(tmp) / "ir"
            src.mkdir()
            # Minimal flat assets (no MDL3 needed to verify inventory/audio/specdb/rtext/manifest).
            (src / "car__0001__0001__interior").write_bytes(b"FAKEINT")
            (src / "car__0001__0001__interior_s").write_bytes(b"FAKEINTS")
            (src / "car__0001__0001__meter").write_bytes(b"FAKEMTR")
            (src / "carsound__engine__00042.esgx").write_bytes(b"ESGX")

            con = sqlite3.connect(":memory:")
            con.executescript(
                """
                CREATE TABLE MAKER (ID INTEGER PRIMARY KEY, Label TEXT);
                CREATE TABLE GENERIC_CAR (CarLabel TEXT PRIMARY KEY, Maker INTEGER, Defaultparts INTEGER);
                CREATE TABLE DEFAULT_PARTS (ID INTEGER PRIMARY KEY, CHASSIS INTEGER, ENGINE INTEGER);
                CREATE TABLE CHASSIS (ID INTEGER PRIMARY KEY, cd INTEGER);
                CREATE TABLE ENGINE (ID INTEGER PRIMARY KEY, soundNum INTEGER);
                INSERT INTO MAKER VALUES (1, 'example');
                INSERT INTO GENERIC_CAR VALUES ('sample_car_01', 1, 1);
                INSERT INTO DEFAULT_PARTS VALUES (1, 10, 20);
                INSERT INTO CHASSIS VALUES (10, 325);
                INSERT INTO ENGINE VALUES (20, 42);
                """
            )
            rt_dir = Path(tmp) / "rtext"
            rt_dir.mkdir()
            (rt_dir / "US.rt2").write_bytes(b"RT04" + b"\x00" * 12 + b"sample_car_01\x00\x00Desc\x00")

            with Gt6SpecDb.from_connection(con) as db:
                out = export_car_ir_from_dir(
                    "sample_car_01",
                    src,
                    ir_root,
                    specdb=db,
                    rtext=Gt6RtextReader(rt_dir),
                    copy_source=True,
                )

            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["museum_uid"], "gt6:sample_car_01")
            self.assertEqual(manifest["source_gen"], "gt6")
            self.assertEqual(manifest["normalized"]["drag_cd"], 0.325)
            self.assertEqual(manifest["cockpit"]["interior_layout"], "split")
            self.assertTrue(manifest["cockpit"]["has_meter"])
            self.assertEqual(manifest["audio_files"], ["audio/carsound__engine__00042.esgx"])
            self.assertIn("physics.json", manifest["file_sha256"])
            loc = json.loads((out / "localization.json").read_text(encoding="utf-8"))
            self.assertEqual(loc["descriptions"]["us"], "Desc")


if __name__ == "__main__":
    unittest.main()
