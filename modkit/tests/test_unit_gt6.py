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

    def test_decode_pmsh_normals_interleaved_and_extra(self) -> None:
        from modkit.frontends.gt6.mdl3_gt6 import _decode_pmsh_normals

        def dec3n(x: float, y: float, z: float) -> int:
            xi = int(round(x * 1023)) & 0x7FF
            yi = int(round(y * 1023)) & 0x7FF
            zi = int(round(z * 511)) & 0x3FF
            return xi | (yi << 11) | (zi << 22)

        pfvf = {"stride": 8, "attrs": [{"name": "normal", "dtype": 6, "count": 1, "offset": 0}]}
        inter = struct.pack(">II", dec3n(1, 0, 0), 0) + struct.pack(">II", dec3n(0, 1, 0), 0)
        buf = b"\x00" * 16 + inter + b"\x00" * 16
        got = _decode_pmsh_normals(buf, 0, 16, 0, 32, 2, {"bx": 16, "by": 16, "bz": 16, "bw": 0}, pfvf, False)
        assert got is not None
        np.testing.assert_allclose(got, [[1, 0, 0], [0, 1, 0]], atol=1e-3)

        extra = bytearray(2 * 10)
        extra[6:10] = struct.pack(">I", dec3n(0, 0, 1))
        extra[16:20] = struct.pack(">I", dec3n(1, 0, 0))
        got_extra = _decode_pmsh_normals(
            bytes(extra), 0, 0, 0, 20, 2,
            {"bx": 16, "by": 16, "bz": 16, "bw": 32}, pfvf, True,
        )
        assert got_extra is not None
        np.testing.assert_allclose(got_extra, [[0, 0, 1], [1, 0, 0]], atol=1e-3)
        self.assertIsNone(_decode_pmsh_normals(
            buf, 0, 16, 0, 32, 2, {"bx": 16, "by": 16, "bz": 16, "bw": 0},
            {"stride": 8, "attrs": []}, False,
        ))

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
            INSERT INTO VARIATION VALUES ('sample_car_01', 0, 'Test Red', '赤', 1, 160, 1, 2);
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
        self.assertEqual(rec["VARIATIONS"][0]["color_chip_hex"], "#A00000")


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
            self.assertEqual(manifest["audio_aliases"], {"engine.esgx": "carsound__engine__00042.esgx"})
            self.assertEqual((out / "audio/engine.esgx").read_bytes(), b"ESGX")
            self.assertIn("physics.json", manifest["file_sha256"])
            loc = json.loads((out / "localization.json").read_text(encoding="utf-8"))
            self.assertEqual(loc["descriptions"]["us"], "Desc")


class TestGt6PowertrainFidelity(unittest.TestCase):
    def test_gt6_clutch_idle_gear_type_and_pattern_preserved(self) -> None:
        from modkit.frontends.gt6.specdb import build_normalized_physics
        from modkit.targets.gt7 import compile_gt7 as gt
        from modkit.targets.gt7 import stock_import

        rec = {
            "GENERIC_CAR": {"CarID": 1, "CarLabel": "sample_car", "Year": 2007, "Price": 100000, "Maker": 1, "Tuner": 1},
            "MAKER": {"MakerString": "example"},
            "ENGINE": {
                "ID": 10, "Label": "en_sample", "soundNum": 1, "displacement": 4000,
                "enginetype": "V8", "cam": "DOHC", "aspiration": "NA", "psvalue": 500,
                "RedLine": 90, "revlimit": 9500, "shiftlimit": 9000,
                "idlerpm": 800, "clutchmeetrpm": 2500,
                "rpmA": 10, "torqueA": 30000, "rpmB": 90, "torqueB": 40000,
            },
            "CHASSIS": {"ID": 20, "length": 4500, "width": 1900, "height": 1200, "wheelbase": 2650, "mass": 1200},
            "GEAR": {
                "ID": 30, "Label": "ge_sample", "geartype": 6, "Nshift": 6,
                "LowGearPos": 0, "ReverseGearPos": 0, "GearPattern": 3,
                "Gear1st": 3154, "Gear2nd": 2176, "Gear3rd": 1565, "Gear4th": 1185, "Gear5th": 935, "Gear6th": 758,
                "GearReverse": 2385, "finalgearMIN": 3500, "finalgearMAX": 4500, "finalgearDF": 4100,
            },
            "DRIVETRAIN": {"ID": 40, "drivetype": 3},
            "LSD": {"ID": 50},
            "BRAKE": {"ID": 60},
            "SUSPENSION": {"ID": 70},
        }
        phys = build_normalized_physics(rec)
        self.assertEqual(phys["engine"]["idle_rpm"], 800)
        self.assertEqual(phys["engine"]["clutch_meet_rpm"], 2500)
        self.assertEqual(phys["gear"]["gear_type"], 6)
        self.assertEqual(phys["gear"]["shift_pattern"], [0, 0, 3])

        class _StubEd:
            def __init__(self, row_size: int, rows: list[bytearray] | None = None) -> None:
                self.row_size = row_size
                self.rows = rows or []
            def set_u32(self, r: bytearray, o: int, v: int) -> None:
                struct.pack_into("<I", r, o, v)
            def u32(self, r: bytes | bytearray, o: int) -> int:
                return struct.unpack_from("<I", r, o)[0]
            def set_f64(self, r: bytearray, o: int, v: float) -> None:
                struct.pack_into("<d", r, o, v)
            def set_str(self, r: bytearray, o: int, s: str) -> None:
                pass

        eng_ed = _StubEd(648)
        eng_row = stock_import.combustion_engine(eng_ed, phys["engine"])
        self.assertEqual(struct.unpack_from("<d", eng_row, 0xA0)[0], 2500.0)
        gt._apply_engine_from_ir(eng_ed, eng_row, 10, "en_sample", "sample_car", "4000cc", "V8", "DOHC", "NA", "V8", phys["engine"])
        self.assertEqual(struct.unpack_from("<d", eng_row, 0x98)[0], 800.0)
        self.assertEqual(struct.unpack_from("<d", eng_row, 0xA0)[0], 2500.0)

        sample_gear = bytearray(304)
        struct.pack_into("<III", sample_gear, 24, 8000, 0, 6)
        struct.pack_into("<3I", sample_gear, 208, 1, 0xFFFFFFFF, 1)
        gear_ed = _StubEd(304, [sample_gear])
        gear_row = stock_import.transmission(gear_ed, phys["gear"])
        self.assertEqual(struct.unpack_from("<I", gear_row, 0x1C)[0], 6)
        self.assertEqual(struct.unpack_from("<3I", gear_row, 0xD0), (0, 0, 3))
        gt._apply_gear_from_ir(gear_ed, gear_row, 30, "ge_sample", phys["gear"], "gt6_parity")
        self.assertEqual(struct.unpack_from("<I", gear_row, 0x1C)[0], 6)
        self.assertEqual(struct.unpack_from("<3I", gear_row, 0xD0), (0, 0, 3))


class TestGt6RaceStreams(unittest.TestCase):
    def test_decode_48xx_plain_bw_bit_list(self) -> None:
        from modkit.frontends.gt6.mdl3_gt6 import decode_gt6_pfmt_spu

        # Encode two 11-bit triangles: (0,1,2) and (0,2,3) packed MSB-first in 16 bytes (qcnt=1).
        indices = [0, 1, 2, 0, 2, 3]
        bits = "".join(f"{v:011b}" for v in indices).ljust(128, "0")
        idx_blob = int(bits, 2).to_bytes(16, "big")
        fmt_blob = b"\x48\x20\x06\x02\x80\x00\x80\x00" + b"\x00" * 8
        buf = b"\x00" * 16 + idx_blob + fmt_blob
        tris = decode_gt6_pfmt_spu(buf, 16, 32, nv=4, qcnt=1, flags=0x00020B00)
        np.testing.assert_array_equal(tris, np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32))

    def test_decode_bw10_spu_ring_cache_final_draw(self) -> None:
        from modkit.frontends.gt6.mdl3_gt6 import decode_gt6_pfmt_spu

        # Encode two 10-bit triangles: (0,1,2) and (1,3,2) in 16 bytes (qcnt=1).
        indices = [0, 1, 2, 1, 3, 2]
        bits = "".join(f"{v:010b}" for v in indices).ljust(128, "0")
        idx_blob = int(bits, 2).to_bytes(16, "big")
        # 28 00 08 00 header followed by draw-only opcode 0110011100 at bit 52.
        fmt_bits = (
            f"{0x28000800:032b}"
            + "0" * 20
            + "0110011100"
        )
        fmt_bits = fmt_bits.ljust(128, "0")
        fmt_blob = int(fmt_bits, 2).to_bytes(16, "big")
        buf = b"\x00" * 16 + idx_blob + fmt_blob
        tris = decode_gt6_pfmt_spu(buf, 16, 32, nv=4, qcnt=1, flags=0x00010A00)
        np.testing.assert_array_equal(tris[:6], np.array([0, 1, 2, 1, 3, 2], dtype=np.uint32))

    def test_decode_bw10_spu_ring_cache_remap(self) -> None:
        from modkit.frontends.gt6.mdl3_gt6 import decode_gt6_pfmt_spu

        # First batch draws 4 tris (only tri 0 non-degenerate) using identity cache, then reloads bank 1
        # with vertex 10..15. Then final draw reads cache slot 256 -> vertex 10.
        first_tris = [0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        second_tris = [256, 257, 258]
        bits = "".join(f"{v:010b}" for v in (first_tris + second_tris)).ljust(256, "0")
        idx_blob = int(bits, 2).to_bytes(32, "big")
        # bank=1 (001), flag=0, nseg=1 (12b total from p+13 -> 000000000001),
        # seg0: s_idx=10 (20b), c_m1=5 (10b), tail: 35b zero + 11b (ntri//4=1) + 1b zero.
        op0 = (
            "0110001010"
            + "001"
            + "000000000001"
            + f"{10:020b}{5:010b}"
            + "0" * 35
            + f"{1:011b}"
            + "0"
        )
        op1 = "0110011100"
        fmt_bits = (f"{0x28000800:032b}" + "0" * 20 + op0 + op1).ljust(256, "0")
        fmt_blob = int(fmt_bits, 2).to_bytes(32, "big")
        buf = b"\x00" * 16 + idx_blob + fmt_blob
        tris = decode_gt6_pfmt_spu(buf, 16, 48, nv=20, qcnt=2, flags=0x00020A00)
        np.testing.assert_array_equal(tris, np.array([0, 1, 2, 10, 11, 12], dtype=np.uint32))

    def test_terminal_draw_count_trims_trailing_padding_tris(self) -> None:
        from modkit.frontends.gt6.mdl3_gt6 import decode_gt6_pfmt_spu

        # Pack 5 triangles in qcnt=2 (first 4 valid, 5th is trailing padding).
        # Terminal opcode 0110011100 has ntri//4 = 1 at bits [p+39:p+50], so tri #4 must be trimmed.
        tris_raw = [0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 0, 5, 9]
        bits = "".join(f"{v:010b}" for v in tris_raw).ljust(256, "0")
        idx_blob = int(bits, 2).to_bytes(32, "big")
        op_final = "0110011100" + "0" * 29 + f"{1:011b}" + "0" * 10
        fmt_bits = (f"{0x28000800:032b}" + "0" * 20 + op_final).ljust(256, "0")
        fmt_blob = int(fmt_bits, 2).to_bytes(32, "big")
        buf = b"\x00" * 16 + idx_blob + fmt_blob
        tris = decode_gt6_pfmt_spu(buf, 16, 48, nv=10, qcnt=2, flags=0x00020A00)
        np.testing.assert_array_equal(
            tris, np.array([0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5], dtype=np.uint32)
        )


class TestGt6V11Regressions(unittest.TestCase):
    def test_dmsb_true_string_offsets_scans_all_rows(self) -> None:
        from modkit.formats.gt7.dmsb_writer import DmsbEditor

        hdr = bytearray(0x20)
        hdr[0:4] = b"dmsb"
        row_size = 32
        pool = b"\x00abc\x00_15\x00"
        rows = bytearray()
        for i in range(70):
            r = bytearray(row_size)
            struct.pack_into("<I", r, 0, i + 1)
            struct.pack_into("<Q", r, 8, 1)  # real string "abc"
            # First 65 rows hold 5 (start of "_15"); row 65+ hold 9000 (invalid ptr).
            struct.pack_into("<Q", r, 24, 5 if i < 65 else 9000)
            rows.extend(r)
        struct.pack_into("<QQQ", hdr, 8, 70, len(hdr), len(hdr) + len(rows))
        ed = DmsbEditor(bytes(hdr) + bytes(rows) + pool, "SUSPENSION.dmsb")
        self.assertEqual(ed.true_string_offsets(), [8])

    def test_extract_gt6_textures_matches_by_explicit_tid(self) -> None:
        from dataclasses import dataclass
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from modkit.frontends.gt6.mdl3_gt6 import extract_gt6_textures_from_packs

        @dataclass
        class _FakeTex:
            index: int
            width: int
            height: int
            fmt: int
            data_size: int
            data_off: int = 0

        body = bytearray(0x80)
        body[0:4] = b"MDL3"
        struct.pack_into(">I", body, 0x38, 0x40)  # non-zero p_txs3
        # Pack directory has tid=5 FIRST (offset 0x40) and tid=2 SECOND (offset 0x50).
        dec = bytearray(0x60)
        struct.pack_into(">H", dec, 0x16, 2)  # n_tex_dir
        struct.pack_into(">I", dec, 0x1C, 0x20)  # p_tex_tbl
        struct.pack_into(">IIII", dec, 0x20, 5, 0x40, 0, 0)
        struct.pack_into(">IIII", dec, 0x30, 2, 0x50, 0, 0)
        dec[0x40:0x44] = b"FIVE"
        dec[0x50:0x54] = b"TWOO"

        fake_entries = [
            _FakeTex(index=2, width=2, height=2, fmt=0x86, data_size=4),
            _FakeTex(index=5, width=2, height=2, fmt=0x86, data_size=4),
        ]
        seen = {}

        def fake_decode(buf, entry):
            seen[entry.index] = buf[entry.data_off : entry.data_off + entry.data_size]
            return Image.new("RGBA", (2, 2), (entry.index * 40, 0, 0, 255))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("modkit.frontends.gt6.mdl3_gt6.Mdl3ModelSet") as mock_ms,
            patch("modkit.frontends.gt6.mdl3_gt6.parse_txs3_entries", return_value=fake_entries),
            patch("modkit.frontends.gt6.mdl3_gt6.decode_txs3_entry", side_effect=fake_decode),
        ):
            mock_ms.return_value.p_txs3 = 0x40
            out = extract_gt6_textures_from_packs(bytes(body), (bytes(dec),), Path(tmp))

        self.assertEqual([r["index"] for r in out], [2, 5])
        self.assertEqual(seen, {5: b"FIVE", 2: b"TWOO"})
        self.assertEqual([r["body_s_off"] for r in out], ["0x50", "0x40"])

    def test_inline_texture_fallback_requires_nonzero_raw_offset(self) -> None:
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from PIL import Image
        from modkit.frontends.gt6.mdl3_gt6 import extract_gt6_textures_from_packs

        def _body(raw_doff: int) -> bytes:
            body = bytearray(0x100)
            body[0:4] = b"MDL3"
            struct.pack_into(">I", body, 0x38, 0x40)
            body[0x40:0x44] = b"TXS3"
            struct.pack_into(">H", body, 0x56, 1)  # n_tex_dir
            struct.pack_into(">I", body, 0x5C, 0x20)  # relative table offset -> 0x60
            struct.pack_into(">IIIHHH", body, 0x60, raw_doff, 4, 0x860100, 2, 2, 1)
            body[0x80:0x84] = b"DATA"
            return bytes(body)

        with tempfile.TemporaryDirectory() as tmp, patch(
            "modkit.frontends.gt6.mdl3_gt6.Mdl3ModelSet"
        ) as mock_ms:
            mock_ms.return_value.p_txs3 = 0x40
            with patch("modkit.frontends.gt6.mdl3_gt6.decode_txs3_entry") as decode:
                out = extract_gt6_textures_from_packs(_body(0), (), Path(tmp))
                self.assertEqual(out, [])
                decode.assert_not_called()

            with patch(
                "modkit.frontends.gt6.mdl3_gt6.decode_txs3_entry",
                return_value=Image.new("RGBA", (2, 2)),
            ) as decode:
                out = extract_gt6_textures_from_packs(_body(0x80), (), Path(tmp))
                self.assertEqual([r["index"] for r in out], [0])
                self.assertEqual(out[0]["inline_off"], "0x80")
                decode.assert_called_once()

    def test_meter_convert_accepts_multi_quad_and_0x85_0xbe(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from modkit.targets.gt7 import meter

        sh_off, list_off, q0_off, q1_off, tex_off, data_off = 208, 240, 264, 384, 512, 560
        end_off = data_off + 16
        raw = bytearray(end_off)
        struct.pack_into("<4sII", raw, 0, b"STRB", 0, end_off)
        struct.pack_into("<II", raw, 48 + 8 * 1, sh_off, 1)
        struct.pack_into("<II", raw, 48 + 8 * 16, tex_off, 1)
        struct.pack_into("<II", raw, sh_off + 16, list_off, 2)
        struct.pack_into("<IIII", raw, list_off, q0_off, 1, q1_off, 1)
        for qoff in (q0_off, q1_off):
            struct.pack_into("<IIII8xII", raw, qoff, 0, qoff + 12, 1, 0x1FFFF, qoff + 32, 4)
        struct.pack_into("<IIHHI", raw, tex_off, data_off - 32, 48, 2, 2, 0)
        for fmt in (0x85, 0xBE):
            fake = [
                SimpleNamespace(
                    width=2, height=2, fmt=fmt, data_size=16, mip_count=1, data_off=data_off, is_linear=(fmt == 0xBE)
                )
            ]
            with patch("modkit.targets.gt7.meter.parse_txs3_entries", return_value=fake):
                converted, stats = meter.convert(bytes(raw))
            self.assertEqual(stats["shapes"], 1)
            self.assertEqual(stats["sprites"], 1)
            shapes_off, shapes_cnt = struct.unpack_from("<QQ", converted, 64 + 16 * 1)
            self.assertEqual(shapes_cnt, 1)
            entries_off, quad_cnt = struct.unpack_from("<QQ", converted, shapes_off + 16)
            self.assertEqual(quad_cnt, 2)
            q0_out, q0_one, q1_out, q1_one = struct.unpack_from("<4Q", converted, entries_off)
            self.assertEqual((q0_one, q1_one), (1, 1))
            self.assertEqual(q1_out - q0_out, 136)


class TestGt6V12Fixes(unittest.TestCase):
    def test_surface_routes_cabin_surface_recognizes_gt6_tokens(self) -> None:
        from modkit.targets.gt7 import surface_routes

        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|inte_h|seat|"))
        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|inte1|dash|"))
        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|interior_l|console|"))
        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|GT_INTERIOR|LOW|x|"))
        # Exterior bodywork under SHARE_GROUP remains excluded.
        self.assertFalse(surface_routes.cabin_surface("|GTBE_BODY|SHARE_GROUP|GTBE_INTERIOR_SHARE|fender|"))

    def test_parse_gt6_body_vm_roles_lod_interior_and_calipers(self) -> None:
        from modkit.frontends.gt6.mdl3_gt6 import parse_gt6_body_vm_roles

        # Construct synthetic GTBE_BODY VM:
        #   - preceding interior draw 20 (slot 0)
        #   - switch 02 00 04 <len=7> 09 08 3b 01 00 09 03 3b 02 00  (m=1 -> interior_l, m=2 -> lower_lod)
        #   - empty-b0 switch 02 00 04 <len=4> 09 05 09 03 3b 03 00  (m=3 MUST NOT be dropped)
        #   - caliper slot=3 group: 3b 04 03 (unnamed), 3b 15 03 (named FL/FR caliper)
        #   - matrix skip 0e 11 + 64 bytes containing fake 3b 09 03
        vm = bytearray()
        vm += bytes([0x3B, 20, 0x00])
        vm += bytes([0x02, 0x00, 0x04, 0x00, 0x07, 0x09, 0x08, 0x3B, 1, 0x00, 0x09, 0x03, 0x3B, 2, 0x00])
        vm += bytes([0x02, 0x00, 0x04, 0x00, 0x04, 0x09, 0x05, 0x09, 0x03, 0x3B, 3, 0x00])
        vm += bytes([0x3B, 4, 0x03, 0x3B, 21, 0x03])
        vm += bytes([0x0E, 0x11]) + b"\x3B\x09\x03" + b"\x00" * 61
        vm += b"\x00"

        body = bytearray(0x200)
        name_off = 0x100
        body[name_off : name_off + 10] = b"GTBE_BODY\x00"
        mnames_off = 0x80
        struct.pack_into(">II", body, mnames_off, name_off, 0)
        models_off = 0x90
        vm_off = 0x120
        struct.pack_into(">4I", body, models_off + 16, 0, 0, vm_off, len(vm))
        body[vm_off : vm_off + len(vm)] = vm

        class _FakeMdl:
            model_cnt = 1
            p_mnames = mnames_off
            p_models = models_off
            mesh_names = {
                20: "|GTBE_BODY|FIX|GT_INTERIOR|LOW|interior_l|steer|sShape",
                21: "|GTBE_BODY|FIX|GTM_SUSPENSION_FR|GT_CUSTOM_CALIPER_FR|cShape",
            }

        roles = parse_gt6_body_vm_roles(bytes(body), _FakeMdl())  # type: ignore[arg-type]
        self.assertEqual(roles["lower_lod_meshes"], {2})
        self.assertIn(1, roles["synthetic_names"])
        self.assertIn("|GT_INTERIOR|LOW|interior_l|", roles["synthetic_names"][1])
        self.assertIn(4, roles["synthetic_names"])
        self.assertIn("|GTM_SUSPENSION_FR|GT_CUSTOM_CALIPER_FR|", roles["synthetic_names"][4])
        self.assertNotIn(3, roles["lower_lod_meshes"])
        self.assertNotIn(9, roles["synthetic_names"])
        self.assertEqual(roles["caliper_slots"], {3: "FR"})

    def test_analog_meter_composites_mask_layers(self) -> None:
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        import hashlib
        from modkit.targets.gt7 import analog_meter

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "source/car/interior/00010001"
            p.parent.mkdir(parents=True)
            pts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=np.float32)
            uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
            idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
            npts = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32)
            nidx = np.array([0, 1, 2], dtype=np.uint32)
            face_mesh = SimpleNamespace(mat_idx=0, positions=pts, uvs=uvs, indices=idx)
            mask_mesh = SimpleNamespace(mat_idx=1, positions=pts, uvs=uvs, indices=idx)
            needle_mesh = SimpleNamespace(mat_idx=0, positions=npts, uvs=uvs[:3], indices=nidx)

            # Build VM stream containing two 0x0e 0x11 identity transforms with tags for outputs 1 and 2.
            ident = np.eye(4, dtype=">f4").tobytes()
            vm = (
                b"\x0e\x11" + ident + b"\x2c\x0e\x33\x00\x01\x3e\xff\xff\x3b\x02\x00\x3b\x02"
                + b"\x0e\x11" + ident + b"\x2c\x0e\x33\x00\x02\x3e\xff\xff\x3b\x03\x00\x3b\x03"
            )
            fake_raw = bytearray(0x200)
            struct.pack_into(">I", fake_raw, 0x30, 0x40)
            struct.pack_into(">II", fake_raw, 0x58, 0x80, len(vm))
            fake_raw[0x80 : 0x80 + len(vm)] = vm
            p.write_bytes(fake_raw)
            inv = {
                "model_code": "00010001",
                "files": {"car/interior/00010001": {"sha256": hashlib.sha256(bytes(fake_raw)).hexdigest()}},
            }

            class _FakeModel:
                p_txs3 = 0
                p_mats_hdr = 0
                mesh_names = {
                    0: "|METER|face",
                    1: "|METER|mask",
                    2: "|METER|GTAOROTATE_rpm",
                    3: "|METER|GTAOROTATE_spd",
                }

                def __init__(self, *_a, **_kw) -> None:
                    pass

                def _parse_materials_summary(self, all_shapes=True):
                    return [
                        {"shader_ref": {"diffuse_texture": 0, "samplers": {"emissionMapSampler": 0}}},
                        {"shader_ref": {"diffuse_texture": 1, "samplers": {"alphaMapSampler": 0}}},
                    ]

                def decode_mesh(self, i):
                    return {0: face_mesh, 1: mask_mesh, 2: needle_mesh, 3: needle_mesh}[i]

            captured = {}

            def _fake_decode(_raw, tid):
                if tid == 0:
                    return Image.new("RGBA", (8, 8), (200, 200, 200, 128))
                return Image.new("RGBA", (4, 4), (20, 30, 40, 200))

            def _fake_timeline(_size, images, _tracks):
                captured["base_mean"] = float(np.asarray(images[0])[..., :3].mean())
                return b"STRB", {}

            motions = {1: (b"engineRPM", -0.5, 360.0), 2: (b"speed", -0.5, 360.0)}
            with (
                patch.object(analog_meter, "Mdl3ModelSet", _FakeModel),
                patch.object(analog_meter, "parse_txs3_entries", return_value=[0, 1]),
                patch.object(analog_meter, "decode_txs3_entry", side_effect=_fake_decode),
                patch.object(analog_meter, "_motions", return_value=motions),
                patch.object(analog_meter, "_timeline", side_effect=_fake_timeline),
            ):
                data, stats = analog_meter.synthesize(root, inv)
            self.assertEqual(data, b"STRB")
            self.assertEqual(stats["mask_meshes"], [1])
            self.assertLess(captured["base_mean"], 100.0)


class TestGt6FanCarSupport(unittest.TestCase):
    def test_24_point_torque_downforce_1000_and_7spd_auto_set(self) -> None:
        from modkit.frontends.gt6.specdb import build_normalized_physics
        from modkit.targets.gt7 import vehicle_input

        en = {
            "ID": 10, "soundNum": 100, "displacement": "3000", "enginetype": "V6",
            "cam": "DOHC", "aspiration": "TURBO", "RedLine": 168, "revlimit": 17000,
            "shiftlimit": 16800, "idlerpm": 3000, "clutchmeetrpm": 3500,
        }
        for idx, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWX"):
            en[f"rpm{letter}"] = 55 + idx * 5
            en[f"torque{letter}"] = 5000 + idx * 20
        rec = {
            "GENERIC_CAR": {"CarID": 1, "CarLabel": "sample_proto", "Year": 2014, "Price": 100000, "Maker": 1, "Tuner": 1},
            "MAKER": {"MakerString": "example"},
            "ENGINE": en,
            "CHASSIS": {
                "ID": 20, "length": 4998, "width": 2164, "height": 1000, "wheelbase": 2900, "mass": 545,
                "cd": 260, "clMINF": 500, "clMAXF": 1000, "clDFF": 900, "clMINR": 800, "clMAXR": 2000, "clDFR": 1200,
            },
            "GEAR": {
                "ID": 30, "geartype": 9, "Nshift": 7, "gearflag": 1,
                "maxspeedMIN": 40, "maxspeedMAX": 50, "maxspeedDF": 49,
                "GearReverse": 3000, "finalgearMIN": 2000, "finalgearMAX": 5000, "finalgearDF": 3180,
            },
            "DRIVETRAIN": {"ID": 40, "drivetype": 3},
            "LSD": {"ID": 50},
            "BRAKE": {"ID": 60},
            "SUSPENSION": {"ID": 70, "toeMINF": -100, "toeMAXF": 100, "toeDFF": -50, "toeMINR": -100, "toeMAXR": 100, "toeDFR": 50},
        }
        phys = build_normalized_physics(rec)
        self.assertEqual(len(phys["engine"]["torque_curve"]), 24)
        self.assertEqual(phys["engine"]["torque_curve"][-1]["rpm"], 17000)
        self.assertEqual(phys["chassis"]["front_downforce"], [0.5, 1.0, 0.9])
        self.assertEqual(phys["chassis"]["rear_downforce"], [0.8, 2.0, 1.2])
        self.assertEqual(phys["chassis"]["secondary_downforce"], [0.9, 1.2])
        self.assertEqual(phys["suspension"]["front_toe_deg"], [-1.0, 1.0, -0.5])
        self.assertEqual(phys["suspension"]["rear_toe_deg"], [-1.0, 1.0, 0.5])
        self.assertTrue(phys["gear"]["auto_set"])
        self.assertEqual(phys["gear"]["speed_range_kmh"], [400, 500, 490])
        vehicle_input.gearbox(phys["gear"])  # must accept 7-speed auto_set

    def test_meter_convert_accepts_frame_label_table(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from modkit.targets.gt7 import meter

        # Build minimal STRB v0 with movie[0] having extra=1 frame label "SIDEG\0" before frames table.
        mv_off, ly_off, key_off, mid_off, lbl_off, ft_off, fl_off = 208, 244, 284, 320, 332, 340, 348
        sh_off, sl_off, q_off, tex_off, data_off = 352, 376, 384, 496, 512
        end_off = data_off + 16
        raw = bytearray(end_off)
        struct.pack_into("<4sII", raw, 0, b"STRB", 0, end_off)
        struct.pack_into("<II", raw, 48 + 8 * 0, mv_off, 1)
        struct.pack_into("<II", raw, 48 + 8 * 1, sh_off, 1)
        struct.pack_into("<II", raw, 48 + 8 * 16, tex_off, 1)
        # Movie record: start=mid=mid_off, skip=0, extra=1, frames=ft_off, count=duration=1.
        struct.pack_into("<9I", raw, mv_off, ly_off, 1, mid_off, 0, mid_off, 1, ft_off, 1, 1)
        struct.pack_into("<10I", raw, ly_off, 0, 1, 1, 0, key_off, 0, key_off, 1, key_off + 36, 0)
        # Packed RGBA tint at key+32 (0x3b2600a6) must be preserved while key+28 stays 0.
        struct.pack_into("<II", raw, key_off + 28, 0, 0x3B2600A6)
        struct.pack_into("<III", raw, mid_off, 0, lbl_off, 6)
        raw[lbl_off : lbl_off + 6] = b"SIDEG\x00"
        struct.pack_into("<II", raw, ft_off, fl_off, 1)
        struct.pack_into("<H", raw, fl_off, 0)
        # One shape + one quad + one 2x2 texture.
        struct.pack_into("<16xII", raw, sh_off, sl_off, 1)
        struct.pack_into("<II", raw, sl_off, q_off, 1)
        struct.pack_into("<IIII8xII", raw, q_off, 0, q_off + 12, 1, 0x1FFFF, q_off + 32, 4)
        struct.pack_into("<IIHHI", raw, tex_off, data_off - 32, 48, 2, 2, 0)
        fake = [SimpleNamespace(width=2, height=2, fmt=0xBE, data_size=16, mip_count=1, data_off=data_off, is_linear=True)]
        with patch("modkit.targets.gt7.meter.parse_txs3_entries", return_value=fake):
            out, stats = meter.convert(bytes(raw))
        self.assertEqual(stats["timelines"], 1)
        movies_off, _ = struct.unpack_from("<QQ", out, 64)
        layers_out, _, s_out, sk_out, m_out, ex_out, f_out, _, _, _ = struct.unpack_from("<8QIi", out, movies_off)
        self.assertEqual((sk_out, ex_out), (0, 0))
        self.assertEqual(s_out, f_out)
        self.assertEqual(m_out, f_out)
        keys_out, = struct.unpack_from("<Q", out, layers_out + 32)
        self.assertEqual(struct.unpack_from("<II", out, keys_out + 28), (0, 0x3B2600A6))

    def test_source_lights_classify_excludes_hud_overlays(self) -> None:
        from modkit.targets.gt7 import source_lights

        pts = np.array([[-0.2, 0.5, -0.92], [0.2, 0.5, -0.92], [0.0, 0.6, -0.91]], dtype=np.float32)
        self.assertIsNone(source_lights.classify("|GTBE_BODY|HUD_new1|GT_DAYNIGHT|GT_DAYTIME|HUD3|", {}, pts))
        self.assertIsNone(source_lights.classify("|GTBE_BODY|HUD_new1|GT_DAYNIGHT|GT_NIGHT|HUD6|", {}, pts))

    def test_decode_interior_tex_uses_split_pack_by_tid(self) -> None:
        from dataclasses import dataclass
        from unittest.mock import patch
        from PIL import Image
        from modkit.targets.gt7 import cockpit

        @dataclass
        class _FakeTex:
            index: int
            width: int
            height: int
            fmt: int
            data_size: int
            data_off: int = 0

        dec = bytearray(0x60)
        struct.pack_into(">H", dec, 0x16, 1)
        struct.pack_into(">I", dec, 0x1C, 0x20)
        struct.pack_into(">IIII", dec, 0x20, 7, 0x40, 0, 0)
        dec[0x40:0x44] = b"PACK"
        entries = [_FakeTex(index=7, width=2, height=2, fmt=0x86, data_size=4, data_off=0)]

        seen = {}
        def _fake_decode(buf, entry):
            seen["bytes"] = buf[entry.data_off : entry.data_off + entry.data_size]
            return Image.new("RGBA", (2, 2), (10, 20, 30, 255))

        with patch.object(cockpit, "decode_txs3_entry", side_effect=_fake_decode):
            im = cockpit._decode_interior_tex(b"\x00" * 0x40, entries, 0, [bytes(dec)])
        self.assertEqual(seen["bytes"], b"PACK")
        self.assertEqual(im.size, (2, 2))

    def test_mirror_program_accepts_gt6_0x3c_multilod(self) -> None:
        from modkit.targets.gt7 import cockpit

        shift = struct.pack(">3f", -0.186, 0.595, -0.873)
        entry = lambda mi, mat: b"\x0e\x12" + shift + bytes((14, 6, 0x44, 0x3C, 0, mi, 0, mat, 0x0F, 0x0F))
        code = entry(77, 46) + entry(78, 48) + entry(79, 50) + b"\x00"
        self.assertEqual(len(code), 73)
        mesh_idx, vec = cockpit._mirror_program(code, 0x44)
        self.assertEqual(mesh_idx, 77)
        np.testing.assert_allclose(vec, [-0.186, 0.595, -0.873], atol=1e-5)


class TestGt6V2Regressions(unittest.TestCase):
    def test_gt6_suspension_row_writes_all_14_damper_and_margin_fields(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from modkit.targets.gt7 import stock_import

        class _FakeEditor:
            row_size = 1000
            name = "SUSPENSION.dmsb"
            rows: list[bytes] = []

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_f64(self, buf, off, val):
                struct.pack_into("<d", buf, off, float(val))

            def set_str(self, _buf, _off, _val):
                pass

        phys = {
            "suspension": {"damper_adjusters": [{"levels": 10}]},
            "gt6_raw": {
                "SUSPENSION": {
                    "brmarginF": 15, "brmarginR": 20,
                    "limrF": 125, "limrR": 130,
                    "bumprubberDMF": 50, "bumprubberDMR": 55,
                    "dampV1BF": 30, "dampV1BR": 31, "dampV2BF": 70, "dampV2BR": 71,
                    "dampV1RF": 32, "dampV1RR": 33, "dampV2RF": 72, "dampV2RR": 73,
                }
            },
        }
        ed = _FakeEditor()
        with patch.object(stock_import, "_stock_mode", return_value=bytes(1000 - 0x3E0)):
            row = stock_import.suspension_row(ed, phys)
        self.assertEqual(struct.unpack_from("<I", row, 24)[0], 9004)
        self.assertAlmostEqual(struct.unpack_from("<d", row, 0xE0)[0], 15.0)
        self.assertAlmostEqual(struct.unpack_from("<d", row, 0xE8)[0], 20.0)
        self.assertAlmostEqual(struct.unpack_from("<d", row, 0x100)[0], 125.0)
        self.assertAlmostEqual(struct.unpack_from("<d", row, 0x108)[0], 130.0)
        self.assertAlmostEqual(struct.unpack_from("<d", row, 0x198)[0], 100.0)
        self.assertAlmostEqual(struct.unpack_from("<d", row, 0x1A0)[0], 110.0)
        for off, exp in zip(range(0x1A8, 0x1E8, 8), (0.30, 0.31, 0.70, 0.71, 0.32, 0.33, 0.72, 0.73)):
            self.assertAlmostEqual(struct.unpack_from("<d", row, off)[0], exp, places=6)

    def test_gt6_engine_lists_links_stock_turbinekit_only_when_turbo(self) -> None:
        import tempfile
        from pathlib import Path
        from modkit.targets.gt7 import stock_import

        class _Ed:
            def __init__(self, row_size, start_id=1):
                self.row_size = row_size
                self.rows = []
                self._id = start_id

            def max_u32(self, _off=0):
                return max((struct.unpack_from("<I", r, 0)[0] for r in self.rows), default=self._id - 1)

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_f64(self, buf, off, val):
                struct.pack_into("<d", buf, off, float(val))

            def set_str(self, _buf, _off, _val):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            ir = Path(tmp)
            (ir / "source_inventory.json").write_text("{}", encoding="utf-8")
            mu, el, epl, tk = _Ed(104, 10), _Ed(72, 20), _Ed(200, 30), _Ed(112, 18000)
            spec_turbo = {
                "ir_dir": str(ir),
                "label": "sample_turbo",
                "phys": {
                    "gt6_raw": {
                        "MUFFLER": {"category": 0},
                        "TURBINEKIT": {
                            "category": 0, "wastegate": 20, "boost1": 20,
                            "peakrpm1": 170, "response1": 120,
                            "boost2": 0, "peakrpm2": 0, "response2": 0,
                        },
                    }
                },
            }
            eng, parts = stock_import.engine_lists(spec_turbo, mu, el, epl, tk=tk)
            self.assertEqual(len(tk.rows), 1)
            tid = struct.unpack_from("<I", tk.rows[0], 0)[0]
            self.assertEqual(struct.unpack_from("<I", eng, 0x28)[0], tid)
            self.assertEqual(struct.unpack_from("<I", parts, 0x64)[0], tid)
            self.assertEqual(struct.unpack_from("<I", tk.rows[0], 0x18)[0], 17000)
            self.assertAlmostEqual(struct.unpack_from("<d", tk.rows[0], 0x20)[0], 2.0)
            self.assertAlmostEqual(struct.unpack_from("<d", tk.rows[0], 0x28)[0], 2.0)
            self.assertAlmostEqual(struct.unpack_from("<d", tk.rows[0], 0x30)[0], 17000.0)
            self.assertAlmostEqual(struct.unpack_from("<d", tk.rows[0], 0x38)[0], 12.0)

            spec_na = {
                "ir_dir": str(ir),
                "label": "sample_na",
                "phys": {"gt6_raw": {"MUFFLER": {"category": 0}, "TURBINEKIT": {"wastegate": 0, "boost1": 0}}},
            }
            eng_na, parts_na = stock_import.engine_lists(spec_na, mu, el, epl, tk=tk)
            self.assertEqual(len(tk.rows), 1)
            self.assertEqual(struct.unpack_from("<I", eng_na, 0x28)[0], 0xFFFFFFFF)
            self.assertEqual(struct.unpack_from("<I", parts_na, 0x64)[0], 0xFFFFFFFF)

            spec_cat2 = {
                "ir_dir": str(ir),
                "label": "sample_cat2",
                "phys": {"gt6_raw": {"MUFFLER": {"category": 2}, "TURBINEKIT": {}}},
            }
            stock_import.engine_lists(spec_cat2, mu, el, epl, tk=tk)
            self.assertEqual(struct.unpack_from("<I", mu.rows[-1], 24)[0], 21002)
            self.assertEqual(spec_cat2["muffler"], {"status": "mapped", "category": 2})

            spec_missing = {
                "ir_dir": str(ir), "label": "sample_missing",
                "phys": {"gt6_raw": {"TURBINEKIT": {}}},
            }
            stock_import.engine_lists(spec_missing, mu, el, epl, tk=tk)
            self.assertEqual(spec_missing["muffler"]["status"], "missing")
            self.assertEqual(struct.unpack_from("<I", mu.rows[-1], 24)[0], 21000)

            with self.assertRaises(ValueError):
                stock_import.engine_lists({
                    "ir_dir": str(ir), "label": "sample_bad",
                    "phys": {"gt6_raw": {"MUFFLER": {"category": 4}, "TURBINEKIT": {}}},
                }, mu, el, epl, tk=tk)

            spec_tk4 = {
                "ir_dir": str(ir), "label": "sample_tk4",
                "phys": {"gt6_raw": {"MUFFLER": {"category": 0}, "TURBINEKIT": {
                    "category": 4, "wastegate": 20, "boost1": 20, "peakrpm1": 170, "response1": 120,
                }}},
            }
            eng_tk4, parts_tk4 = stock_import.engine_lists(spec_tk4, mu, el, epl, tk=tk)
            self.assertEqual(len(tk.rows), 2)
            self.assertEqual(struct.unpack_from("<I", tk.rows[-1], 0x18)[0], 17004)
            self.assertEqual(struct.unpack_from("<I", eng_tk4, 0x28)[0], struct.unpack_from("<I", tk.rows[-1], 0)[0])
            self.assertEqual(struct.unpack_from("<I", parts_tk4, 0x74)[0], struct.unpack_from("<I", tk.rows[-1], 0)[0])

    def test_cabin_surface_matches_x2014_inner_tokens_without_exterior_false_positives(self) -> None:
        from modkit.targets.gt7 import surface_routes

        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|GT_LOD|LOD_L|Inner1|Steer_ytani_inner1|foo|"))
        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|GT_LOD|LOD_L|Inner|INNER_new1|bar|"))
        self.assertTrue(surface_routes.cabin_surface("|GTBE_BODY|FIX|GT_LOD|LOD_L|Inner1|CANOPY1|baz|"))
        self.assertFalse(surface_routes.cabin_surface("|GTBE_BODY|FIX|GT_LOD|LOD_H|BODY|MAIN_PANEL|"))
        self.assertFalse(surface_routes.cabin_surface("|GTBE_BODY|FIX|GT_LOD|LOD_H|WIN_H|Win_waku_Out_1|"))


class TestGt6V3StaticAuditFixes(unittest.TestCase):
    def test_gt6_enum_values_pass_through_without_whitelist(self) -> None:
        from unittest.mock import patch
        from modkit.targets.gt7 import stock_import

        class _Ed:
            def __init__(self, row_size):
                self.row_size = row_size
                self.rows = []

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def max_u32(self, _off=0):
                return max((self.u32(r, 0) for r in self.rows), default=20000)

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_f64(self, buf, off, val):
                struct.pack_into("<d", buf, off, float(val))

            def set_str(self, _buf, _off, _val):
                pass

        for wing_type in (1, 2, 4, 7, 9, 14, 34, 38, 41, 255):
            ed = _Ed(408)
            phys = {"gt6_raw": {"CHASSIS": {"ActiveWingType": wing_type, "ActiveWingVelocity1": 30}}}
            aw_id = stock_import.active_wing_row(ed, phys, 20497, "sample")
            self.assertEqual(aw_id, 20497)
            self.assertEqual(struct.unpack_from("<I", ed.rows[-1], 0x1C)[0], wing_type)
        for bad in (256, -1):
            with self.assertRaises(ValueError):
                stock_import.active_wing_row(_Ed(408), {"gt6_raw": {"CHASSIS": {"ActiveWingType": bad}}}, 1, "bad")
        with self.assertRaises(ValueError):
            stock_import.active_wing_row(
                _Ed(408), {"gt6_raw": {"CHASSIS": {"ActiveWingType": 7, "ActiveWingVelocity1": 256}}}, 1, "bad"
            )

        for sus_type in (1, 2, 6, 7, 11):
            ed = _Ed(1000)
            phys = {
                "suspension": {"damper_adjusters": [{"levels": 1}]},
                "gt6_raw": {"SUSPENSION": {"ActiveSuspensionType": sus_type}},
            }
            with patch.object(stock_import, "_stock_mode", return_value=bytes(1000 - 0x3E0)):
                row = stock_import.suspension_row(ed, phys)
            self.assertEqual(struct.unpack_from("<I", row, 0x318)[0], sus_type)
        for bad in (12, 255, -1):
            ed = _Ed(1000)
            phys = {
                "suspension": {"damper_adjusters": [{"levels": 1}]},
                "gt6_raw": {"SUSPENSION": {"ActiveSuspensionType": bad}},
            }
            with patch.object(stock_import, "_stock_mode", return_value=bytes(1000 - 0x3E0)):
                with self.assertRaises(ValueError):
                    stock_import.suspension_row(ed, phys)

    def test_active_wing_row_type_9_and_disabled(self) -> None:
        from modkit.targets.gt7 import stock_import

        class _AwEd:
            row_size = 408

            def __init__(self):
                self.rows = []

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def max_u32(self, _off=0):
                return max((self.u32(r, 0) for r in self.rows), default=17000)

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_str(self, _buf, _off, _val):
                pass

        ed = _AwEd()
        self.assertIsNone(stock_import.active_wing_row(ed, {"gt6_raw": {"CHASSIS": {"ActiveWingType": 0}}}, 20001, "na"))
        self.assertEqual(len(ed.rows), 0)
        phys = {
            "gt6_raw": {
                "CHASSIS": {
                    "ActiveWingType": 9, "ActiveWingVelocity1": 30, "ActiveWingVelocity2": 60,
                    "activeWingVelocity3": 0, "ActiveWingMovingSpeed": 0,
                    "ActiveWingDownForce": 10, "activeWingDownForce2": 0,
                }
            }
        }
        aw_id = stock_import.active_wing_row(ed, phys, 20502, "sample")
        self.assertEqual(aw_id, 20502)
        self.assertEqual(len(ed.rows), 1)
        self.assertEqual(struct.unpack_from("<8I", ed.rows[0], 0x18), (41000, 9, 30, 60, 0, 0, 0, 10))
        self.assertEqual(ed.rows[0][0x38:], bytes(408 - 0x38))

    def test_gt6_active_suspension_type_and_chassis_offsets(self) -> None:
        from unittest.mock import patch
        from modkit.targets.gt7 import stock_import

        class _Ed:
            row_size = 464
            name = "CHASSIS.dmsb"
            rows = []

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_f64(self, buf, off, val):
                struct.pack_into("<d", buf, off, float(val))

            def f64(self, buf, off):
                return struct.unpack_from("<d", buf, off)[0]

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def get_str(self, _buf, _off):
                return "native_a"

            def set_str(self, _buf, _off, _val):
                pass

        su_ed = _Ed()
        su_ed.row_size = 1000
        su_ed.name = "SUSPENSION.dmsb"
        phys = {
            "suspension": {"damper_adjusters": [{"levels": 10}]},
            "gt6_raw": {
                "GENERIC_CAR": {"Category": 1},
                "CHASSIS": {"cartype": 1, "TireWidthRate": 0, "GasCapacity": 100},
                "SUSPENSION": {"ActiveSuspensionType": 6},
            },
        }
        with patch.object(stock_import, "_stock_mode", return_value=bytes(1000 - 0x3E0)):
            su_row = stock_import.suspension_row(su_ed, phys)
        self.assertEqual(struct.unpack_from("<I", su_row, 0x318)[0], 6)

        ch_ed = _Ed()
        with patch.object(stock_import, "_class_defaults"):
            ch_row = stock_import.chassis_base(ch_ed, {"phys": phys}, {0: set(), 1: set()})
        self.assertEqual(struct.unpack_from("<I", ch_row, 0x88)[0], 0)
        self.assertEqual(struct.unpack_from("<I", ch_row, 0xA4)[0], 100)

    def test_gt6_steer_curves_and_stock_tires(self) -> None:
        from collections import Counter
        from modkit.targets.gt7 import stock_import

        class _Ed:
            def __init__(self, row_size, rows=None):
                self.row_size = row_size
                self.rows = list(rows or [])

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def max_u32(self, _off=0):
                return max((self.u32(r, 0) for r in self.rows), default=100)

            def get_str(self, buf, off):
                return buf[off : off + 24].split(b"\x00", 1)[0].decode("ascii", "ignore")

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_str(self, _buf, _off, _val):
                pass

        tail = bytes(range(1, 456 - 344 + 1))
        base_steer = bytearray(456)
        struct.pack_into("<I", base_steer, 24, 3000)
        base_steer[344:] = tail
        steer_ed = _Ed(456, [bytes(base_steer) for _ in range(105)])
        side_payload = bytes(range(1, 17))
        side_row = bytearray(40)
        side_row[24:] = side_payload
        side_ed = _Ed(40, [bytes(side_row)])
        parts = bytearray(112)
        cats = bytearray(248)
        struct.pack_into("<I", parts, 32, 0xFFFFFFFF)
        struct.pack_into("<I", cats, 52, 0xFFFFFFFF)
        struct.pack_into("<I", cats, 64, 0xFFFFFFFF)
        st_raw = {"Label": "test_st", "ID": 150, "steerlimit": 20, "steerlimitMin": 20, "steerlimitMax": 20}
        for mode in ("pad", "steer", "dirt"):
            for axis in ("x", "y"):
                for k in range(1, 7):
                    st_raw[f"{mode}graph{axis}{k}"] = k * 10
        res = stock_import.source_controls(
            {"label": "sample", "phys": {"gt6_raw": {"STEER": st_raw}}, "stock_tires": [["x", "y"]]},
            steer_ed, side_ed, parts, cats,
        )
        self.assertEqual(res["source"], "test_st")
        self.assertEqual(res["source_id"], 150)
        new_row = steer_ed.rows[-1]
        vals = struct.unpack_from("<39d", new_row, 32)
        self.assertEqual(vals[-3:], (20.0, 20.0, 20.0))
        self.assertEqual(vals[:6], (10.0, 20.0, 30.0, 40.0, 50.0, 60.0))
        self.assertEqual(new_row[344:], tail)
        self.assertEqual(len(side_ed.rows), 2)
        self.assertEqual(side_ed.rows[-1][24:], side_payload)
        self.assertEqual(struct.unpack_from("<I", cats, 52)[0], struct.unpack_from("<I", side_ed.rows[-1], 0)[0])

        def _row_named(rid, name):
            b = bytearray(32)
            struct.pack_into("<I", b, 0, rid)
            b[8 : 8 + len(name)] = name.encode("ascii")
            return bytes(b)

        tires = _Ed(32, [_row_named(10, "SPORTS_01_HARD"), _row_named(20, "RACING_01_HARD"), _row_named(30, "RACING_03_SOFT")])
        ctrls = _Ed(32, [_row_named(1, "n")])
        clutches = _Ed(32, [_row_named(2, "n")])
        p_ed = _Ed(112, [bytes(112)])
        c_ed = _Ed(248)
        spec_sh = {"phys": {"gt6_raw": {
            "BRAKECONTROLLER": {"Label": "n"}, "CLUTCH": {"Label": "n"},
            "STOCK_TIRES": {"front": "gthd_trial_s1", "rear": "gthd_trial_s1"},
        }}}
        pl_sh, _ = stock_import.stock_lists(spec_sh, p_ed, c_ed, tires, ctrls, clutches)
        self.assertEqual(struct.unpack_from("<II", pl_sh, 56), (10, 1))
        self.assertEqual(spec_sh["stock_tires"], [["gthd_trial_s1", "SPORTS_01_HARD"], ["gthd_trial_s1", "SPORTS_01_HARD"]])

        spec_f1 = {"phys": {"gt6_raw": {
            "BRAKECONTROLLER": {"Label": "n"}, "CLUTCH": {"Label": "n"},
            "STOCK_TIRES": {"front": "gt5p_f1_07", "rear": "gt5p_f1_07"},
        }}}
        pl_f1, _ = stock_import.stock_lists(spec_f1, p_ed, c_ed, tires, ctrls, clutches)
        self.assertEqual(struct.unpack_from("<II", pl_f1, 56), (30, 1))
        self.assertEqual(spec_f1["stock_tires"][0][:3], ["gt5p_f1_07", "RACING_03_SOFT", "special_fallback"])
        self.assertIn("TIRELIST/TIRE_MAX", spec_f1["stock_tires"][0][3])

    def test_gt6_r_controls_and_missing_tire_markers(self) -> None:
        from modkit.targets.gt7 import stock_import

        class _Ed:
            def __init__(self, row_size, rows=None):
                self.row_size = row_size
                self.rows = list(rows or [])

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def max_u32(self, _off=0):
                return max((self.u32(r, 0) for r in self.rows), default=100)

            def get_str(self, buf, off):
                return buf[off : off + 24].split(b"\x00", 1)[0].decode("ascii", "ignore")

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_str(self, buf, off, val):
                buf[off : off + 24] = val.encode("ascii").ljust(24, b"\x00")

        def row(rid, name):
            buf = bytearray(32)
            struct.pack_into("<I", buf, 0, rid)
            buf[8 : 8 + len(name)] = name.encode("ascii")
            return bytes(buf)

        parts, cats = bytearray(112), bytearray(248)
        spec = {"phys": {"gt6_raw": {
            "BRAKECONTROLLER": {"Label": "r"},
            "CLUTCH": {"Label": "r"},
            "ASCC": {"Label": "normal"},
            "TCSC": {"Label": "b"},
            "STOCK_TIRES": {"front": "gthd_trial_s1", "rear": ""},
        }}}
        pl, cat = stock_import.stock_lists(
            spec, _Ed(112, [bytes(112)]), _Ed(248),
            _Ed(32, [row(10, "SPORTS_01_HARD"), row(20, "RACING_01_HARD")]),
            _Ed(32, [row(1, "n"), row(2, "r")]), _Ed(32, [row(3, "n"), row(4, "r")]),
            _Ed(32, [row(328, "normal"), row(333, "mitsubishi_sawc")]),
            _Ed(32, [row(55, "a"), row(58, "b")]),
        )
        self.assertEqual(struct.unpack_from("<I", pl, 28)[0], 2)
        self.assertEqual(struct.unpack_from("<I", pl, 80)[0], 4)
        self.assertEqual(struct.unpack_from("<I", cat, 60)[0], 2)
        self.assertEqual(struct.unpack_from("<I", cat, 56)[0], 0xFFFFFFFF)
        self.assertEqual(struct.unpack_from("<I", cat, 192)[0], 4)
        self.assertEqual(struct.unpack_from("<II", pl, 88), (328, 58))
        self.assertEqual(struct.unpack_from("<II", cat, 216), (328, 58))
        with self.assertRaises(ValueError):
            stock_import.stock_lists(
                {"phys": {"gt6_raw": {"STOCK_TIRES": {"front": "", "rear": ""}}}},
                _Ed(112), _Ed(248), _Ed(32), _Ed(32), _Ed(32),
            )
        self.assertEqual(spec["stock_tires"], [
            ["gthd_trial_s1", "SPORTS_01_HARD"],
            ["gt6_default", "RACING_01_HARD", "missing"],
        ])

    def test_gt6_special_tire_uses_native_fallback(self) -> None:
        from modkit.targets.gt7 import stock_import

        class _Ed:
            def __init__(self, row_size, rows=None):
                self.row_size = row_size
                self.rows = list(rows or [])
                self._strings = {}

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def max_u32(self, _off=0):
                return max((self.u32(r, 0) for r in self.rows), default=100)

            def get_str(self, buf, off):
                if (id(buf), off) in self._strings:
                    return self._strings[(id(buf), off)]
                return buf[off : off + 24].split(b"\x00", 1)[0].decode("ascii", "ignore")

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def set_str(self, buf, off, val):
                self._strings[(id(buf), off)] = val

        def row(rid, name):
            buf = bytearray(32)
            struct.pack_into("<I", buf, 0, rid)
            buf[8 : 8 + len(name)] = name.encode("ascii")
            return bytes(buf)

        template = bytearray(80)
        struct.pack_into("<I", template, 0, 11008)
        template[8 : 8 + 14] = b"RACING_01_HARD"
        struct.pack_into("<I", template, 0x18, 8)
        struct.pack_into("<III", template, 0x28, 70007, 70107, 70207)
        struct.pack_into("<I", template, 0x40, 704)
        tires = _Ed(80, [bytes(template), row(30, "RACING_03_SOFT")])
        spec = {"phys": {"gt6_raw": {
            "BRAKECONTROLLER": {"Label": "n"}, "CLUTCH": {"Label": "n"},
            "STOCK_TIRES": {
                "front": "gt5p_f1_07", "rear": "gt5p_f1_07",
                "front_compounds": [3914, 3925, 3958],
                "rear_compounds": [3914, 3925, 3958],
            },
        }}}
        pl, _ = stock_import.stock_lists(
            spec, _Ed(112, [bytes(112)]), _Ed(248), tires,
            _Ed(32, [row(1, "n")]), _Ed(32, [row(2, "n")]),
        )
        self.assertEqual(len(tires.rows), 2)
        self.assertEqual(struct.unpack_from("<II", pl, 56), (30, 1))
        self.assertEqual(struct.unpack_from("<II", pl, 64), (30, 2))
        self.assertEqual(spec["stock_tires"][0][:3], ["gt5p_f1_07", "RACING_03_SOFT", "special_fallback"])
        self.assertEqual(spec["stock_tires"][1][:3], ["gt5p_f1_07", "RACING_03_SOFT", "special_fallback"])
        self.assertIn("TIRELIST/TIRE_MAX", spec["stock_tires"][0][3])

        bad_spec = {"phys": {"gt6_raw": {
            "BRAKECONTROLLER": {"Label": "n"}, "CLUTCH": {"Label": "n"},
            "ASCC": {"Label": "normal"}, "TCSC": {"Label": "tcsc_370z_08"},
            "STOCK_TIRES": {"front": "unknown_compound", "rear": "unknown_compound"},
        }}}
        pl_bad, _ = stock_import.stock_lists(
            bad_spec, _Ed(112, [bytes(112)]), _Ed(248), _Ed(80, [bytes(template)]),
            _Ed(32, [row(1, "n")]), _Ed(32, [row(2, "n")]),
            ascc=_Ed(32, [row(328, "normal")]),
            tcsc=_Ed(32, [row(55, "a"), row(58, "b"), row(60, "b10")]),
        )
        self.assertEqual(struct.unpack_from("<II", pl_bad, 56), (11008, 1))
        self.assertEqual(bad_spec["stock_tires"][0][:3], ["unknown_compound", "RACING_01_HARD", "special_fallback"])
        self.assertEqual(bad_spec["stock_controls"]["TCSC"]["status"], "unresolved_fallback")
        self.assertEqual(bad_spec["stock_controls"]["ASCC"]["status"], "mapped")
        self.assertEqual(
            struct.unpack_from("<I", pl_bad, 92)[0],
            bad_spec["stock_controls"]["TCSC"]["target"],
        )

    def test_gt6_tuner_category_two_is_preserved(self) -> None:
        from modkit.targets.gt7 import stock_import

        class _Ed:
            def __init__(self, row_size, rows=None):
                self.row_size = row_size
                self.rows = list(rows or [])

            def u32(self, buf, off):
                return struct.unpack_from("<I", buf, off)[0]

            def set_u32(self, buf, off, val):
                struct.pack_into("<I", buf, off, val)

            def get_str(self, buf, off):
                return buf[off : off + 24].split(b"\x00", 1)[0].decode("ascii", "ignore")

            def set_str(self, _buf, _off, _val):
                pass

        phys = {"drivetrain": {"layout": 3}, "gt6_raw": {"GENERIC_CAR": {"Category": 2}}}
        self.assertEqual(stock_import._vehicle_kind(phys), 2)
        with self.assertRaises(ValueError):
            stock_import._vehicle_kind({"gt6_raw": {"GENERIC_CAR": {"Category": 3}}})
        ct = _Ed(48)
        row = stock_import.vehicle_type(ct, phys)
        self.assertEqual(list(row[20:23]), [0, 0, 1])

        native = bytearray(96)
        native[8 : 8 + 5] = b"tuner"
        struct.pack_into("<3I", native, 40, 0, 2, 7)
        for off, val in zip((60, 64, 68, 76, 80, 84, 88, 92), (4, 4, 4, 4, 4, 62183, 100, 100)):
            struct.pack_into("<I", native, off, val)
        out = stock_import.catalog_row(_Ed(96, [bytes(native)]), phys, 54321)
        self.assertEqual(struct.unpack_from("<3I", out, 40), (0, 2, 7))
        self.assertEqual(struct.unpack_from("<I", out, 72)[0], 54321)
        self.assertEqual(struct.unpack_from("<I", out, 76)[0], 4)

    def test_gt6_decal_materials_export_semantics(self) -> None:
        from modkit.frontends.gt6.export_ir import _attach_decal_semantics

        mats = [
            {"shader_ref": {"name": "X2014_Dec_Bull_Col_H__CLR_VARI", "diffuse_texture": 5,
                            "samplers": {"alphaMapSampler": 2, "diffuseMapSampler": 3}}},
            {"shader_ref": {"name": "CARBON_std", "diffuse_texture": 2,
                            "samplers": {"alphaMapSampler": 2, "diffuseMapSampler": 3}}},
            {"shader_ref": {"name": "CC_Line_A__CLR_VARI_0", "diffuse_texture": 7,
                            "samplers": {"diffuseMapSampler": 3}}},
        ]
        _attach_decal_semantics(mats)
        self.assertTrue(mats[0]["shader_ref"]["source_decal"])
        self.assertNotIn("source_decal", mats[1]["shader_ref"])
        self.assertNotIn("source_decal", mats[2]["shader_ref"])

    def test_window_surface_matches_gt6_win_out(self) -> None:
        from modkit.targets.gt7 import mdl4_compiler

        self.assertTrue(mdl4_compiler._window_surface("|GTBE_BODY|FIX|GT_LOD|LOD_H|X2014_X1_SubD_|WIN_H|Win_Out_|Win_Out_Shape"))
        self.assertTrue(mdl4_compiler._window_surface("|GTBE_BODY|FIX|GT_LOD|LOD_L|WIN_L|LOD_Win_Out__AUTO_GEN|LEVEL_0|Win_Out_|Win_Out_Shape"))


if __name__ == "__main__":
    unittest.main()
