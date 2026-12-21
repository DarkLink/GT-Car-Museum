# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Standalone tests using synthetic paths, byte records and temporary files."""

import struct
import tempfile
import unittest
from pathlib import Path

from modkit.formats.gt7.vfs import (
    FormatError, GT7Vfs, NodeEntry, PathIndex, VolumeEntry, canonical_path,
    fnv1a, path_vertex,
)
from modkit.formats.gt7 import vfs_writer as writer


def fixture(*slots):
    labels = bytes((13 * j) % 256 for j in range(73))
    bits = sum(1 << s for s in slots)
    return PathIndex(97, (101, 103, 107), labels, bits.to_bytes(40, "little"))


class TableTests(unittest.TestCase):
    def test_fixed_path_vectors(self):
        # Fixed expected values are independent of the graph builder.
        parameters = (3100000001, 2000000033, 1700000021)
        index = PathIndex(51902, parameters, bytes(i % 256 for i in range(38927)), bytes(19468))
        self.assertEqual(len(index.occupancy), 19464)
        vectors = (
            ("fixture/chassis", 0x3305616D, [1344, 9632, 36206], 61534),
            ("fixture/body", 0xFC2E78BF, [30767, 23203, 7805], 111609),
            ("fixture/model", 0x34245804, [22823, 41757, 32519], 136323),
            ("test/a", 0xF34C5A4D, [50764, 28164, 42316], 146120),
            ("beta", 0xAF81E4C7, [38573, 9175, 42241], 38573),
        )
        for name, tag, lanes, slot in vectors:
            with self.subTest(name=name):
                self.assertEqual(fnv1a(name), tag)
                self.assertEqual([path_vertex(name, p, 51902) for p in parameters], lanes)
                self.assertEqual(index.slot(name), slot)

    def test_rank_boundaries(self):
        occupied = [0, 1, 31, 32, 33, 63, 128, 201, 255, 256, 290]
        index = fixture(*occupied)
        self.assertEqual(index.count, len(occupied))
        for slot in range(291):
            self.assertEqual(index.rank(slot), occupied.index(slot) if slot in occupied else None)
        for slot in (-1, 291):
            with self.assertRaises(IndexError):
                index.rank(slot)

    def test_invalid_tables(self):
        for params, labels, bitmap in (
            ((1, 0, 3), bytes(73), bytes(40)),
            ((1, 2, 3), bytes(72), bytes(40)),
            ((1, 2, 3), bytes(73), bytes(39)),
            ((1, 2, 3), bytes(73), bytes(40) + b"\x01\x00\x00\x00"),
            ((1, 2, 3), bytes(73), bytes(39) + b"\x80"),
        ):
            with self.assertRaises(FormatError):
                PathIndex(97, params, labels, bitmap)
        with self.assertRaises(FormatError):
            GT7Vfs(fixture(1), b"", ())

    def test_manual_node_with_high_size_and_last_address(self):
        record = bytes.fromhex("4d5a4cf3 34120000 00000000 34120000 ffffffff 01010080")
        node = NodeEntry.unpack(record)
        self.assertEqual(node, NodeEntry(0xF34C5A4D, 0x100001234, 127, (1 << 25) - 1))
        self.assertEqual(node.to_bytes(), record)
        with self.assertRaises(FormatError):
            NodeEntry.unpack(record[:-1])
        for pos in (4, 8, 20, 22, 23):
            bad = bytearray(record)
            bad[pos] ^= 1
            with self.assertRaises(FormatError):
                NodeEntry.unpack(bad)
        for size, vol, sec in ((1 << 40, 0, 1), (1, 128, 1), (1, 1, 0), (1, 0, 1 << 25)):
            with self.assertRaises(FormatError):
                NodeEntry(0, size, vol, sec)

    def test_occupied_slot_still_requires_exact_tag(self):
        node = NodeEntry(0xF34C5A4D, 6, 0, 1)
        volumes = (VolumeEntry(Path("sample.raw"), 65536),)
        vfs = GT7Vfs(fixture(121), node.to_bytes(), volumes)
        self.assertEqual(vfs.lookup("//TEST/A"), ("test/a", 0, node))
        self.assertEqual(writer.mph_slot_index(vfs, "other/105"), (121, True))
        self.assertIsNone(vfs.lookup("other/105"))
        self.assertIsNone(vfs.lookup("demo/ax"))
        for rank in (-1, 1):
            with self.assertRaises(IndexError):
                vfs.get_node_by_index(rank)
        with self.assertRaises(FileNotFoundError):
            vfs.read("demo/ax")

    def test_user_paths(self):
        self.assertEqual(canonical_path("/A/B"), "a/b")
        for path in ("", "/", "a//b", "..", "./v", "a/../x", "q\\abc", "C:/v", "a\0x", "é"):
            with self.assertRaises(ValueError):
                canonical_path(path)

    def test_deterministic_graph_from_scratch(self):
        paths = [f"synthetic/part_{i % 13}/item_{i}" for i in range(1200)]
        index = writer.build_index(paths)
        self.assertEqual(index, writer.build_index(reversed(paths)))
        self.assertEqual({index.rank(index.slot(p)) for p in paths}, set(range(len(paths))))
        with self.assertRaises(ValueError):
            writer.build_index(["A", "/a"])
        with self.assertRaises(ValueError):
            writer.build_index(["a", "b"], width=1)

    def test_fixed_allocation_vectors(self):
        index = PathIndex(97, (1228934567, 876543213, 2345678911), bytes(73), bytes(40))
        vfs = GT7Vfs(index, b"", ())
        reserved = {23, 30}
        brand, paths, slots = writer.find_vacant_brand_slug(vfs, "foo", True, reserved, 2)
        self.assertEqual(brand, "foo_0000000")
        self.assertEqual(slots, [68, 67, 10, 9, 20, 21, 71, 14, 13, 35])
        self.assertEqual(paths[4], "piece/4k/brand_logo_mono/foo_0000000.img")
        code, paths, slots = writer.find_vacant_car_model_code(
            vfs, "85", 412, ("info", "meter"), reserved, 2)
        self.assertEqual((code, slots), ("85000413", [81, 32]))
        self.assertEqual(paths, ["car/8500/0413/info", "car/8500/0413/meter"])
        self.assertEqual(reserved, {23, 30})
        with self.assertRaises(RuntimeError):
            writer.find_vacant_car_model_code(vfs, "85", 412, ("info",), reserved, 1)
        with self.assertRaises(ValueError):
            writer.find_vacant_car_model_code(vfs, suffixes=("a", "A"))

    def test_numbered_search_matches_first_scalar_hit(self):
        graph = writer.build_index([], width=1543)
        vfs = GT7Vfs(graph, b"", ())
        reserved = {graph.slot("piece/4k/brand_logo_l_b/demo.img")}
        reserved.update(graph.slot(f"piece/4k/brand_logo_l_b/demo_{i:07d}.img")
                        for i in range(151))
        scalar = writer.find_vacant_brand_slug(vfs, "demo", True, reserved, 3000)
        bulk = writer.find_vacant_brand_slug(vfs, "demo", True, reserved, 10000)
        self.assertEqual(scalar, bulk)
        self.assertEqual(scalar[0], "demo_0000151")

    def test_numbered_search_wraps_at_six_digits(self):
        graph = writer.build_index([], width=1543)
        vfs = GT7Vfs(graph, b"", ())
        blocked = set()
        for i in range(1150):
            n = (998951 + i) % 1_000_000
            blocked.add(graph.slot(f"car/89{n // 10000:02d}/{n % 10000:04d}/info"))
        args = vfs, "89", 998951, ("info", "meter"), blocked
        scalar = writer.find_vacant_car_model_code(*args, max_attempts=3000)
        bulk = writer.find_vacant_car_model_code(*args, max_attempts=10000)
        self.assertEqual(scalar, bulk)
        self.assertLess(int(bulk[0][2:]), 1000)

    def test_small_graph_spreads_unassigned_vertices(self):
        graph = writer.build_index(("plain/0", "plain/2"), width=17)
        record = NodeEntry(1, 1, 0, 1).to_bytes()
        vfs = GT7Vfs(graph, record * 2, (VolumeEntry(Path("x.raw"), 65536),))
        _, paths, slots = writer.find_vacant_brand_slug(vfs, "demo", True, max_attempts=100)
        self.assertEqual(len(set(slots)), 10)
        self.assertTrue(all(writer.mph_slot_index(vfs, p) == (s, False)
                            for p, s in zip(paths, slots)))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "sample.pvfs"
        self.volume = self.root / "base.raw"

    def test_empty_and_aligned_round_trip(self):
        expected = {"empty": b"", "exact": b"x" * 2048, "cross": b"y" * 65537}
        vfs = writer.create_archive(self.path, expected)
        self.assertEqual(self.volume.stat().st_size, 2 * 65536)
        with self.volume.open("rb") as f:
            self.assertEqual(struct.unpack("<QIIQII", f.read(32)),
                             (0x2B26958523AD, 2048, 65536, 131072, 2, 0))
        back = GT7Vfs.open(self.path)
        self.assertEqual(back, vfs)
        for path, body in expected.items():
            self.assertEqual(back.read(path), body)
        self.assertEqual(self.path.read_bytes(), back.to_bytes())

    def test_empty_then_add_multiple_volumes(self):
        empty = writer.create_archive(self.path, [])
        self.assertEqual(empty.node_count, 0)
        first = writer.write_delta(empty, self.root / "one.pvfs", "one.raw", inserts={"a": b"old"})
        writer.write_delta(first, self.root / "two.pvfs", "two.raw", updates={"/A": b"new"})
        second = GT7Vfs.open(self.root / "two.pvfs")
        self.assertEqual(first.read("a"), b"old")
        self.assertEqual(second.read("a"), b"new")
        self.assertEqual(second.lookup("a").node.volume_index, 2)
        self.assertIsNone(GT7Vfs.open(self.path).lookup("a"))

    def test_merge_before_between_after_existing_nodes(self):
        original = ("test/a", "a", "example/01")
        base = GT7Vfs(fixture(121, 155, 218), b"".join(
            NodeEntry(fnv1a(p), i + 1, 0, i + 1).to_bytes() for i, p in enumerate(original)
        ), (VolumeEntry(self.volume, 65536),))
        update = {"a": b"new a"}
        inserts = {"example/meter": b"last", "example/info": b"first", "example/body": b"middle"}
        new_path = self.root / "next.pvfs"
        writer.write_delta(base, new_path, "delta.raw", updates=update, inserts=inserts)
        result = GT7Vfs.open(new_path)
        self.assertEqual(result.index.labels, base.index.labels)
        self.assertEqual(result.index.parameters, base.index.parameters)
        self.assertEqual(result.node_count, 6)
        for path in original:
            self.assertEqual(writer.mph_slot_index(base, path), writer.mph_slot_index(result, path))
            if path not in update:
                self.assertEqual(base.lookup(path).node.to_bytes(), result.lookup(path).node.to_bytes())
        for path, body in (inserts | update).items():
            self.assertEqual(result.read(path), body)
        self.assertEqual([result.lookup(p).index for p in original], [1, 3, 4])
        self.assertEqual(base.node_count, 3)

    def test_conflicts_do_not_leave_files(self):
        node = NodeEntry(0xF34C5A4D, 6, 0, 1)
        base = GT7Vfs(fixture(121), node.to_bytes(), (VolumeEntry(self.volume, 65536),))
        for kwargs in (
            {"updates": {"other/105": b"x"}},
            {"inserts": {"other/105": b"x"}},
            {"inserts": {"TEST/A": b"x"}},
            {"updates": {"missing": b"x"}},
            {"inserts": {"test/a": b"x"}, "updates": {"/test/a": b"y"}},
            {"inserts": [("case", b"x"), ("CASE", b"y")]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                writer.write_delta(base, self.path, "delta.raw", **kwargs)
        blank = GT7Vfs(fixture(), b"", ())
        with self.assertRaises(writer.SlotConflict):
            writer.write_delta(blank, self.path, "delta.raw",
                               inserts={"test/a": b"one", "other/105": b"two"})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_exclusive_creation_and_rollback(self):
        self.path.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            writer.create_archive(self.path, {"a": b"value"})
        self.assertEqual(self.path.read_bytes(), b"keep")
        self.assertFalse(self.volume.exists())
        self.volume.write_bytes(b"keep this too")
        with self.assertRaises(FileExistsError):
            writer.create_archive(self.root / "other.pvfs", {"b": b"value"})
        self.assertEqual(self.volume.read_bytes(), b"keep this too")
        self.assertFalse((self.root / "other.pvfs").exists())

    def test_reject_unsupported_or_malformed_files(self):
        data = writer.create_archive(self.path, {"one": b"one"}).to_bytes()
        for damaged in (
            data[:-1], data + b"\0", b"x" * len(data),
            data[:32] + b"../x.raw".ljust(32, b"\0") + data[64:],
            data[:32] + b"x.raw\0xx".ljust(32, b"\0") + data[64:],
            data[:-8] + struct.pack("<I", 1 << 25 | 1) + data[-4:],
            data[:-8] + struct.pack("<I", 32) + data[-4:],
            data[:-1] + b"\0",
        ):
            self.path.write_bytes(damaged)
            with self.assertRaises(FormatError):
                GT7Vfs.open(self.path)

    def test_reject_missing_truncated_or_nonraw_volume(self):
        vfs = writer.create_archive(self.path, {"one": b"one"})
        image = self.volume.read_bytes()
        for damaged in (image[:-1], b"\0" * 8 + image[8:],
                        image[:24] + b"\x01" + image[25:], image[:28] + b"\x01" + image[29:]):
            self.volume.write_bytes(damaged)
            with self.assertRaises(FormatError):
                vfs.read("one")
        self.volume.unlink()
        with self.assertRaises(FileNotFoundError):
            vfs.read("one")

    def test_reject_non_sibling_names_and_wrong_output_type(self):
        for name in ("NUL.raw", "../other.raw", "sub\\file.raw", "X:alt.raw", ".raw", "data.vol"):
            with self.assertRaises(FormatError):
                writer.create_archive(self.path, {}, volume=name)
        with self.assertRaises(ValueError):
            writer.create_archive(self.root / "other.idx", {})
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
