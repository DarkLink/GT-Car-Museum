# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read plain VFS tables and the standalone PVFS v1 container.

PVFS has a 32-byte little-endian header (signature, partition width, three
path parameters, volume count and node count), a directory of <32sQ> entries,
packed vertex labels, the occupancy bitmap and dense 24-byte nodes. Only
uncompressed, directly readable sibling .raw volumes are supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from os import fstat
from pathlib import Path
import re
from struct import Struct
from typing import NamedTuple

SECTOR_SIZE = 2048
CLUSTER_SIZE = 65536
CLUSTER_MAGIC = 0x2B26958523AD
RAW = 2
VOLUME_HEADER = Struct("<QIIQII")
SIGNATURE = b"PVFS\x01\r\n\x1a"
HEADER = Struct("<8s6I")
DIRECTORY = Struct("<32sQ")
NODE = Struct("<II4sIIBBBB")
WORD = Struct("<I")
U32 = (1 << 32) - 1


class FormatError(ValueError):
    """Malformed or unsupported plain data."""


def canonical_path(path: str) -> str:
    """Use the same spelling for queries, duplicate checks and writes."""
    name = path.lstrip("/").lower()
    if (not path.isascii() or not name.isprintable() or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"Invalid VFS path {path!r}")
    return name


def fnv1a(name: str) -> int:
    """32-bit FNV-1a for an ASCII name (RFC 9923)."""
    value = 0x811C9DC5
    for byte in name.encode("ascii"):
        value = ((value ^ byte) * 0x01000193) & U32
    return value


def path_residue(name: str, parameter: int, width: int) -> int:
    """Return the path polynomial modulo the partition's parameter."""
    position = parameter
    accumulator = 1_111_111_111
    for char in name.encode("ascii"):
        position = (1_504_569_917 * position + 987_987_987) & U32
        if position == 0:
            raise FormatError("Undefined position modulus for this path")
        digit = (123_456_789_012_345 + 1_350_490_027 * char) % position % width
        accumulator = ((accumulator * 103) % parameter + digit) & U32
    return accumulator % parameter


def path_vertex(name: str, parameter: int, width: int) -> int:
    """Project an ASCII path into one partition of the three-partite graph."""
    return path_residue(name, parameter, width) % width


def table_lengths(width: int) -> tuple[int, int]:
    if not 0 < width <= U32 // 3:
        raise FormatError("Invalid partition width")
    count = 3 * width
    return (count + 3) // 4, ((count + 31) // 32) * WORD.size


@dataclass(frozen=True, slots=True)
class PathIndex:
    """Packed BDZ labels and a separate set of occupied slots."""

    width: int
    parameters: tuple[int, int, int]
    labels: bytes
    occupancy: bytes
    _prefix: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if len(self.parameters) != 3 or any(not 0 < p <= U32 for p in self.parameters):
            raise FormatError("Expected three nonzero 32-bit path parameters")
        label_bytes, bitmap_bytes = table_lengths(self.width)
        # An imported bitmap may have one zero sentinel word. PVFS always
        # stores the shortest whole-word representation.
        bitmap = bytes(self.occupancy)
        if len(bitmap) == bitmap_bytes + WORD.size and bitmap[-WORD.size:] == bytes(WORD.size):
            bitmap = bitmap[:bitmap_bytes]
        if (len(self.labels), len(bitmap)) != (label_bytes, bitmap_bytes):
            raise FormatError("Invalid packed table lengths")
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "labels", bytes(self.labels))
        object.__setattr__(self, "occupancy", bitmap)
        before = [0]
        for (word,) in WORD.iter_unpack(self.occupancy):
            before.append(before[-1] + word.bit_count())
        tail = self.capacity % 32
        if tail and int.from_bytes(self.occupancy[-4:], "little") >> tail:
            raise FormatError("Occupied slot beyond the end of the graph")
        object.__setattr__(self, "_prefix", tuple(before))

    @property
    def capacity(self) -> int:
        return 3 * self.width

    @property
    def count(self) -> int:
        return self._prefix[-1]

    def vertices(self, name: str) -> tuple[int, int, int]:
        a, b, c = self.parameters
        w = self.width
        return (path_vertex(name, a, w),
                w + path_vertex(name, b, w),
                2 * w + path_vertex(name, c, w))

    def slot(self, name: str) -> int:
        vertices = self.vertices(name)
        total = sum((self.labels[v // 4] >> (2 * (v % 4))) & 3 for v in vertices)
        return vertices[total % 3]

    def rank(self, slot: int) -> int | None:
        """A vacant slot has no rank, even if the next node has a matching hash."""
        if not 0 <= slot < self.capacity:
            raise IndexError(slot)
        block, bit = divmod(slot, 32)
        word, = WORD.unpack_from(self.occupancy, block * WORD.size)
        mask = 1 << bit
        if not word & mask:
            return None
        return self._prefix[block] + (word & (mask - 1)).bit_count()


@dataclass(frozen=True, slots=True)
class NodeEntry:
    entry_hash: int
    uncompressed_size: int
    volume_index: int
    sector_index: int
    flags = 0
    extra_flags = 0x80
    use_volume = True
    is_compressed = False
    is_fragmented = False

    def __post_init__(self):
        if not (0 <= self.entry_hash <= U32 and 0 <= self.uncompressed_size < 1 << 40
                and 0 <= self.volume_index < 128 and 0 < self.sector_index < 1 << 25):
            raise FormatError("Invalid node size, hash, volume or sector")

    @property
    def compressed_size(self) -> int:
        return self.uncompressed_size

    @property
    def encoded_data(self) -> int:
        return (self.volume_index << 25) | self.sector_index

    @property
    def offset(self) -> int:
        return self.sector_index * SECTOR_SIZE

    def to_bytes(self) -> bytes:
        high, low = divmod(self.uncompressed_size, 1 << 32)
        return NODE.pack(self.entry_hash, low, bytes(4), low, self.encoded_data,
                         high, high, self.flags, self.extra_flags)

    @classmethod
    def unpack(cls, data: bytes, offset: int = 0) -> NodeEntry:
        if offset < 0 or offset + NODE.size > len(data):
            raise FormatError("Truncated node")
        tag, stored, spare, length, address, hi, top, flags, source = NODE.unpack_from(data, offset)
        if ((stored, hi) != (length, top) or spare != bytes(4)
                or flags != cls.flags or source != cls.extra_flags):
            raise FormatError("Expected a plain, contiguous volume node")
        volume, sector = divmod(address, 1 << 25)
        return cls(tag, length + (top << 32), volume, sector)


def volume_name(name: str) -> str:
    if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,27}\.raw", name)
            or re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", name[:-4].lower())):
        raise FormatError("Expected a simple sibling .raw filename")
    return name


@dataclass(frozen=True, slots=True)
class VolumeEntry:
    file_path: Path
    volume_size: int
    sector_size = SECTOR_SIZE
    cluster_size = CLUSTER_SIZE
    vflags = RAW

    def __post_init__(self):
        object.__setattr__(self, "file_path", Path(self.file_path))
        volume_name(self.file_name)
        if (not CLUSTER_SIZE <= self.volume_size <= (1 << 25) * SECTOR_SIZE
                or self.volume_size % CLUSTER_SIZE):
            raise FormatError("Invalid raw volume length")

    @property
    def file_name(self) -> str:
        return self.file_path.name

    @property
    def present(self) -> bool:
        return self.file_path.is_file() and not self.file_path.is_symlink()

    def read(self, node: NodeEntry) -> bytes:
        if node.offset + node.uncompressed_size > self.volume_size:
            raise FormatError("Node extends beyond the volume")
        if not self.present:
            raise FileNotFoundError(f"Missing or linked volume {self.file_name}")
        with self.file_path.open("rb") as stream:
            if fstat(stream.fileno()).st_size != self.volume_size:
                raise FormatError("Volume length differs from the directory")
            expected = VOLUME_HEADER.pack(CLUSTER_MAGIC, SECTOR_SIZE, CLUSTER_SIZE,
                                          self.volume_size, RAW, 0)
            if stream.read(VOLUME_HEADER.size) != expected:
                raise FormatError("Unsupported volume header")
            stream.seek(node.offset)
            data = stream.read(node.uncompressed_size)
        if len(data) != node.uncompressed_size:
            raise FormatError("Short volume read")
        return data


class Hit(NamedTuple):
    path: str
    index: int
    node: NodeEntry


@dataclass(frozen=True, slots=True)
class GT7Vfs:
    """Construct from explicit plain tables, or call open() for a PVFS file."""

    index: PathIndex
    node_data: bytes
    volumes: tuple[VolumeEntry, ...]

    def __post_init__(self):
        object.__setattr__(self, "node_data", bytes(self.node_data))
        object.__setattr__(self, "volumes", tuple(self.volumes))
        if len(self.node_data) != self.node_count * NODE.size:
            raise FormatError("Node count differs from occupied slot count")
        names = {v.file_name.lower() for v in self.volumes}
        if len(names) != len(self.volumes) or len(names) > 128:
            raise FormatError("Duplicate or excessive volume names")
        for n in range(self.node_count):
            node = self.get_node_by_index(n)
            if node.volume_index >= len(self.volumes):
                raise FormatError("Unknown volume number")
            if node.offset + node.uncompressed_size > self.volumes[node.volume_index].volume_size:
                raise FormatError("Node outside declared volume")

    @property
    def node_count(self) -> int:
        return self.index.count

    def get_node_by_index(self, index: int) -> NodeEntry:
        if not 0 <= index < self.node_count:
            raise IndexError(index)
        return NodeEntry.unpack(self.node_data, index * NODE.size)

    def lookup(self, raw_path: str) -> Hit | None:
        name = canonical_path(raw_path)
        rank = self.index.rank(self.index.slot(name))
        if rank is None:
            return None
        node = self.get_node_by_index(rank)
        if node.entry_hash != fnv1a(name):
            return None
        return Hit(name, rank, node)

    def read_node(self, node: NodeEntry) -> bytes:
        if node.volume_index >= len(self.volumes):
            raise FormatError("Unknown volume number")
        return self.volumes[node.volume_index].read(node)

    def read(self, name: str) -> bytes:
        hit = self.lookup(name)
        if hit is None:
            raise FileNotFoundError(name)
        return self.read_node(hit.node)

    def to_bytes(self) -> bytes:
        header = HEADER.pack(SIGNATURE, self.index.width, *self.index.parameters,
                             len(self.volumes), self.node_count)
        directory = b"".join(DIRECTORY.pack(v.file_name.encode("ascii"), v.volume_size)
                             for v in self.volumes)
        return b"".join((header, directory, self.index.labels,
                         self.index.occupancy, self.node_data))

    @classmethod
    def open(cls, path: str | Path) -> GT7Vfs:
        path = Path(path).absolute()
        with path.open("rb") as stream:
            def take(size):
                data = stream.read(size)
                if len(data) != size:
                    raise FormatError("Truncated PVFS index")
                return data

            magic, width, a, b, c, volumes, count = HEADER.unpack(take(HEADER.size))
            if magic != SIGNATURE:
                raise FormatError("Only PVFS v1 plaintext indexes are supported")
            labels, bitmap = table_lengths(width)
            expected = HEADER.size + DIRECTORY.size * volumes + labels + bitmap + NODE.size * count
            if volumes > 128 or count > width * 3 or expected != fstat(stream.fileno()).st_size:
                raise FormatError("Invalid PVFS table sizes")
            entries = []
            for _ in range(volumes):
                name, size = DIRECTORY.unpack(take(DIRECTORY.size))
                try:
                    leaf = volume_name(name.rstrip(b"\0").decode("ascii"))
                except UnicodeDecodeError as exc:
                    raise FormatError("Non-ASCII volume name") from exc
                entries.append(VolumeEntry(path.parent / leaf, size))
            index = PathIndex(width, (a, b, c), take(labels), take(bitmap))
            return cls(index, take(count * NODE.size), tuple(entries))
