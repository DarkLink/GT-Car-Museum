# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Create independent, plaintext PVFS archives. All output files must be new.

    base = create_archive("demo.pvfs", {"sample/one": b"first"})
    revised = write_delta(base, "edit.pvfs", "edit.raw",
                          updates={"sample/one": b"revised"})
    assert revised.read("sample/one") == b"revised"
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from random import Random
import re

from modkit.formats.gt7.vfs import (
    CLUSTER_MAGIC, CLUSTER_SIZE, NODE, RAW, SECTOR_SIZE, VOLUME_HEADER,
    GT7Vfs, NodeEntry, PathIndex, VolumeEntry, canonical_path, fnv1a,
    path_residue, table_lengths, volume_name,
)

Payloads = Mapping[str, bytes] | Iterable[tuple[str, bytes]]


class SlotConflict(ValueError):
    """An insertion would reuse a slot, or an update did not match its node."""


def mph_slot_index(vfs: GT7Vfs, path: str) -> tuple[int, bool]:
    slot = vfs.index.slot(canonical_path(path))
    return slot, vfs.index.rank(slot) is not None


def _assign(graph: PathIndex, names: Sequence[str]) -> PathIndex | None:
    """Peel degree-one vertices and assign labels in reverse order (BDZ)."""
    # XOR of incident edge numbers identifies the last edge at degree one.
    degree = [0] * graph.capacity
    incident = [0] * graph.capacity
    edges = [graph.vertices(name) for name in names]
    for number, edge in enumerate(edges):
        for vertex in edge:
            incident[vertex] ^= number
            degree[vertex] += 1

    leaves = deque(i for i, count in enumerate(degree) if count == 1)
    peeled = []
    while leaves:
        leaf = leaves.popleft()
        if not degree[leaf]:
            continue
        number = incident[leaf]
        edge = edges[number]
        peeled.append((leaf, edge))
        for vertex in edge:
            incident[vertex] ^= number
            degree[vertex] -= 1
            if degree[vertex] == 1:
                leaves.append(vertex)
    if len(peeled) != len(edges):
        return None

    # Keep the free vertices distributed across all three partitions so
    # later insertions can use them even when the source set was tiny.
    labels = bytearray(graph.labels)
    occupancy = bytearray(len(graph.occupancy))
    for leaf, edge in reversed(peeled):
        total = sum((labels[v // 4] >> (2 * (v % 4))) & 3 for v in edge)
        byte, shift = leaf // 4, 2 * (leaf % 4)
        previous = (labels[byte] >> shift) & 3
        label = (previous + edge.index(leaf) - total) % 3
        labels[byte] ^= (previous ^ label) << shift
        occupancy[leaf // 8] |= 1 << (leaf % 8)
    return PathIndex(graph.width, graph.parameters, bytes(labels), bytes(occupancy))


def build_index(paths: Iterable[str], *, width: int | None = None) -> PathIndex:
    """Build a fresh deterministic graph. Incremental edits never call this."""
    names = sorted(canonical_path(path) for path in paths)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate canonical paths")
    if width is None:
        width = max(97, (46 * len(names) + 99) // 100)
    labels, bitmap = table_lengths(width)
    if len(names) > 3 * width - 2:
        raise ValueError("Partition width too small for a peelable graph")
    rng = Random(20261221)
    for _ in range(64):
        parameters = tuple(rng.randrange(1 << 30, 1 << 31) for _ in range(3))
        result = _assign(PathIndex(width, parameters, rng.randbytes(labels), bytes(bitmap)), names)
        if result is not None:
            return result
    raise ValueError("Could not construct a peelable graph. Increase the partition width.")


def _payloads(items: Payloads) -> dict[str, bytes]:
    result = {}
    pairs = items.items() if isinstance(items, Mapping) else items
    for raw, body in pairs:
        name = canonical_path(raw)
        if name in result:
            raise ValueError(f"Duplicate path {name}")
        if not isinstance(body, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes for {name}")
        result[name] = bytes(body)
    return result


def build_delta_vol(payloads: Payloads, volume_index: int = 0) -> tuple[bytes, dict[str, NodeEntry]]:
    """Return a raw volume image and the nodes that describe it."""
    if not 0 <= volume_index < 128:
        raise ValueError("Volume number must fit in seven bits")
    image = bytearray(SECTOR_SIZE)
    nodes = {}
    for name, body in sorted(_payloads(payloads).items()):
        nodes[name] = NodeEntry(fnv1a(name), len(body), volume_index, len(image) // SECTOR_SIZE)
        image.extend(body)
        image.extend(bytes(-len(image) % SECTOR_SIZE))
    image.extend(bytes(-len(image) % CLUSTER_SIZE))
    VOLUME_HEADER.pack_into(image, 0, CLUSTER_MAGIC, SECTOR_SIZE, CLUSTER_SIZE, len(image), RAW, 0)
    return bytes(image), nodes


def patch_index(base: GT7Vfs, *, updates: Mapping[str, NodeEntry],
                inserts: Mapping[str, NodeEntry], extra_volumes: Sequence[VolumeEntry] = ()) -> GT7Vfs:
    """Merge by physical slot. Unchanged records are copied byte for byte."""
    edits = {}
    occupied = bytearray(base.index.occupancy)
    for additions, entries in ((False, updates), (True, inserts)):
        for raw, node in entries.items():
            path = canonical_path(raw)
            slot, busy = mph_slot_index(base, path)
            if slot in edits or (additions and busy):
                raise SlotConflict(f"Slot {slot} already occupied for {path}")
            if not additions and base.lookup(path) is None:
                raise SlotConflict(f"No matching node to update for {path}")
            if node.entry_hash != fnv1a(path):
                raise ValueError(f"Mismatched path hash for {path}")
            occupied[slot // 8] |= 1 << (slot % 8)
            edits[slot] = node

    old = base.index
    index = PathIndex(old.width, old.parameters, old.labels, bytes(occupied))
    output = bytearray()
    source = memoryview(base.node_data)
    cursor = 0
    for slot, node in sorted(edits.items()):
        # The new rank includes all earlier insertions. Copy just the gap
        # between this edit and the previous one from the original table.
        gap = index.rank(slot) * NODE.size - len(output)
        output.extend(source[cursor:cursor + gap])
        cursor += gap
        if old.rank(slot) is not None:
            cursor += NODE.size
        output.extend(node.to_bytes())
    output.extend(source[cursor:])
    return GT7Vfs(index, bytes(output), base.volumes + tuple(extra_volumes))


def _save(path: Path, result: GT7Vfs, image: bytes) -> GT7Vfs:
    if path.suffix != ".pvfs":
        raise ValueError("Output must have the .pvfs extension")
    if any(v.file_path.parent != path.parent for v in result.volumes):
        raise ValueError("Index and volumes must be siblings")
    with ExitStack() as rollback:
        for target, contents in ((result.volumes[-1].file_path, image), (path, result.to_bytes())):
            with target.open("xb") as stream:
                rollback.callback(target.unlink, missing_ok=True)
                stream.write(contents)
        rollback.pop_all()
    return result


def create_archive(path: str | Path, payloads: Payloads, *, volume: str = "base.raw",
                   width: int | None = None) -> GT7Vfs:
    """Write a new index and a new sibling raw volume."""
    path = Path(path).absolute()
    target = path.parent / volume_name(volume)
    image, nodes = build_delta_vol(payloads)
    graph = build_index(nodes, width=width)
    records = b"".join(nodes[name].to_bytes() for name in sorted(nodes, key=graph.slot))
    result = GT7Vfs(graph, records, (VolumeEntry(target, len(image)),))
    return _save(path, result, image)


def write_delta(base: GT7Vfs, path: str | Path, volume: str, *,
                updates: Payloads = (), inserts: Payloads = ()) -> GT7Vfs:
    """Produce a new index referencing the original volumes plus one new one."""
    path = Path(path).absolute()
    target = path.parent / volume_name(volume)
    changed = _payloads(updates)
    added = _payloads(inserts)
    if changed.keys() & added.keys() or not (changed or added):
        raise ValueError("Expected nonempty edits with disjoint update and insert paths")
    image, nodes = build_delta_vol(changed | added, len(base.volumes))
    result = patch_index(base, updates={p: nodes[p] for p in changed},
                         inserts={p: nodes[p] for p in added},
                         extra_volumes=(VolumeEntry(target, len(image)),))
    return _save(path, result, image)


CAR_VFS_SUFFIXES_CORE = (
    "hq/body", "hq/wheel", "race/body", "race/wheel", "info", "meter",
    "thumbnail/73_00.img", "thumbnail/used_00.jpg",
)
CAR_VFS_SUFFIXES_WITH_HQ_SEPDAT = ("hq/body", "hq/body.sepdat", *CAR_VFS_SUFFIXES_CORE[1:])


def _numbered_slot(index: PathIndex, render: Callable[[int], str], digits: int,
                   labels: bytes) -> Callable[[int], int]:
    """Compile a fixed-width decimal search into two small tables per lane.

    Without 32-bit overflow each position contributes independently modulo p.
    Measure each digit against the all-zero spelling, using the same evaluator
    as a single lookup. Split at the thousands digit to bound table sizes.
    """
    width = index.width

    def parts(p):
        zero = path_residue(render(0), p, width)

        def group(places, initial):
            values = [initial]
            for exponent in places:
                delta = [path_residue(render(d * 10 ** exponent), p, width) - zero
                         for d in range(10)]
                values = [(v + x) % p for v in values for x in delta]
            return values

        return group(range(digits - 1, 2, -1), zero), group((2, 1, 0), 0)

    a, b, c = index.parameters
    ah, al = parts(a)
    bh, bl = parts(b)
    ch, cl = parts(c)

    def resolve(number):
        high, low = divmod(number, 1000)
        x = (ah[high] + al[low]) % a % width
        y = (bh[high] + bl[low]) % b % width + width
        z = (ch[high] + cl[low]) % c % width + 2 * width
        return (x, y, z)[(labels[x] + labels[y] + labels[z]) % 3]

    return resolve


def _vacant(vfs: GT7Vfs, templates: Sequence[str], reserved_slots: Iterable[int] | None,
            render: Callable[[int], str], digits: int, start: int, attempts: int,
            first: str | None = None) -> tuple[str, list[str], list[int]]:
    if not templates or len(set(templates)) != len(templates):
        raise ValueError("Expected distinct nonempty path templates")
    index = vfs.index
    blocked = bytearray(index.occupancy)
    for slot in reserved_slots or ():
        if 0 <= slot < index.capacity:
            blocked[slot // 8] |= 1 << (slot % 8)
    if len(templates) > index.capacity - sum(byte.bit_count() for byte in blocked):
        raise RuntimeError("Too few vacant slots")

    fast = []
    period = 10 ** digits
    for step in range(-1 if first is not None else 0, attempts):
        # Small searches and parameters that could wrap use the scalar path.
        if step == 64 and attempts > 4096 and max(index.parameters) + index.width <= 1 << 32:
            labels = bytes((index.labels[v // 4] >> (2 * (v % 4))) & 3
                           for v in range(index.capacity))
            for template in templates:
                def render_path(n, pattern=template):
                    return pattern.replace("{}", render(n), 1)

                fast.append(_numbered_slot(index, render_path, digits, labels))
        number = (start + step) % period
        slots = []
        for i, template in enumerate(templates):
            if fast:
                slot = fast[i](number)
            else:
                candidate = first if step < 0 else render(number)
                slot = index.slot(template.replace("{}", candidate, 1))
            if blocked[slot // 8] & (1 << (slot % 8)) or slot in slots:
                break
            slots.append(slot)
        else:
            candidate = first if step < 0 else render(number)
            paths = [t.replace("{}", candidate, 1) for t in templates]
            if fast and slots != [index.slot(p) for p in paths]:
                raise RuntimeError("Inconsistent numbered path projection")
            return candidate, paths, slots
    raise RuntimeError("No disjoint set of vacant slots within the search budget")


def find_vacant_brand_slug(vfs: GT7Vfs, prefix: str = "dome", include_2k: bool = False,
                           reserved_slots: Iterable[int] | None = None,
                           max_attempts: int = 10_000_000) -> tuple[str, list[str], list[int]]:
    if not re.fullmatch("[a-z0-9_-]+", prefix) or not 0 <= max_attempts <= 10_000_000:
        raise ValueError("Invalid brand prefix or attempt count")
    sizes = ("4k", "2k") if include_2k else ("4k",)
    styles = ("l_b", "l_w", "m_b", "m_w", "mono")
    templates = [f"piece/{size}/brand_logo_{style}/" + "{}.img"
                 for size in sizes for style in styles]

    return _vacant(vfs, templates, reserved_slots, lambda n: f"{prefix}_{n:07d}",
                   7, 0, max_attempts, first=prefix)


def find_vacant_car_model_code(vfs: GT7Vfs, gen_prefix: str = "95", start_hint: int = 0,
                               suffixes: Sequence[str] = CAR_VFS_SUFFIXES_CORE,
                               reserved_slots: Iterable[int] | None = None,
                               max_attempts: int = 1_000_000) -> tuple[str, list[str], list[int]]:
    if (not re.fullmatch("[0-9]{2}", gen_prefix) or start_hint < 0
            or not 0 <= max_attempts <= 1_000_000):
        raise ValueError("Invalid model prefix, starting number or attempt count")
    templates = ["car/{}/" + canonical_path(s) for s in suffixes]

    def directory_name(n):
        code = f"{gen_prefix}{n:06d}"
        return f"{code[:4]}/{code[4:]}"

    directory, paths, slots = _vacant(vfs, templates, reserved_slots, directory_name,
                                     6, start_hint, max_attempts)
    return directory.replace("/", ""), paths, slots
