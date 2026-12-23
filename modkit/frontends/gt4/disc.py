# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Copy only the two GT4 volume files from a dual-layer PS2 ISO9660 image."""

from __future__ import annotations

import argparse
from pathlib import Path

from modkit.config import get_config

from .car4 import fields, word

SECTOR = 2048


def volume_extents(stream):
    stream.seek(0, 2)
    size = stream.tell()
    base = 0
    volumes = {}
    for name in ("GT4.VOL", "GT4L1.VOL"):
        stream.seek((base + 16) * SECTOR)
        pvd = stream.read(SECTOR)
        if len(pvd) != SECTOR or pvd[:7] != b"\x01CD001\x01" or fields(pvd, 128, "H")[0] != SECTOR:
            raise ValueError(f"Expected a GT4 ISO9660 descriptor for {name}")
        blocks = word(pvd, 80)
        sector, length = word(pvd, 158), word(pvd, 166)
        if (blocks <= 16 or (base + blocks - 16) * SECTOR > size or not 0 < length <= 1024 * 1024
                or sector * SECTOR + length > blocks * SECTOR):
            raise ValueError("Invalid GT4 root directory extent")
        stream.seek((base + sector) * SECTOR)
        directory = stream.read(length)
        pos = 0
        while pos < len(directory):
            n = directory[pos]
            if not n:
                pos = (pos // SECTOR + 1) * SECTOR
                continue
            record = directory[pos:pos + n]
            if len(record) != n or n < 34 or 33 + record[32] > n:
                raise ValueError("Invalid GT4 ISO directory entry")
            entry = record[33:33 + record[32]].split(b";")[0]
            if entry == name.encode("ascii"):
                start, count = word(record, 2), word(record, 10)
                offset = (base + start) * SECTOR
                if (name in volumes or record[25] & 0x82 or count == 0 or offset + count > size
                        or start * SECTOR + count > blocks * SECTOR):
                    raise ValueError(f"Invalid or duplicate extent for {name}")
                volumes[name] = (offset, count)
            pos += n
        if name not in volumes:
            raise ValueError(f"Missing {name}")
        # Layer 1's descriptor starts at the layer 0 volume-space boundary.
        base += blocks - 16
    return volumes


def extract_volumes(iso: Path, output: Path):
    with iso.open("rb") as source:
        extents = volume_extents(source)
        output.mkdir(parents=True, exist_ok=False)
        for name, (offset, remaining) in extents.items():
            source.seek(offset)
            with (output / name).open("xb") as target:
                while remaining:
                    chunk = source.read(min(remaining, 8 * 1024 * 1024))
                    if not chunk:
                        raise ValueError("Short GT4 ISO read")
                    target.write(chunk)
                    remaining -= len(chunk)
    return extents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for copied volumes")
    args = parser.parse_args()
    output = get_config().ensure_output_path(args.out.resolve(), label="GT4 volume copies")
    try:
        for name, (offset, size) in extract_volumes(args.iso, output).items():
            print(f"{name} offset={offset} bytes={size}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
