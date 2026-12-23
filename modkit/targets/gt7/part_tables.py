# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)

"""Field-only DMSB round trips without registered IDs or donor rows."""

import struct

from modkit.formats.gt7 import dmsb_writer as writer
from modkit.paths import sha256_file
from . import compile_gt7 as gt
from .vehicle_input import gearbox
from .stock_import import width_map, write_wheel_sizes


def probe(vfs, folder, chassis, gear, curve, sizes):
    gearbox(gear)
    _, entries = writer.parse_gpb4_full(vfs.read_node(vfs.lookup(gt.GPB_VFS_PATH)[2]))
    report = {}
    folder.mkdir()
    for name, size in (("CHASSIS", 464), ("GEAR", 304), ("ENGINE", 648), ("NormalWHEEL", 616)):
        key = name + ".dmsb"
        raw, = [b for path, b in entries if path.split("/")[-1] == key]
        ed = writer.DmsbEditor(raw, key)
        if ed.row_size != size or not ed.rows or ed.no_strings:
            raise ValueError(f"Unknown table layout {name}")
        row = bytearray(size)
        if name == "CHASSIS":
            gt.write_chassis_dimensions(ed, row, chassis)
            expected = [(0x20, "4d", [chassis[k] for k in ("length_mm", "height_mm", "wheelbase_mm", "mass_kg")]),
                        (0x50, "3d", [chassis[k] for k in ("length_mm", "height_mm", "mass_kg")]),
                        (0xE0, "2d", [chassis["tread_front_mm"], chassis["tread_rear_mm"]]),
                        (0x110, "2d", [chassis["width_mm"]] * 2)]
            reference = dict(min_front_track=min(ed.f64(r, 0xE0) for r in ed.rows))
        elif name == "NormalWHEEL":
            write_wheel_sizes(row, sizes)
            widths = width_map(ed)
            expected = [(0x1C + 12 * i, "3f", list(axle[:3])) for i, axle in enumerate(sizes)]
            reference = dict(rim_width_candidates=[widths.get(w) for _, _, w, _ in sizes],
                             outside_diameter_range=[not 400 <= d <= 1000 for _, _, _, d in sizes])
        elif name == "GEAR":
            count, ratios = gear["gear_count"], gear["ratios"]
            final = [gear[k] for k in ("reverse_ratio", "final_drive_min", "final_drive_max", "final_drive")]
            gt.write_gear_ratios(ed, row, count, ratios, *final)
            expected = [(0x20, "I", [count]), (0x28, "11d", ratios + [0] * (11 - count)), (0x80, "4d", final)]
            reference = dict(same_count=sum(ed.u32(r, 32) == count for r in ed.rows))
        else:
            gt.write_torque_samples(ed, row, curve)
            expected = [(0xA8, "d", [len(curve)])]
            for offset, field in ((0xB0, "torque_kgfm"), (0x170, "rpm")):
                expected.append((offset, "24d", [p[field] for p in curve] + [0] * (24 - len(curve))))
            reference = dict(min_redline=min(ed.f64(r, 128) for r in ed.rows))
        # No labels, IDs, sound, car links or defaults. Only the numeric spans above are meaningful.
        ed.rows = [row]
        ed.str_pool = bytearray(1)
        target = folder / (name + ".probe")
        target.write_bytes(ed.serialize())
        result, = writer.DmsbEditor(target.read_bytes(), key).rows
        if result != row or any(list(struct.unpack_from("<" + fmt, result, off)) != values
                                for off, fmt, values in expected):
            raise ValueError(f"Field readback mismatch {name}")
        report[name] = dict(sha256=sha256_file(target), reference=reference,
                            fields=[dict(offset=o, format=f, values=v) for o, f, v in expected])
    return report
