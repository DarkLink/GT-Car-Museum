# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Static GT4 render command inventory. Keep conditional edges, never run the VM."""

from __future__ import annotations

from collections import defaultdict
import struct

from .car4 import block, fields

# Operands for the vehicle command forms we can traverse. Unseen forms stop
# the model walk rather than shifting the cursor onto arbitrary operand bytes.
_OPERANDS = {
    "": (11, 12, 13, 23, 24, 26, 27, 29, 30, 34, 35, 37, 38, 45, 46, 67, 78, 79, 86, 87, 88),
    "B": (4, 8, 14, 25, 31, 41, 42, 43, 47, 80, 89),
    "H": (5, 9, 44, 68, 69, 70, 72, 73, 74, 75, 76, 81, 90),
    # US retail opcode 84 spans eight operand bytes. Shorter reads
    # terminate inside the operand and strand forward branch targets.
    "4H": (84,),
    "BB": (28, 32), "I": (33, 36), "f": (20, 21, 22, 39, 52), "HH": (53,),
    "3f": (17, 18), "4f": (19, 82, 83), "16f": (15, 16),
}
_FORMATS = {op: fmt for fmt, ops in _OPERANDS.items() for op in ops}


def instructions(data, start, limit):
    pos = start
    while pos < limit:
        op = data[pos]
        if op == 0:
            yield pos, op, (), []
            return
        if op in (6, 7, 77):
            # The relative offsets are based at each offset word itself.
            fmt = "4fB" if op == 7 else "HB"
            args = fields(data, pos + 1, fmt)
            base = pos + 1 + struct.calcsize("<" + fmt)
            offsets = fields(data, base, f"{args[-1]}H")
            end = base + 2 * len(offsets)
            edges = [base + 2 * i + displacement for i, displacement in enumerate(offsets)]
            if op != 7:
                edges.append(end)  # out-of-range callback / VM branch
        elif op in _FORMATS:
            fmt = _FORMATS[op]
            args = fields(data, pos + 1, fmt)
            end = pos + 1 + struct.calcsize("<" + fmt)
            edges = [pos + 1 + args[0] if op in (8, 9) else end]
        else:
            raise ValueError(f"Unrecognized render opcode {op} at {pos}")
        if not edges or any(dest < end or dest >= limit for dest in edges):
            raise ValueError(f"Out-of-range render branch at {pos}")
        yield pos, op, args, edges
        pos = end
    raise ValueError("Unterminated GT4 command stream")


def trace_model(data, start, limit, model, shape_count):
    """Propagate all possible LOD and texture table selections to each call."""
    block(data, start, limit - start)
    states = defaultdict(set)
    states[start].add((-1, "unresolved", -1))
    program, calls = [], []
    for pos, op, args, edges in instructions(data, start, limit):
        incoming = states.pop(pos, set())
        program.append(dict(offset=pos, opcode=op, operands=args, successors=edges))
        for lod, source, slot in sorted(incoming):
            if op in (43, 44, 80, 81):
                source = "local" if op in (43, 44) else "external"
                slot = args[0]
            if op in (4, 5, 53):
                if args[0] >= shape_count:
                    raise ValueError(f"Invalid shape call at {pos}")
                view = f"model{model}" + (f".lod{lod}" if lod >= 0 else "")
                calls.append((args[0], dict(model=model, lod=lod if lod >= 0 else None, view=view,
                                            instruction=pos, texture_source=source, slot=slot)))
            for branch, target in enumerate(edges):
                states[target].add((branch if op == 7 else lod, source, slot))
                if len(states[target]) > 256:
                    raise ValueError("Excessive GT4 command state fanout")
    if states:
        raise ValueError("Render branch does not point to an instruction")
    return program, calls


def draw_table(data, meta):
    draws = defaultdict(list)
    issues = []
    starts = {model["commands"] for model in meta["models"] if model["commands"]}
    starts.update(shape["offset"] for shape in meta["shapes"])
    starts.add(len(data))
    for i, model in enumerate(meta["models"]):
        start = model["commands"]
        if start:
            try:
                program, calls = trace_model(data, start, min(p for p in starts if p > start),
                                             i, len(meta["shapes"]))
                model["program"] = program
                for shape, draw in calls:
                    draws[shape].append(draw)
            except ValueError as exc:
                issues.append(f"Model {i}: {exc}")
    return dict(draws), issues
