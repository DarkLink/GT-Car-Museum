# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read MDL3 light drivers, parameter indices and component curves."""
import struct

import numpy as np


CHANNELS = ('basicLight', 'basicLight2', 'basicTail', 'position', 'flashlight')


def _table(data, ptr, count, fmt):
    size = struct.calcsize(fmt) * count
    if not ptr or ptr + size > len(data):
        raise ValueError('Invalid MDL3 lamp table')
    return struct.iter_unpack(fmt, memoryview(data)[ptr:ptr + size])


def _name(data, ptr):
    end = data.find(b'\0', ptr, ptr + 256)
    if not ptr or end < ptr:
        raise ValueError('Invalid MDL3 lamp name')
    return data[ptr:end].decode('ascii')


def _directory(data):
    if len(data) < 0xbc or data[:4] != b'MDL3':
        raise ValueError('Missing MDL3 lamp header')
    ptr, = struct.unpack_from('>I', data, 0xb8)
    if not ptr:
        return
    (count, num_curves, records, curves), = _table(data, ptr, 1, '>HHII')
    if not count:
        return
    # The first halfword after the name is a VM variable. Requiring 3
    # here silently rejected both front-light channels.
    for name, variable, size, targets, _ in _table(data, records, count, '>IHHII'):
        channel = _name(data, name)
        if channel not in CHANNELS or not size:
            continue
        for row in _table(data, targets, size, '>8H'):
            if row[7] != 0xffff or max(row[4:7]) >= num_curves:
                raise ValueError('Unsupported MDL3 lamp components')
            yield channel, variable, row, curves


def source_targets(data, name):
    """Parameter slots for one named control, including non-emissive targets."""
    return {row[0] for channel, _, row, _ in _directory(data) if channel.encode() == name}


def _parameter(data, table, count, slot, index):
    if slot >= count or not table:
        raise ValueError('Invalid MDL3 lamp parameter slot')
    (size, _, names), = _table(data, table + 40 * slot + 10, 1, '>HII')
    matches = [_name(data, ptr) for ptr, idx in _table(data, names, size, '>II') if idx == index]
    if len(matches) != 1:
        raise ValueError('Ambiguous MDL3 lamp parameter')
    return matches[0]


def _curve(data, table, index):
    if not table:
        raise ValueError('Missing MDL3 lamp curves')
    (kind, count, ptr), = _table(data, table + 8 * index, 1, '>HHI')
    # GT5 curves use kind=1; GT6 curves use kind=0 with the same (x, y) float32 pairs.
    if kind not in (0, 1) or not count or not ptr or ptr + 8 * count > len(data):
        raise ValueError('Unsupported MDL3 lamp curve')
    points = np.frombuffer(data, '>f4', 2 * count, ptr).reshape(-1, 2)
    if not np.isfinite(points).all() or (np.diff(points[:, 0]) < 0).any():
        raise ValueError('Invalid MDL3 lamp curve')
    return points


def _emission_states(rgb, inputs):
    return [any(np.interp(level, x, y) > 0 for x, y in (p.T for p in rgb)) for level in inputs]


def read_controls(model):
    """Resolve each authored target through P1, including reflection-only controls."""
    data = model.data
    count, = struct.unpack_from('>H', data, model.p_mats_hdr + 2)
    table, = struct.unpack_from('>I', data, model.p_mats_hdr + 12)
    controls = {}
    for channel, variable, row, curves in _directory(data):
        slot, index = row[:2]
        parameter = _parameter(data, table, count, slot, index)
        rgb = [_curve(data, curves, k) for k in row[4:7]]
        target = dict(channel=channel, variable=variable, parameter=parameter,
                      curves=list(row[4:7]))
        if channel in ('basicLight', 'basicLight2') and parameter == 'emissionColor':
            # The supported GT5 VM normalizes the four steady lightMode
            # inputs to thirds. The channel name alone does not distinguish
            # high-only from emitters that are also on with dipped beams.
            target['modes'] = _emission_states(rgb, (0, 1/3, 2/3, 1))
        elif channel == 'basicTail' and parameter == 'emissionColor':
            # GT5 basicTail uses 0 / 0.5 / 1 for off / marker / brake.
            # Require an authored dark plateau through marker and a lit endpoint.
            target['brake_only'] = (_emission_states(rgb, (0, .5, 1)) == [False, False, True]
                                    and all(not y[x <= .5].any() for x, y in (p.T for p in rgb)))
        controls.setdefault(slot, []).append(target)
    return controls
