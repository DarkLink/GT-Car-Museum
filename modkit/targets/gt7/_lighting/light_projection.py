# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Resolve source anchors and verify GT7 spotlight/flare/corona arrays after packaging."""
from __future__ import annotations

import hashlib
import struct

import numpy as np

from modkit.frontends.gt5 import car5_lamps
from modkit.targets.gt7 import car5_cameras, mdl4_lights


def _boxes(info):
    boxes = car5_cameras.read_car5_boxes(info)
    return {role: boxes[key] for role, key in (('head_left', 'L_HEADLIGHT'), ('head_right', 'R_HEADLIGHT'),
                                               ('tail_left', 'L_TAILLIGHT'), ('tail_right', 'R_TAILLIGHT'))
            if key in boxes}


def _rear(groups, boxes):
    """A brake-only centre record cannot replace a pair of known rear lenses."""
    if not groups:
        return [], 'box-no-source'
    stop = car5_lamps.outer_pair(groups['brake'])
    tail = car5_lamps.outer_pair(groups['tail'])
    if stop:
        return tail or stop, 'source-tail' if tail else 'source-brake'
    if tail:
        if groups['brake'] and all(key in boxes and np.all(np.asarray(boxes[key][0]) <= lamp['point'])
                                   and np.all(np.asarray(boxes[key][1]) >= lamp['point'])
                                   for key, lamp in zip(('tail_left', 'tail_right'), tail)):
            return [], 'box-verified-tail-unpaired-stop'
        return tail, 'source-tail'
    return [], 'box-unpaired-source'


def finalize(data, stats, *, hq, root, info=None, boxes=None):
    """The donor's ability to project reverse light alone never authorizes a pair."""
    if info is not None:
        boxes = _boxes(info)
    boxes = dict(boxes or {})
    for key in ('reverse_left', 'reverse_right'):
        boxes.pop(key, None)
    if stats.get('reverse_emitter') or 'reverse' in stats.get('signal_emitters', {}):
        boxes.update(stats['reverse_lamp_boxes'])
    front, fallback, reverse = mdl4_lights._boxes_to_lamp_groups(boxes)
    groups = car5_lamps.read(root) if root is not None else None
    rear, reason = _rear(groups, boxes)
    lamps = dict(front_lamps=front, tail_flares=rear or fallback, reverse_lamps=reverse)
    if groups:
        lamps['brake_flares'] = car5_lamps.outer_pair(groups['brake'])
    data, report = mdl4_lights.patch_mdl4_lights(data, lamps, hq=hq)
    report['rear_basis'] = reason
    report['source_rear_counts'] = {k: len(v) for k, v in (groups or {}).items()}
    report['rear_targets'] = [r['point'] for r in rear or fallback]
    report['brake_targets'] = [r['point'] for r in lamps.get('brake_flares', [])]
    report['projection_sha256'] = signature(data)
    stats['mdl4_lights'] = report
    verify(data, stats, hq=hq)
    return data


def signature(raw):
    p, sp, ns, fl, nf, co, nc = mdl4_lights._parse_p178_tables(raw)
    digest = hashlib.sha256()
    if p:
        for table in mdl4_lights._read_p178_vm_bindings(raw, p, ns, nf):
            digest.update(repr(sorted(table.items())).encode('utf8'))
        for start, count, stride in ((sp, ns, 80), (fl, nf, 96), (co, nc, 76)):
            digest.update(struct.pack('<I', count))
            digest.update(raw[start:start+count*stride])
    return digest.hexdigest()


def verify(data, stats, *, hq):
    report = stats['mdl4_lights']
    if signature(data) != report['projection_sha256']:
        raise ValueError('Changed projected lights or VM bindings')
    p, sp, ns, fl, nf, _, _ = mdl4_lights._parse_p178_tables(data)
    if not p:
        return
    spots, flares = mdl4_lights._read_p178_vm_bindings(data, p, ns, nf)
    active = mdl4_lights.read_active_mdl4_lights(data)
    for key in ('spotlights_active', 'flares_active', 'coronas_active'):
        if len(active[key]) != report[key]:
            raise ValueError('Live light count mismatch ' + key)
    for table, base, stride, name, key in (
            (spots, sp, 80, 'tailSpotlight', 'spotlights_active'),
            (flares, fl, 96, 'tailLight', 'flares_active'),
            (flares, fl, 96, 'brakeLight', 'flares_active')):
        targets = report['rear_targets']
        if name == 'brakeLight':
            targets = report['brake_targets'] or targets
        ids = [row['i'] for row in active[key] if table.get(row['i']) == name]
        if not ids or len(targets) != 2:
            continue
        if name == 'tailSpotlight' and not hq:
            targets = [np.mean(targets, axis=0)]
        actual = sorted(struct.unpack_from('<3f', data, base + stride*i) for i in ids)
        if len(ids) != len(targets) or not np.allclose(actual, targets, atol=1e-5):
            raise ValueError('Misplaced rear projection ' + name)
    if not (stats.get('reverse_emitter') or 'reverse' in stats.get('signal_emitters', {})):
        if any(spots.get(r['i']) == 'reverseSpotlight' for r in active['spotlights_active']) or any(
                flares.get(r['i']) == 'reverseLight' for r in active['flares_active']):
            raise ValueError('Reverse projection without a source surface')
