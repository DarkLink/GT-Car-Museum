# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Opt-in estimates for GT7-only fields. Never represents an in-game measurement."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import struct

import numpy as np


TIRES = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13)
# A single front wheel is always simulated as two front corners on a 20 mm
# track.  Stiffening that axle toward the native kart preset reduces load
# transfer chatter and rollover without changing the visible wheel position.
GT4_SINGLE_FRONT_SPRING_KGF_PER_MM = 3.5
# Positive measurements use log space. The last three columns are signed.
POSITIVE = (0, 1, 2, 3, 4, 9, 11, 13, 14, 15, 16, 17)


def _is_imported_label(label: str) -> bool:
    """True for target labels belonging to an imported source generation."""
    return '__gt5' in label or '__gt6' in label or '__gt4' in label


def _base(table):
    return {table.get_str(r, 16): r for r in table.rows if table.get_str(r, 8).endswith('_a')}


def _d(row, off):
    return struct.unpack_from('<d', row, off)[0]


def _u(row, off):
    return struct.unpack_from('<I', row, off)[0]


def _features(ch, en, dt, br, su):
    mass, power, torque = _d(ch, 56), _d(en, 96), _d(en, 112)
    points = int(_d(en, 0xA8))
    if not torque and 1 <= points <= 32:
        torque = max(struct.unpack_from(f'<{points}d', en, 0xB0))
    width, height, wheelbase = _d(ch, 0x110), _d(ch, 40), _d(ch, 48)
    area = width * height * 1e-6
    drag = area * _d(ch, 0xA8)
    if min(mass, power, torque, wheelbase, drag) <= 0:
        return None
    layout = _u(dt, 32)
    return [math.log(x) for x in (power / mass, torque / mass, power / drag,
                                  mass, power, drag, wheelbase)] + [
        _d(ch, 64) / 100, width / wheelbase, height / width,
        *[math.log1p(_d(ch, off) * area * 1000 / mass) for off in (0xC0, 0xD8)],
        (_d(br, 48) + _d(br, 56)) / mass,
        *[_d(su, off) for off in (0xB8, 0xD8)],
        *[math.log1p(_d(su, off) * 1000 / mass) for off in (0x130, 0x150)],
        *[float(layout == i) for i in range(1, 5)],
        float(_u(su, 24) == 9004),
    ]


def _fit(x, y, query):
    """Multi-output ridge regression with linear and smooth nonlinear terms."""
    scale = np.maximum(x.std(axis=0), 0.001)
    a = np.clip((x - x.mean(axis=0)) / scale, -4, 4)
    b = np.clip((query - x.mean(axis=0)) / scale, -4, 4)

    def kernel(p):
        dot = p @ a.T
        dist = (p*p).sum(axis=1)[:, None] + (a*a).sum(axis=1) - 2 * dot
        return dot / a.shape[1] + np.exp(-np.maximum(dist, 0) / (2 * a.shape[1]))

    mean = y.mean(axis=0)
    weights = np.linalg.solve(kernel(a) + 0.035 * np.eye(len(a)), y - mean)
    pred = mean + kernel(b) @ weights
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite GT7 estimate')
    return np.clip(pred, y.min(axis=0), y.max(axis=0))


def _predict(x, measurements, query):
    y = measurements.copy()
    y[:, :, POSITIVE] = np.log(y[:, :, POSITIVE])
    out = _fit(x, y.reshape(len(y), -1), query).reshape(-1, len(TIRES), 21)
    out[:, :, POSITIVE] = np.exp(out[:, :, POSITIVE])
    # Reserved cells and the constant speed reference are not responses.
    out[:, :, 5:9] = 0
    out[:, :, 12] = 0
    out[:, :, 10] = measurements[0, 0, 10]
    return out


def _validate(x, y):
    # Group duplicate feature vectors and all tire variants of a car together.
    folds = np.array([hashlib.sha256(r.astype('<f8').tobytes()).digest()[0] % 5 for r in x])
    pred = np.empty_like(y)
    for fold in range(5):
        mask = folds == fold
        pred[mask] = _predict(x[~mask], y[~mask], x[mask])
    errors = np.abs(pred - y)
    pp = errors[:, :, 0] * 1000
    return {'cars': len(x), 'folds': 5, 'pp_x1000_median_error': round(float(np.median(pp)), 2),
            'pp_x1000_p90_error': round(float(np.percentile(pp, 90)), 2),
            'mae_by_offset': {hex(32 + i * 8): round(float(errors[:, :, i].mean()), 5)
                              for i in range(21)}}


def _calibrate(label, phys, rows, stock, features):
    """Estimate size-dependent controls within the matching GT7 suspension class."""
    ch, _, dt, _, su = rows[label]
    adj = _u(su, 24) == 9004
    group = [k for k in stock if _u(rows[k][4], 24) == _u(su, 24)
             and all(_d(rows[k][4], j) == (10 if adj else 1) for j in (0x2D8, 0x2F8))]
    if len(group) < 60:
        raise ValueError('Not enough comparable suspensions')
    src = phys['suspension']
    offsets = (0xF0, 0xF8, 0x188, 0x190, 0x2C8, 0x2D0, 0x2E0, 0x2E8, 0x300, 0x308)
    def targets(k):
        c, _, _, _, s = rows[k]
        return [_d(c, 0x68)] + [_d(s, off) for off in offsets]

    def estimate(keys, fn):
        x = np.array([features[k] for k in keys])
        y = np.array([fn(k) for k in keys])
        return _fit(x, y, np.array([features[label]]))[0]

    values = estimate(group, targets)
    struct.pack_into('<d', ch, 0x68, round(values[0] / 5) * 5)
    for off, value in zip(offsets, values[1:]):
        if 'gt4_fixed_bumpstops' in phys and off in (0xF0, 0xF8):
            # The stock builder has already written the paired GT4 positions.
            continue
        step = 2.5 if off in (0x2C8, 0x2D0) else 1
        struct.pack_into('<d', su, off, round(value / step) * step)
    # MR only. Retain the explicit GT5 inertia and non-driven front axle.
    mr = [k for k in stock if _u(rows[k][2], 32) == 3]
    for off, value in zip((0x58, 0x60, 0x68, 0x78), estimate(
            mr, lambda k: [_d(rows[k][2], j) for j in (0x58, 0x60, 0x68, 0x78)])):
        struct.pack_into('<d', dt, off, round(float(value), 3))

    result = {'class_samples': len(group), 'mr_samples': len(mr)}
    single_front = phys['chassis'].get('topology') == 'single_front'
    for i, axle in enumerate(('front', 'rear')):
        # Quarter-car approximation. Use the estimated unsprung mass per wheel.
        share = phys['chassis']['front_weight_pct'] / 100
        corner_mass = _d(ch, 56) * (share if not i else 1 - share) / 2
        unsprung_off = 0x2C8 + 8 * i
        unsprung = _d(su, unsprung_off)
        # The regression was fitted on road cars down to roughly 700 kg. For
        # lightweight veteran cars such as the 265-290 kg GT4 carriages its
        # extrapolated unsprung mass can exceed the whole axle corner, leaving
        # a non-physical negative sprung mass. Keep the estimated value when
        # it is physical; otherwise cap it at 35% of the corner mass.
        # A single visible front wheel still has two simulated corners.
        cap_ratio = 0.35
        if unsprung > corner_mass * cap_ratio:
            clamped = round(corner_mass * cap_ratio, 3)
            result.setdefault('unsprung_mass_clamps', []).append({
                'axle': axle, 'estimated_kg': round(unsprung, 3),
                'written_kg': clamped, 'corner_mass_kg': round(corner_mass, 3),
                'cap_ratio': cap_ratio})
            unsprung = clamped
            struct.pack_into('<d', su, unsprung_off, unsprung)
        mass = corner_mass - unsprung
        if mass <= 0:
            raise ValueError(f'Invalid sprung mass for {label}')
        ratio = src[f'{axle}_motion_ratio']
        def frequency(rate):
            hz = ratio * math.sqrt(rate * 9806.65 / mass) / (2 * math.pi)
            return round(round(hz * 20) / 20, 2)
        spring_rates = [float(r) for r in src[f'{axle}_spring_kgf_per_mm']]
        if single_front and i == 0:
            # Explicit single-front compatibility override; the source rates
            # remain in physics.json under suspension.front_spring_kgf_per_mm.
            spring_rates = [GT4_SINGLE_FRONT_SPRING_KGF_PER_MM] * 3
            struct.pack_into('<3d', su, 0x120, *spring_rates)
        freq = [frequency(r) for r in spring_rates]
        if not 1 <= freq[0] <= freq[2] <= freq[1] <= 6.9:
            raise ValueError(f'Unsupported frequency for {label}: {freq}')
        struct.pack_into('<3d', su, 0x3A8 + 32*i, *freq)
        # Map the selected notch, not the raw GT5 force endpoints.
        bar = src[f'{axle}_anti_roll_bar']
        count = bar['levels']
        setting = bar['bands'][0]['setting']
        start = 0x2D8 + 32*i
        if (count != (7 if adj else 1) or not 1 <= setting <= count
                or _d(su, start+8) > _d(su, start+16)):
            raise ValueError(f'Invalid anti-roll bar for {label}')
        step = 1 + math.floor(0.5 + 9 * (setting-1)/(count-1)) if adj else 1
        struct.pack_into('<d', su, start+24, step)
        bar_zero_replaced = False
        if (not adj and count == 1
                and bar['bands'][0]['min_raw'] == 0
                and bar['bands'][0]['max_raw'] == 0):
            # GT4 fixed stabilizer 0 means no adjustable bar. Writing literal
            # zero into GT7's force fields removes all roll stiffness (no
            # native class-9000 car has 0/0), so retain the regression pair
            # and record the override explicitly.
            bar_zero_replaced = True
        ratios = []
        for j in range(2):
            off = 0x320 + 64*i + 32*j
            damper = src['damper_adjusters'][2*i+j]
            if adj:
                lo, hi = ((0.2, 0.4), (0.3, 0.6))[j]
                pos = (damper['bands'][0]['setting'] - 1) / (damper['levels'] - 1)
                default = round(lo + pos * (hi - lo), 2)
            else:
                # A fixed GT5 damper has no slider position. Use the class median.
                default = lo = hi = float(np.median([_d(rows[k][4], off+8) for k in group]))
            struct.pack_into('<3d', su, off+8, default, lo, hi)
            ratios.append(default)
        result[axle] = {'frequency_hz': freq, 'damper_ratios': ratios, 'bar_step': step,
                        'sprung_kg_per_corner': round(mass, 2)}
        if single_front and i == 0:
            info = dict(source_spring_kgf_per_mm=src['front_spring_kgf_per_mm'],
                        written_spring_kgf_per_mm=spring_rates,
                        frequency_hz=freq)
            phys['gt4_single_front_stability'] = info
            result[axle]['single_front_stability'] = info
        if bar_zero_replaced:
            pair = list(struct.unpack_from('<2d', su, start+8))
            phys.setdefault('gt4_arb_zero_replaced', {})[axle] = pair
            result[axle]['bar_zero_replaced_by_regression'] = pair
    return result


def apply(specs, chassis, engine, drive, brake, suspension, performance):
    tables = [chassis, engine, drive, brake, suspension]
    if [t.row_size for t in tables[2:]] != [152, 88, 1000] or performance.row_size != 200:
        raise ValueError('Unsupported performance layout')
    # The retail schema uses the same exact floating-point constant in every row.
    constants = {bytes(r[112:120]) for r in performance.rows
                 if not _is_imported_label(performance.get_str(r, 24))}
    if len(constants) != 1:
        raise ValueError('Ambiguous performance test constant')
    constant, = constants
    sources = [_base(t) for t in tables]
    rows = {k: tuple(s[k] for s in sources) for k in set.intersection(*(set(s) for s in sources))}
    tires = defaultdict(dict)
    for r in performance.rows:
        label = performance.get_str(r, 24)
        _, front, rear = performance.get_str(r, 8).split('_')
        if front == rear and int(front) in TIRES:
            tires[label][int(front)] = r
    features = {k: _features(*v) for k, v in rows.items()}
    labels = [s['label'] for s in specs]
    stock, samples = [], []
    for k in sorted(rows):
        if k in labels or _is_imported_label(k) or features[k] is None or len(tires[k]) != len(TIRES):
            continue
        y = np.array([struct.unpack_from('<21d', tires[k][i], 32) for i in TIRES])
        # Exclude incomplete tests, e.g. cars too slow for some measured speeds.
        if np.all(y[:, POSITIVE] > 0) and not np.any(y[:, 12]) and np.isfinite(y).all():
            stock.append(k)
            samples.append(y)
    if len(stock) < 350 or any(set(tires[k]) != set(TIRES) for k in labels):
        raise ValueError('Missing performance records')
    x = np.array([features[k] for k in stock])
    y = np.array(samples)
    prediction = _predict(x, y, np.array([features[k] for k in labels]))
    report = {'source': 'offline_estimate', 'validation': _validate(x, y), 'cars': {}}
    for spec, results in zip(specs, prediction):
        k = spec['label']
        controls = _calibrate(k, spec['phys'], rows, stock, features)
        scores = {}
        for tire, values in zip(TIRES, results):
            # The 40-unit lower sanity bound for response 9 was above the
            # valid expectation for the 1 PS 1886 carriages (and training has
            # slower outliers down to ~17). Keep positive ordering checks and
            # a lower floor instead of rejecting very slow source cars.
            if not (0 < values[0] < 1.5 and values[4] > values[3] > 0 and values[9] > 10):
                raise ValueError(
                    f'Invalid performance estimate for {k} tire {tire}: '
                    f'values={[round(float(v), 5) for v in values]}')
            row = tires[k][tire]
            struct.pack_into('<21d', row, 32, *np.round(values, 7))
            row[0x70:0x78] = constant
            scores[str(tire)] = round(float(values[0])*1000, 2)
        report['cars'][k] = {'controls': controls, 'pp_x1000': scores}
    return report
