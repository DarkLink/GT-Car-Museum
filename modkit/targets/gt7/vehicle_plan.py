# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only donor and signal preflight for archived vehicle IRs.

Run with python -m modkit.targets.gt7.vehicle_plan --pack PATH IR [IR ...].
The plan describes observed capabilities and hypotheses. Compilation and
final-byte admission remain mandatory, including for prebuilt bodies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

from modkit.frontends.gt5 import car5_lamps, signal_surfaces
from modkit.targets.gt7 import donor_profiles


def choose(generation, phys, available, *, high_open=False, centered=False):
    """Use structured evidence only. A geometry match is not a vehicle classification."""
    if generation not in ('gt4', 'gt5', 'gt6'):
        raise ValueError('Unknown source generation')
    chassis = phys.get('chassis', {})
    reasons = []
    if generation == 'gt4':
        if chassis.get('topology') not in ('four_wheels', 'single_front'):
            raise ValueError('Missing GT4 wheel topology')
        high_open = high_open or chassis['topology'] == 'single_front'
        info = 'open_vintage' if high_open else 'street_universal'
        body = 'street_universal'
        reasons.append('high-open-or-single-front' if high_open else 'four-wheel-standard-height')
    else:
        if 'is_race' in phys:
            if not isinstance(phys['is_race'], bool):
                raise ValueError('Invalid source race classification')
            aero = phys['is_race']
            reasons.append('source-classification')
        else:
            axles = [chassis.get(key) for key in ('front_downforce', 'rear_downforce')]
            if any(not isinstance(a, (list, tuple)) or len(a) != 3
                   or not all(math.isfinite(x) for x in a) for a in axles):
                raise ValueError('Unknown source downforce layout')
            # An initial template preference only. A road car can have this layout too.
            aero = all(max(a) > 0 for a in axles)
            reasons.append('two-axle-aero' if aero else 'no-two-axle-aero')
        body = 'race_general' if aero else 'street_universal'
        info = body
        if centered and aero:
            info = 'open_formula'
            reasons.append('centered-seat-and-controls')
        elif phys.get('open_top'):
            info = 'open_roadster'
            reasons.append('open-top')
        if generation == 'gt6':
            # This generation currently imports its already compiled compatibility body.
            body = 'legacy_787b'
            reasons.append('require-prebuilt-readback')
    available = set(available)
    if info not in available or body not in available:
        raise ValueError(f'Missing planned templates {sorted({info, body} - available)}')
    donor_profiles.select_body_donor({}, available=available, override=body)
    return dict(info=info, body=body, reasons=reasons, prebuilt=generation == 'gt6')


def required_roles(profile, *, hq):
    """Collect the missing non-legacy material and proxy roles for one tier."""
    roles = profile.get('material_roles', {})
    missing = [r for r in ('solid_pbr', 'glass', 'lens') if not roles.get(r)]
    if hq:
        missing.extend(r for r in ('cabin', 'cabin_slots') if not roles.get(r))
    if not profile.get('combined0'):
        missing.append('combined0')
    proxies = ['occlusion', 'occlusion_main', 'ss_shadow_box']
    if hq:
        proxies.append('shadow_box')
    missing.extend(key for key in proxies if not profile.get('aux_proxies', {}).get(key))
    return missing


def capabilities(rt, tier):
    from modkit.formats.gt7 import mdl4
    from modkit.targets.gt7 import reverse_lights, signal_lights

    profile = rt['donor_profile'][tier]
    raw = rt[tier + '/body']
    model = mdl4.parse_mdl4(raw, None)
    commands = profile['body_vm_cmds']
    supported = signal_lights.discover(model, commands, ('turn', 'reverse'))
    roles = ['textured_reverse' if k == 'reverse' else k for k in supported]
    if reverse_lights.discover(model, commands):
        roles.append('paired_reverse')
    return dict(template_sha256=hashlib.sha256(raw).hexdigest(),
                missing_roles=required_roles(profile, hq=tier == 'hq'),
                signal_layouts=roles, projection=bool(profile['lights'].get('has_p178')),
                named_brake=profile['lights'].get('brake_var') is not None)


def plan(root, available, inspect):
    """Build a serializable report. Neither label nor baseline participates in selection."""
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
    generation = manifest['source_gen']
    phys = json.loads((root/'physics.json').read_text(encoding='utf8'))
    inputs = {}
    for key in ('manifest.json', 'physics.json', 'source_inventory.json'):
        inputs[key] = hashlib.sha256((root/key).read_bytes()).hexdigest()
    if generation == 'gt4':
        from modkit.frontends.gt4.assembly import Assembly, verified_input
        from modkit.targets.gt7.static_models import high_open_layout
        _, phys, _ = verified_input(root)
        high = high_open_layout(Assembly(root, phys, 'menu').axles)
        decision = choose(generation, phys, available, high_open=high)
    elif generation in ('gt5', 'gt6'):
        raw = car5_lamps.verified_source(root)
        if raw is None:
            raise ValueError('Missing source CAR5')
        car5_lamps.parse(raw)
        inputs['source_info'] = hashlib.sha256(raw).hexdigest()
        driver, = struct.unpack_from('>I', raw, 0x68)
        if not 0 < driver <= len(raw)-104:
            raise ValueError('Invalid source driver')
        steer, hip = struct.unpack_from('>f48xf', raw, driver)
        if not math.isfinite(steer) or not math.isfinite(hip):
            raise ValueError('Invalid seat or steering centre')
        decision = choose(generation, phys, available, centered=max(abs(steer), abs(hip)) < .05)
    else:
        raise ValueError('Unknown IR generation')
    tiers = {}
    for tier in ('hq', 'race'):
        if decision['prebuilt']:
            tiers[tier] = dict(status='prebuilt-requires-admission')
            continue
        target = inspect(decision['body'], tier)
        if target['missing_roles']:
            raise ValueError(f"Unaudited {tier} roles {target['missing_roles']}")
        evidence = signal_surfaces.inspect_tier(root, tier) if generation == 'gt5' else None
        missing = sorted(set(evidence['signals']) - set(target['signal_layouts'])) if evidence else []
        tiers[tier] = dict(target=target, source=evidence, incompatible_signals=missing,
                           status='unresolved' if missing else 'candidate')
    return dict(source_gen=generation, inputs=inputs, **decision, tiers=tiers)


def gt4_runtimes(root, pack, binding):
    """Use the same checked plan for target export as for the read-only preview."""
    from modkit.targets.gt7 import runtime_pack
    available = runtime_pack.available_donors(pack)
    cache = {}

    def load(name):
        if name not in cache:
            cache[name] = runtime_pack.load(pack, *binding, profile=name)
        return cache[name]

    if available == ['legacy_787b']:
        runtime = load(available[0])
        return runtime, runtime, dict(body=available[0], info=available[0],
                                      reasons=['legacy-only-pack'], source_gen='gt4')
    decision = plan(root, available, lambda name, tier: capabilities(load(name), tier))
    if decision['source_gen'] != 'gt4':
        raise ValueError('Expected a GT4 inspection archive')
    return load(decision['body']), load(decision['info']), decision


def main(argv=None):
    from functools import lru_cache
    from modkit.config import get_config
    from modkit.paths import binding_hashes, sha256_file
    from modkit.targets.gt7 import runtime_pack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('roots', type=Path, nargs='+')
    args = parser.parse_args(argv)
    binding = binding_hashes(get_config())
    available = runtime_pack.available_donors(args.pack)

    @lru_cache(maxsize=1)
    def load(name):
        return runtime_pack.load(args.pack, *binding, profile=name)

    @lru_cache(maxsize=None)
    def inspect(name, tier):
        return capabilities(load(name), tier)

    plans, errors = {}, {}
    for root in args.roots:
        key = str(root)
        try:
            plans[key] = plan(root, available, inspect)
        except (ValueError, KeyError, OSError, struct.error) as exc:
            errors[key] = str(exc)
    print(json.dumps(dict(pack_sha256=sha256_file(args.pack), plans=plans, errors=errors), indent=2))
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
