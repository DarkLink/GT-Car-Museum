#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""
Public plaintext GT7 content compiler.

Compiles verified GT5 Museum Vehicle IR v1 bundles into:
- Modified GPB4 / DMSB database tables (preserving col0 sort invariants and foreign keys)
- A structured localization_patch.json payload (text loaded from a local non-public pack)
- Brand logo, MDL4/CAR5 model, and thumbnail payloads
- A plaintext PVFS preview archive plus shop_catalog_1710.json and deploy_manifest.json

The public layer never reads encrypted game containers, locates keys, edits RT05
databases, or writes a live game installation. Encrypted overlay/RT05 output is
outside the public scope.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from modkit.config import ConfigError, get_config
from modkit.formats.gt7 import dmsb as gt7_dmsb
from modkit.formats.gt7 import dmsb_writer as gt7_dmsb_writer
from modkit.formats.gt7 import vfs as pvfs
from modkit.formats.gt7 import vfs_writer
from modkit.packs import Pack, get_pack
from modkit.paths import binding_hashes, open_plaintext_vfs, resolve_output, sha256_file
from modkit.targets.gt7 import dealer_intros, dealer_paint, engine_audio, logo_compiler, mdl4_builder, mdl4_compiler, performance, stock_import
from modkit.targets.gt7.body_textures import BodyAtlas
from modkit.targets.gt7.vehicle_input import load_vehicle, chassis_offsets, gearbox, rear_differential

_sha256_file = sha256_file

GPB_VFS_PATH = 'dmsdata/1e683cc48de38d7cea055f5801c54a505170ff28607b3cf81cd24e29b5254ea0.gpb'
RTEXT_LANGS = ('us', 'cn', 'tw', 'jp')
MODEL_PROFILES = ('round10', 'compat', 'textured', 'ground', 'ground-v2', 'canopy',
                  'race-wheel', 'race-wheel-v2', 'wheel-states', 'wheel-probe', 'standalone')
DEFAULT_MODEL_PROFILE = 'compat'
RUNNING_GEAR_PROFILES = ('gt5-running-gear', 'gt5-performance')
LSD_PROFILES = ('gt5-lsd', *RUNNING_GEAR_PROFILES)
DAMPER_PROFILES = ('gt5-dampers', *LSD_PROFILES)
SPRING_PROFILES = ('gt5-springs', *DAMPER_PROFILES)
CHASSIS_PROFILES = ('gt5-chassis', *SPRING_PROFILES)
PHYSICS_PROFILES = ('legacy', 'gt5-v1', 'gt5-v2-rpm', 'gt5-audio', *CHASSIS_PROFILES)


def _find_row_idx(ed: gt7_dmsb_writer.DmsbEditor, str_off: int, target: str) -> int:
    for i, r in enumerate(ed.rows):
        if ed.get_str(r, str_off) == target:
            return i
    raise KeyError(f'{ed.name}: row with str@0x{str_off:X}=={target!r} not found')


def _encode_jpeg_1200x776(png_path: str) -> bytes:
    im = Image.open(png_path).convert('RGB')
    if im.size != (1200, 776):
        im = im.resize((1200, 776), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=92, optimize=True)
    return buf.getvalue()


def _allocate_or_load_vacant_slots(
    vfs: pvfs.GT7Vfs,
    cache_path: str,
    pack: Pack,
) -> dict:
    """Resolve and cache disjoint BDZ MPH vacant slots for the new brand and baseline cars."""
    cfg_data = pack.compile_gt7()
    maker = cfg_data['new_manufacturer']
    maker_code = maker['maker_code']
    roles = cfg_data['baseline_roles']
    car_keys = (roles['primary'], roles['new_manufacturer'])
    hints = cfg_data['vehicle_allocation_hints']
    expected_logo_paths = 5 * (2 if maker.get('include_2k', True) else 1)
    if os.path.exists(cache_path):
        cached = json.load(open(cache_path, 'r', encoding='utf-8'))
        maker_paths = list(cached[maker_code]['paths'])
        valid = len(maker_paths) == expected_logo_paths
        all_paths = list(maker_paths)
        for ckey in car_keys:
            cpaths = list(cached[ckey]['paths'])
            if not any(p.endswith('/thumbnail/73_00.img') for p in cpaths):
                valid = False
            all_paths.extend(cpaths)
        seen_slots: Set[int] = set()
        if valid:
            for p in all_paths:
                slot, used = vfs_writer.mph_slot_index(vfs, p)
                if used or slot in seen_slots:
                    valid = False
                    break
                seen_slots.add(slot)
        if valid:
            return cached

    reserved: Set[int] = set()
    maker_slug, maker_paths, maker_slots = vfs_writer.find_vacant_brand_slug(
        vfs, prefix=maker['prefix'], include_2k=maker.get('include_2k', True),
        reserved_slots=reserved, max_attempts=10_000_000
    )
    reserved.update(maker_slots)

    alloc_cars: Dict[str, dict] = {}
    for ckey in car_keys:
        hint = hints[ckey]
        suffix_mode = 'with_hq_sepdat'
        try:
            mc, paths, slots = vfs_writer.find_vacant_car_model_code(
                vfs, gen_prefix='95', start_hint=hint,
                suffixes=vfs_writer.CAR_VFS_SUFFIXES_WITH_HQ_SEPDAT,
                reserved_slots=reserved, max_attempts=1_000_000,
            )
        except RuntimeError:
            suffix_mode = 'core'
            mc, paths, slots = vfs_writer.find_vacant_car_model_code(
                vfs, gen_prefix='95', start_hint=hint,
                suffixes=vfs_writer.CAR_VFS_SUFFIXES_CORE,
                reserved_slots=reserved, max_attempts=1_000_000,
            )
        reserved.update(slots)
        alloc_cars[ckey] = {'model_code': mc, 'suffix_mode': suffix_mode, 'paths': paths, 'slots': slots}

    result = {
        maker_code: {'slug': maker_slug, 'paths': maker_paths, 'slots': maker_slots},
        **alloc_cars,
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    return result


def build_shop_catalog(shop: dict, entries_spec: List[Tuple[int, str, int, int]]) -> dict:
    """Return a shop catalog with the new entries prepended to the used-car list."""
    cars = shop['used_car_dealer']['online_car_shop']['cars']
    target_labels = {lbl for _, lbl, _, _ in entries_spec}
    target_ids = {sid for sid, _, _, _ in entries_spec}
    cars = [
        c for c in cars
        if c.get('id') not in target_ids and c.get('car_parameter', {}).get('car_label') not in target_labels
    ]
    new_entries = []
    for shop_id, lbl, price, odo in entries_spec:
        new_entries.append({
            'id': shop_id,
            'is_new': True,
            'is_hot': True,
            'price': price,
            'rarity': 1,
            'discount_price': 0,
            'car_parameter': {
                'car_label': lbl,
                'accumulated_status': {'odo_meter': odo, 'rainx': 1, 'body_coating': 1, 'tire_wax': 1},
                'basic_info': {'variation': 0},
            },
            'soldout_info': {'status': 0},
            '_variants': [
                {
                    'car_label': lbl,
                    'accumulated_status': {'odo_meter': odo, 'rainx': 1, 'body_coating': 1, 'tire_wax': 1},
                    'basic_info': {'variation': 0},
                }
            ],
        })
    shop = json.loads(json.dumps(shop))
    shop['used_car_dealer']['online_car_shop']['cars'] = new_entries + cars
    return shop


class _PatchEditor:
    def __init__(self, target, table):
        self.target = target
        self.table = table

    def upsert(self, category, key, value):
        self.target.setdefault(self.table, []).append(
            {'category': category, 'key': key, 'value': value}
        )


class LocalizationPatch:
    """Collect ordered localization upserts for the private companion to replay."""
    format = 'gtcm-localization-patch-v1'

    def __init__(self, languages=RTEXT_LANGS):
        self.languages = {lang: {'common': [], 'car_description': []} for lang in languages}

    def editor(self, lang, table):
        return _PatchEditor(self.languages[lang], table)

    def to_dict(self):
        return {'format': self.format, 'languages': self.languages}


def _apply_engine_from_ir(
    ed: gt7_dmsb_writer.DmsbEditor,
    row: bytearray,
    eng_id: int,
    eng_label: str,
    car_label: str,
    disp: str,
    layout: str,
    valvetrain: str,
    aspiration: str,
    engine_name: str,
    phys_eng: dict,
) -> None:
    curve = phys_eng['torque_curve']
    peak_trq_pt = max(curve, key=lambda pt: pt['torque_kgfm'])
    peak_ps_pt = max(curve, key=lambda pt: pt['power_ps'])

    ed.set_u32(row, 0x00, eng_id)
    ed.set_str(row, 0x08, eng_label)
    ed.set_str(row, 0x10, car_label)
    ed.set_str(row, 0x20, disp)
    ed.set_str(row, 0x28, layout)
    ed.set_str(row, 0x40, valvetrain)
    ed.set_str(row, 0x48, aspiration)
    # The tuning sheet reads a shared model string, independent of the sound bank.
    ed.set_str(row, 0x280, engine_name)

    ed.set_f64(row, 0x60, round(float(peak_ps_pt['power_ps']), 1))
    ed.set_str(row, 0x68, str(int(round(peak_ps_pt['rpm']))))
    ed.set_f64(row, 0x70, round(float(peak_trq_pt['torque_kgfm']), 2))
    ed.set_str(row, 0x78, str(int(round(peak_trq_pt['rpm']))))
    ed.set_f64(row, 0x80, float(phys_eng['redline_rpm']))
    ed.set_f64(row, 0x88, float(phys_eng['limiter_rpm']))
    idle_rpm = float(phys_eng['idle_rpm']) if phys_eng.get('idle_rpm') else float(curve[0]['rpm'])
    ed.set_f64(row, 0x98, idle_rpm)
    write_torque_samples(ed, row, curve)


def write_torque_samples(ed, row, curve):
    ed.set_f64(row, 0xA8, float(len(curve)))

    for j in range(24):
        if j < len(curve):
            rpm = float(curve[j]['rpm'])
            trq = float(curve[j]['torque_kgfm'])
        else:
            rpm, trq = 0.0, 0.0
        ed.set_f64(row, 0x0B0 + j * 8, trq)
        ed.set_f64(row, 0x170 + j * 8, rpm)


def _apply_engine_references(ed, row, spec, vfs, audio_payloads, runtime=None):
    """Restore the GT5 RPM cue independently of torque, rev limit and sound."""
    phys = spec['phys']['engine']
    rpm = phys['shift_rpm']
    if not (0 < rpm <= phys['limiter_rpm'] and rpm % 100 == 0):
        raise ValueError(f"Invalid shift RPM {rpm} for {spec['label']}. Re-export the GT5 IR.")
    ed.set_u32(row, 0x238, rpm // 100)

    layout = ed.u32(row, 0x244)
    if audio_payloads is None:
        return {'shift_rpm': rpm, 'sound_source': spec['donor_label'], 'sound_bank_id': layout}
    # All three paths need unused VFS vertices and compatible start sound
    # name buckets. The index writer also checks against the other inserts.
    bank = spec.get('private_bank')
    if bank is None:
        raise ValueError(f"Missing reference sound bank for {spec['ir_key']}; supply it from the local reference pack")
    if spec.get("independent_audio"):
        layout = engine_audio.compatible_layout(bank)
    existing = [r for r in ed.rows if ed.u32(r, 0x244) == bank]
    if existing:
        owner = spec.get("shared_bank_owner")
        owner_ok = bool(owner) and any(ed.get_str(r, 0x10) == owner for r in existing)
        if not (spec.get("share_private_bank") and owner_ok
                and not any(vfs_writer.mph_slot_index(vfs, p)[1]
                            for p in engine_audio.bank_paths(bank))):
            raise ValueError(f'GT5 audio bank {bank} is not vacant')
        # Several source cars can share one sound number (for example the two
        # 1886 GT4 carriages). Compile the bank once from the first car and
        # reuse its payloads and layout for the named owner.
        ed.set_u32(row, 0x244, bank)
        return {'shift_rpm': rpm,
                'sound_source': (spec.get('man') or {}).get('source_gen', 'gt5'),
                'sound_bank_id': bank, 'layout_id': layout,
                'shared_bank_owner': owner}
    if any(vfs_writer.mph_slot_index(vfs, p)[1] for p in engine_audio.bank_paths(bank)):
        raise ValueError(f'GT5 audio bank {bank} is not vacant')
    payloads, report = engine_audio.compile_audio(vfs, spec['ir_dir'], layout, bank, runtime)
    ed.set_u32(row, 0x244, bank)
    audio_payloads.extend(payloads)
    return {'shift_rpm': rpm,
            'sound_source': (spec.get('man') or {}).get('source_gen', 'gt5'), **report}


def _apply_chassis_from_ir(
    ed: gt7_dmsb_writer.DmsbEditor,
    row: bytearray,
    chassis_id: int,
    chassis_label: str,
    phys_ch: dict,
) -> None:
    ed.set_u32(row, 0x00, chassis_id)
    ed.set_str(row, 0x08, chassis_label)
    write_chassis_dimensions(ed, row, phys_ch)


def write_chassis_dimensions(ed, row, phys_ch):
    ed.set_f64(row, 0x020, float(phys_ch['length_mm']))
    ed.set_f64(row, 0x028, float(phys_ch['height_mm']))
    ed.set_f64(row, 0x030, float(phys_ch['wheelbase_mm']))
    ed.set_f64(row, 0x038, float(phys_ch['mass_kg']))
    ed.set_f64(row, 0x050, float(phys_ch['length_mm']))
    ed.set_f64(row, 0x058, float(phys_ch['height_mm']))
    ed.set_f64(row, 0x060, float(phys_ch['mass_kg']))
    ed.set_f64(row, 0x0E0, stock_import.effective_tread_front_mm(phys_ch))
    ed.set_f64(row, 0x0E8, float(phys_ch['tread_rear_mm']))
    ed.set_f64(row, 0x110, float(phys_ch['width_mm']))
    ed.set_f64(row, 0x118, float(phys_ch['width_mm']))


def write_gear_ratios(ed, row, count, ratios, reverse, lo, hi, final):
    ed.set_u32(row, 0x20, count)
    struct.pack_into('<11d', row, 0x28, *ratios, *([0.0] * (11 - len(ratios))))
    struct.pack_into('<4d', row, 0x80, reverse, lo, hi, final)


def _apply_gear_from_ir(
    ed: gt7_dmsb_writer.DmsbEditor,
    row: bytearray,
    gear_id: int,
    gear_label: str,
    phys_gear: dict,
    physics_profile: str,
) -> None:
    ed.set_u32(row, 0x00, gear_id)
    ed.set_str(row, 0x08, gear_label)
    ratios = phys_gear.get('ratios') or []
    if physics_profile != 'legacy':
        count = phys_gear['gear_count']
        lo, hi, final = (phys_gear[k] for k in ('final_drive_min', 'final_drive_max', 'final_drive'))
        gearbox(phys_gear)
        if len(row) != 0x130:
            raise ValueError(f'Invalid gearbox layout or final drive for {gear_label}')
        if phys_gear['auto_set']:
            # GT5 may store no fixed ratios here. GT7 stock adjustable
            # six-speeds use category 8004, type 11 and a speed preset.
            low, high, preset = phys_gear['speed_range_kmh']
            row[0x18:] = bytes(len(row) - 0x18)
            struct.pack_into('<II', row, 0x18, 8004, 11)
            struct.pack_into('<4d', row, 0xB0, 1.0, low, high, preset)
        else:
            # Keep the GT7 manual shift pattern. Clear unused forward slots.
            gear_type = int(phys_gear.get('gear_type') or 0)
            struct.pack_into('<II', row, 0x18, 8000, gear_type)
            row[0xA0:0xD0] = bytes(0x30)
        write_gear_ratios(ed, row, count, ratios, phys_gear['reverse_ratio'], lo, hi, final)
        return

    # Reproduce earlier overlays, including their mistaken reverse field.
    if len(ratios) >= 4:
        for gi in range(7):
            val = float(ratios[gi]) if gi < len(ratios) else 0.0
            ed.set_f64(row, 0x028 + gi * 8, val)
        if phys_gear.get('final_drive'):
            ed.set_f64(row, 0x080, float(phys_gear['final_drive']))


def _apply_gt5_aero_alignment(label, ch, su, chassis, suspension):
    """Write the stock car's aero and alignment to its two private rows."""
    if len(chassis) != 0x1D0 or len(suspension) != 0x3E8:
        raise ValueError(f'Unsupported chassis or suspension layout for {label}')
    drag = ch['drag_coefficient']
    if not 0 < drag <= 1.15:
        raise ValueError(f'Invalid drag coefficient for {label}')
    struct.pack_into('<d', chassis, 0xA8, drag)
    for i, axle in enumerate(('front', 'rear')):
        lo, hi, default = ch[f'{axle}_downforce']
        if not 0 <= lo <= default <= hi <= 2.1:
            raise ValueError(f'Invalid {axle} downforce for {label}')
        struct.pack_into('<3d', chassis, 0xB0 + i * 0x18, lo, hi, default)

        # GT5 allows 10 degrees. Restrict the slider to the GT7 stock range,
        # but never silently change the source car's installed angle.
        lo, hi, default = su[f'{axle}_camber_deg']
        if not (0 <= lo <= default <= hi <= 10 and default <= 6):
            raise ValueError(f'Invalid {axle} camber for {label}')
        struct.pack_into('<3d', suspension, 0x30 + i * 0x18, lo, min(hi, 6), default)
        lo, hi, default = su[f'{axle}_toe_deg']
        if not -1 <= lo <= default <= hi <= 1:
            raise ValueError(f'Invalid {axle} toe for {label}')
        struct.pack_into('<3d', suspension, 0x70 + i * 0x18, lo, hi, default)


def _apply_gt5_springs(label, su, row):
    """Copy spring rates and motion ratios only. GT7 has separate frequency controls."""
    for i, axle in enumerate(('front', 'rear')):
        lo, hi, default = su[f'{axle}_spring_kgf_per_mm']
        ratio = su[f'{axle}_motion_ratio']
        if not (0 < lo <= default <= hi <= 20 and 0 < ratio <= 1):
            raise ValueError(f'Invalid GT5 {axle} spring or motion ratio for {label}')
        struct.pack_into('<3d', row, 0x120 + i * 0x20, lo, hi, default)
        # GT7 stores the same ratio in all three fields for each axle.
        struct.pack_into('<3d', row, 0x158 + i * 0x18, ratio, ratio, ratio)


def _apply_gt5_dampers(label, su, row):
    """Convert the four two-band records, leaving GT7's separate ratio controls intact."""
    adjusters = su.get('damper_adjusters', ())
    if len(adjusters) != 4 or len(row) != 0x3E8:
        raise ValueError(f'Unexpected damper layout for {label}')
    values = []
    for i, adj in enumerate(adjusters):
        levels, bands = adj['levels'], adj['bands']
        if levels not in (1, 3, 10) or len(bands) != 2:
            raise ValueError(f'Invalid GT5 damper {i} for {label}')
        values.append(levels)
        for band in bands:
            lo, hi, setting = band['min_raw'], band['max_raw'], band['setting']
            if (not all(type(v) is int for v in (levels, lo, hi, setting))
                    or not (0 < lo <= hi <= 255 and 1 <= setting <= levels)
                    or (levels == 1 and lo != hi)):
                raise ValueError(f'Invalid GT5 damper {i} range or selector for {label}')
            # All 15 matching spring sets reproduce GT7 exactly with this
            # endpoint scale. Selectors are already one-based on both sides.
            values.extend((lo * 5, hi * 5, setting))
    struct.pack_into('<28d', row, 0x1E8, *values)


def _install_gt5_suspension(ed, label, phys, chassis, parts, categories, *, physics_profile, source_running=False):
    """Give each car its own default suspension without modifying stock parts."""
    if ed.row_size != 0x3E8:
        raise ValueError('Unsupported SUSPENSION layout')
    old_id = struct.unpack_from('<I', parts, 0x30)[0]
    if source_running:
        row = stock_import.suspension_row(ed, phys)
    else:
        row = bytearray(next(r for r in ed.rows if ed.u32(r, 0) == old_id))
    # GT7 indexes suspension slots by category, 9000 through 9004.
    category = ed.u32(row, 0x18)
    slot = 0x74 + 4 * (category - 9000)
    if not 9000 <= category <= 9004 or struct.unpack_from('<I', categories, slot)[0] != old_id:
        raise ValueError(f'Unexpected suspension references for {label}')
    sid = ed.max_u32(0) + 1
    ed.set_u32(row, 0, sid)
    ed.set_str(row, 8, f'su_{label}_a')
    ed.set_str(row, 0x10, label)
    ch, su = phys['chassis'], phys['suspension']
    if physics_profile in CHASSIS_PROFILES:
        _apply_gt5_aero_alignment(label, ch, su, chassis, row)
    if physics_profile in SPRING_PROFILES:
        _apply_gt5_springs(label, su, row)
    if physics_profile in DAMPER_PROFILES:
        _apply_gt5_dampers(label, su, row)
    if not 0 < ch['front_weight_pct'] < 100:
        raise ValueError(f'Invalid front weight distribution for {label}')
    struct.pack_into('<d', chassis, 0x40, ch['front_weight_pct'])
    for i, axle in enumerate(('front', 'rear')):
        low, high, default = su[f'{axle}_height_mm']
        if not (0 < low <= default <= high and default == ch['ride_height_mm'][i]):
            raise ValueError(f'Inconsistent {axle} height for {label}')
        struct.pack_into('<3d', row, 0xA8 + i * 0x20, low, high, default)
        struct.pack_into('<I', chassis, 0x138 + i * 4, default)
    ed.rows.append(row)
    struct.pack_into('<I', parts, 0x30, sid)
    struct.pack_into('<I', categories, slot, sid)


def _install_gt5_rear_lsd(ed, label, phys, parts, categories, *, source_lists=False):
    """Install a private rear differential. Leave optional tuning shop parts alone."""
    diff = phys['lsd']
    rear = diff['rear']
    fields = ('initial_torque', 'acceleration', 'braking')
    if ed.row_size != 0xF8 or phys['default_part_ids']['23'] != diff['lsd_id']:
        raise ValueError(f'Unsupported GT5 differential layout for {label}')
    category, rear_type = rear_differential(diff)

    old_id = ed.u32(parts, 0x34)
    slot = 0x8C + 4 * (category - 10000)
    if ed.u32(categories, slot) != old_id or (not source_lists and not any(
            ed.u32(r, 0) == old_id and ed.u32(r, 0x18) == category for r in ed.rows)):
        raise ValueError(f'Unexpected default LSD slot for {label}')

    # GT7 adjustable rear LSDs use 0..30 for initial torque, 0..100 for
    # acceleration/braking. Preserve the installed GT5 values, never clamp.
    row = bytearray(ed.row_size)
    ed.set_u32(row, 0x18, category)
    ed.set_u32(row, 0x88, rear_type)
    for field, off, limit in zip(fields, (0x90, 0xB0, 0xD0), (30, 100, 100)):
        lo, hi, default = rear[field]
        if category == 10003:
            lo, hi = 0, limit
        struct.pack_into('<3d', row, off, lo, hi, default)
        if field != 'initial_torque':
            ed.set_f64(row, off - 8, default)
    new_id = ed.max_u32(0) + 1
    ed.set_u32(row, 0, new_id)
    ed.set_str(row, 8, f'ls_{label}_a')
    ed.set_str(row, 0x10, label)
    ed.rows.append(row)
    ed.set_u32(parts, 0x34, new_id)
    ed.set_u32(categories, slot, new_id)


def _install_running_gear(label, phys, chassis, parts, categories, brake, drive, native_classes=None):
    """Private standard parts. Pad and handbrake slots can reuse the same numeric IDs."""
    ch, br, dt = phys['chassis'], phys['brake'], phys['drivetrain']
    layout_names = {0: 'FR', 1: 'FF', 2: '4WD', 3: 'MR', 4: 'RR'}
    if (len(chassis) != 0x1D0 or brake.row_size != 88 or drive.row_size != 152
            or br['brake_id'] != phys['default_part_ids']['2']
            or dt['drivetrain_id'] != phys['default_part_ids']['11']
            or dt['layout'] not in layout_names or not 0 < dt['inertia'] <= 1):
        raise ValueError(f'Unsupported running gear for {label}')
    aero = ch['secondary_downforce']
    if aero != [ch['front_downforce'][2], ch['rear_downforce'][2]]:
        raise ValueError(f'Unexpected secondary downforce for {label}')
    struct.pack_into('<2d', chassis, 0x128, *aero)
    struct.pack_into('<2d', chassis, 0x100, *ch['axle_settings'])

    def private_part(ed, prefix, offset, base, slot_base, allowed):
        old_id = ed.u32(parts, offset)
        if native_classes is not None:
            kind = stock_import._vehicle_kind(phys)
            row = stock_import.running_base(ed, phys, base + (2 if base == 1000 and kind == 1 else 0), native_classes)
        else:
            row = bytearray(next(r for r in ed.rows if ed.u32(r, 0) == old_id))
        category = ed.u32(row, 0x18)
        slot = slot_base + 4 * (category - base)
        if category not in allowed or ed.u32(categories, slot) != old_id:
            raise ValueError(f'Unexpected {prefix} category for {label}')
        part_id = ed.max_u32() + 1
        ed.set_u32(row, 0, part_id)
        ed.set_str(row, 8, f'{prefix}_{label}_a')
        ed.set_str(row, 16, label)
        ed.set_u32(parts, offset, part_id)
        ed.set_u32(categories, slot, part_id)
        ed.rows.append(row)
        return row

    b = private_part(brake, 'br', 0x10, 1000, 0x10, (1000, 1002))
    if not 0 < br['rear_raw'] <= br['front_raw'] <= 255:
        raise ValueError(f'Invalid brake pair for {label}')
    struct.pack_into('<2d', b, 0x30, 10 * br['front_raw'], 10 * br['rear_raw'])
    d = private_part(drive, 'dt', 0x28, 7000, 0x58, (7000,))
    expected_name = dt.get('layout_name') or layout_names[dt['layout']]
    if (expected_name != layout_names[dt['layout']]
            or drive.get_str(d, 0x28) != expected_name
            or drive.u32(d, 0x20) != dt['layout']):
        raise ValueError(f'Incompatible drivetrain for {label}')
    drive.set_f64(d, 0x50, dt['inertia'])


def build_preview(
    *,
    ir_root=None,
    reference_pack=None,
    plaintext_archive=None,
    out_dir=None,
    runtime_pack_path=None,
    model_profile: str = DEFAULT_MODEL_PROFILE,
    physics_profile: str = 'legacy',
    dealer_dialogue: bool = False,
    source_swatches: bool = False,
    source_wheel_shadows: bool = False,
    stock_records: bool = False,
    stock_parts: bool = False,
    native_states: bool = False,
    clean_wheels: bool = False,
    clean_bodies: bool = False,
    clean_images: bool = False,
    source_meter: bool = False,
    dealer_colors: bool = False,
    paired_tail: bool = False,
    source_tail: bool = False,
    wheel_maps: bool = False,
    source_proxies: bool = False,
    direct_projection: bool = False,
    wheel_plate: bool = False,
    source_lamps: bool = False,
    source_driver: bool = False,
    source_dimensions: bool = False,
    source_catalog: bool = False,
    source_lists: bool = False,
    source_running: bool = False,
    source_controls: bool = False,
    source_specs: bool = False,
    stock_custom: bool = False,
    preview_models: Optional[dict] = None,
    race_brakes: bool = False,
    factory_rows: bool = False,
    native_tail: bool = False,
    live_bindings: bool = False,
    stock_options: bool = False,
    lamp_scene: str = '',
    factory_paint: Optional[dict] = None,
    inline_streams: str = 'legacy',
    expansion=None,
    published_manifest=None,
) -> dict:
    if source_wheel_shadows and model_profile in ('standalone', 'wheel-probe'):
        raise ValueError('Source shadows need the native wheel programs')
    if physics_profile not in PHYSICS_PROFILES:
        raise ValueError(f'Unknown physics profile: {physics_profile}')
    if model_profile not in MODEL_PROFILES:
        raise ValueError(f'Unknown model profile: {model_profile}')
    cfg = get_config()
    out_dir = resolve_output(out_dir, cfg.build.dir, cfg, label='compile output')
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = get_pack(reference_pack, cfg, required=True)
    pack_cfg = pack.compile_gt7()
    maker_cfg = pack_cfg['new_manufacturer']
    maker_code = maker_cfg['maker_code']
    roles = pack_cfg['baseline_roles']
    car_keys = (roles['primary'], roles['new_manufacturer'])
    vehicles_pack = pack.vehicles()
    if ir_root is None:
        ir_root = cfg.ir.roots[0]
    ir_root = Path(ir_root)
    orig_gt_idx_sha = orig_eboot_sha = None
    try:
        orig_gt_idx_sha, orig_eboot_sha = binding_hashes(cfg)
    except ConfigError:
        if runtime_pack_path:
            raise

    print('1/6 Opening plaintext PVFS input & finding/validating disjoint BDZ MPH vacant slots...')
    vfs = open_plaintext_vfs(cfg, plaintext_archive)
    runtime = None
    if runtime_pack_path:
        from modkit.targets.gt7 import runtime_pack
        if not (wheel_maps and source_proxies and source_driver and source_meter and source_tail):
            raise ValueError('Stripped layouts require source geometry, materials, lights and driver')
        runtime = runtime_pack.load(runtime_pack_path, orig_gt_idx_sha, orig_eboot_sha)
    slots_cache_path = os.path.join(out_dir, 'vacant_slots_cache.json')
    alloc = _allocate_or_load_vacant_slots(vfs, slots_cache_path, pack)

    for label, code in (preview_models or {}).items():
        if (not factory_rows or not source_meter or label not in alloc or 'model_code' not in alloc[label]
                or len(code) != 8 or not code.isascii() or not code.isdigit()):
            raise ValueError('Invalid preview allocation')
        alloc[label] = dict(model_code=code, suffix_mode='core')
    maker_slug = alloc[maker_code]['slug']
    print(f'  Allocated vacant slots: new_maker={maker_slug!r}, '
          + ', '.join(f'{k}={alloc[k]["model_code"]} ({alloc[k]["suffix_mode"]})' for k in car_keys))

    print('2/6 Parsing GPB4 dmsdata archive & registering independent Dome manufacturer + GT5 cars...')
    raw_gpb = vfs.read_node(vfs.lookup(GPB_VFS_PATH)[2])
    gpb_hdr16, gpb_entries = gt7_dmsb_writer.parse_gpb4_full(raw_gpb)
    path_by_base = {p.rsplit('/', 1)[-1]: p for p, _ in gpb_entries}
    data_by_path = dict(gpb_entries)

    def open_ed(base_name: str) -> gt7_dmsb_writer.DmsbEditor:
        return gt7_dmsb_writer.DmsbEditor(data_by_path[path_by_base[base_name]], base_name)

    def save_ed(ed: gt7_dmsb_writer.DmsbEditor) -> None:
        data_by_path[path_by_base[ed.name]] = ed.serialize()

    ed_cc = open_ed('CarCodeList.dmsb')
    ed_cf = open_ed('CarFlags.dmsb')
    ed_na = open_ed('CAR_NAME_ALPHABET.dmsb')
    ed_nj = open_ed('CAR_NAME_JAPAN.dmsb')
    ed_ct = open_ed('CarType.dmsb')
    native_classes = None
    if source_running:
        native_classes = [frozenset(ed_ct.get_str(r, 8) for r in ed_ct.rows if r[off]) for off in (20, 21, 22)]
    ed_vc = open_ed('VARIATION_CARLIST.dmsb')
    ed_va = open_ed('VARIATION.dmsb') if source_swatches else None
    swatches = {}
    ed_eng = open_ed('ENGINE.dmsb')
    ed_ch = open_ed('CHASSIS.dmsb')
    ed_ge = open_ed('GEAR.dmsb')
    ed_su = open_ed('SUSPENSION.dmsb') if physics_profile != 'legacy' else None
    ed_lsd = open_ed('LSD.dmsb') if physics_profile in LSD_PROFILES else None
    running_gear = physics_profile in RUNNING_GEAR_PROFILES
    ed_br = open_ed('BRAKE.dmsb') if running_gear else None
    ed_dt = open_ed('DRIVETRAIN.dmsb') if running_gear else None
    ed_el = open_ed('EngineList.dmsb')
    if clean_images and not clean_bodies:
        raise ValueError('Texture cleanup needs audited body and wheel geometry')
    if clean_bodies and not (clean_wheels and inline_streams == 'both'):
        raise ValueError('Clean bodies require the complete inline stock profile')
    if clean_wheels and not (native_states and source_wheel_shadows):
        raise ValueError('Wheel cleanup requires native states and source shadows')
    if native_states and model_profile != 'canopy':
        raise ValueError('Native wheel states require the canopy profile')
    if stock_parts and not (stock_records and running_gear):
        raise ValueError('Stock parts require stock records and the GT5 running gear')
    ed_mu = open_ed('MUFFLER.dmsb') if stock_parts else None
    ed_tk = open_ed('TURBINEKIT.dmsb') if (stock_parts and 'TURBINEKIT.dmsb' in path_by_base) else None
    tk_initial_rows = len(ed_tk.rows) if ed_tk is not None else 0
    ed_aw = open_ed('ACTIVEWING.dmsb') if (stock_parts and 'ACTIVEWING.dmsb' in path_by_base) else None
    aw_initial_rows = len(ed_aw.rows) if ed_aw is not None else 0
    ed_epl = open_ed('EnginePartsList.dmsb')
    ed_pl = open_ed('PartsList.dmsb')
    ed_pcl = open_ed('PartsCategoryList.dmsb')
    ed_bop = open_ed('BoP.dmsb')
    ed_tuner = open_ed('TUNER.dmsb')
    ed_asb = open_ed('AsiaBrand.dmsb')
    ed_nw = open_ed('NormalWHEEL.dmsb')
    ed_mi = open_ed('MODEL_INFO.dmsb')
    if source_specs and (not stock_custom or physics_profile != 'gt5-performance'):
        raise ValueError('Source specs require the full stock performance profile')
    if stock_custom and not stock_options:
        raise ValueError('Independent customization requires stock options')
    if wheel_maps and not (native_states and clean_images and clean_wheels):
        raise ValueError('Source wheel maps require clean GT5 wheel states')
    if source_proxies and not (source_lamps and clean_bodies):
        raise ValueError('Generated hulls require clean source bodies')
    if direct_projection and not source_lamps:
        raise ValueError('Projection requires source lamp bounds')
    if wheel_plate and not (native_states and clean_wheels):
        raise ValueError('PLATE requires cleaned native wheel states')
    if source_lamps and not (source_driver and source_tail and not paired_tail):
        raise ValueError('Source lamp boxes require driver and active source tail profiles')
    if source_driver and not source_dimensions:
        raise ValueError('Source driver requires independent dimensions')
    if source_dimensions and not (source_catalog and stock_custom and source_meter and source_swatches and stock_parts):
        raise ValueError('Independent dimensions require catalog and custom references')
    if source_catalog and not (source_lists and physics_profile == 'gt5-performance'):
        raise ValueError('Independent catalog needs source lists, private audio and GT5 performance')
    if source_lists and not source_running:
        raise ValueError('Source lists require independent running gear')
    if source_lists:
        shared_parts = [open_ed(name+'.dmsb') for name in ('TIRE','BRAKECONTROLLER','CLUTCH','ASCC','TCSC')]
        tire_rows_before = len(shared_parts[0].rows)
    else:
        tire_rows_before = None
    if source_running and not source_controls:
        raise ValueError('Independent running gear needs source controls')
    if source_controls and not source_specs:
        raise ValueError('Source controls require stock specification rows')
    if source_controls:
        steer = open_ed('STEER.dmsb')
        side = open_ed('SIDE_BRAKE.dmsb')
    custom = open_ed('CARCUSTOM_INFO.dmsb') if stock_custom else None
    ed_ma = open_ed('MODEL_AERO.dmsb')
    ed_mr = open_ed('MODEL_ROLL_CAGE.dmsb')
    ed_mo = open_ed('MOTOR.dmsb')
    ed_pi = open_ed('PerformanceInfo.dmsb')

    # Check ID collisions before adding
    existing_car_ids = {ed_cc.u32(r, 0x00) for r in ed_cc.rows}
    existing_car_labels = {ed_cc.get_str(r, 0x08) for r in ed_cc.rows}
    for ckey in car_keys:
        cid_chk = int(vehicles_pack[ckey]['car_id'])
        lbl_chk = vehicles_pack[ckey]['target_label']
        if cid_chk in existing_car_ids or lbl_chk in existing_car_labels:
            raise RuntimeError(f'Car collision in official GT7 DB: id={cid_chk}, label={lbl_chk}')

    # Register the new manufacturer cleanly in TUNER & AsiaBrand.
    dome_ir_dir = ir_root / 'manufacturers' / maker_code
    dome_meta = json.loads((dome_ir_dir / 'manufacturer.json').read_text(encoding='utf-8'))
    maker_display_names = maker_cfg['display_names']
    asiabrand = maker_cfg['asiabrand']
    dome_tuner_id = max(ed_tuner.max_u32(0), 165) + 1
    mazda_tuner = bytearray(ed_tuner.rows[_find_row_idx(ed_tuner, 0x08, 'mazda')])
    ed_tuner.set_u32(mazda_tuner, 0x00, dome_tuner_id)
    ed_tuner.set_str(mazda_tuner, 0x08, maker_slug)
    ed_tuner.set_u32(mazda_tuner, 0x10, int(maker_cfg.get('tuner_country_id', 2)))
    ed_tuner.set_u32(mazda_tuner, 0x14, 1)
    ed_tuner.set_str(mazda_tuner, 0x18, maker_display_names['en'])
    ed_tuner.rows.append(mazda_tuner)

    existing_asb_ids = {ed_asb.u32(r, 0x00) for r in ed_asb.rows}
    dome_asb_id = 2021
    while dome_asb_id in existing_asb_ids:
        dome_asb_id += 1
    mazda_asb = bytearray(ed_asb.rows[_find_row_idx(ed_asb, 0x08, 'mazda')])
    ed_asb.set_u32(mazda_asb, 0x00, dome_asb_id)
    ed_asb.set_str(mazda_asb, 0x08, maker_slug)
    ed_asb.set_str(mazda_asb, 0x10, asiabrand['language'])
    ed_asb.set_str(mazda_asb, 0x18, asiabrand['region'])
    ed_asb.set_u32(mazda_asb, 0x20, int(asiabrand['country_code']))
    ed_asb.set_u32(mazda_asb, 0x24, int(asiabrand['order']))
    ed_asb.set_f64(mazda_asb, 0x28, float(asiabrand['lon']))
    ed_asb.set_f64(mazda_asb, 0x30, float(asiabrand['lat']))
    ed_asb.set_u32(mazda_asb, 0x38, int(asiabrand['year']))
    ed_asb.set_str(mazda_asb, 0x48, str(asiabrand.get('extra', '')))
    ed_asb.rows.append(mazda_asb)

    root = cfg.workspace.data / 'modkit'
    registry = json.loads((cfg.registry.dir / 'id_allocations.json').read_text(encoding='utf-8'))

    def vehicle(label):
        spec = load_vehicle(ir_root / 'gt5' / label, registry)
        return dict(spec, model_code=alloc[label]['model_code'], suffix_mode=alloc[label]['suffix_mode'])

    gt5_chassis = physics_profile in CHASSIS_PROFILES
    gt5_audio = gt5_chassis or physics_profile == 'gt5-audio'
    audio_payloads = [] if gt5_audio else None
    compile_cars = pack_cfg['cars']
    desc_mode = 'gt5_audio' if gt5_audio else ('estimated' if physics_profile != 'legacy' else 'legacy')

    def make_spec(ckey):
        loaded = vehicle(ckey)
        pdata = dict(compile_cars[ckey])
        bodies = pdata.pop('desc_bodies')
        dynamic_fields = pdata.pop('dynamic_fields', [])
        spec = {**loaded, **pdata}
        if 'maker_id' in dynamic_fields:
            spec['maker_id'] = dome_tuner_id
        prov = loaded['loc']['provenance_header']
        spec['desc'] = {
            'en': prov['en'] + ' ' + bodies[desc_mode]['en'],
            'cn': prov['zh_tw'] + ' ' + bodies[desc_mode]['cn'],
            'jp': prov['ja'] + ' ' + bodies[desc_mode]['jp'],
        }
        bank = vehicles_pack.get(ckey, {}).get('engine_refs', {}).get('sound_bank_id')
        if bank is not None:
            spec.setdefault('private_bank', bank)
        return spec

    car_specs = [make_spec(ckey) for ckey in car_keys]

    if expansion:
        expansion.register(car_specs, ed_cc, ed_tuner, open_ed, save_ed, registry)
    if physics_profile != 'legacy':
        for spec in car_specs:
            phys = spec['phys']
            if (not phys.get('suspension') or 'gear_count' not in phys['gear']
                    or (gt5_chassis and 'drag_coefficient' not in phys['chassis'])
                    or (gt5_chassis and 'front_toe_deg' not in phys['suspension'])
                    or (physics_profile in SPRING_PROFILES and 'front_spring_kgf_per_mm' not in phys['suspension'])
                    or (physics_profile in DAMPER_PROFILES and 'damper_adjusters' not in phys['suspension'])
                    or (ed_lsd is not None and not phys.get('lsd'))
                    or (running_gear and not phys.get('brake'))):
                raise ValueError('Re-export GT5 physics with python -m modkit.frontends.gt5.export_ir')

    for spec in car_specs:
        if (spec.get('preview_files') and spec.get('bbox_min') is not None
                and spec.get('bbox_max') is not None):
            # Precompiled source-generation models carry their own bounds;
            # no GT5-looking exterior GLB is required or permitted.
            chassis_offsets(spec['phys'])
            continue
        fz, rz, half_tf, half_tr = chassis_offsets(spec['phys'])
        ext_glb = os.path.join(spec['ir_dir'], 'geometry', 'exterior_hq.glb')
        mat_json = os.path.join(spec['ir_dir'], 'geometry', 'materials.json')
        buckets = mdl4_compiler.load_glb_buckets(
            ext_glb, mat_json, front_z=fz, rear_z=rz, half_tread_f=half_tf, half_tread_r=half_tr
        )
        all_pos = mdl4_compiler._merge_bucket_geometry(buckets)[0]
        spec['bbox_min'] = [float(x) for x in all_pos.min(axis=0).tolist()]
        spec['bbox_max'] = [float(x) for x in all_pos.max(axis=0).tolist()]

    next_eng_id = ed_eng.max_u32(0) + 1
    next_ch_id = ed_ch.max_u32(0) + 1
    next_ge_id = ed_ge.max_u32(0) + 1
    next_el_id = max(ed_el.max_u32(0), ed_pl.max_u32(0)) + 1
    next_epl_id = ed_epl.max_u32(0) + 1
    next_pcl_id = ed_pcl.max_u32(0) + 1
    next_bop_id = ed_bop.max_u32(0) + 1
    next_cf_id = max(ed_cf.max_u32(0), 1200) + 1
    next_mi_id = ed_mi.max_u32(0) + 1
    next_pi_id = ed_pi.max_u32(0) + 1
    existing_ma_ids = {ed_ma.u32(r, 0x00) for r in ed_ma.rows}
    existing_mr_ids = {ed_mr.u32(r, 0x00) for r in ed_mr.rows}

    if paired_tail and not source_tail:
        raise ValueError('Paired lamps need the source tail profile')
    if source_tail and not race_brakes:
        raise ValueError('Source tail requires track brake states')
    if race_brakes and not factory_rows:
        raise ValueError('Track-only braking requires the factory row profile')
    if factory_rows and (inline_streams != 'both' or not dealer_colors or lamp_scene or not clean_bodies):
        raise ValueError('Factory rows require the full palette and the original drawing program')
    if native_tail and not live_bindings:
        raise ValueError('Native tail requires live material validation')
    if live_bindings and not (lamp_scene and clean_bodies and stock_options):
        raise ValueError('Live binding cleanup requires stock options, lamp states and geometry cleanup')
    if lamp_scene and not dealer_colors:
        raise ValueError('Lamp test requires the audited palette profile')
    if dealer_colors and (factory_paint != {} or not clean_images):
        raise ValueError('Dealer colors require clean images and unmodified factory defaults')
    if factory_paint is not None:
        if not source_swatches or model_profile not in ('wheel-states', 'race-wheel-v2', 'canopy'):
            raise ValueError('Factory paint needs source swatches and canopy body support')
        if set(factory_paint) - {s['ir_key'] for s in car_specs}:
            raise ValueError('Unknown GT5 paint target')
        from modkit.frontends.gt5.variation import default_variation
        from modkit.frontends.gt5 import factory_paint as factory
        for spec in car_specs:
            if spec.get('preview_files'):
                continue
            palette = json.loads((Path(spec['ir_dir']) / 'variations.json').read_text(encoding='utf-8'))
            spec['paint_index'] = factory_paint.get(spec['ir_key'], default_variation(palette['items']))
            spec['dealer_colors'] = dealer_colors and palette['count'] > 1
            spec['lock_palette'] = live_bindings or factory_rows
            spec['paint_inputs'] = {}
            for mode in ('hq', 'race'):
                inputs, report = factory.load(spec['ir_dir'], spec['paint_index'], mode)
                spec['paint_inputs'][mode] = inputs
                (out_dir / f"{spec['ir_key']}-{mode}-paint.json").write_text(
                    json.dumps(report, indent=2), encoding='utf-8')
    if stock_records:
        widths = stock_import.width_map(ed_nw)
    for idx_c, spec in enumerate(car_specs):
        if not source_dimensions:
            dlbl = spec['donor_label']
            dmc = spec['donor_mc']
        lbl = spec['label']
        cid = spec['car_id']
        mc = spec['model_code']

        if not source_catalog:
            base_cc = ed_cc.rows[_find_row_idx(ed_cc, 0x08, dlbl)]
        if stock_records:
            base_cf = stock_import.blank(ed_cf, 48)
            base_na = stock_import.blank(ed_na, 40)
            base_nj = stock_import.blank(ed_nj, 40)
            base_bop = stock_import.blank(ed_bop, 64)
            base_mo = stock_import.blank(ed_mo, 176)
            base_nw = stock_import.make_wheel(ed_nw, spec, widths)
        else:
            base_cf = ed_cf.rows[_find_row_idx(ed_cf, 0x08, f'cf_{dlbl}')]
            base_na = ed_na.rows[_find_row_idx(ed_na, 0x08, dlbl)]
            base_nj = ed_nj.rows[_find_row_idx(ed_nj, 0x08, dlbl)]
            base_bop = ed_bop.rows[_find_row_idx(ed_bop, 0x08, f'bp_{dlbl}')]
            base_nw = [r for r in ed_nw.rows if ed_nw.u32(r, 0x00) == 100000000 + int(dmc)][0]
        base_ct = (stock_import.vehicle_type(ed_ct, spec['phys']) if source_specs
                   else ed_ct.rows[_find_row_idx(ed_ct, 0x08, dlbl)])
        if not source_dimensions:
            base_eng = ed_eng.rows[_find_row_idx(ed_eng, 0x10, dlbl)]
        if stock_parts:
            base_el, base_epl = stock_import.engine_lists(spec, ed_mu, ed_el, ed_epl, tk=ed_tk)
        else:
            base_el = ed_el.rows[_find_row_idx(ed_el, 0x08, f'el_{dlbl}')]
            base_epl = ed_epl.rows[_find_row_idx(ed_epl, 0x08, f'epl_{dlbl}')]
        if source_lists:
            base_pl, base_pcl = stock_import.stock_lists(spec, ed_pl, ed_pcl, *shared_parts)
            base_ch = (stock_import.chassis_base(ed_ch, spec, native_classes) if source_dimensions
                       else ed_ch.rows[_find_row_idx(ed_ch, 8, f'ch_{dlbl}_a')])
        else:
            base_pl = ed_pl.rows[_find_row_idx(ed_pl, 0x08, f'dt_pt_{dlbl}')]
            base_pcl = ed_pcl.rows[_find_row_idx(ed_pcl, 0x08, f'pcl_{dlbl}')]
            base_ch_id = ed_pl.u32(base_pl, 0x24)
            base_ch = [r for r in ed_ch.rows if ed_ch.u32(r, 0x00) == base_ch_id][0]
        if not stock_records:
            base_mo = [r for r in ed_mo.rows if ed_mo.u32(r, 0x00) == base_ch_id][0]
        if source_specs:
            base_ge = stock_import.transmission(ed_ge, spec['phys']['gear'],
                                                gt4_raw=spec['phys'].get('gt4_raw'))
        else:
            base_ge_id = ed_pl.u32(base_pl, 0x2C)
            base_ge = next(r for r in ed_ge.rows if ed_ge.u32(r, 0x00) == base_ge_id)
        base_mi = (stock_import.model_base(ed_mi, ed_cc, spec['phys'], native_classes) if source_dimensions
                   else ed_mi.rows[_find_row_idx(ed_mi, 0x08, dmc)])

        eng_id = next_eng_id + idx_c
        ch_id = next_ch_id + idx_c
        ge_id = next_ge_id + idx_c
        el_id = next_el_id + idx_c
        epl_id = next_epl_id + idx_c
        pcl_id = next_pcl_id + idx_c
        bop_id = next_bop_id + idx_c
        cf_id = next_cf_id + idx_c
        mi_id = next_mi_id + idx_c
        nw_id = 100000000 + int(mc)

        # ENGINE
        spec["independent_audio"] = source_dimensions
        if source_specs:
            r_eng = stock_import.combustion_engine(ed_eng, spec['phys']['engine'])
            # Only the sound container layout still comes from the tested GT7 bank.
            if not source_dimensions:
                ed_eng.set_u32(r_eng, 0x244, ed_eng.u32(base_eng, 0x244))
        else:
            r_eng = bytearray(base_eng)
        _apply_engine_from_ir(
            ed_eng, r_eng, eng_id, f'en_{lbl}_a', lbl, *spec['eng_meta'], spec['phys']['engine']
        )
        if gt5_audio or physics_profile == 'gt5-v2-rpm':
            spec['engine_refs'] = _apply_engine_references(
                ed_eng, r_eng, spec, vfs, audio_payloads, runtime,
            )
        ed_eng.rows.append(r_eng)

        # CHASSIS & MOTOR
        r_ch = bytearray(base_ch)
        _apply_chassis_from_ir(ed_ch, r_ch, ch_id, f'ch_{lbl}_a', spec['phys']['chassis'])
        ed_ch.set_str(r_ch, 0x10, lbl)

        r_mo = bytearray(base_mo)
        ed_mo.set_u32(r_mo, 0x00, ch_id)
        ed_mo.set_str(r_mo, 0x08, f'mo_{lbl}_a')
        ed_mo.set_str(r_mo, 0x10, lbl)
        ed_mo.rows.append(r_mo)

        # GEAR
        r_ge = bytearray(base_ge)
        _apply_gear_from_ir(ed_ge, r_ge, ge_id, f'ge_{lbl}_a', spec['phys']['gear'], physics_profile)
        ed_ge.set_str(r_ge, 0x10, lbl)
        ed_ge.rows.append(r_ge)

        # EngineList & EnginePartsList
        r_el = bytearray(base_el)
        ed_el.set_u32(r_el, 0x00, el_id)
        ed_el.set_str(r_el, 0x08, f'el_{lbl}')
        ed_el.set_u32(r_el, 0x10, eng_id)
        ed_el.set_u32(r_el, 0x14, ch_id)
        ed_el.rows.append(r_el)

        r_epl = bytearray(base_epl)
        ed_epl.set_u32(r_epl, 0x00, epl_id)
        ed_epl.set_str(r_epl, 0x08, f'epl_{lbl}')
        ed_epl.set_u32(r_epl, 0x10, el_id)
        ed_epl.set_u32(r_epl, 0x14, eng_id)
        ed_epl.set_u32(r_epl, 0x18, ch_id)
        ed_epl.rows.append(r_epl)

        # NormalWHEEL
        r_nw = bytearray(base_nw)
        ed_nw.set_u32(r_nw, 0x00, nw_id)
        ed_nw.set_str(r_nw, 0x08, lbl)
        ed_nw.set_u32(r_nw, 0x10, cid)
        ed_nw.set_u32(r_nw, 0x14, int(mc))
        ed_nw.set_str(r_nw, 0x58, lbl)
        if not stock_records:
            override = compile_cars.get(spec['ir_key'], {}).get('wheel_overrides', {})
            for off, val in override.get('u32', {}).items():
                ed_nw.set_u32(r_nw, int(off, 16), int(val))
            for off, val in override.get('f32', {}).items():
                struct.pack_into('<f', r_nw, int(off, 16), float(val))
        ed_nw.rows.append(r_nw)

        # PartsList -> links new chassis, gear, NormalWHEEL, and el_id
        r_pl = bytearray(base_pl)
        ed_pl.set_u32(r_pl, 0x00, el_id)
        ed_pl.set_str(r_pl, 0x08, f'dt_pt_{lbl}')
        ed_pl.set_u32(r_pl, 0x24, ch_id)
        ed_pl.set_u32(r_pl, 0x2C, ge_id)
        ed_pl.set_u32(r_pl, 0x48, nw_id)

        # PartsCategoryList
        r_pcl = bytearray(base_pcl)
        ed_pcl.set_u32(r_pcl, 0x00, pcl_id)
        ed_pcl.set_str(r_pcl, 0x08, f'pcl_{lbl}')
        ed_pcl.set_u32(r_pcl, 0x48, ch_id)
        ed_pcl.set_u32(r_pcl, 0x4C, epl_id)
        ed_pcl.set_u32(r_pcl, 0x60, ge_id)
        if ed_su is not None:
            _install_gt5_suspension(ed_su, lbl, spec['phys'], r_ch, r_pl, r_pcl,
                                    physics_profile=physics_profile, source_running=source_running)
            if spec['phys']['gear']['auto_set']:
                # Stock adjustable six-speed cars have no alternate gear
                # entries. In particular, do not offer 787B five-speed kits.
                struct.pack_into('<4i', r_pcl, 0x64, -1, -1, -1, -1)
        if ed_lsd is not None:
            _install_gt5_rear_lsd(ed_lsd, lbl, spec['phys'], r_pl, r_pcl, source_lists=source_lists)
        if running_gear:
            _install_running_gear(lbl, spec['phys'], r_ch, r_pl, r_pcl, ed_br, ed_dt, native_classes)
        if stock_parts:
            stock_import.stock_categories(r_pl, r_pcl)
        if source_controls:
            spec['controls'] = stock_import.source_controls(spec, steer, side, r_pl, r_pcl)
        if ed_aw is not None:
            aw_id = stock_import.active_wing_row(ed_aw, spec['phys'], ch_id, lbl)
            if aw_id is not None:
                ed_pl.set_u32(r_pl, 0x68, aw_id)
                ed_pcl.set_u32(r_pcl, 0xF0, aw_id)
        ed_ch.rows.append(r_ch)
        ed_pl.rows.append(r_pl)
        ed_pcl.rows.append(r_pcl)

        # BoP
        r_bop = bytearray(base_bop)
        ed_bop.set_u32(r_bop, 0x00, bop_id)
        ed_bop.set_str(r_bop, 0x08, f'bp_{lbl}')
        ed_bop.rows.append(r_bop)

        # CarFlags (Brand Central showroom + purchase enabled)
        r_cf = bytearray(base_cf)
        ed_cf.set_u32(r_cf, 0x00, cf_id)
        ed_cf.set_str(r_cf, 0x08, f'cf_{lbl}')
        r_cf[0x14] = 1
        ed_cf.rows.append(r_cf)

        # CarCodeList
        r_cc = (stock_import.catalog_row(ed_cc, spec['phys'], ed_eng.u32(r_eng, 0x244))
                if source_catalog else bytearray(base_cc))
        ed_cc.set_u32(r_cc, 0x00, cid)
        ed_cc.set_str(r_cc, 0x08, lbl)
        ed_cc.set_u32(r_cc, 0x10, el_id)
        ed_cc.set_u32(r_cc, 0x14, pcl_id)
        ed_cc.set_u32(r_cc, 0x18, cf_id)
        ed_cc.set_u32(r_cc, 0x1C, spec['year'])
        ed_cc.set_u32(r_cc, 0x20, spec['country_id'])
        ed_cc.set_u32(r_cc, 0x24, spec['maker_id'])
        ed_cc.set_u32(r_cc, 0x34, bop_id)
        ed_cc.set_u32(r_cc, 0x38, spec['price'])
        ed_cc.rows.append(r_cc)

        # CAR_NAME_ALPHABET & CAR_NAME_JAPAN
        r_na = bytearray(base_na)
        ed_na.set_u32(r_na, 0x00, cid)
        ed_na.set_str(r_na, 0x08, lbl)
        ed_na.set_str(r_na, 0x20, spec['names']['en_short'])
        ed_na.rows.append(r_na)

        r_nj = bytearray(base_nj)
        ed_nj.set_u32(r_nj, 0x00, cid)
        ed_nj.set_str(r_nj, 0x08, lbl)
        ed_nj.set_str(r_nj, 0x20, spec['names']['jp_short'])
        ed_nj.rows.append(r_nj)

        # CarType & VARIATION_CARLIST
        r_ct = bytearray(base_ct)
        ed_ct.set_u32(r_ct, 0x00, cid)
        ed_ct.set_str(r_ct, 0x08, lbl)
        ed_ct.rows.append(r_ct)

        if ed_va is not None:
            swatches[lbl] = dealer_paint.register(ed_va, ed_vc, spec, dealer_slots=pack.dealer_slots())
        else:
            # Retain byte-for-byte reproducibility of pre-swatches overlays.
            r_vc = bytearray(ed_vc.rows[_find_row_idx(ed_vc, 0x08, dlbl)])
            ed_vc.set_u32(r_vc, 0x00, cid)
            ed_vc.set_str(r_vc, 0x08, lbl)
            ed_vc.set_str(r_vc, 0x10, mc)
            ed_vc.set_u32(r_vc, 0x18, 1)
            for slot_off in range(0x20, 0x38, 4):
                ed_vc.set_u32(r_vc, slot_off, 0xFFFFFFFF)
            r_vc[0x21C] = 1
            for b_off in range(0x21D, 0x224):
                r_vc[b_off] = 0
            ed_vc.rows.append(r_vc)

        # MODEL_INFO (map car_id at +0x10, model_code string at +0x08, & filtered asymmetric GT5 bounds in meters)
        r_mi = bytearray(base_mi)
        ed_mi.set_u32(r_mi, 0x00, mi_id)
        ed_mi.set_str(r_mi, 0x08, mc)
        ed_mi.set_u32(r_mi, 0x10, cid)
        bmin, bmax = spec['bbox_min'], spec['bbox_max']
        ed_mi.set_f64(r_mi, 0x18, float(bmax[0] - bmin[0]))
        ed_mi.set_f64(r_mi, 0x20, float(bmax[1]))
        ed_mi.set_f64(r_mi, 0x28, abs(float(bmin[2])))
        ed_mi.set_f64(r_mi, 0x30, abs(float(bmax[2])))
        if stock_custom:
            stock_import.bind_stock_customization(custom, r_mi, cid)
        ed_mi.rows.append(r_mi)

        # MODEL_AERO & MODEL_ROLL_CAGE
        if stock_options:
            stock_import.register_options(ed_ma, ed_mr, spec, existing_ma_ids, existing_mr_ids)
        else:
            for r_orig in [r for r in ed_ma.rows if ed_ma.get_str(r, 0x20) == dmc]:
                r_new = bytearray(r_orig)
                orig_id = ed_ma.u32(r_orig, 0x00)
                cand_id = cid * 1000 + (orig_id % 1000)
                while cand_id in existing_ma_ids:
                    cand_id += 1
                existing_ma_ids.add(cand_id)
                ed_ma.set_u32(r_new, 0x00, cand_id)
                ed_ma.set_str(r_new, 0x08, ed_ma.get_str(r_orig, 0x08).replace(dlbl, lbl))
                ed_ma.set_u32(r_new, 0x18, cid)
                ed_ma.set_str(r_new, 0x20, mc)
                ed_ma.rows.append(r_new)

            for r_orig in [r for r in ed_mr.rows if ed_mr.get_str(r, 0x20) == dmc]:
                r_new = bytearray(r_orig)
                orig_id = ed_mr.u32(r_orig, 0x00)
                cand_id = cid * 1000 + (orig_id % 1000)
                while cand_id in existing_mr_ids:
                    cand_id += 1
                existing_mr_ids.add(cand_id)
                ed_mr.set_u32(r_new, 0x00, cand_id)
                ed_mr.set_str(r_new, 0x08, ed_mr.get_str(r_orig, 0x08).replace(dlbl, lbl))
                ed_mr.set_u32(r_new, 0x18, cid)
                ed_mr.set_str(r_new, 0x20, mc)
                ed_mr.rows.append(r_new)

        # Every estimated field is written below. Generate the tire keys directly.
        if physics_profile == 'gt5-performance':
            entries = [(f'{cid}_{t}_{t}', bytearray(ed_pi.row_size)) for t in sorted(performance.TIRES, key=lambda t: f'{t}_')]
        else:
            donor_cid = ed_cc.u32(base_cc, 0)
            entries = [(ed_pi.get_str(r, 8).replace(str(donor_cid), str(cid), 1), bytearray(r))
                       for r in ed_pi.rows if ed_pi.get_str(r, 24) == dlbl]
        for new_pi_key, r_pi in entries:
            ed_pi.set_u32(r_pi, 0x00, next_pi_id)
            next_pi_id += 1
            ed_pi.set_str(r_pi, 0x08, new_pi_key)
            ed_pi.set_u32(r_pi, 0x10, cid)
            ed_pi.set_str(r_pi, 0x18, lbl)
            ed_pi.rows.append(r_pi)

    if physics_profile == 'gt5-performance':
        performance_report = performance.apply(car_specs, ed_ch, ed_eng, ed_dt, ed_br, ed_su, ed_pi)
    else:
        performance_report = None
    if source_lists and len(shared_parts[0].rows) != tire_rows_before:
        save_ed(shared_parts[0])
    if source_controls:
        save_ed(steer)
        save_ed(side)
    if stock_custom:
        save_ed(custom)
    if running_gear:
        save_ed(ed_br)
        save_ed(ed_dt)
    for ed in (
        ed_cc, ed_cf, ed_na, ed_nj, ed_ct, ed_vc, ed_eng, ed_ch, ed_ge,
        ed_el, ed_epl, ed_pl, ed_pcl, ed_bop, ed_tuner, ed_asb, ed_nw, ed_mi, ed_ma, ed_mr,
        ed_mo, ed_pi,
    ):
        save_ed(ed)
    if ed_su is not None:
        save_ed(ed_su)
    if ed_lsd is not None:
        save_ed(ed_lsd)
    if ed_va is not None:
        save_ed(ed_va)
    if ed_mu is not None:
        save_ed(ed_mu)
    if ed_tk is not None and len(ed_tk.rows) != tk_initial_rows:
        save_ed(ed_tk)
    if ed_aw is not None and len(ed_aw.rows) != aw_initial_rows:
        save_ed(ed_aw)
    introductions = dealer_intros.register(open_ed, save_ed, car_specs, RTEXT_LANGS, pack=pack) if dealer_dialogue else {}
    if expansion and hasattr(expansion, 'after_tables'):
        expansion.after_tables(open_ed, save_ed)

    new_gpb_entries = [(p, data_by_path[p]) for p, _ in gpb_entries]
    new_gpb_bytes = gt7_dmsb_writer.build_gpb4(new_gpb_entries, gpb_hdr16)

    print('3/6 Building structured localization patch (us / cn / tw / jp)...')
    update_payloads: List[Tuple[str, bytes]] = [(GPB_VFS_PATH, new_gpb_bytes)]
    localization = LocalizationPatch(RTEXT_LANGS)
    tnn_names = maker_cfg['tuner_names']
    profile = maker_cfg['brandcentral_profile']
    tuner_sort = maker_cfg.get('tuner_sort', '')
    for lang in RTEXT_LANGS:
        ed_com = localization.editor(lang, 'common')
        ed_com.upsert('TunerName', f'TNN_{maker_slug}', tnn_names[lang])
        ed_com.upsert('TunerName', f'TNN_SORT_{maker_slug}', tuner_sort)
        for field, value in zip(('HeadOffice', 'Founder', 'EstablishmentDate'), profile[lang]):
            ed_com.upsert('BrandCentralMuseum', maker_slug.upper() + '_' + field, value)
        if expansion:
            expansion.localize(ed_com, lang)
        for category, key, text in introductions.get(lang, ()):
            ed_com.upsert(category, key, text)
        name_lang = 'en' if lang == 'us' else ('cn' if lang in ('cn', 'tw') else lang)
        for spec in car_specs:
            lbl = spec['label']
            short = spec['names'][f'{name_lang}_short']
            lng = spec['names'][f'{name_lang}_long']
            ed_com.upsert('CarNameAR', f'CNA_{lbl}', short)
            ed_com.upsert('CarNameShort', f'CNS_{lbl}', short)
            ed_com.upsert('CarNameLong', f'CNL_{lbl}', lng)

        ed_dsc = localization.editor(lang, 'car_description')
        dkey = 'en' if lang == 'us' else ('cn' if lang in ('cn', 'tw') else lang)
        for spec in car_specs:
            lbl = spec['label']
            catch = spec['desc'].get(lang, spec['desc'][dkey])
            ed_dsc.upsert('DescriptionCatch', f'DSC_{lbl}', catch)
            ed_dsc.upsert('DescriptionLong', f'DSL_{lbl}', spec.get('histories', {}).get(lang, catch))

    print('4/6 Compiling real GT5 Dome brand logos & GT5 3D MDL4/CAR5 models + thumbnails...')
    new_payloads: List[Tuple[str, bytes]] = list(audio_payloads or [])

    dome_png = os.path.join(str(dome_ir_dir), dome_meta['logos']['L']['file'])
    dome_logos = logo_compiler.compile_brand_logos_from_png(
        vfs, maker_slug, dome_png, template_slug=maker_cfg.get('logo_template', 'mazda'),
        include_2k=maker_cfg.get('include_2k', True), orange_only=True
    )
    for lp, lb in sorted(dome_logos.items()):
        new_payloads.append((lp, lb))

    # Load shader runtime sources (car/0001/0102) & Brand Central 73_00 thumbnail template
    tmpl_body = runtime['hq/body'] if runtime else vfs.read_node(vfs.lookup('car/0001/0102/hq/body')[2])
    tmpl_race_body = runtime['race/body'] if runtime else vfs.read_node(vfs.lookup('car/0001/0102/race/body')[2])
    tmpl_body_sep = None
    if model_profile != 'standalone' and inline_streams != 'both':
        if any(spec['suffix_mode'] != 'with_hq_sepdat' for spec in car_specs):
            raise ValueError('Round #10 bodies require reserved hq/body.sepdat paths for both cars')
        tmpl_body_sep = vfs.read_node(vfs.lookup('car/0001/0102/hq/body.sepdat')[2])
    tmpl_wheel = runtime['hq/wheel'] if runtime else vfs.read_node(vfs.lookup('car/0001/0102/hq/wheel')[2])
    tmpl_rwheel = runtime['race/wheel'] if runtime else vfs.read_node(vfs.lookup('car/0001/0102/race/wheel')[2])
    tmpl_thumb_73 = runtime['thumbnail'] if runtime else vfs.read_node(vfs.lookup('car/0328/0001/thumbnail/73_00.img')[2])

    compiled_reports: Dict[str, dict] = {}
    if expansion:
        new_payloads.extend(expansion.logos.items())
        if getattr(expansion, 'shared_payloads', None):
            new_payloads.extend(expansion.shared_payloads.items())
    for spec in car_specs:
        refresh = expansion and expansion.refresh_standard and 'preview_files' not in spec
        if expansion and not refresh:
            expansion.add_models(spec, new_payloads, compiled_reports)
            continue
        mc = spec['model_code']
        car_dir = f'car/{mc[:4]}/{mc[4:]}'
        ir_dir = spec['ir_dir']
        fz, rz, half_tf, half_tr = chassis_offsets(spec['phys'])
        ext_glb = os.path.join(ir_dir, 'geometry', 'exterior_hq.glb')
        whl_glb = os.path.join(ir_dir, 'geometry', 'wheel_hq.glb')
        mat_json = os.path.join(ir_dir, 'geometry', 'materials.json')

        atlas = None
        body_profile = 'canopy' if model_profile in ('race-wheel-v2', 'wheel-states') else model_profile
        if body_profile in ('textured', 'ground', 'ground-v2', 'canopy', 'race-wheel'):
            ext_glb = os.path.join(ir_dir, 'geometry', 'exterior_textured.glb')
            if not os.path.isfile(ext_glb):
                raise FileNotFoundError(f'Re-export GT5 IR to generate {ext_glb}')
            atlas = BodyAtlas(Path(ext_glb).parent, spec['label'], profile=body_profile,
                              factory=spec.get('paint_inputs', {}).get('hq'))
        if refresh:
            atlas.source_root,atlas.axles = ir_dir,spec['stock_axles']
        if source_lamps:
            atlas.routes = []
        if spec.get('dealer_colors'):
            atlas.factory_rows = factory_rows
            atlas.selector = spec['paint_inputs']['hq'][1][:, :, 1]
        if lamp_scene:
            atlas.night, atlas.brake_states = lamp_scene == 'night', {}
        body_args = (ext_glb, mat_json, fz, rz, half_tf, half_tr)
        style = spec['paint_style']
        if model_profile == 'standalone':
            comp_body, bstats = mdl4_builder.build_standalone_body_mdl4(tmpl_body, *body_args, paint_style=style)
            comp_race_body, rbstats = mdl4_builder.build_standalone_body_mdl4(
                tmpl_race_body, *body_args, paint_style=style, is_race=True,
            )
        else:
            comp_body, bstats = mdl4_compiler.compile_body_mdl4(
                tmpl_body, *body_args, paint_style=style, collapse_interior=model_profile != 'round10', atlas=atlas,
            )
            # Keep the tested race atlas and its UV packing byte-identical.
            if atlas and (atlas.canopy or factory_paint is not None):
                atlas = BodyAtlas(Path(ext_glb).parent, spec['label'], profile='ground-v2',
                                  factory=spec.get('paint_inputs', {}).get('race'))
            if spec.get('dealer_colors'):
                atlas.factory_rows = factory_rows
                atlas.selector = spec['paint_inputs']['race'][1][:, :, 1]
            if refresh:
                atlas.source_root,atlas.axles = ir_dir,spec['stock_axles']
            if lamp_scene or race_brakes:
                atlas.night, atlas.brake_states = lamp_scene == 'night', {}
            if native_tail or source_tail:
                atlas.native_tail = True
                atlas.source_tail = source_tail
                atlas.paired_tail = paired_tail
            comp_race_body, rbstats = mdl4_compiler.compile_race_body_mdl4(
                tmpl_race_body, *body_args, paint_style=style,
                suppress_race_patches=model_profile != 'round10' and spec.get('suppress_race_patches', False),
                inset_race_proxies=model_profile != 'round10',
                atlas=atlas,
            )
        if clean_bodies:
            for source, data, stats, hq in ((tmpl_body, comp_body, bstats, True),
                                            (tmpl_race_body, comp_race_body, rbstats, False)):
                if source_proxies:
                    data = mdl4_compiler.build_body_proxies(data, stats, hq, root=ir_dir)
                start = mdl4_builder.extract_shader_runtime(source)['old_gpu_code_start']
                result, stats['geometry_cleanup'] = mdl4_compiler.retire_body_geometry(
                    source, data, start, hq=hq)
                # Factory palettes reclaim the unused p150 arrays themselves.
                if live_bindings or (source_tail and (not hq or source_lamps) and not spec.get('dealer_colors')):
                    result, stats['live_materials'] = mdl4_compiler.retain_live_bindings(result, stats)
                if hq:
                    comp_body = result
                else:
                    comp_race_body = result
        if inline_streams in ('race', 'both'):
            comp_race_body, meta = mdl4_compiler.retire_body_streams(
                comp_race_body, car_dir + '/race/body', hq=False)
            rbstats.update(meta)
        if inline_streams == 'both':
            comp_body, meta = mdl4_compiler.retire_body_streams(comp_body, car_dir + '/hq/body', hq=True)
            bstats.update(meta)
        if factory_rows and spec.get('dealer_colors'):
            def color_body(data, stats, level):
                colors = [factory.load(ir_dir, i, level)[0][2] for i in swatches[spec['label']]['indices']]
                return mdl4_compiler.install_factory_rows(data, stats, colors, level == 'hq')
            comp_body = color_body(comp_body, bstats, 'hq')
            comp_race_body = color_body(comp_race_body, rbstats, 'race')
        if lamp_scene or race_brakes:
            from modkit.targets.gt7 import stock_states
            if lamp_scene:
                comp_body, bstats['brake'] = stock_states.install_switch(comp_body, True)
            states = rbstats.get('light_states',{})
            comp_race_body, rbstats['brake'] = stock_states.install_switch(
                comp_race_body, False, marker_var=states['variable'] if 'night_marker' in states else None)
        if model_profile in ('standalone', 'wheel-probe'):
            comp_wheel, wstats = mdl4_builder.build_standalone_hq_wheel_mdl4(tmpl_wheel, whl_glb)
        else:
            comp_wheel, wstats = mdl4_compiler.compile_wheel_mdl4(
                tmpl_wheel, whl_glb, source_shadows=source_wheel_shadows)
        if model_profile in ('race-wheel', 'race-wheel-v2', 'wheel-states'):
            state_path = None
            if model_profile == 'wheel-states':
                state_path = os.path.join(ir_dir, 'geometry', 'states', 'wheel', 'race',
                                          spec['phys']['model_code'] + '.glb')
            comp_rwheel, rwstats = mdl4_builder.build_standalone_race_wheel_mdl4(
                tmpl_rwheel, whl_glb, native_passes=model_profile != 'race-wheel', state_path=state_path,
            )
        else:
            state_path = os.path.join(ir_dir, 'geometry', 'states', 'wheel', 'race',
                                      spec['phys']['model_code'] + '.glb') if native_states else None
            comp_rwheel = mdl4_compiler.compile_race_wheel_mdl4(tmpl_rwheel, whl_glb, state_path=state_path)
            rwstats = {'mode': 'native-states' if native_states else 'compat', 'output_size': len(comp_rwheel)}

        if direct_projection:
            from modkit.targets.gt7 import stock_states
            comp_race_body = stock_states.brake_projection(comp_race_body)
        if wheel_plate:
            from modkit.targets.gt7 import stock_states
            comp_rwheel = stock_states.wheel_plate(comp_rwheel)
        if clean_wheels:
            def clean(template, compiled, stats):
                start = mdl4_builder.extract_shader_runtime(template)['old_gpu_code_start']
                result, stats['geometry_cleanup'] = mdl4_compiler.retire_wheel_geometry(template, compiled, start)
                return result
            comp_wheel = clean(tmpl_wheel, comp_wheel, wstats)
            comp_rwheel = clean(tmpl_rwheel, comp_rwheel, rwstats)
        if clean_images:
            retire = mdl4_compiler.retire_unused_car_images
            comp_body = retire(comp_body, car_dir + '/hq/body', bstats)
            comp_race_body = retire(comp_race_body, car_dir + '/race/body', rbstats)
            comp_wheel = retire(comp_wheel, car_dir + '/hq/wheel', wstats)
            comp_rwheel = retire(comp_rwheel, car_dir + '/race/wheel', rwstats)

        if wheel_maps:
            from modkit.targets.gt7.wheel_surfaces import bind
            comp_wheel = bind(comp_wheel, ir_dir, 'hq', wstats, include_discs=bool(refresh))
            comp_rwheel = bind(comp_rwheel, ir_dir, 'race', rwstats, include_discs=bool(refresh))
        if refresh:
            # Retain the validated driving position, cameras and brake boxes.
            comp_info = expansion.payload(expansion.previous, car_dir+'/info')
            if 'lit' in rbstats.get('light_states',{}).get('draws',{}):
                from modkit.targets.gt7.source_lights import bind_head_geometry
                comp_info = bind_head_geometry(comp_info,comp_race_body,rbstats['light_states'])
                rbstats['derived_head_boxes'] = True
        else:
            donor_info_raw = runtime['info'] if runtime else vfs.read_node(vfs.lookup(f'car/{spec["info_template_vfs_dir"]}/info')[2])
            comp_info = mdl4_compiler.compile_car5_info(
                donor_info_raw,
                bstats['bbox_min'],
                bstats['bbox_max'],
                fz,
                rz,
                spec['tire_d'],
                driver_pos=None if source_driver else spec['driver_pos'],
                seat_dy=0 if source_driver else spec['seat_dy'],
                driver_blk_dy=0 if source_driver else spec['driver_blk_dy'],
                source_dir=Path(ir_dir) if source_driver else None,
            )
            if source_lamps:
                comp_info = mdl4_compiler.source_tail_boxes(comp_info, comp_race_body, rbstats['brake'])
        if source_meter:
            inventory = json.loads((Path(ir_dir) / 'source_inventory.json').read_text(encoding='utf-8'))
            if not clean_bodies or any(p.startswith('car/meter/') for p in inventory['files']):
                raise ValueError('Meter omission requires an inactive cockpit and no GT5 meter')
        thumb_png = os.path.join(ir_dir, 'media', 'thumbnail_gt7_1200x776.png')
        thumb_73 = logo_compiler.compile_thumbnail_73_img(tmpl_thumb_73, thumb_png)
        thumb_jpg = _encode_jpeg_1200x776(thumb_png)

        new_payloads.append((f'{car_dir}/hq/body', comp_body))
        if tmpl_body_sep is not None:
            new_payloads.append((f'{car_dir}/hq/body.sepdat', tmpl_body_sep))
        new_payloads.append((f'{car_dir}/race/body', comp_race_body))
        new_payloads.append((f'{car_dir}/hq/wheel', comp_wheel))
        new_payloads.append((f'{car_dir}/race/wheel', comp_rwheel))
        new_payloads.append((f'{car_dir}/info', comp_info))
        if not source_meter:
            meter = vfs.read_node(vfs.lookup(f'car/{spec["donor_vfs_dir"]}/meter')[2])
            new_payloads.append((f'{car_dir}/meter', meter))
        new_payloads.append((f'{car_dir}/thumbnail/73_00.img', thumb_73))
        new_payloads.append((f'{car_dir}/thumbnail/used_00.jpg', thumb_jpg))

        if refresh:
            for name, payload in new_payloads:
                if name.startswith(car_dir+'/') and name.endswith(('/body','/wheel')):
                    expansion.rebuilt[name] = hashlib.sha256(payload).hexdigest()
        compiled_reports[spec['label']] = {
            'car_id': spec['car_id'],
            'model_code': mc,
            'vfs_dir': car_dir,
            'hq_mode': bstats['mode'],
            'body': bstats,
            'race_body': rbstats,
            'wheel': wstats,
            'race_wheel': rwstats,
            'stock_tires': spec.get('stock_tires'),
            'stock_axles': spec.get('stock_axles'),
            'engine_refs': spec.get('engine_refs'),
            'controls': spec.get('controls'),
            'suffix_mode': 'with_hq_sepdat' if tmpl_body_sep is not None else 'core',
        }
        print(
            f'  Compiled {spec["label"]} [{model_profile}]: mc={mc}, hq={bstats["output_size"]:,}B ({bstats["total_tris"]} tris), '
            f'race={rbstats["output_size"]:,}B, wheel={wstats["wheel_tris"]} tris'
        )

    print('5/6 Writing plaintext PVFS preview & localization patch...')
    previews = {}
    if preview_models:
        payloads = dict(new_payloads)
        occupied = {vfs_writer.mph_slot_index(vfs, path)[0] for path in payloads}
        for spec in car_specs:
            if spec['ir_key'] not in preview_models:
                continue
            label = spec['label']
            folder = compiled_reports[label]['vfs_dir'] + '/thumbnail/'
            report = previews[label] = {'aliases': {}, 'unavailable': []}
            for fmt in ('73_%02d.img', 'used_%02d.jpg'):
                base = folder + (fmt % 0)
                for i in range(1, len(swatches[label]['indices'])):
                    path = folder + (fmt % i)
                    slot, used = vfs_writer.mph_slot_index(vfs, path)
                    if used or slot in occupied:
                        report['unavailable'].append(path)
                        continue
                    occupied.add(slot)
                    report['aliases'][path] = base
                    new_payloads.append((path, payloads[base]))

    # Partition payloads into node updates (existing paths) and inserts. The
    # original public PVFS base supplies the graph/occupancy; new payloads are
    # placed in new plain volumes.
    all_new = {}
    for path, data in new_payloads:
        all_new[path.lower()] = data
    updates, inserts = {}, {}
    for path, data in update_payloads:
        key = path.lower()
        if vfs.lookup(key) is None:
            inserts[key] = data
        else:
            updates[key] = data
    for path, data in all_new.items():
        if vfs.lookup(path) is not None:
            updates[path] = data
        else:
            inserts[path] = data
    regular = {p: d for p, d in {**updates, **inserts}.items() if not p.startswith('carsound/gtes2/')}
    race = {p: d for p, d in {**updates, **inserts}.items() if p.startswith('carsound/gtes2/')}
    nodes = {}
    volume_payloads = []
    volume_index = len(vfs.volumes)
    if regular:
        image, vol_nodes = vfs_writer.build_delta_vol(regular, volume_index=volume_index)
        nodes.update(vol_nodes)
        volume_payloads.append(('gt98.raw', image))
        volume_index += 1
    if race:
        image, vol_nodes = vfs_writer.build_delta_vol(race, volume_index=volume_index)
        nodes.update(vol_nodes)
        volume_payloads.append(('gt97.raw', image))
    update_meta = {p.lower(): nodes[p.lower()] for p in updates}
    insert_meta = {p.lower(): nodes[p.lower()] for p in inserts}
    extra_volumes = tuple(pvfs.VolumeEntry(out_dir / 'preview' / name, len(image))
                          for name, image in volume_payloads)
    preview_dir = out_dir / 'preview'
    preview_dir.mkdir(parents=True, exist_ok=True)
    result = vfs_writer.patch_index(vfs, updates=update_meta, inserts=insert_meta, extra_volumes=extra_volumes)
    index_path = preview_dir / 'gt.pvfs'
    with ExitStack() as rollback:
        for name, image in volume_payloads:
            target = preview_dir / name
            stream = target.open('xb')
            rollback.callback(stream.close)
            rollback.callback(target.unlink, missing_ok=True)
            stream.write(image)
        stream = index_path.open('xb')
        rollback.callback(stream.close)
        rollback.callback(index_path.unlink, missing_ok=True)
        stream.write(result.to_bytes())
        rollback.pop_all()
    check = pvfs.GT7Vfs.open(index_path)
    if check.node_count != vfs.node_count + len(insert_meta):
        raise ValueError('Unexpected preview node count')
    alloc_slots = {}
    for path in inserts:
        hit = check.lookup(path)
        if hit is None:
            raise IOError(f'Preview readback failed: {path}')
        if hashlib.sha256(check.read_node(hit.node)).hexdigest() != hashlib.sha256(inserts[path]).hexdigest():
            raise IOError(f'Preview readback failed: {path}')
        alloc_slots[path] = vfs_writer.mph_slot_index(vfs, path)[0]
    for path in updates:
        hit = check.lookup(path)
        if hit is None or check.read_node(hit.node) != updates[path]:
            raise IOError(f'Preview update readback failed: {path}')

    patch_path = out_dir / 'localization_patch.json'
    patch_path.write_text(json.dumps(localization.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')

    print('6/6 Writing shop catalog and build manifest...')
    shop_source = cfg.rygt.shop_catalog
    if shop_source is None:
        raise ConfigError('rygt.shop_catalog is not configured; needed to build the shop catalog from its .bak')
    base_bak = Path(str(shop_source) + '.bak')
    if not base_bak.is_file():
        raise ConfigError(f'base shop catalog backup not found: {base_bak}')
    base_shop = json.loads(base_bak.read_text(encoding='utf-8'))
    shop = build_shop_catalog(
        base_shop,
        [(1998 + i, spec['label'], spec['price'], spec['year']) for i, spec in enumerate(car_specs)],
    )
    shop_out = out_dir / 'shop_catalog_1710.json'
    shop_out.write_text(json.dumps(shop, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'shop_catalog_1710.json.bak').write_bytes(base_bak.read_bytes())

    manifest = {
        'public_layer': True,
        'model_profile': model_profile,
        'physics_profile': physics_profile,
        'performance_estimate': performance_report,
        'dealer_intros': dealer_dialogue,
        'source_swatches': swatches,
        'source_wheel_shadows': source_wheel_shadows,
        'stock_records': stock_records,
        'wheel_binding': 'vehicle',
        'stock_parts': stock_parts,
        'native_states': native_states,
        'clean_wheels': clean_wheels,
        'clean_bodies': clean_bodies,
        'clean_images': clean_images,
        'source_meter': source_meter,
        'dealer_colors': dealer_colors,
        'paired_tail': paired_tail,
        'source_tail': source_tail,
        'bounded_uniforms': True,
        'runtime_pack_sha256': _sha256_file(runtime_pack_path) if runtime else None,
        'wheel_maps': wheel_maps,
        'source_proxies': source_proxies,
        'direct_projection': direct_projection,
        'wheel_plate': wheel_plate,
        'source_lamps': source_lamps,
        'source_driver': source_driver,
        'source_dimensions': source_dimensions,
        'source_catalog': source_catalog,
        'source_lists': source_lists,
        'source_running': source_running,
        'source_controls': source_controls,
        'source_specs': source_specs,
        'stock_custom': stock_custom,
        'preview_aliases': previews,
        'race_brakes': race_brakes,
        'factory_rows': factory_rows,
        'native_tail': native_tail,
        'live_bindings': live_bindings,
        'stock_options': stock_options,
        'lamp_scene': lamp_scene,
        'factory_paint': factory_paint,
        'inline_streams': inline_streams,
        'orig_gt_idx_sha256': orig_gt_idx_sha,
        'orig_eboot_sha256': orig_eboot_sha,
        'dome_manufacturer': {
            'tuner_id': dome_tuner_id,
            'asiabrand_id': dome_asb_id,
            'slug': maker_slug,
            'logo_paths': sorted(dome_logos.keys()),
        },
        'cars': compiled_reports,
        'inserted_vfs_slots': alloc_slots,
        'pvfs': {
            'format': 'PVFS',
            'index': 'preview/gt.pvfs',
            'volumes': ['preview/' + name for name, _ in volume_payloads],
            'index_sha256': _sha256_file(index_path),
            'volume_sha256': {name: hashlib.sha256(image).hexdigest() for name, image in volume_payloads},
            'index_bytes': index_path.stat().st_size,
            'volume_bytes': sum(len(image) for _, image in volume_payloads),
        },
        'localization_patch': {
            'file': 'localization_patch.json',
            'format': localization.format,
            'sha256': _sha256_file(patch_path),
        },
        'shop_catalog': {
            'file': 'shop_catalog_1710.json',
            'sha256': _sha256_file(shop_out),
        },
    }
    if expansion:
        manifest['batch_run'] = expansion.run_id
        if expansion.rebuilt:
            manifest['rebuilt_models'] = expansion.rebuilt
        manifest['lotus_manufacturer'] = expansion.brand
        if getattr(expansion, 'brands', None):
            manifest['imported_manufacturers'] = expansion.brands
    manifest_path = out_dir / 'deploy_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f"DONE! Plaintext PVFS preview: {index_path.name} ({index_path.stat().st_size:,} B), "
          f"inserted={len(alloc_slots)} paths, localization patch={patch_path.name}")
    return manifest

def main(argv=None) -> None:
    from modkit.targets.gt7 import runtime_pack
    parser = argparse.ArgumentParser(description='Compile configured GT5 IR bundles into a plaintext GT7 preview.')
    parser.add_argument('--ir-root', type=Path, help='IR root containing gt5/, manufacturers/ (default: first ir.roots entry)')
    parser.add_argument('--reference-pack', help='local non-public reference pack directory')
    parser.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS GT7 input')
    parser.add_argument('--out', '--build-dir', dest='out_dir', type=Path,
                        help='output directory for manifest/PVFS/localization patch/shop JSON')
    parser.add_argument('--published-manifest', type=Path, help='existing baseline manifest (reference only)')
    parser.add_argument('--model-profile', choices=MODEL_PROFILES, default=DEFAULT_MODEL_PROFILE,
                        help='model profile (compat default; see docs for profiles)')
    parser.add_argument('--physics-profile', choices=PHYSICS_PROFILES, default='legacy',
                        help='physics profile (legacy default; gt5-* profiles import GT5 parameters)')
    parser.add_argument('--dealer-intros', action='store_true',
                        help='Enable Brand Central and Used Cars introductions from the pack.')
    parser.add_argument('--source-swatches', action='store_true',
                        help='Use GT5 variation 1 for the available _00 dealer preview.')
    parser.add_argument('--source-wheel-shadows', action='store_true',
                        help='Use GT5 rim geometry for the four showroom wheel shadow passes.')
    parser.add_argument('--preview-model', action='append', default=[], metavar='LABEL=MODEL')
    parser.add_argument('--paired-tail', action='store_true')
    parser.add_argument('--source-tail', action='store_true')
    parser.add_argument('--prepare-runtime', help='write a runtime layout archive from the plaintext PVFS input')
    parser.add_argument('--runtime-pack')
    parser.add_argument('--wheel-maps', action='store_true')
    parser.add_argument('--source-proxies', action='store_true')
    parser.add_argument('--direct-projection', action='store_true')
    parser.add_argument('--wheel-plate', action='store_true')
    parser.add_argument('--source-lamps', action='store_true')
    parser.add_argument('--source-driver', action='store_true')
    parser.add_argument('--source-dimensions', action='store_true')
    parser.add_argument('--source-catalog', action='store_true')
    parser.add_argument('--source-lists', action='store_true')
    parser.add_argument('--source-running', action='store_true')
    parser.add_argument('--source-controls', action='store_true')
    parser.add_argument('--source-specs', action='store_true')
    parser.add_argument('--stock-custom', action='store_true')
    parser.add_argument('--race-brakes', action='store_true')
    parser.add_argument('--factory-rows', action='store_true')
    parser.add_argument('--native-tail', action='store_true')
    parser.add_argument('--live-bindings', action='store_true')
    parser.add_argument('--stock-options', action='store_true')
    parser.add_argument('--lamp-scene', choices=('day', 'night'), default='',
                        help='Diagnostic fixed GT5 lighting geometry with a native BRAKE switch.')
    parser.add_argument('--dealer-colors', action='store_true',
                        help='Experimental native paint pass and GT5 dealer palette.')
    parser.add_argument('--source-meter', action='store_true',
                        help='Omit the optional cockpit display for GT5 cars without meter assets.')
    parser.add_argument('--clean-images', action='store_true',
                        help='Retire unused car texture slots after mesh cleanup.')
    parser.add_argument('--clean-bodies', action='store_true',
                        help='Remove hidden body draws and retire template geometry outside live proxy passes.')
    parser.add_argument('--clean-wheels', action='store_true',
                        help='Retire unused original vertex and index bytes in both wheel containers.')
    parser.add_argument('--native-states', action='store_true',
                        help='Pack GT5 MODEL and BLUR into native outer and inner wheel formats.')
    parser.add_argument('--stock-parts', action='store_true',
                        help='Build stock exhaust lists and remove alternate chassis parts.')
    parser.add_argument('--stock-records', action='store_true',
                        help='Source GT5 WHEEL sizes and build fresh flags, names, neutral BoP and motor rows.')
    parser.add_argument('--factory-paint', nargs='*', metavar='LABEL=INDEX',
                        help='Bake one source paint per vehicle. Defaults to the GT5 factory selection.')
    parser.add_argument('--inline-streams', choices=('legacy', 'race', 'both'), default='legacy',
                        help='Retire unused external texture bindings in compatibility bodies.')
    args = parser.parse_args(argv)
    cfg = get_config()
    if args.prepare_runtime:
        vfs = open_plaintext_vfs(cfg, args.plaintext_archive)
        runtime_pack.prepare(vfs, args.prepare_runtime, *binding_hashes(cfg))
        return
    selections = None
    if args.factory_paint is not None:
        selections = {}
        for value in args.factory_paint:
            key, _, index = value.partition('=')
            if not index.isdecimal() or int(index) < 1 or key in selections:
                parser.error('Expected unique LABEL=INDEX with a positive GT5 index')
            selections[key] = int(index)
    preview_models = {}
    for value in args.preview_model:
        if '=' not in value:
            parser.error('Expected LABEL=MODEL for --preview-model')
        key, code = value.split('=', 1)
        preview_models[key] = code
    build_preview(
        ir_root=args.ir_root, reference_pack=args.reference_pack,
        plaintext_archive=args.plaintext_archive, out_dir=args.out_dir,
        runtime_pack_path=Path(args.runtime_pack) if args.runtime_pack else None,
        model_profile=args.model_profile, physics_profile=args.physics_profile,
        dealer_dialogue=args.dealer_intros, source_swatches=args.source_swatches,
        source_wheel_shadows=args.source_wheel_shadows, stock_records=args.stock_records,
        factory_paint=selections, inline_streams=args.inline_streams, stock_parts=args.stock_parts,
        native_states=args.native_states, clean_wheels=args.clean_wheels,
        clean_bodies=args.clean_bodies, clean_images=args.clean_images, source_meter=args.source_meter,
        dealer_colors=args.dealer_colors, lamp_scene=args.lamp_scene, stock_options=args.stock_options,
        live_bindings=args.live_bindings, native_tail=args.native_tail, factory_rows=args.factory_rows,
        race_brakes=args.race_brakes, stock_custom=args.stock_custom,
        source_specs=args.source_specs, source_tail=args.source_tail, paired_tail=args.paired_tail,
        source_controls=args.source_controls, source_running=args.source_running,
        source_lists=args.source_lists, source_catalog=args.source_catalog,
        source_dimensions=args.source_dimensions, source_driver=args.source_driver,
        source_lamps=args.source_lamps, direct_projection=args.direct_projection,
        wheel_plate=args.wheel_plate, source_proxies=args.source_proxies, wheel_maps=args.wheel_maps,
        preview_models=preview_models or None,
        published_manifest=args.published_manifest,
    )


if __name__ == '__main__':
    main()
