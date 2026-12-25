# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Construct stock records from GT5 SpecDB and GT7 table layouts."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import median
import struct

from modkit.frontends.gt5.specdb import decode_gtdb, parse_gtid


@lru_cache(maxsize=4)
def source_table(root, name):
    inventory = json.loads((root / 'source_inventory.json').read_text(encoding='utf-8'))
    def source(ext):
        key = inventory['specdb'] + '/' + name + '.' + ext
        path = root / 'source' / key
        if hashlib.sha256(path.read_bytes()).hexdigest() != inventory['files'][key]['sha256']:
            raise ValueError(f'Stale GT5 {key}')
        return path
    return dict(decode_gtdb(source('dbt'))[0]), parse_gtid(source('idi'))


def wheel_table(root):
    return source_table(root, 'WHEEL')


GT4_TUCKED_TIRE_SET_BASE = 940
GT4_TUCKED_TIRE_MATERIAL_BASE = 9400
GT4_TUCKED_TIRE_MODEL_ID = 23
GT4_TUCKED_TIRE_MARGIN_MM = 12.0
GT4_TUCKED_TIRE_WIDTH_DELTA = -0.92
GT4_NEUTRAL_LIP_MM = 18
# GT7's procedural tire uses a byte-sized rim radius (max 25.5 in). Fixed-wheel
# and oversized GT4 wheels (>=26 in or NoChangeWheel=1) keep explicit outer
# diameter for physics and use an invisible zero-mesh tire 4LDM (derived from
# native m0023) together with a wheel-swap lock (+0x54=0). The TIRE_MATERIAL
# profile remains a safe native-like envelope (never near-zero f20/f28, which
# blows up the crown Bezier control point into multi-meter cylinders) as a
# belt-and-suspenders guard for shadow/depth passes.
GT4_CLAMPED_TIRE_RIM_IN = 25.0
GT4_INVISIBLE_TIRE_SET_ID = 940
GT4_INVISIBLE_TIRE_MATERIAL_ID = 9400
GT4_SAFE_TIRE_SHAPE = (0.92, 0.80, 0.85, 0.56, 0.0, 0.722, 0.277)
GT4_INVISIBLE_TIRE_PROFILE = (
    float(GT4_NEUTRAL_LIP_MM), GT4_TUCKED_TIRE_WIDTH_DELTA,
) + GT4_SAFE_TIRE_SHAPE
GT4_TIRE_MATERIAL_DONOR_FAMILY = 27  # native row 125 +0x04 (model id is +0x10=23)


def gt4_uses_invisible_tire(phys: dict) -> bool:
    """True when a GT4 car locks stock wheels or exceeds GT7's 25-inch rim byte."""
    if not phys or 'gt4_raw' not in phys:
        return False
    car = phys['gt4_raw'].get('car') or {}
    if int(car.get('NoChangeWheel') or 0) == 1:
        return True
    return any(rim > 25.0 for rim, _, _, _ in gt4_wheel_specs_from_physics(phys))


def gt4_tucked_tire_lip_mm(rim_in: float, diameter_mm: float) -> int:
    """Return the procedural profile lip, independent of the wheel bead."""
    if rim_in > 25.0:
        return GT4_NEUTRAL_LIP_MM
    eff_rim_r = float(rim_in) * 25.4 / 2.0
    outer_r = float(diameter_mm) / 2.0
    return max(0, int(round(outer_r - eff_rim_r - GT4_TUCKED_TIRE_MARGIN_MM)))


def gt4_tire_profile(rim_in: float, diameter_mm: float) -> tuple[float, ...]:
    """Return the nine TIRE_MATERIAL floats at +0x18 for one GT4 axle."""
    lip = gt4_tucked_tire_lip_mm(rim_in, diameter_mm)
    return (float(lip), GT4_TUCKED_TIRE_WIDTH_DELTA) + GT4_SAFE_TIRE_SHAPE


def verify_tire_material_profile(
    profile, *, rim_in: float, outer_diameter_mm: float, section_width_mm: float,
) -> float:
    """Reject out-of-envelope tire profiles that blow up the crown Bezier arc."""
    import math
    if len(profile) != 9 or not all(math.isfinite(float(v)) for v in profile):
        raise ValueError(f'Invalid TIRE_MATERIAL profile length/values: {profile!r}')
    bead, f1c, f20, f24, f28 = (float(profile[i]) for i in range(5))
    if not (18.0 <= bead <= 500.0):
        raise ValueError(f'GT4 TIRE_MATERIAL bead {bead} outside [18, 500]')
    if not (-0.95 <= f1c <= 0.20):
        raise ValueError(f'GT4 TIRE_MATERIAL f1c {f1c} outside [-0.95, 0.20]')
    if not (0.45 <= f20 <= 0.96):
        raise ValueError(f'GT4 TIRE_MATERIAL f20 {f20} outside [0.45, 0.96]')
    if not (0.50 <= f24 <= 0.98):
        raise ValueError(f'GT4 TIRE_MATERIAL f24 {f24} outside [0.50, 0.98]')
    if not (0.40 <= f28 <= 0.995):
        raise ValueError(f'GT4 TIRE_MATERIAL f28 {f28} outside [0.40, 0.995]')
    r_rim = min(float(rim_in), GT4_CLAMPED_TIRE_RIM_IN) * 0.0127
    r_out = float(outer_diameter_mm) * 0.0005
    sidewall = max(0.0, r_out - r_rim)
    dx = 0.0005 * (1.0 + f1c) * float(section_width_mm) * f24
    dy = (1.0 - f28) * (1.0 - f20) * sidewall
    if dx <= 1e-4:
        raise ValueError(f'GT4 TIRE_MATERIAL crown dx too small: {dx}')
    bulge = 0.5 * dy * dy / dx
    if bulge > 0.10:
        raise ValueError(
            f'GT4 TIRE_MATERIAL crown Bezier bulge {bulge:.4f} m exceeds 0.10 m limit'
        )
    return bulge


def gt4_wheel_bead_mm(rim_in: float, diameter_mm: float) -> int:
    """The clamped profile starts at the wheel's unshifted bead."""
    return 0 if rim_in > 25.0 else gt4_tucked_tire_lip_mm(rim_in, diameter_mm)


def gt4_tucked_tire_ids(rim_in: float, diameter_mm: float) -> tuple[int, int, int]:
    """Return ``(lip_mm, tire_set_id, tire_material_id)`` for one GT4 axle."""
    lip = gt4_tucked_tire_lip_mm(rim_in, diameter_mm)
    if not (0 <= lip <= 500):
        raise ValueError(f'GT4 tucked tire lip offset out of range: {lip} mm')
    return (lip, GT4_TUCKED_TIRE_SET_BASE + lip, GT4_TUCKED_TIRE_MATERIAL_BASE + lip)


def gt4_wheel_specs_from_physics(phys: dict) -> list[tuple[float, float, float, float]]:
    """Decode ``(rim_in, aspect, width_mm, diameter_mm)`` axles from GT4 physics."""
    raw = phys['gt4_raw']
    car = raw.get('car') or {}
    result = []
    for name in ('FRONTTIRE', 'REARTIRE'):
        tire = (raw.get('tires', {}).get(name) or {}).get('tiresize') or {}
        code = int(tire.get('diameter') or 0)
        fixed_wheel = False
        if 90 <= code <= 255:
            rim = code / 10.0
        elif 0 < code < 50 and int(car.get('NoChangeWheel') or 0):
            # Fixed-wheel GT4 cars encode the rim diameter directly in
            # whole inches. The 1886 Daimler/Benz carriages use 34-45 inch
            # spoked wheels whose overall diameter exceeds the native GT7
            # road-car range; keep the source diameter in the float fields.
            # GeneralFlags differs on these bodies (5 while CAR4 flags are
            # 12), so gate the interpretation on NoChangeWheel here.
            rim = float(code)
            fixed_wheel = True
        else:
            raise ValueError(f'Unresolved GT4 rim diameter code {code}')
        aspect = float(tire.get('flatness') or 0) * 5.0
        width = float(tire.get('width') or 0) * 5.0
        diameter = round(25.4 * rim + 0.02 * aspect * width, 2)
        max_diameter = 1300.0 if fixed_wheel else 1000.0
        if not (rim.is_integer() and aspect > 0 and width > 0
                and 400 <= diameter <= max_diameter):
            raise ValueError(f'Unsupported GT4 TIRESIZE dimensions: {diameter} mm')
        result.append((rim, aspect, width, diameter))
    return result

SPECIAL_NATIVE_TIRES = {
    # Native GT7 X2014 Standard uses RACING_03_SOFT for gt5p_f1_07.
    'gt5p_f1_07': 'RACING_03_SOFT',
}


def engine_lists(spec, mu, el, epl, tk=None):
    """Build a stock exhaust and two sparse GT7 lists, with no upgrade IDs."""
    if (mu.row_size, el.row_size, epl.row_size) != (104, 72, 200):
        raise ValueError('Unsupported GT7 stock exhaust layout')
    root = Path(spec['ir_dir'])
    manifest = json.loads((root / 'source_inventory.json').read_text(encoding='utf-8'))
    kind = 0
    turbine_raw = None
    tk_cat = 0
    source_parts = None
    if 'gt6_raw' in spec['phys']:
        source_parts = spec['phys']['gt6_raw']
    elif 'gt4_raw' in spec['phys']:
        source_parts = spec['phys']['gt4_raw'].get('parts') or {}
    if source_parts is not None:
        gen = 'GT6' if 'gt6_raw' in spec['phys'] else 'GT4'
        mu_raw = (source_parts.get('MUFFLER') or {})
        if mu_raw and mu_raw.get('category') is not None:
            raw_kind = int(mu_raw['category'])
            if raw_kind not in (0, 1, 2, 3):
                raise ValueError(f'Unsupported {gen} MUFFLER category {raw_kind}')
            kind = raw_kind
            spec['muffler'] = {'status': 'mapped', 'category': raw_kind}
        else:
            spec['muffler'] = {'status': 'missing', 'category': 0}
    else:
        shared = root.parents[1] / 'shared' / 'gt5' / manifest['patch_sha256']
        rows, labels = source_table(shared, 'MUFFLER')
        key = spec['phys']['default_part_ids'].get('19')
        stock_label = 'mu_' + manifest['orig_label'] + '_a'
        if key is not None:
            if labels.get(key) != stock_label:
                raise ValueError('GT5 stock muffler identity mismatch')
            a, b, c, reserved, kind, x, y, z = struct.unpack('>4H4B', rows[key])
            if (a, b, c, reserved, x, y, z) != (100, 100, 100, 0, 0, 0, 0) or kind not in (0, 3):
                raise ValueError('Unsupported GT5 stock muffler')
        elif stock_label in labels.values():
            raise ValueError('GT5 muffler lacks a default part reference')
        tk_key = spec['phys'].get('default_part_ids', {}).get('15')
        if tk_key is not None:
            tk_rows, tk_labels = source_table(shared, 'TURBINEKIT')
            label = tk_labels.get(tk_key)
            if label == 'na':
                pass
            elif label != 'tk_' + manifest['orig_label'] + '_a':
                raise ValueError('GT5 stock turbine identity mismatch')
            else:
                raw = tk_rows[tk_key]
                if len(raw) != 21 or raw[10] not in (0, 1, 2, 3) or not (raw[11] or raw[12]):
                    raise ValueError('Unsupported GT5 stock turbine row')
                turbine_raw = raw
                tk_cat = int(raw[10])
        else:
            _, tk_labels = source_table(shared, 'TURBINEKIT')
            if 'tk_' + manifest['orig_label'] + '_a' in tk_labels.values():
                raise ValueError('GT5 turbine lacks a default part reference')
    row = bytearray(mu.row_size)
    mid = mu.max_u32(0) + 1
    mu.set_u32(row, 0, mid)
    mu.set_str(row, 8, f"mu_{spec['label']}_a")
    mu.set_str(row, 16, spec['label'])
    mu.set_u32(row, 24, 21000 + kind)
    struct.pack_into('<3d', row, 32, 1, 1, 1)
    mu.set_u32(row, 80, kind)
    mu.set_f64(row, 88, 1.0)
    mu.rows.append(row)
    engine = bytearray(el.row_size)
    parts = bytearray(epl.row_size)
    engine[0x18:0x44] = b'\xff' * 44
    parts[0x1c:0xc4] = b'\xff' * 168
    el.set_u32(engine, 0x2c, mid)
    epl.set_u32(parts, 0x7c + 4 * kind, mid)
    if tk is not None and source_parts is not None:
        tk_raw = source_parts.get('TURBINEKIT') or {}
        if tk_raw and (float(tk_raw.get('wastegate') or 0) > 0 or float(tk_raw.get('boost1') or 0) > 0):
            if tk.row_size != 112:
                raise ValueError('Unsupported GT7 stock turbine layout')
            tk_cat = int(tk_raw.get('category') or 0)
            if not (0 <= tk_cat <= 4):
                raise ValueError(f'Unsupported GT6 TURBINEKIT category {tk_cat}')
            trow = bytearray(tk.row_size)
            tid = tk.max_u32(0) + 1
            tk.set_u32(trow, 0, tid)
            tk.set_str(trow, 8, f"tk_{spec['label']}_a")
            tk.set_str(trow, 16, spec['label'])
            tk.set_u32(trow, 0x18, 17000 + tk_cat)
            tk.set_u32(trow, 0x1c, 0)
            tk.set_f64(trow, 0x20, float(tk_raw.get('wastegate') or 0) / 10.0)
            tk.set_f64(trow, 0x28, float(tk_raw.get('boost1') or 0) / 10.0)
            tk.set_f64(trow, 0x30, float(tk_raw.get('peakrpm1') or 0) * 100.0)
            tk.set_f64(trow, 0x38, float(tk_raw.get('response1') or 0) / 10.0)
            tk.set_f64(trow, 0x40, float(tk_raw.get('boost2') or 0) / 10.0)
            tk.set_f64(trow, 0x48, float(tk_raw.get('peakrpm2') or 0) * 100.0)
            tk.set_f64(trow, 0x50, float(tk_raw.get('response2') or 0) / 10.0)
            tk.rows.append(trow)
            el.set_u32(engine, 0x28, tid)
            epl.set_u32(parts, 0x64 + 4 * tk_cat, tid)
    elif tk is not None and turbine_raw is not None:
        if tk.row_size != 112:
            raise ValueError('Unsupported GT7 stock turbine layout')
        trow = bytearray(tk.row_size)
        tid = tk.max_u32(0) + 1
        tk.set_u32(trow, 0, tid)
        tk.set_str(trow, 8, f"tk_{spec['label']}_a")
        tk.set_str(trow, 16, spec['label'])
        tk.set_u32(trow, 0x18, 17000 + tk_cat)
        tk.set_u32(trow, 0x1c, 0)
        for pos, value, scale in (
            (0x20, turbine_raw[11], 0.1), (0x28, turbine_raw[12], 0.1),
            (0x30, turbine_raw[13], 100.0), (0x38, turbine_raw[14], 0.1),
            (0x40, turbine_raw[15], 0.1), (0x48, turbine_raw[16], 100.0),
            (0x50, turbine_raw[17], 0.1),
        ):
            tk.set_f64(trow, pos, float(value) * scale)
        tk.rows.append(trow)
        el.set_u32(engine, 0x28, tid)
        epl.set_u32(parts, 0x64 + 4 * tk_cat, tid)
    # Preserve the native list footer independently of optional part IDs.
    epl.set_u32(parts, 0xc4, 5)
    return engine, parts


def stock_categories(parts, categories):
    """Keep the installed part only in confirmed GT7 category ranges."""
    if (len(parts), len(categories)) != (112, 248):
        raise ValueError('Unsupported GT7 part category layout')
    for offset, first, count in ((0x10, 0x10, 5), (0x2c, 0x60, 5),
                                 (0x30, 0x74, 5), (0x34, 0x8c, 4)):
        active = struct.unpack_from('<I', parts, offset)[0]
        slots = struct.unpack_from(f'<{count}I', categories, first)
        if active == 0xffffffff or slots.count(active) != 1:
            raise ValueError(f'Missing stock part at {offset:#x}')
        categories[first:first + count * 4] = b'\xff' * (count * 4)
        struct.pack_into('<I', categories, first + slots.index(active) * 4, active)


def wheel_specs(root):
    root = Path(root)
    phys = json.loads((root / 'physics.json').read_text(encoding='utf-8'))
    gt6_wheel = (phys.get('gt6_raw') or {}).get('WHEEL')
    if gt6_wheel:
        result = []
        for prefix in ('Front', 'Rear'):
            rim = float(gt6_wheel[f'{prefix}Diameter']) / 10.0
            aspect = float(gt6_wheel[f'{prefix}Aspect'])
            width = float(gt6_wheel[f'{prefix}Width'])
            diameter = round(25.4 * rim + 0.02 * aspect * width, 2)
            if not (rim.is_integer() and aspect > 0 and width > 0 and 400 <= diameter <= 1000):
                raise ValueError('Unsupported GT6 WHEEL dimensions')
            result.append((rim, aspect, width, diameter))
        return result
    if 'gt4_raw' in phys:
        return gt4_wheel_specs_from_physics(phys)
    manifest = json.loads((root / 'source_inventory.json').read_text(encoding='utf-8'))
    shared = root.parents[1] / 'shared' / 'gt5' / manifest['patch_sha256']
    wheels, labels = wheel_table(shared)
    cid = phys['car_id']
    row = wheels[cid]
    if labels[cid] != manifest['orig_label']:
        raise ValueError('GT5 WHEEL label mismatch')
    return decode_wheel(row, manifest['model_code'])


def decode_wheel(row, model_code):
    if len(row) != 32 or struct.unpack_from('>I', row)[0] != int(model_code):
        raise ValueError('GT5 WHEEL identity mismatch')
    result = []
    for offset in (12, 22):
        rim, aspect, width = struct.unpack_from('>3H', row, offset)
        rim, aspect, width = rim / 10, aspect * 5, width * 5
        diameter = round(25.4 * rim + 0.02 * aspect * width, 2)
        if not (rim.is_integer() and aspect and width and 400 <= diameter <= 1000):
            raise ValueError('Unsupported GT5 WHEEL dimensions')
        result.append((rim, aspect, width, diameter))
    return result


def width_map(editor):
    # GT5 WHEEL has tire dimensions but no confirmed rim width in inches.
    # Use the most frequent native GT7 width for the same section, across axles.
    counts = {}
    for row in editor.rows:
        for j in range(2):
            size = struct.unpack_from('<f', row, 0x24 + j * 12)[0]
            width = struct.unpack_from('<f', row, 0x60 + j * 4)[0]
            if width > 0:
                counts.setdefault(size, Counter())[width] += 1
    return {size: sorted(freq, key=lambda w: (-freq[w], w))[0] for size, freq in counts.items()}


def write_wheel_sizes(row, axles):
    for i, (rim, aspect, width, _) in enumerate(axles):
        struct.pack_into('<3f', row, 0x1C + 12 * i, rim, aspect, width)


def make_wheel(editor, spec, widths):
    if editor.row_size != 616:
        raise ValueError('Unsupported NormalWHEEL layout')
    axles = wheel_specs(spec['ir_dir'])
    row = bytearray(editor.row_size)
    editor.set_u32(row, 0x18, 1)
    editor.set_u32(row, 0x54, 0x101)
    editor.set_u32(row, 0x1DC, 0xFFFFFFFF)
    editor.set_u32(row, 0x25C, 1)
    written_axles = []
    for i, (rim, aspect, width, diameter) in enumerate(axles):
        if rim > 25.0:
            # GT7's procedural tire derives its rim radius from a uint8
            # (rim_in * 10 mod 256). Clamp to the native 25 in maximum and
            # use flag=1 explicit outer diameter; fixed/oversized GT4 cars
            # bind to the invisible zero-mesh tire model with wheel-swap lock.
            editor.set_u32(row, 0x34 + 4 * i, 1)
            struct.pack_into('<f', row, 0x3C + 4 * i, float(diameter))
            spec.setdefault('wheel_rim_clamps', []).append({
                'axle': i,
                'source_rim_in': rim,
                'written_rim_in': GT4_CLAMPED_TIRE_RIM_IN,
                'procedural_tire': 'invisible_m0023',
                'explicit_diameter_mm': diameter,
            })
            written_axles.append((GT4_CLAMPED_TIRE_RIM_IN, 0.0, width, diameter))
        else:
            written_axles.append((rim, aspect, width, diameter))
    write_wheel_sizes(row, written_axles)
    phys = spec.get('phys')
    if phys is None:
        phys_path = Path(spec['ir_dir']) / 'physics.json'
        if phys_path.is_file():
            phys = json.loads(phys_path.read_text(encoding='utf-8'))
    is_gt4 = bool(phys and 'gt4_raw' in phys)
    use_invisible = False
    if is_gt4:
        use_invisible = bool(
            int((phys['gt4_raw'].get('car') or {}).get('NoChangeWheel') or 0) == 1
            or any(rim > 25.0 for rim, _, _, _ in axles)
        )
    if use_invisible:
        # Lock stock wheels in GT Auto so bare aftermarket rims cannot be fitted
        # over an invisible procedural tire.
        editor.set_u32(row, 0x54, 0)
        spec['gt4_invisible_tire'] = True
        spec['gt4_tire_lips_mm'] = [GT4_NEUTRAL_LIP_MM, GT4_NEUTRAL_LIP_MM]
        spec['tire_shape_ids'] = [GT4_INVISIBLE_TIRE_SET_ID, GT4_INVISIBLE_TIRE_SET_ID]
    elif is_gt4:
        tucked = [gt4_tucked_tire_ids(rim, diameter) for rim, _, _, diameter in axles]
        spec['gt4_invisible_tire'] = False
        spec['gt4_tire_lips_mm'] = [item[0] for item in tucked]
        spec['tire_shape_ids'] = [item[1] for item in tucked]
    else:
        spec['tire_shape_ids'] = [24, 24]
    for i, (rim, aspect, width, diameter) in enumerate(written_axles):
        k = i * 4
        # Keep auxiliary fitment/rim fields at the clamped native value; only
        # the primary float rim (and the procedural profile) is collapsed.
        aux_rim = float(min(axles[i][0], 25.0)) if axles[i][0] > 25.0 else float(rim)
        for off in (0x44, 0x4C):
            editor.set_u32(row, off + k, int(aux_rim))
        rim_width = widths.get(width)
        if rim_width is None:
            # Narrow veteran-car tires (50 mm section) have no native GT7
            # candidate. Keep a deterministic source-derived rim width in
            # inches and record the fallback instead of borrowing a wide tire.
            rim_width = round(width / 25.4, 1)
            spec.setdefault('wheel_width_fallbacks', []).append({
                'axle': i, 'section_width_mm': width, 'rim_width_in': rim_width})
        # Keep optional fitments at stock dimensions. No alternative upgrades.
        for off in (0x60, 0x1C0, 0x210, 0x248):
            struct.pack_into('<f', row, off + k, rim_width)
        for off in (0x1E0, 0x218):
            editor.set_u32(row, off + k, 1)
            struct.pack_into('<f', row, off + 8 + k, aux_rim)
            struct.pack_into('<f', row, off + 16 + k, width)
            struct.pack_into('<f', row, off + 32 + k, diameter)
        editor.set_str(row, 0x1B0 + i * 8, '')
        # Shared GT7 tire appearance. GT4 ships complete rim+tire meshes in
        # hq/wheel & race/wheel, so point at custom tucked TIRE_SET rows backed
        # by native m0023 (42 KB, 0 meshes) so GT7 finishes tire loading
        # (enabling car->+0x43d0) while burying the tiny procedural core inside
        # each GT4 tire band.
        editor.set_u32(row, 0x68 + k, spec['tire_shape_ids'][i])
        editor.set_u32(row, 0x80 + 8 * i, 70)
    spec['tire_d'] = axles[0][3] / 1000
    spec['stock_axles'] = axles
    return row


def ensure_tucked_tire_rows(
    open_ed, save_ed, lip_offsets_mm, *, invisible_model_id: int | None = None,
) -> list[dict]:
    """Register GT4 tucked and optional invisible TIRE_MATERIAL/TIRE_SET rows."""
    lips = sorted({int(v) for v in lip_offsets_mm})
    if not lips and invisible_model_id is None:
        return []
    for lip in lips:
        if not (0 <= lip <= 500):
            raise ValueError(f'Invalid tucked tire lip offset: {lip} mm')

    tm = open_ed('TIRE_MATERIAL.dmsb')
    base_tm = next((r for r in tm.rows if tm.u32(r, 0) == 125), None)
    if base_tm is None:
        raise ValueError('Native TIRE_MATERIAL row 125 missing')
    if tm.u32(base_tm, 0x10) != GT4_TUCKED_TIRE_MODEL_ID:
        raise ValueError(
            f'Native TIRE_MATERIAL row 125 model_id {tm.u32(base_tm, 0x10)} != {GT4_TUCKED_TIRE_MODEL_ID}'
        )
    if base_tm[0x5D] != 0 or base_tm[0x5E] != 0:
        raise ValueError('Native TIRE_MATERIAL row 125 has unexpected format flags')
    tm_by_id = {tm.u32(r, 0): r for r in tm.rows}
    donor_family = tm.u32(base_tm, 0x04)  # 27 for native row 125; not the model id
    if invisible_model_id is not None:
        inv_tm = tm_by_id.get(GT4_INVISIBLE_TIRE_MATERIAL_ID)
        if inv_tm is None:
            inv_tm = bytearray(base_tm)
            tm.set_u32(inv_tm, 0x00, GT4_INVISIBLE_TIRE_MATERIAL_ID)
            tm.rows.append(inv_tm)
            tm_by_id[GT4_INVISIBLE_TIRE_MATERIAL_ID] = inv_tm
        tm.set_u32(inv_tm, 0x04, donor_family)
        tm.set_u32(inv_tm, 0x10, int(invisible_model_id))
        struct.pack_into('<9f', inv_tm, 0x18, *GT4_INVISIBLE_TIRE_PROFILE)
    for lip in lips:
        tm_id = GT4_TUCKED_TIRE_MATERIAL_BASE + lip
        tm_row = tm_by_id.get(tm_id)
        if tm_row is None:
            tm_row = bytearray(base_tm)
            tm.set_u32(tm_row, 0x00, tm_id)
            tm.rows.append(tm_row)
            tm_by_id[tm_id] = tm_row
        tm.set_u32(tm_row, 0x04, donor_family)
        tm.set_u32(tm_row, 0x10, GT4_TUCKED_TIRE_MODEL_ID)
        struct.pack_into(
            '<9f', tm_row, 0x18,
            float(lip), GT4_TUCKED_TIRE_WIDTH_DELTA, *GT4_SAFE_TIRE_SHAPE,
        )
    tm.rows.sort(key=lambda r: tm.u32(r, 0))
    save_ed(tm)

    ts = open_ed('TIRE_SET.dmsb')
    base_ts = next((r for r in ts.rows if ts.u32(r, 0) == 17), None)
    if base_ts is None:
        raise ValueError('Native TIRE_SET row 17 missing')
    ts_by_id = {ts.u32(r, 0): r for r in ts.rows}
    results = []
    if invisible_model_id is not None:
        inv_ts = ts_by_id.get(GT4_INVISIBLE_TIRE_SET_ID)
        if inv_ts is None:
            inv_ts = bytearray(base_ts)
            ts.set_u32(inv_ts, 0x00, GT4_INVISIBLE_TIRE_SET_ID)
            ts.rows.append(inv_ts)
            ts_by_id[GT4_INVISIBLE_TIRE_SET_ID] = inv_ts
        ts.set_str(inv_ts, 0x08, 'gt4_invisible_tire')
        for off in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34):
            ts.set_u32(inv_ts, off, GT4_INVISIBLE_TIRE_MATERIAL_ID)
        results.append({
            'lip_mm': GT4_NEUTRAL_LIP_MM,
            'tire_set_id': GT4_INVISIBLE_TIRE_SET_ID,
            'tire_material_id': GT4_INVISIBLE_TIRE_MATERIAL_ID,
            'model_id': int(invisible_model_id),
            'profile': 'invisible_m0023',
        })
    for lip in lips:
        ts_id = GT4_TUCKED_TIRE_SET_BASE + lip
        tm_id = GT4_TUCKED_TIRE_MATERIAL_BASE + lip
        ts_row = ts_by_id.get(ts_id)
        if ts_row is None:
            ts_row = bytearray(base_ts)
            ts.set_u32(ts_row, 0x00, ts_id)
            ts.rows.append(ts_row)
            ts_by_id[ts_id] = ts_row
        ts.set_str(ts_row, 0x08, f'gt4_tucked_tire_{lip}')
        for off in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34):
            ts.set_u32(ts_row, off, tm_id)
        results.append({
            'lip_mm': lip,
            'tire_set_id': ts_id,
            'tire_material_id': tm_id,
            'model_id': GT4_TUCKED_TIRE_MODEL_ID,
            'profile': 'tucked',
        })
    ts.rows.sort(key=lambda r: ts.u32(r, 0))
    save_ed(ts)
    return results


def blank(editor, expected):
    if editor.row_size != expected:
        raise ValueError(f'Unsupported stock row layout for {editor.name}')
    row = bytearray(expected)
    if expected == 40:
        editor.set_str(row, 16, '')
        editor.set_str(row, 24, '')
    elif expected == 48:
        # Most common native purchase-enabled flags. No model-specific tag.
        row[19] = row[20] = row[25] = 1
        editor.set_str(row, 32, '')
    elif expected == 64:
        struct.pack_into('<6d', row, 16, *([1.0] * 6))
    return row

def register_options(aero, cage, spec, aero_ids, cage_ids):
    """Emit stock GT7 option keys without inheriting body kits or wing settings."""
    cid, label, model = spec['car_id'], spec['label'], spec['model_code']

    def add(editor, ids, suffix, key):
        if editor.row_size != 48:
            raise ValueError(f'Unexpected option layout for {editor.name}')
        row = bytearray(48)
        rid = cid * 1000 + suffix
        if rid in ids:
            raise ValueError(f'{editor.name} option ID collision: {rid}')
        ids.add(rid)
        editor.set_u32(row, 0, rid)
        editor.set_str(row, 8, f'{label}_{key}')
        editor.set_str(row, 16, key)
        editor.set_u32(row, 24, cid)
        editor.set_str(row, 32, model)
        editor.rows.append(row)
        return row

    for side, end in enumerate(('FRONT', 'REAR')):
        for wide, prefix in enumerate(('', 'WIDE_')):
            for index, kind in enumerate(('CUSTOM1', 'CUSTOM2', 'NORMAL'), 1):
                key = f'CUSTOM_{end}_END_{prefix}{kind}'
                row = add(aero, aero_ids, side*6 + wide*3 + index, key)
                aero.set_u32(row, 40 + side*4, 1 if kind == 'NORMAL' else 2)
                aero.set_u32(row, 44 - side*4, 0xffffffff)
    for suffix, kind in zip((53, 54, 55, 61, 62, 63),
                            ('NORMAL', 'ROLLHOOP', 'ROLLBAR', 'ROLLCAGE1', 'ROLLCAGE2', 'ROLLCAGE3')):
        row = add(cage, cage_ids, suffix, f'CUSTOM_ROLL_CAGE_{kind}')
        cage.set_str(row, 40, 'rc_' + kind.lower())

def bind_stock_customization(editor, model, car_id):
    """Own the 62 MODEL_INFO custom references without enabling unsupported upgrades."""
    offsets = [*range(160, 368, 4), *range(432, 472, 4)]
    suffixes = [*range(1, 53), 53, 54, 55, 61, 62, 63, 57, 58, 59, 60]
    if len(model) != 496 or editor.row_size != 24:
        raise ValueError('Unknown stock customization layout')
    keys = {}
    for row in editor.rows:
        vehicle, suffix = divmod(editor.u32(row, 0), 1000)
        key = editor.get_str(row, 8)
        if vehicle == car_id or keys.setdefault(suffix, key) != key:
            raise ValueError('Ambiguous customization ID')
    if set(keys) != set(suffixes):
        raise ValueError('Unexpected stock customization key set')
    for offset, suffix in zip(offsets, suffixes):
        new_id = car_id * 1000 + suffix
        struct.pack_into('<I', model, offset, new_id)
        row = bytearray(24)
        editor.set_u32(row, 0, new_id)
        editor.set_str(row, 8, keys[suffix])
        editor.rows.append(row)


def _class_defaults(row, samples, blocks):
    # Keep related fields together. Never copy a unique vehicle tuple.
    for start, end in blocks:
        counts = Counter(bytes(r[start:end]) for r in samples)
        if not counts or max(counts.values()) < 2:
            raise ValueError(f'No shared GT7 defaults at {start:#x}')
        row[start:end] = counts.most_common(1)[0][0]


# Native type-0 kinematics preset: zero type/geometry fields but a non-zero
# steering-axis caster at +0x1AC (kart 2.71875 deg). Native rows never carry
# zero caster; V8 zeroed the whole block and left the front axle unstable.
GT4_BASIC_KINEMATICS = bytes(0x18) + struct.pack('<f', 2.71875) + bytes(0x1c)


def _passive_fixed_geometry(raw):
    """GT4 fixed wheels without rebound limits, stroke camber or stabilizers."""
    su = raw.get('parts', {}).get('SUSPENSION', {})
    if raw.get('car', {}).get('NoChangeWheel') != 1:
        return False
    if su.get('ActiveSuspensionType') != 0:
        return False
    for axle in ('F', 'R'):
        if any(su.get(k + axle) != 0 for k in
               ('limr', 'strokecamber', 'stabilizerMIN', 'stabilizerMAX')):
            return False
        if (su.get('stabilizer' + axle + 'level') != 1
                or not su.get('rideheightMIN' + axle)
                or su['rideheightMIN' + axle] != su.get('rideheightMAX' + axle)):
            return False
    return True


def _gt4_fixed_bumpstops(su):
    """Paired margin and touch positions in the two suspension layouts."""
    values = [su.get(key + axle) for key in ('brmargin', 'brtouch') for axle in 'FR']
    if (not all(type(v) is int and v >= 0 for v in values)
            or any(m >= t for m, t in zip(values[:2], values[2:]))):
        raise ValueError('Invalid GT4 fixed bumpstop positions')
    return values


def chassis_base(editor, spec, native_classes):
    phys = spec['phys']
    if 'gt6_raw' in phys or 'gt4_raw' in phys:
        if editor.row_size != 464:
            raise ValueError('Unsupported chassis format')
        if 'gt6_raw' in phys:
            raw = phys['gt6_raw']
            gt6_ch = raw.get('CHASSIS') or {}
            tire_width_rate = gt6_ch.get('TireWidthRate')
            gas_capacity = gt6_ch.get('GasCapacity')
            gen = 'GT6'
        else:
            raw = phys['gt4_raw']
            gt6_ch = (raw.get('parts') or {}).get('CHASSIS') or {}
            tire_width_rate = gt6_ch.get('TireWidthR')
            if tire_width_rate is None:
                tire_width_rate = gt6_ch.get('TireWidthRate')
            gas_capacity = gt6_ch.get('GasCapacity')
            gen = 'GT4'
        kind = _vehicle_kind(phys)
        if kind not in (0, 1, 2):
            raise ValueError(f'Unsupported {gen} vehicle category {kind}')
        row = bytearray(464)
        samples = [r for r in editor.rows if editor.get_str(r, 16) in native_classes[kind]
                   and editor.u32(r, 24) == 4000]
        _class_defaults(row, samples, [(72, 80), (112, 136), (160, 168), (240, 256),
                                       (288, 296), (320, 344), (344, 400), (400, 408),
                                       (408, 424), (424, 448), (448, 464)])
        struct.pack_into('<II', row, 24, 4000, int(gt6_ch.get('cartype') or 0))
        editor.set_u32(row, 0x88, int(tire_width_rate or 0))
        editor.set_u32(row, 0xA4, int(gas_capacity or 80))
        if gen == 'GT4' and _passive_fixed_geometry(raw):
            # Type zero selects the target's basic suspension path. A class
            # preset adds unrelated roll/pitch curves, so use the native kart
            # preset that keeps non-zero caster (2.71875 deg) and zero roll
            # geometry instead of an all-zero block.
            row[0x194:0x1cc] = GT4_BASIC_KINEMATICS
            spec['gt4_basic_kinematics'] = True
        for offset in (144, 152):
            vals = [editor.f64(r, offset) for r in samples]
            editor.set_f64(row, offset, median(vals) if vals else 0.0)
        return row
    raw = bytes.fromhex(phys['chassis']['raw_hex'])
    kind = bytes.fromhex(phys['raw_tables_hex']['generic_car'])[41]
    if editor.row_size != 464 or len(raw) != 68 or kind not in (0, 1):
        raise ValueError('Unsupported chassis format')
    row = bytearray(464)
    samples = [r for r in editor.rows if editor.get_str(r, 16) in native_classes[kind]
               and editor.u32(r, 24) == 4000]
    _class_defaults(row, samples, [(72, 80), (112, 136), (160, 168), (240, 256),
                                   (288, 296), (320, 344), (344, 400), (400, 408),
                                   (408, 424), (424, 448), (448, 464)])
    struct.pack_into('<II', row, 24, 4000, raw[33])
    editor.set_u32(row, 136, raw[39])
    # GT5 uses discrete codes. Estimate each continuous GT7 field from cars
    # with matching chassis labels in both games and the same source code.
    root = Path(spec['ir_dir'])
    patch = json.loads((root / 'source_inventory.json').read_text('utf8'))['patch_sha256']
    data, labels = source_table(root.parents[1] / 'shared' / 'gt5' / patch, 'CHASSIS')
    sources = {labels[i]: r for i, r in data.items() if i in labels}
    for index, offset in ((40, 144), (41, 152)):
        values = [editor.f64(r, offset) for r in editor.rows
                  if (src := sources.get(editor.get_str(r, 8))) and src[index] == raw[index]]
        if len(values) < 5:
            raise ValueError('No supported GT5 chassis conversion')
        editor.set_f64(row, offset, median(values))
    return row


def _vehicle_kind(phys) -> int:
    if 'gt6_raw' in phys:
        cat = int((phys['gt6_raw'].get('GENERIC_CAR') or {}).get('Category') or 0)
        if cat not in (0, 1, 2):
            raise ValueError(f'Unsupported GT6 vehicle category {cat}')
        return cat
    if 'gt4_raw' in phys:
        cat = int((phys['gt4_raw'].get('car') or {}).get('Category') or 0)
        resolved = phys.get('vehicle_category') or {}
        if resolved.get('source_raw') == cat and resolved.get('target_kind') in (0, 1, 2):
            if resolved.get('status') == 'special_to_road_fallback':
                phys.setdefault('enum_audit', {})['vehicle_category'] = {
                    'source': cat, 'target_kind': resolved['target_kind'],
                    'status': resolved['status']}
            return int(resolved['target_kind'])
        if cat in (0, 1, 2):
            return cat
        if cat == 100:
            # GT4 special/classic/novelty class; map to GT7 road class with
            # an explicit audit entry for legacy IR without a resolution block.
            phys.setdefault('enum_audit', {})['vehicle_category'] = {
                'source': cat, 'target_kind': 0, 'status': 'special_to_road_fallback'}
            return 0
        raise ValueError(f'Unsupported GT4 vehicle category {cat}')
    return bytes.fromhex(phys['raw_tables_hex']['generic_car'])[41]


SINGLE_FRONT_PHYSICS_TREAD_MM = 20.0
# Explicit front camber-gain override (scaled x100 into a signed byte at load,
# giving ~1 deg/m rigid-fork gain). Leaving +0x60 at zero lets the engine
# auto-compute camber gain inversely from half the front track, which diverges
# (~4500 deg/m) on a 20 mm single-front proxy and flips the wheel upside down
# under static sag.
SINGLE_FRONT_CAMBER_GAIN_OVERRIDE = 0.01


def effective_tread_front_mm(ch: dict) -> float:
    """Return non-singular front physics track for GT7 4-wheel runtime."""
    tread = float(ch['tread_front_mm'])
    if ch.get('topology') == 'single_front' and tread == 0.0:
        return SINGLE_FRONT_PHYSICS_TREAD_MM
    return tread


def model_base(editor, catalog, phys, native_classes):
    kind = _vehicle_kind(phys)
    if editor.row_size != 496 or kind not in (0, 1, 2):
        raise ValueError('Unsupported model format')
    ids = {catalog.u32(r, 0) for r in catalog.rows if catalog.get_str(r, 8) in native_classes[kind]}
    samples = [r for r in editor.rows if editor.u32(r, 16) in ids]
    row = bytearray(496)
    _class_defaults(row, samples, [(72, 88), (96, 112), (112, 144), (368, 388),
                                   (388, 396), (396, 424), (424, 432), (472, 480), (488, 496)])
    for offset in (64, 88, 480):
        editor.set_str(row, offset, Counter(editor.get_str(r, offset) for r in samples).most_common(1)[0][0])
    ch = phys['chassis']
    ratios = [editor.f64(r, 56)/(editor.f64(r, 24)*editor.f64(r, 32)) for r in samples
              if min(editor.f64(r, i) for i in (24, 32, 56)) > 0]
    editor.set_f64(row, 56, median(ratios)*ch['width_mm']*ch['height_mm']/1e6)
    struct.pack_into('<2d', row, 144, effective_tread_front_mm(ch), ch['tread_rear_mm'])
    return row


def catalog_row(editor, phys, bank):
    """GT5 supplies the road/race flag, not a GT7 homologation or series ID."""
    if 'gt6_raw' in phys or 'gt4_raw' in phys:
        kind = _vehicle_kind(phys)
    else:
        generic = bytes.fromhex(phys['raw_tables_hex']['generic_car'])
        if len(generic) != 47 or generic[41] not in (0, 1):
            raise ValueError('Unsupported catalog format or GT5 vehicle type')
        kind = generic[41]
    if editor.row_size != 96 or kind not in (0, 1, 2):
        raise ValueError('Unsupported catalog format or GT5 vehicle type')
    group = 6 if kind == 1 else 7  # Gr.X for unclassified race cars, Gr.N for road/tuner cars
    # Use the most common complete settings tuple of unlinked native entries.
    settings = Counter(struct.unpack_from('<3I4x5I', r, 60) for r in editor.rows
                       if struct.unpack_from('<3I', r, 40) == (0, kind, group)
                       and not editor.get_str(r, 8).endswith(('__gt5', '__gt6', '__gt4')))
    if not settings or not bank:
        raise ValueError('Missing native catalog defaults or engine bank')
    defaults = settings.most_common(1)[0][0]
    row = bytearray(96)
    struct.pack_into('<3I', row, 40, 0, kind, group)
    struct.pack_into('<9I', row, 60, *defaults[:3], 0 if kind == 1 else bank, *defaults[3:])
    return row


def vehicle_type(editor, phys):
    """Translate the road/race class and native mid-engine flag."""
    layout = phys['drivetrain']['layout']
    if editor.row_size != 48 or layout not in (0, 1, 2, 3, 4):
        raise ValueError('Unsupported vehicle class or engine placement')
    if 'gt6_raw' in phys or 'gt4_raw' in phys:
        cat = _vehicle_kind(phys)
    else:
        generic = bytes.fromhex(phys['raw_tables_hex']['generic_car'])
        if len(generic) != 47 or generic[41] not in (0, 1, 2):
            raise ValueError('Unsupported vehicle class or engine placement')
        cat = generic[41]
    row = bytearray(48)
    editor.set_u32(row, 16, 0xffffffff)
    row[20 + cat] = 1
    if layout == 3:
        row[40] = 1  # all 133 native MR entries
    return row


def _native_gear_rows(editor, count, gear_type=None):
    rows = [r for r in editor.rows if editor.u32(r, 24) == 8000
            and editor.u32(r, 32) == count]
    if gear_type is not None:
        rows = [r for r in rows if editor.u32(r, 28) == gear_type]
    return rows


def transmission(editor, gear, *, gt4_raw=None):
    """Build a fresh GEAR row. Ratios, speeds and labels are written by the compiler."""
    if editor.row_size != 304:
        raise ValueError('Unexpected gearbox layout')
    row = bytearray(304)
    if gear['auto_set']:
        return row
    count = gear['gear_count']
    source_type = gear.get('gear_type')
    if gt4_raw is not None and count in (1, 2) and source_type == 0:
        # GT7 accepts 1..11 ratios independently of transmission type. Type
        # 4 can select electric range instead of fuel even with a petrol tank.
        # Only the unassigned selector is resolved for these short gearsets.
        raw = gt4_raw['parts']['GEAR']
        gate = [raw.get(k) for k in ('LowGearPos', 'ReverseGearPos', 'GearPattern')]
        if (raw.get('geartype') != 0 or raw.get('Nshift') != count
                or raw.get('gearflag') != 0 or gate != [0, 0, 0]
                or gear.get('shift_code') != gate or gear.get('shift_pattern') is not None):
            raise ValueError('Unresolved GT4 short gearbox selector')
        # A zero gate is present on stock GT7 type-0 rows. Do not infer the
        # drivetrain family from the number of forward ratios.
        if not any(editor.u32(r, 24) == 8000 and editor.u32(r, 28) == 0
                   and r[208:220] == bytes(12) for r in editor.rows):
            raise ValueError('Missing GT7 type-0 unassigned gate')
        return row
    patterns = Counter(bytes(r[208:220]) for r in _native_gear_rows(editor, count, 0))
    fallback = False
    if not patterns:
        # Some automatics have no native type-0 gate row. Use the complete native row
        # family with the same gear count, including its type, and record the
        # substitution rather than inventing a gate tuple.
        family = _native_gear_rows(editor, count)
        patterns = Counter(bytes(r[208:220]) for r in family)
        fallback = True
    if not patterns:
        raise ValueError('No compatible GT7 shift pattern')
    if 'raw_hex' not in gear:
        sp = gear.get('shift_pattern')
        if isinstance(sp, (list, tuple)) and len(sp) == 3:
            row[208:220] = struct.pack('<3I', *(0xffffffff if (int(x) == 255 or int(x) < 0) else int(x) for x in sp))
        else:
            row[208:220] = patterns.most_common(1)[0][0]
        if fallback:
            chosen = bytes(row[208:220])
            matching = [r for r in _native_gear_rows(editor, count)
                        if bytes(r[208:220]) == chosen]
            types = Counter(editor.u32(r, 28) for r in matching)
            template_type = types.most_common(1)[0][0] if types else int(source_type or 0)
            gear['gear_type'] = template_type
            gear['shift_pattern_fallback'] = {
                'source_type': source_type,
                'target_type': template_type,
                'pattern_u32': list(struct.unpack('<3I', chosen)),
                'native_rows': len(matching),
            }
        if gear.get('gear_type') is not None:
            editor.set_u32(row, 28, int(gear['gear_type']))
        return row
    raw = bytes.fromhex(gear['raw_hex'])
    if len(raw) != 45 or raw[36] != count or raw[37]:
        raise ValueError('Unsupported source gear selector')
    # Preserve an explicit selector. If absent use the common GT7 shift pattern
    # among fixed manuals with this number of forward gears.
    if any(raw[42:45]):
        pattern = struct.pack('<3I', *(0xffffffff if x == 255 else x for x in raw[42:45]))
        if pattern not in patterns:
            raise ValueError('Unknown source manual shift pattern')
    else:
        pattern = patterns.most_common(1)[0][0]
    row[208:220] = pattern
    return row


def combustion_engine(editor, engine):
    """Standard combustion engine without a donor's optional dimensions or effects."""
    if editor.row_size != 648 or not engine['torque_curve']:
        raise ValueError('Unsupported combustion engine')
    if 'raw_hex' in engine:
        raw = bytes.fromhex(engine['raw_hex'])
        if (len(raw) != 116 or not raw[86]
                or raw[112]*100 != engine['shift_rpm'] or raw[114] != 100):
            raise ValueError('Unsupported GT5 combustion engine')
    row = bytearray(648)
    editor.set_u32(row, 24, 5000)
    for off in (48, 56, 80, 592, 608):
        editor.set_str(row, off, '-')
    editor.set_u32(row, 88, 1)
    if 'raw_hex' in engine:
        editor.set_f64(row, 160, raw[86]*10.0)
        editor.set_f64(row, 560, float(raw[114]))
    else:
        clutch = float(engine.get('clutch_meet_rpm') or 2500.0)
        editor.set_f64(row, 160, clutch)
        editor.set_f64(row, 560, 100.0)
    editor.set_u32(row, 620, 1)
    return row


def _install_side_brake(spec, side, categories, label):
    """Install the native SIDE_BRAKE row when stock tires are present."""
    if spec.get('stock_tires') or side.u32(categories, 52) != 0xffffffff:
        payload, = {bytes(r[24:]) for r in side.rows}
        row = bytearray(side.row_size)
        bid = side.max_u32() + 1
        side.set_u32(row, 0, bid)
        side.set_str(row, 8, f'sb_{label}_b')
        side.set_str(row, 16, label)
        row[24:] = payload
        side.rows.append(row)
        side.set_u32(categories, 52, bid)


def source_controls(spec, steer, side, parts, categories):
    """Map three source steering curves and their limits to the native GT7 groups."""
    if 'gt6_raw' in spec['phys'] or 'gt4_raw' in spec['phys']:
        if steer.u32(parts, 32) != steer.u32(categories, 64):
            raise ValueError('Inconsistent stock steering references')
        if 'gt6_raw' in spec['phys']:
            st_raw = spec['phys']['gt6_raw'].get('STEER') or {}
            gen = 'GT6'
        else:
            st_raw = (spec['phys']['gt4_raw'].get('parts') or {}).get('STEER') or {}
            gen = 'GT4'
        curve_keys = [
            f'{mode}graph{axis}{k}'
            for mode in ('pad', 'steer', 'dirt')
            for axis in ('x', 'y')
            for k in range(1, 7)
        ] + ['steerlimit', 'steerlimitMin', 'steerlimitMax']
        sid = steer.max_u32() + 1
        label = spec['label']
        keys_ok = st_raw and all(st_raw.get(k) is not None for k in curve_keys)
        if not keys_ok and gen == 'GT4' and st_raw:
            base_keys = curve_keys[:37]
            if all(st_raw.get(k) is not None for k in base_keys):
                limit = float(st_raw['steerlimit'])
                # GT4 stores one steering limit; use it for the GT7 min/default/max triplet.
                st_raw = dict(st_raw, steerlimitMin=limit, steerlimitMax=limit)
                keys_ok = True
        if keys_ok and steer.row_size == 456:
            tails = Counter(bytes(r[344:]) for r in steer.rows if steer.u32(r, 24) == 3000)
            tail, count = tails.most_common(1)[0]
            if count < 100:
                raise ValueError('No standard steering extension')
            row = bytearray(steer.row_size)
            steer.set_u32(row, 0, sid)
            steer.set_str(row, 8, f'st_{label}_a')
            steer.set_str(row, 16, label)
            steer.set_u32(row, 24, 3000)
            struct.pack_into('<39d', row, 32, *(float(st_raw[k]) for k in curve_keys))
            row[344:] = tail
            src_name = str(st_raw.get('Label') or f'{gen.lower()}_steer')
            src_id = int(st_raw.get('ID') or st_raw.get('RowId') or 0)
        else:
            stock_steer = next((r for r in steer.rows if steer.u32(r, 24) == 3000), None)
            if stock_steer is None:
                raise ValueError('No standard steering row')
            row = bytearray(stock_steer)
            steer.set_u32(row, 0, sid)
            steer.set_str(row, 8, f'st_{label}_a')
            steer.set_str(row, 16, label)
            src_name, src_id = f'{gen.lower()}_default', 0
        steer.rows.append(row)
        steer.set_u32(parts, 32, sid)
        steer.set_u32(categories, 64, sid)
        steer.set_u32(categories, 68, 0xffffffff)
        _install_side_brake(spec, side, categories, label)
        return dict(source=src_name, source_id=src_id, steering_id=sid)
    root = Path(spec['ir_dir'])
    manifest = json.loads((root / 'source_inventory.json').read_text(encoding='utf8'))
    shared = root.parents[1] / 'shared' / 'gt5' / manifest['patch_sha256']
    rows, labels = source_table(shared, 'STEER')
    key = spec['phys']['default_part_ids']['10']
    raw = rows[key]
    if (steer.row_size != 456 or side.row_size != 40 or len(raw) != 41
            or raw[0] or raw[40] or len(parts) != 112 or len(categories) != 248):
        raise ValueError('Unsupported steering layout')
    for start in (1, 13, 25):
        speeds = list(raw[start:start+7])
        if speeds != sorted(speeds) or speeds[-1] != 255:
            raise ValueError('Unsupported steering breakpoints')
    if steer.u32(parts, 32) != steer.u32(categories, 64):
        raise ValueError('Inconsistent stock steering references')
    # GT7-only controls following the three limits use the most common stock tuple.
    tails = Counter(bytes(r[344:]) for r in steer.rows if steer.u32(r, 24) == 3000)
    tail, count = tails.most_common(1)[0]
    if count < 100:
        raise ValueError('No standard steering extension')
    row = bytearray(steer.row_size)
    sid = steer.max_u32() + 1
    label = spec['label']
    steer.set_u32(row, 0, sid)
    steer.set_str(row, 8, f'st_{label}_a')
    steer.set_str(row, 16, label)
    steer.set_u32(row, 24, 3000)
    struct.pack_into('<39d', row, 32, *raw[1:40])
    row[344:] = tail
    steer.rows.append(row)
    steer.set_u32(parts, 32, sid)
    steer.set_u32(categories, 64, sid)
    steer.set_u32(categories, 68, 0xffffffff)
    _install_side_brake(spec, side, categories, label)
    return dict(source=labels[key], source_id=key, steering_id=sid)


def _factory_rows(editor, category):
    return (r for r in editor.rows if editor.u32(r, 24) == category
            and editor.get_str(r, 8).endswith('_a') and not any(t in editor.get_str(r, 16) for t in ('__gt5', '__gt6', '__gt4')))


def _stock_mode(editor, category, read):
    rows = _factory_rows(editor, category)
    counts = Counter(read(r) for r in rows)
    if not counts or sum(counts.values()) < 20:
        raise ValueError(f'Insufficient factory defaults in {editor.name}')
    return counts.most_common(1)[0][0]


def _gt4_limits(editor, category, raw):
    """Project paired fixed-suspension zeros to the observed native median.

    Experimental compatibility policy. GT4 zero more plausibly means
    unspecified/unlimited than the minimum native rebound limit (20 mm, used
    only by the kart). Using the native median removes the out-of-envelope
    rebound stop that chatters the single-front axle. Never use a previously
    imported row as a target reference.
    """
    source = [raw.get(k) for k in ('limrF', 'limrR')]
    if not all(type(x) is int and 0 <= x <= 255 for x in source):
        raise ValueError('Missing or invalid GT4 limr fields')
    if all(source):
        return dict(source=source, written=source.copy(), policy='direct')
    if source != [0, 0] or category != 9000 or raw.get('ActiveSuspensionType') != 0:
        raise ValueError('Unresolved GT4 zero limr layout')
    pairs = [struct.unpack_from('<2d', r, 0x100) for r in _factory_rows(editor, category)]
    if len(pairs) < 20 or not all(0 < n < float('inf') for pair in pairs for n in pair):
        raise ValueError('Cannot establish positive GT7 limr bounds')
    columns = list(zip(*pairs))
    medians = []
    for values in columns:
        ordered = sorted(values)
        mid = len(ordered) // 2
        medians.append(ordered[mid] if len(ordered) % 2
                       else (ordered[mid - 1] + ordered[mid]) / 2.0)
    return dict(source=source, written=medians,
                policy='experimental_native_median', samples=len(pairs))


def suspension_row(editor, phys):
    """Build the fixed or adjustable base. The performance pass fills derived fields."""
    su = phys['suspension']
    if 'gt6_raw' in phys or 'gt4_raw' in phys:
        if editor.row_size != 1000:
            raise ValueError('Unexpected suspension layout')
        levels = int(su['damper_adjusters'][0]['levels']) if su.get('damper_adjusters') else 1
        category = 9004 if levels > 1 else 9000
        row = bytearray(1000)
        editor.set_u32(row, 24, category)
        for pos in (32, 40):
            editor.set_str(row, pos, '-')
        if 'gt6_raw' in phys:
            su_raw = phys['gt6_raw'].get('SUSPENSION') or {}
        else:
            su_raw = (phys['gt4_raw'].get('parts') or {}).get('SUSPENSION') or {}
            limits = _gt4_limits(editor, category, su_raw)
            phys['gt4_limr'] = limits
            if _passive_fixed_geometry(phys['gt4_raw']):
                stops = _gt4_fixed_bumpstops(su_raw)
                phys['gt4_fixed_bumpstops'] = stops
                struct.pack_into('<2d', row, 0xf0, *stops[2:])
            su_raw = dict(su_raw, limrF=limits['written'][0], limrR=limits['written'][1])
            if (phys.get('chassis') or {}).get('topology') == 'single_front':
                editor.set_f64(row, 0x60, SINGLE_FRONT_CAMBER_GAIN_OVERRIDE)
                phys['gt4_single_front_camber_gain'] = SINGLE_FRONT_CAMBER_GAIN_OVERRIDE
        for pos, key, scale in (
            (0xe0, 'brmarginF', 1.0),
            (0xe8, 'brmarginR', 1.0),
            (0x100, 'limrF', 1.0),
            (0x108, 'limrR', 1.0),
            (0x198, 'bumprubberDMF', 2.0),
            (0x1a0, 'bumprubberDMR', 2.0),
            (0x1a8, 'dampV1BF', 0.01),
            (0x1b0, 'dampV1BR', 0.01),
            (0x1b8, 'dampV2BF', 0.01),
            (0x1c0, 'dampV2BR', 0.01),
            (0x1c8, 'dampV1RF', 0.01),
            (0x1d0, 'dampV1RR', 0.01),
            (0x1d8, 'dampV2RF', 0.01),
            (0x1e0, 'dampV2RR', 0.01),
        ):
            val = su_raw.get(key)
            if val is None and key == 'bumprubberDMR':
                val = su_raw.get('bumprubberR_1')
            if val is not None:
                editor.set_f64(row, pos, float(val) * scale)
        for pos in (0x2d8, 0x2f8):
            editor.set_f64(row, pos, levels)
        active_sus = int(su_raw.get('ActiveSuspensionType') or 0)
        if not 0 <= active_sus < ENGINE_SUSPENSION_TYPES:
            raise ValueError(
                f'ActiveSuspensionType={active_sus} outside engine table 0..{ENGINE_SUSPENSION_TYPES - 1}'
            )
        if active_sus > 0:
            editor.set_u32(row, 0x318, active_sus)
            phys.setdefault('enum_audit', {})['active_suspension'] = {
                'type': active_sus, 'status': 'engine_table',
            }
        for pos in range(0x320, 0x3e0, 32):
            editor.set_u32(row, pos, levels)
        row[0x3e0:] = _stock_mode(editor, category, lambda r: bytes(r[0x3e0:]))
        return row
    raw = bytes.fromhex(phys['raw_tables_hex']['suspension'])
    if (editor.row_size != 1000 or len(raw) != 147 or raw[26] not in (0, 4)
            or su['suspension_id'] != phys['default_part_ids']['4']):
        raise ValueError('Unknown GT5 suspension type')
    category = 9000 + raw[26]
    levels = 10 if category == 9004 else 1
    if any(item['levels'] != levels for item in su['damper_adjusters']):
        raise ValueError('Unresolved GT5 damper level count')
    row = bytearray(1000)
    editor.set_u32(row, 24, category)
    for pos in (32, 40):
        editor.set_str(row, pos, '-')
    struct.pack_into('<2d', row, 0xe0, *raw[57:59])
    struct.pack_into('<2d', row, 0x100, *raw[61:63])
    struct.pack_into('<2d', row, 0x198, *(2*x for x in raw[74:76]))
    struct.pack_into('<8d', row, 0x1a8, *(x/100 for x in raw[76:84]))
    for pos in (0x2d8, 0x2f8):
        editor.set_f64(row, pos, levels)
    for pos in range(0x320, 0x3e0, 32):
        editor.set_u32(row, pos, levels)
    row[0x3e0:] = _stock_mode(editor, category, lambda r: bytes(r[0x3e0:]))
    return row


ENGINE_ACTIVE_WING_BRANCHES = frozenset({7, 9, 14, 34, 38})
ENGINE_SUSPENSION_TYPES = 12  # target engine table indices 0..11


def _wing_byte(ch, key, label, required=False):
    raw = ch.get(key)
    if raw is None:
        if required:
            raise ValueError(f'{label}: missing {key}')
        return 0
    value = int(raw)
    if not 0 <= value <= 255:
        raise ValueError(f'{label}: {key}={value} outside the target byte field')
    return value


def active_wing_row(editor, phys, ch_id, label):
    """Append a GT6 ACTIVEWING row when ``ActiveWingType > 0`` and return its ID.

    Target types are pass-through values, not a whitelist: the engine has a
    jump table and special branches for values absent from native cars (for
    example type 9). Only the byte-wide field boundary is enforced because the
    target packs +0x1C..+0x38 into low bytes.
    """
    if editor is None or 'gt6_raw' not in phys:
        return None
    ch_raw = phys['gt6_raw'].get('CHASSIS') or {}
    raw_type = ch_raw.get('ActiveWingType')
    aw_type = int(raw_type) if raw_type is not None else 0
    if aw_type == 0:
        return None
    if aw_type < 0:
        raise ValueError(f'{label}: invalid ActiveWingType {aw_type}')
    aw_type = _wing_byte(ch_raw, 'ActiveWingType', label, required=True)
    fields = [
        ('ActiveWingVelocity1', 0x20), ('ActiveWingVelocity2', 0x24),
        ('activeWingVelocity3', 0x28), ('ActiveWingMovingSpeed', 0x2C),
        ('ActiveWingDownForce', 0x34), ('activeWingDownForce2', 0x38),
    ]
    if editor.row_size != 408:
        raise ValueError('Unsupported ACTIVEWING layout')
    existing = {editor.u32(r, 0) for r in editor.rows}
    aw_id = ch_id if ch_id not in existing else editor.max_u32(0) + 1
    row = bytearray(editor.row_size)
    editor.set_u32(row, 0x00, aw_id)
    editor.set_str(row, 0x08, f'aw_{label}_a')
    editor.set_str(row, 0x10, label)
    editor.set_u32(row, 0x18, 41000)
    editor.set_u32(row, 0x1C, aw_type)
    for key, off in fields:
        editor.set_u32(row, off, _wing_byte(ch_raw, key, label))
    editor.set_u32(row, 0x30, 0)
    editor.rows.append(row)
    if aw_type in ENGINE_ACTIVE_WING_BRANCHES:
        status = 'engine_branch'
    elif 1 <= aw_type <= 41:
        status = 'jump_table'
    else:
        status = 'default_branch'
    phys.setdefault('enum_audit', {})['active_wing'] = {
        'type': aw_type, 'status': status,
        'fields': {key: int(ch_raw.get(key) or 0) for key, _ in fields},
    }
    return aw_id


def running_base(editor, phys, category, native_classes):
    """Use source layout and GT7 factory class defaults for GT7-only controls."""
    row = bytearray(editor.row_size)
    editor.set_u32(row, 24, category)
    if category in (1000, 1002) and len(row) == 88:
        for pos in (32, 40):
            editor.set_str(row, pos, '-')
        row[64:] = _stock_mode(editor, category, lambda r: bytes(r[64:]))
    elif category == 7000 and len(row) == 152:
        layout_names = {0: 'FR', 1: 'FF', 2: '4WD', 3: 'MR', 4: 'RR'}
        if 'gt6_raw' in phys or 'gt4_raw' in phys:
            if 'gt6_raw' in phys:
                dt_raw = phys['gt6_raw'].get('DRIVETRAIN') or {}
                gen = 'GT6'
            else:
                dt_raw = (phys['gt4_raw'].get('parts') or {}).get('DRIVETRAIN') or {}
                gen = 'GT4'
            layout = int(dt_raw.get('drivetype') if dt_raw.get('drivetype') is not None
                         else phys['drivetrain']['layout'])
            if layout not in layout_names:
                raise ValueError(f'Unsupported {gen} drivetrain layout {layout}')
            raw_type = dt_raw.get('type4WD')
            type4wd = 254 if raw_type is None else int(raw_type)
            if not 0 <= type4wd <= 255:
                raise ValueError(f'Unsupported {gen} type4WD {type4wd}')
            if layout != 2 and type4wd != 254:
                phys.setdefault('enum_audit', {})['drivetrain_type4wd'] = {
                    'source': type4wd, 'written': 254, 'status': 'unresolved_fallback',
                }
                type4wd = 254
            elif layout == 2 and type4wd not in (254, 1, 2, 6, 10, 13):
                # GT4/GT6 4WD enumerations are not yet confirmed against GT7.
                phys.setdefault('enum_audit', {})['drivetrain_type4wd'] = {
                    'source': type4wd, 'written': 254, 'status': 'unresolved_fallback',
                }
                type4wd = 254
        else:
            raw = bytes.fromhex(phys['drivetrain']['raw_hex'])
            if len(raw) != 21 or raw[16] not in layout_names or raw[17] != 254:
                raise ValueError('Unsupported GT5 drivetrain')
            layout, type4wd = raw[16], raw[17]
        editor.set_u32(row, 28, 1)
        editor.set_u32(row, 32, layout)
        editor.set_str(row, 40, layout_names[layout])
        editor.set_u32(row, 48, type4wd)
        # Preserve the most common complete native extension per layout/class.
        kind = _vehicle_kind(phys)
        samples = Counter(bytes(r[128:]) for r in editor.rows if editor.u32(r, 24) == category
                          and editor.u32(r, 32) == layout and not any(t in editor.get_str(r, 16) for t in ('__gt5', '__gt6', '__gt4'))
                          and editor.get_str(r, 16) in native_classes[kind])
        if sum(samples.values()) < 20:
            raise ValueError(f'Missing native {layout_names[layout]} drivetrain controls')
        row[128:] = samples.most_common(1)[0][0]
    else:
        raise ValueError('Unknown stock running gear')
    return row


def stock_lists(spec, parts, categories, tires, controllers, clutches, ascc=None, tcsc=None):
    """Start with no installed parts. Resolve shared stock IDs using GT5 labels."""
    if (parts.row_size, categories.row_size) != (112, 248):
        raise ValueError('Unexpected part list layout')
    def lookup(editor, key):
        match, = [editor.u32(r, 0) for r in editor.rows if editor.get_str(r, 8) == key]
        return match

    if 'gt4_raw' in spec['phys']:
        pl, cat = bytearray(16), bytearray(16)
        pl.extend(b'\xff' * 96)
        cat.extend(b'\xff' * 232)
        raw = spec['phys']['gt4_raw']
        raw_parts = raw.get('parts') or {}
        ctrl_label = (raw_parts.get('BRAKECONTROLLER') or {}).get('Label')
        clutch_label = (raw_parts.get('CLUTCH') or {}).get('Label')
        if ctrl_label not in ('n', 'r') or clutch_label not in ('n', 'r'):
            raise ValueError(f'Unsupported GT4 default controls: {ctrl_label!r}/{clutch_label!r}')
        controller = lookup(controllers, ctrl_label)
        clutch = lookup(clutches, clutch_label)
        parts.set_u32(pl, 28, controller)
        parts.set_u32(pl, 80, clutch)
        categories.set_u32(cat, 56 if ctrl_label == 'n' else 60, controller)
        categories.set_u32(cat, 192, clutch)
        categories.set_u32(cat, 160, 1)
        categories.set_u32(cat, 164, 0)
        categories.set_u32(cat, 244, 0)
        spec.setdefault('stock_controls', {})
        for offset, key, editor in ((88, 'ASCC', ascc), (92, 'TCSC', tcsc)):
            label = (raw_parts.get(key) or {}).get('Label')
            status = 'missing'
            value = Counter(parts.u32(r, offset) for r in parts.rows).most_common(1)[0][0]
            if editor is not None and label:
                labels = {editor.get_str(r, 8): editor.u32(r, 0) for r in editor.rows}
                if str(label) in labels:
                    value, status = labels[str(label)], 'mapped'
                else:
                    status = 'unresolved_fallback'
            spec['stock_controls'][key] = {'source': label, 'target': value, 'status': status}
            parts.set_u32(pl, offset, value)
            categories.set_u32(cat, offset + 128, value)
        mapping = {
            'gt4_ec': 'COMFORT_01_HARD', 'gt4_st': 'COMFORT_01_HARD',
            'gt4_sp': 'SPORTS_01_HARD', 'gt4_ch': 'COMFORT_01_HARD',
            'gt4_cm': 'COMFORT_02_MEDIUM', 'gt4_cs': 'COMFORT_03_SOFT',
            'gt4_rh': 'RACING_01_HARD', 'gt4_rm': 'RACING_02_MEDIUM',
            'gt4_rs': 'RACING_03_SOFT', 'gt4_rq': 'RACING_03_SOFT',
            'gt4_rsh': 'RACING_01_HARD', 'gt4_dirt': 'DIRT_01', 'gt4_snow': 'SNOW_01',
        }
        spec['stock_tires'] = []
        for axle, name in enumerate(('FRONTTIRE', 'REARTIRE')):
            tire = raw.get('tires', {}).get(name) or {}
            compound = str((tire.get('tirecompound0') or {}).get('Label') or '')
            if compound in mapping:
                target, mode, reason = mapping[compound], 'mapped', None
            else:
                target = 'COMFORT_01_HARD'
                mode = 'missing' if not compound else 'unresolved_fallback'
                reason = (f'{compound or "gt4_default"}: no confirmed GT4->GT7 compound mapping; '
                          f'using native {target}')
            tire_id = lookup(tires, target)
            struct.pack_into('<II', pl, 56 + axle * 8, tire_id, axle + 1)
            entry = [compound or 'gt4_default', target]
            if mode not in ('mapped',):
                entry.append(mode)
            if reason:
                entry.append(reason)
            spec['stock_tires'].append(entry)
        return pl, cat

    if 'gt6_raw' in spec['phys']:
        pl, cat = bytearray(16), bytearray(16)
        pl.extend(b'\xff' * 96)
        cat.extend(b'\xff' * 232)
        raw = spec['phys']['gt6_raw']
        ctrl_label = (raw.get('BRAKECONTROLLER') or {}).get('Label')
        clutch_label = (raw.get('CLUTCH') or {}).get('Label')
        if ctrl_label not in ('n', 'r') or clutch_label not in ('n', 'r'):
            raise ValueError(f'Unsupported GT6 default controls: {ctrl_label!r}/{clutch_label!r}')
        controller = lookup(controllers, ctrl_label)
        clutch = lookup(clutches, clutch_label)
        parts.set_u32(pl, 28, controller)
        parts.set_u32(pl, 80, clutch)
        categories.set_u32(cat, 56 if ctrl_label == 'n' else 60, controller)
        categories.set_u32(cat, 192, clutch)
        categories.set_u32(cat, 160, 1)
        categories.set_u32(cat, 164, 0)
        categories.set_u32(cat, 244, 0)
        spec.setdefault('stock_controls', {})
        for offset, key, editor in ((88, 'ASCC', ascc), (92, 'TCSC', tcsc)):
            label = (raw.get(key) or {}).get('Label')
            status = 'missing'
            value = Counter(parts.u32(r, offset) for r in parts.rows).most_common(1)[0][0]
            if editor is not None and label:
                labels = {editor.get_str(r, 8): editor.u32(r, 0) for r in editor.rows}
                if str(label) in labels:
                    value, status = labels[str(label)], 'mapped'
                else:
                    status = 'unresolved_fallback'
            spec['stock_controls'][key] = {'source': label, 'target': value, 'status': status}
            parts.set_u32(pl, offset, value)
            categories.set_u32(cat, offset + 128, value)
        gt6_tires = raw.get('STOCK_TIRES') or {}
        spec['stock_tires'] = []
        for axle, key in enumerate(('front', 'rear')):
            compound = str(gt6_tires.get(key) or '')
            target = 'RACING_01_HARD'
            tire_id = None
            reason = None
            mode = 'missing' if not compound else 'default'
            if '_' in compound:
                family, code = compound.rsplit('_', 1)
                if family == 'gthd_trial' and len(code) == 2 and code[0] in 'nsr' and code[1] in '123':
                    group = {'n': 'COMFORT', 's': 'SPORTS', 'r': 'RACING'}[code[0]]
                    grade = {'1': 'HARD', '2': 'MEDIUM', '3': 'SOFT'}[code[1]]
                    target = f'{group}_0{code[1]}_{grade}'
                    mode = 'mapped'
                else:
                    # Native GT7 TIRELIST has fixed 14 class slots and the
                    # engine's TIRE enum tops out below synthetic IDs; adding
                    # a TIRE row without registering it there breaks PP/tire
                    # simulation. Use the native cross-generation row for the
                    # same GT6 compound, or fail closed to RACING_01_HARD.
                    target = SPECIAL_NATIVE_TIRES.get(compound, 'RACING_01_HARD')
                    mode = 'special_fallback'
                    reason = (f'{compound}: using native {target} row; '
                              'synthetic TIRE rows are not registered in TIRELIST/TIRE_MAX')
            elif compound:
                target = SPECIAL_NATIVE_TIRES.get(compound, 'RACING_01_HARD')
                mode = 'special_fallback'
                reason = (f'{compound}: using native {target} row; '
                          'synthetic TIRE rows are not registered in TIRELIST/TIRE_MAX')
            if tire_id is None:
                tire_id = lookup(tires, target)
            struct.pack_into('<II', pl, 56 + axle * 8, tire_id, axle + 1)
            entry = [compound or 'gt6_default', target]
            if mode in ('special_inserted', 'special_mapped', 'special_fallback', 'missing'):
                entry.append(mode)
            if reason:
                entry.append(reason)
            spec['stock_tires'].append(entry)
        return pl, cat

    root = Path(spec['ir_dir'])
    manifest = json.loads((root / 'source_inventory.json').read_text(encoding='utf8'))
    shared = root.parents[1] / 'shared' / 'gt5' / manifest['patch_sha256']
    ids = spec['phys']['default_part_ids']

    def shared_id(name, category, editor):
        _, labels = source_table(shared, name)
        key = labels[ids[category]]
        if key not in ('n', 'r'):
            raise ValueError(f'Unsupported {name} label {key}')
        return lookup(editor, key)

    pl, cat = bytearray(16), bytearray(16)
    pl.extend(b'\xff'*96)
    cat.extend(b'\xff'*232)
    controller = shared_id('BRAKECONTROLLER', '3', controllers)
    clutch = shared_id('CLUTCH', '20', clutches)
    parts.set_u32(pl, 28, controller)
    parts.set_u32(pl, 80, clutch)
    categories.set_u32(cat, 56 if controller == lookup(controllers, 'n') else 60, controller)
    categories.set_u32(cat, 192, clutch)
    categories.set_u32(cat, 160, 1)
    categories.set_u32(cat, 164, 0)
    categories.set_u32(cat, 244, 0)
    # Shared equipment slots use native stock defaults, never a vehicle's own row.
    for offset in (88, 92):
        value = Counter(parts.u32(r, offset) for r in parts.rows).most_common(1)[0][0]
        parts.set_u32(pl, offset, value)
        categories.set_u32(cat, offset+128, value)
    _, compounds = source_table(shared, 'TIRECOMPOUND')
    spec['stock_tires'] = []
    for axle, name in enumerate(('FRONTTIRE', 'REARTIRE')):
        rows, labels = source_table(shared, name)
        key = ids[str(24+axle)]
        if not labels[key].startswith(('ft_' if axle == 0 else 'rt_') + manifest['orig_label'] + '_'):
            raise ValueError('GT5 tire belongs to another model')
        kind, cid = struct.unpack_from('>II', rows[key], 8)
        family, code = compounds[cid].rsplit('_', 1)
        if kind != 35 or family != 'gthd_trial' or len(code) != 2 or code[1] not in '123':
            raise ValueError(f'Unknown GT5 tire compound {compounds[cid]}')
        group = {'n': 'COMFORT', 's': 'SPORTS', 'r': 'RACING'}[code[0]]
        grade = {'1': 'HARD', '2': 'MEDIUM', '3': 'SOFT'}[code[1]]
        target = f'{group}_0{code[1]}_{grade}'
        struct.pack_into('<II', pl, 56+axle*8, lookup(tires, target), axle+1)
        spec['stock_tires'].append([compounds[cid], target])
    return pl, cat
