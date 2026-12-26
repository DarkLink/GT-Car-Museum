# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Build independent GT7 dealer swatches for the available GT5 preview."""
import json
from pathlib import Path
import struct

from modkit.frontends.gt5.variation import default_variation


def swatch_words(item):
    """Preserve the four packed color slots, including gaps and high-byte flags."""
    if 'raw_hex' not in item:
        # GT6 VARIATION rows use the same four packed words as native GT7 rows:
        # ColorChip (low RGB + high flag), then ColorChip1..3. Do not truncate
        # to 24 bits or drop the secondary chips.
        words = (
            int(item.get('color_chip_int') or item.get('bgr_int') or 0),
            int(item.get('color_chip1_int') or 0),
            int(item.get('color_chip2_int') or 0),
            int(item.get('color_chip3_int') or 0),
        )
        if any(word < 0 or word > 0xFFFFFFFF for word in words):
            raise ValueError('Unknown packed swatch format')
        if words[0] >> 24 not in (0, 1, 3, 7) or any(w >> 24 not in (0, 1) for w in words[1:]):
            raise ValueError('Unknown packed swatch format')
        return words
    words = struct.unpack('>11I', bytes.fromhex(item['raw_hex']))
    if words[1] != item['var_index'] or words[5] != item['bgr_int']:
        raise ValueError('GT5 variation disagrees with source bytes')
    if words[5] >> 24 not in (0, 1, 3, 7) or any(w >> 24 not in (0, 1) for w in words[6:9]):
        raise ValueError('Unknown packed swatch format')
    return words[5:9]


def register(variations, listings, spec, *, dealer_slots=None):
    if (variations.row_size, listings.row_size) != (0x30, 0x2A8):
        raise ValueError('Unsupported GT7 variation schema')
    root = Path(spec['ir_dir'])
    palette = json.loads((root / 'variations.json').read_text(encoding='utf-8'))
    by_index = {item['var_index']: item for item in palette['items']}
    if len(by_index) != palette['count']:
        raise ValueError('Missing or ambiguous GT5 variation index')
    index = spec.get('paint_index', default_variation(palette['items']))
    indices = sorted(by_index) if spec.get('dealer_colors') else [index]
    if len(indices) > 128:
        raise ValueError('GT7 dealer variation capacity exceeded')
    vid = variations.max_u32() + 1
    ids = list(range(vid,vid+len(indices)))
    if spec.get('lock_palette'):
        if dealer_slots is None:
            from modkit.packs import get_pack
            dealer_slots = get_pack(spec.get('reference_pack'), required=True).dealer_slots()
        registry = dealer_slots
        def published(entry):
            ids = entry.get('ids',list(range(entry['first_id'],entry['first_id']+len(entry['indices']))))
            if len(ids)!=len(entry['indices']) or ids[0]!=entry['first_id']:
                raise ValueError('Invalid dealer ID reservation')
            return dict(zip(entry['indices'],ids))
        reserved = {i for entry in registry.values() for i in published(entry).values()}
        if len(reserved) != sum(len(entry['indices']) for entry in registry.values()):
            raise ValueError('Overlapping GT7 palette reservations')
        entry = registry.get(spec['label'])
        if entry:
            if (entry['car_id'] != spec['car_id'] or
                    (indices != entry['indices'] and (spec.get('dealer_colors') or index not in entry['indices']))):
                raise ValueError('Published GT7 palette slots changed')
            ids = [published(entry)[i] for i in indices]
        else:
            vid = max(vid, max(reserved, default=0) + 1)
            ids = list(range(vid,vid+len(indices)))
        if set(ids) & {variations.u32(r, 0) for r in variations.rows}:
            raise ValueError('GT7 variation ID collision')
    if max(ids) >= 0xFFFFFFFF:
        raise ValueError('GT7 variation ID exhausted')

    listing = bytearray(listings.row_size)
    listings.set_u32(listing, 0, spec['car_id'])
    listings.set_str(listing, 8, spec['label'])
    listings.set_str(listing, 16, spec['model_code'])
    listings.set_u32(listing, 0x18, indices.index(index) + 1)
    listing[0x1C:0x21C] = b'\xff' * 512
    for slot, source in enumerate(indices):
        item = by_index[source]
        color = bytearray(variations.row_size)
        variations.set_u32(color, 0, ids[slot])
        variations.set_str(color, 8, item['name_en'] or item['name_ja'])
        struct.pack_into('<4I', color, 0x10, *swatch_words(item))
        variations.set_u32(color, 0x20, 0xFFFFFFFF)
        variations.rows.append(color)
        listings.set_u32(listing, 0x1C + 4*slot, ids[slot])
        listing[0x21C + slot] = 1
    listing[0x29C:0x2A4] = b'\xff' * 8
    listings.rows.append(listing)
    variations.rows.sort(key=lambda r:variations.u32(r,0))
    report = {'source_index': index, 'variation_id': ids[indices.index(index)], 'rgb': by_index[index].get('rgb_hex') or by_index[index].get('color_chip_hex', '#000000'),
              'indices': indices, 'inactive_source_indices': sorted(set(by_index) - set(indices))}
    if ids != list(range(ids[0],ids[0]+len(ids))):
        report['ids'] = ids
    return report
