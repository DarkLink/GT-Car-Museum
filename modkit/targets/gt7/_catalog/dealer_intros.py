# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT7 dealer conversations. The collection's DSC/DSL entries are separate.

Vehicle-specific page scripts live in a local non-public reference pack; the
public module contains only the table registration logic.
"""

from __future__ import annotations

import struct

from modkit.packs import get_pack


def _scripts(pack):
    pack = pack or get_pack(required=True)
    data = pack.dealer_intros()
    return data['brand'], data['used']


def register(open_ed, save_ed, specs, languages, *, pack=None):
    """Link each shop's owner, car ID and label to a localized paged message."""
    brand_scripts, used_scripts = _scripts(pack)
    shops = (
        ('BrandCentralOwner', 1020000, 5, brand_scripts),
        ('UsedCarOwner', 1000000, 3, used_scripts),
    )
    tables = {name: open_ed(f'{name}CarDescriptionMessages.dmsb') for name, *_ in shops}
    # Both shops use the same ordinal for a car, but have different gaps.
    last = max(tables[name].max_u32() - base for name, base, *_ in shops)
    messages = {lang: [] for lang in languages}
    for owner, base, speaker, scripts in shops:
        table = tables[owner]
        if table.row_size != 0x48 or not table.sort_by_col0 or not 0 < last + len(specs) < 10000:
            raise ValueError(f'Unexpected dealer message layout for {owner}')
        for ordinal, spec in enumerate(specs, last + 1):
            label, car_id = spec['label'], spec['car_id']
            if any(table.u32(r, 0x18) == car_id or table.get_str(r, 0x40) == label for r in table.rows):
                raise ValueError(f'Duplicate {owner} introduction for {label}')
            mid = base + ordinal
            key = f'Buddy_ContentCar_{owner}_normal_{label}_{mid}'
            # Shared GT7 owner-message fields. +0x18 is CarCodeList.id.
            row = bytearray(table.row_size)
            table.set_u32(row, 0, mid)
            table.set_str(row, 8, f'{owner}_{label}')
            struct.pack_into('<6If', row, 0x10, speaker, 1, car_id, 3, 9, 0, -1.0)
            table.set_str(row, 0x38, key)
            table.set_str(row, 0x40, label)
            table.rows.append(row)
            for lang in languages:
                owner_key = 'intro_brand' if owner == 'BrandCentralOwner' else 'intro_used'
                pages = (spec.get(owner_key) or {}).get(lang)
                if not pages:
                    pages = spec['intro'][lang] if 'intro' in spec else scripts[spec['ir_key']][lang]
                text = '<p/>\n'.join(pages).replace('\n', '\r\n')
                messages[lang].append((f'BuddyContentCar{owner}', key, text))
        save_ed(table)
    return messages
