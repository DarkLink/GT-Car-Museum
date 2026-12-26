# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read local GT5 RT04 vehicle histories and pair them with pack dialogue.

The public module contains only parsing/localization logic. The short dealer
page scripts live in a local non-public reference pack.
"""

from __future__ import annotations

import ctypes
import re
import struct
from functools import lru_cache

from modkit.packs import get_pack


@lru_cache(maxsize=4)
def histories(path):
    raw = path.read_bytes()
    if raw[:4] != b'RT04' or raw[32:47] != b'CarDescription\0':
        raise ValueError('Unknown GT5 description format')
    count, start = struct.unpack_from('<II', raw, 20)

    def string(p):
        return raw[p:raw.index(b'\0', p)].decode('utf8')

    return {string(k): string(t) for _, k, t in struct.iter_unpack('<III', raw[start:start + 12 * count])}


def simplified(text):
    target = ctypes.create_unicode_buffer(len(text) * 2 + 2)
    if not ctypes.windll.kernel32.LCMapStringW(0x804, 0x02000000, text, -1, target, len(target)):
        raise ValueError('Chinese conversion failed')
    return target.value.replace('利曼', '勒芒').replace('煞车', '刹车').replace('变速器', '变速箱')


def localized(folder, label, lang, *, pack=None):
    """Return ``(history_text, dealer_pages)`` for one vehicle and language."""
    src = 'tw' if lang == 'cn' else lang
    pack = pack or get_pack(required=True)
    dialogue = pack.vehicle_history()
    text = histories(folder / (src.upper() + '.rt2'))[label]
    text = re.sub(r'[\r\n]+', '\r\n', text.strip())
    text = text.replace('<', '').replace('>', '')
    if label not in dialogue:
        raise KeyError(f'No pack dialogue for {label}')
    pages = tuple(dialogue[label][src])
    if lang == 'cn':
        text = simplified(text)
        pages = tuple(simplified(p) for p in pages)
    return text, pages
