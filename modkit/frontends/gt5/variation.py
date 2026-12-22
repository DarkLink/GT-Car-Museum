# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT5 variation indices are one-based. Numbered thumbnails are zero-based."""


def default_variation(items):
    indices = [v['var_index'] for v in items]
    if not indices or sorted(indices) != list(range(1, len(items) + 1)):
        raise ValueError('Missing or ambiguous GT5 variation index')
    marked = [
        v['var_index']
        for v in items
        if (v['is_default'] if 'is_default' in v else (int(v['raw_hex'][32:40], 16) & 1))
    ]
    if len(items) == 1:
        return indices[0]
    if len(marked) != 1:
        raise ValueError('Ambiguous GT5 default paint')
    return marked[0]


def thumbnail(label, index):
    return f'car/thumbnail_M/{label}_{index - 1:02d}'
