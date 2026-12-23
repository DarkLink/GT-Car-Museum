# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Shared GT5 pass routing for exterior LODs and independent interiors."""
import struct


def texture_name(model, sid):
    table, = struct.unpack_from('>I', model.data, model.p_mats_hdr+20)
    ptr, = struct.unpack_from('>I', model.data, table + sid*68 + 64)
    return model.data[ptr:ptr+512].split(bytes(1), 1)[0].lower().split(b'/')[-1]


def weave(model, shader):
    samplers = shader['samplers']
    sid = samplers.get('diffuseMapSampler')
    if sid is None:
        return None
    name = texture_name(model, sid)
    if sid == samplers.get('specularMapSampler'):
        # Single-channel base colour preview. Preserve packed maps in the IR.
        if name == b'carbon_r_g_ch3.dds':
            return 'R'
        if name in (b'carbon_3232_dxt1.dds', b'carbon_03_3232_dxt1.dds'):
            return 'G'
    if name == b'carbon_color_dxt1.dds':
        return 'RGB'
    return None


def base_image(image, channel):
    if channel in ('R', 'G'):
        image = image.getchannel(channel)
    return image.convert('RGB')


def cabin_surface(path):
    parts = {s.split(':')[-1].upper() for s in path.split('|')}
    # SHARE_GROUP is also the source of visible bodywork in the driving LOD.
    # Only explicit interior tags within that group warrant cockpit shading.
    if 'SHARE_GROUP' in parts:
        parts.discard('GTBE_INTERIOR_SHARE')
    return bool(parts & {'GTBE_INTERIOR_SHARE', 'INTE', 'INTE_H', 'INTE1', 'INTERIOR_L',
                         'INNER1', 'INNER_NEW1', 'STEER_YTANI_INNER', 'STEER_YTANI_INNER1',
                         'INNER_STEER', 'CANOPY1',
                         'GT_INTERIOR', 'STEERING', 'STEER',
                         'DRIVER_INTERIORS_FOR_MENU', 'MENU_INTERIORS', 'INTERIOR_MODEL1',
                         'LOD_INTERORS', 'LM_LOD_INTERIOR_PARTS', 'L_INTERIOR1'})
