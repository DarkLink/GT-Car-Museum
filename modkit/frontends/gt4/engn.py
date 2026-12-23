# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Parse Gran Turismo 4 ENGN engine and exhaust sound banks.

GT4 shares the GT3 ENGN layout: a fixed header, one 16-byte record per RPM
layer, and one looped PS-ADPCM sample per layer. Each layer supplies the same
fields the GT7 audio compiler consumes from GT5 SGXD loops.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

HEADER_SIZE = 0x30
LAYER_SIZE = 16
BLOCK_BYTES = 16
SAMPLES_PER_BLOCK = 28
PITCH_BASE = 4096
SOURCE_RATE = 44100


@dataclass(frozen=True)
class EngnLayer:
    index: int
    base_rpm: int
    lo_rpm: int
    hi_rpm: int
    volume: int
    pitch: int
    offset: int
    frames: int
    loop_start_frame: int
    payload: bytes

    @property
    def rpm(self) -> int:
        return self.base_rpm

    @property
    def rate(self) -> int:
        return SOURCE_RATE

    @property
    def count(self) -> int:
        return self.frames * SAMPLES_PER_BLOCK

    @property
    def start(self) -> int:
        return self.loop_start_frame * SAMPLES_PER_BLOCK


@dataclass(frozen=True)
class EngnBank:
    count: int
    data_offset: int
    data_size: int
    layers: tuple[EngnLayer, ...]


def _walk_layer(raw: bytes, start: int, index: int) -> tuple[int, int, bytes]:
    """Follow one PS-ADPCM layer until its end frame and collect loop metadata."""
    cur = start
    frames = 0
    loop_start = None
    while cur + BLOCK_BYTES <= len(raw):
        block = raw[cur:cur + BLOCK_BYTES]
        if block[0] >= 0x50:
            raise ValueError(f"ENGN layer {index} has invalid predictor/shift {block[0]:#x}")
        flag = block[1]
        if flag not in (0, 2, 3, 6):
            raise ValueError(f"ENGN layer {index} has invalid frame flags {flag:#x}")
        if flag & 0x04:
            if loop_start is not None:
                raise ValueError(f"ENGN layer {index} has multiple loop start frames")
            loop_start = frames
        frames += 1
        if flag & 0x01:
            if flag != 3 or loop_start is None:
                raise ValueError(f"ENGN layer {index} has invalid end frame {flag:#x}")
            payload = bytearray(raw[start:cur + BLOCK_BYTES])
            # GT7 WAVD owns the loop end point; its final frame continues.
            payload[-15] = 2
            return frames, loop_start, bytes(payload)
        cur += BLOCK_BYTES
    raise ValueError(f"ENGN layer {index} has no end frame")


def read_engn(raw: bytes) -> EngnBank:
    """Validate and decode one ENGN header and its RPM layers."""
    if len(raw) < HEADER_SIZE or raw[:4] != b"ENGN":
        raise ValueError("Expected GT4 ENGN sound bank")
    header_size, = struct.unpack_from("<I", raw, 0x08)
    data_size, = struct.unpack_from("<I", raw, 0x10)
    data_offset, = struct.unpack_from("<I", raw, 0x14)
    count, = struct.unpack_from("<I", raw, 0x18)
    table_offset, = struct.unpack_from("<I", raw, 0x1C)
    if not 3 <= count <= 9:
        raise ValueError(f"Unsupported ENGN layer count {count}")
    if table_offset != HEADER_SIZE or header_size != HEADER_SIZE + LAYER_SIZE * count:
        raise ValueError("Invalid ENGN header or layer table offset")
    if data_offset != header_size or data_offset + data_size != len(raw):
        raise ValueError("Invalid ENGN data span")
    layers = []
    previous = -1
    for i in range(count):
        rec = raw[HEADER_SIZE + LAYER_SIZE * i:HEADER_SIZE + LAYER_SIZE * (i + 1)]
        base_rpm, lo_rpm, hi_rpm, volume, pitch, offset = struct.unpack("<HhhhII", rec)
        if not 500 <= base_rpm <= 9768 or base_rpm <= previous:
            raise ValueError(f"Invalid ENGN layer {i} base RPM {base_rpm}")
        previous = base_rpm
        if lo_rpm != (0 if i == 0 else base_rpm) or hi_rpm != (32767 if i == count - 1 else base_rpm):
            raise ValueError(f"Invalid ENGN layer {i} RPM range")
        if not 1290 <= volume <= 16383:
            raise ValueError(f"Invalid ENGN layer {i} volume {volume}")
        if not 0x210 <= pitch <= 0x1174:
            raise ValueError(f"Invalid ENGN layer {i} pitch {pitch:#x}")
        start = data_offset + offset
        if start % BLOCK_BYTES or not data_offset <= start < len(raw):
            raise ValueError(f"Invalid ENGN layer {i} sample offset {offset:#x}")
        frames, loop_start, payload = _walk_layer(raw, start, i)
        layers.append(EngnLayer(i, base_rpm, lo_rpm, hi_rpm, volume, pitch, offset,
                                frames, loop_start, payload))
    return EngnBank(count, data_offset, data_size, tuple(layers))


def playback_rate(layer: EngnLayer) -> int:
    """Return the playback rate in Hz at the layer's base RPM."""
    return round(layer.rate * layer.pitch / PITCH_BASE)


_PREDICTOR = ((0, 0), (60, 0), (115, -52), (98, -55), (122, -60))


def decode_layer(layer: EngnLayer):
    """Decode a validated ENGN PS-ADPCM layer to signed 16-bit mono PCM."""
    import numpy as np

    samples = np.empty(layer.frames * SAMPLES_PER_BLOCK, dtype="<i2")
    pos = 0
    hist1 = hist2 = 0
    payload = layer.payload
    for frame in range(layer.frames):
        block = payload[frame * BLOCK_BYTES:(frame + 1) * BLOCK_BYTES]
        predictor, shift = block[0] >> 4, block[0] & 0x0F
        if predictor >= len(_PREDICTOR):
            raise ValueError(f"ENGN layer {layer.index} has unsupported predictor {predictor}")
        k0, k1 = _PREDICTOR[predictor]
        for byte in block[2:16]:
            for nibble in (byte & 0x0F, byte >> 4):
                delta = (nibble - 16 if nibble & 8 else nibble) << 12
                sample = ((hist1 * k0 + hist2 * k1) >> 6) + (delta >> shift)
                sample = max(-32768, min(32767, sample))
                hist2, hist1 = hist1, sample
                samples[pos] = sample
                pos += 1
    return samples
