# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT5 ESGX engine loops and SGXD startup -> private GT7 GTES2 banks.

Keep the host's control graph (camera, throttle, RPM slots) with private names.
Rebuild every audio stream from the selected car's own GT5 IR. No fallback
to an existing GT7 recording when an input is missing or unsupported.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Loop:
    rpm: int
    pitch: int
    rate: int
    count: int
    start: int
    payload: bytes


def _u32(buf, pos):
    return struct.unpack_from('<I', buf, pos)[0]


def _require(cond, message):
    if not cond:
        raise ValueError(message)


def read_esgx(raw):
    """Read the little-endian SGXD mono PS-ADPCM loops embedded in ESGX."""
    _require(raw[:4] == b'ESGX' and _u32(raw, 16) == 36, 'Expected GT5 ESGX')
    count = _u32(raw, 12)
    _require(0 < count <= 64 and 36 + 16 * count <= _u32(raw, 8), 'Invalid ESGX table')
    loops = []
    for i in range(count):
        rpm, _, _, _, pitch, p = struct.unpack_from('<4HII', raw, 36 + 16 * i)
        _require(rpm > 0 and pitch > 0 and (not loops or loops[-1].rpm < rpm), 'Bad RPM slots')
        _require(raw[p:p+4] == b'SGXD' and raw[p+16:p+20] == b'WAVE', 'Missing SGXD WAVE')
        codec, ch, rate = struct.unpack_from('<BBxxI', raw, p+40)
        frames, start, end, size, offset = struct.unpack_from('<5I', raw, p+64)
        _require((codec, ch) == (3, 1) and rate > 0, 'Expected mono PS-ADPCM')
        _require(frames == end == size // 16 * 28 and size % 16 == 0
                 and 0 < start < end and start % 28 == 0, 'Invalid GT5 loop points')
        base = p + _u32(raw, p+8) + offset
        data = bytearray(raw[base:base+size])
        _require(len(data) == size and max(data[::16]) < 0x50
                 and data[start // 28 * 16 + 1] == 6 and data[-15] == 3, 'Invalid GT5 ADPCM blocks')
        # GT7 WAVD owns the end point. Its final block uses continue, not stop.
        data[-15] = 2
        loops.append(Loop(rpm, pitch, rate, frames, start, bytes(data)))
    return loops


def bank_paths(bank):
    prefix = f'carsound/gtes2/{bank}/{bank}'
    return (prefix + '.gtesd1', prefix + '.gtesd2', f'carsound/start/{bank}.szd3')


def _sections(buf):
    _require(buf[:4] in (b'GTED', b'GTEB') and _u32(buf, 4) == len(buf), 'Bad GTES2 size')
    count = _u32(buf, 0x64)
    _require(0 < count <= 4096, 'Bad GTES2 directory')
    for i in range(count):
        rel = 0x68 + i * 4
        off = rel + _u32(buf, rel)
        _require(0x68 + count*4 <= off < len(buf), 'Bad GTES2 section offset')
        yield rel, off


def wave_rows(snd):
    wp = snd.find(b'WAVD')
    _require(snd[:4] == b'SNDZ' and wp >= 0, 'Expected SNDZ/WAVD')
    stride, count = struct.unpack_from('<II', snd, wp+4)
    _require(stride == 64 and 0 < count <= 128, 'Unsupported WAVD layout')
    for i in range(count):
        p = wp + 8 + i * stride
        name = p + 8 + _u32(snd, p+8)
        yield p, snd[name:snd.index(b'\0', name)].decode('ascii')


def _relative(buf, field):
    _require(0 <= field <= len(buf)-4, 'Invalid GTES2 pointer field')
    pos = field + _u32(buf, field)
    _require(field < pos < len(buf), 'Invalid GTES2 relative pointer')
    return pos


def _rename_prefix(buf, pos, old, new):
    _require(buf[pos:pos+5] == old and buf[pos+5:pos+6] in (b'_', b'\0'),
             'Unexpected GTES2 bank name')
    buf[pos:pos+5] = new


def _rekey_track(header, old, new, track_name, rows):
    """Rebuild the named WAVS, BLNS and REQS lookups, leaving index lookups alone."""
    _rename_prefix(header, 0x20, old, new)
    _require(header[0x84:0x88] == b'HTBS' and _u32(header, 0xec) == 0x80010,
             'Unsupported SNDZ lookup layout')
    # One string can be referenced by the blend, request and hash records.
    strings = set()
    for tag, field in ((b'WAVS', 0x11c), (b'BLNS', 0x13c), (b'REQS', 0x15c)):
        _require(header[field-4:field] == tag and _u32(header, field-8) == 1,
                 'Missing SNDZ name lookup')
        table = _relative(header, field)
        stride, buckets = struct.unpack_from('<HH', header, table)
        _require(stride == 20 and 0 < buckets <= 8, 'Invalid SNDZ buckets')
        names = [name for _, name in rows] if tag == b'WAVS' else [track_name]
        seen = set()
        for i in range(buckets):
            bucket = table + 4 + i * stride
            slot = _u32(header, bucket)
            start = _relative(header, bucket + 16)
            size, count = struct.unpack_from('<HH', header, start)
            _require(size == 12 and 0 < count <= len(names), 'Invalid SNDZ hash records')
            updated = []
            for j in range(count):
                record = start + 4 + j * size
                key, index = struct.unpack_from('<II', header, record)
                pos = _relative(header, record + 8)
                name = header[pos:header.index(0, pos)].decode('ascii')
                _require(index < len(names) and name == names[index] and index not in seen
                         and key == _name_hash(name) and key % 8 == slot, 'Invalid SNDZ name')
                seen.add(index)
                strings.add(pos)
                value = _name_hash(new.decode('ascii') + name[5:])
                _require(value % 8 == slot, 'Private SNDZ key would change bucket')
                updated.append((value, index, pos))
            # Changing the bank prefix can wrap a 32-bit name key. Sort the
            # entire record, retaining wave indices and relative string links.
            updated.sort()
            hashes = [key for key, _, _ in updated]
            _require(len(set(hashes)) == len(hashes), 'Duplicate private SNDZ name')
            for j, (key, index, pos) in enumerate(updated):
                record = start + 4 + j * size
                struct.pack_into('<III', header, record, key, index, pos-record-8)
            struct.pack_into('<III', header, bucket+4, int(np.bitwise_or.reduce(hashes)),
                             hashes[0], hashes[-1])
        _require(len(seen) == len(names), 'Incomplete SNDZ lookup')
    for pos in strings:
        _rename_prefix(header, pos, old, new)
    _require(old not in header, 'Unresolved SNDZ track name')


def _track(snd, old, new, track_name, loops, channels):
    # Drop the original wave region, including padding.
    rows = list(wave_rows(snd))
    first = _u32(snd, rows[0][0]+0x30)
    _require(first == min(_u32(snd, p+0x30) for p, _ in rows)
             and rows[-1][0] + 64 <= first < len(snd), 'Unordered SNDZ data')
    out = bytearray(snd[:first])
    _rekey_track(out, old, new, track_name, rows)
    _require(channels in (1, 2, 4), 'Unsupported GTES2 channel layout')
    for p, name in rows:
        _require(snd[p+21] == channels, f'TRCK/WAVD channel mismatch for {name}')
        rpm = int(name.rsplit('_', 1)[1])
        clip = min(loops, key=lambda c: abs(c.rpm - rpm))
        # The GT7 graph modulates pitch around the slot's nominal RPM.
        # Compensate for its distance to the source key and GT5 Q12 tuning.
        rate = round(clip.rate * clip.pitch * rpm / (4096 * clip.rpm))
        _require(8000 <= rate <= 192000, f'Unsupported rate {rate} for {name}')
        out.extend(bytes(-len(out) % 128))
        struct.pack_into('<BBxx7I', out, p + 20, 0x20, channels, rate, clip.count, 0,
                         clip.start, clip.count, len(clip.payload) * channels, len(out))
        # HEVAG interleaves one 16-byte block per channel. Keep the GT7
        # mixer's input width and GT5's original samples and per-channel loop.
        if channels == 1:
            out.extend(clip.payload)
        else:
            blocks = np.frombuffer(clip.payload, dtype='V16')
            out.extend(np.repeat(blocks, channels).tobytes())
    struct.pack_into('<I', out, 4, len(out))
    return out, len(rows)


def _binm_entries(control, sections, count):
    """Resolve GTED's second stream index. Each offset is relative to its own field."""
    directories = [p for p in sections if control[p:p+4] == b'BINM']
    _require(len(directories) == 1, 'Expected one GTES2 BINM directory')
    field = directories[0] + 16
    _require(field + 4 <= len(control), 'Truncated BINM header')
    table = field + _u32(control, field)
    end = table + 4 + 4 * count
    _require(field < table and end <= len(control) and _u32(control, table) == count,
             'Invalid BINM track directory')
    for field in range(table + 4, end, 4):
        entry = field + _u32(control, field)
        _require(end <= entry <= len(control) - 24, 'Invalid BINM entry')
        yield entry


def _running_sound(control, streams, bank, engine, exhaust):
    meta = bytearray(control)
    sections = [p for _, p in _sections(control)]
    tracks = [p for p in sections if control[p:p+4] == b'TRCK']
    vehicle, = [p for p in sections if control[p:p+4] == b'VHCL']
    directory = list(_sections(streams))
    _require(len(tracks) == len(directory), 'GTED/GTEB track mismatch')
    entries = _binm_entries(control, sections, len(tracks))
    buf = bytearray(streams[:0x68 + len(tracks)*4])
    old_name, new_name = control[16:21], str(bank).encode('ascii')
    _require(old_name.isdigit() and int(old_name) == _u32(control, vehicle+20),
             'GTES2 vehicle bank mismatch')
    _rename_prefix(meta, 16, old_name, new_name)
    _rename_prefix(buf, 16, old_name, new_name)
    for asset in sections:
        if control[asset:asset+4] == b'ASST':
            base = _relative(control, asset+32)
            _require(control[base:base+4] == b'SNDZ', 'Invalid GTES2 mixer asset')
            _rename_prefix(meta, base+32, old_name, new_name)
    struct.pack_into('<I', meta, vehicle+20, bank)
    names = set()
    waves = 0
    for track, (link, old), entry in zip(tracks, directory, entries, strict=True):
        off, size = struct.unpack_from('<II', control, track+32)
        _require(struct.unpack_from('<II', control, entry) == (off, size),
                 'GTES2 BINM/TRCK stream mismatch')
        _require((off, size) == (old+4, _u32(streams, old)) and off+size <= len(streams),
                 'Invalid GTES2 stream reference')
        role = control[track+24]
        _require(role < 7, 'Unknown GTES2 channel')
        # Close/far exhaust and overrun use GT5 exhaust. Cockpit, induction
        # and engine routes use GT5 engine. SGXD sources are single-channel.
        key = _relative(control, track+20)
        track_name = control[key:control.index(0, key)].decode('ascii')
        names.update((key, _relative(control, track+44), _relative(control, entry+12)))
        snd, count = _track(streams[off:off+size], old_name, new_name, track_name,
                            exhaust if role in (2, 3, 5) else engine, control[track+25])
        waves += count
        struct.pack_into('<I', buf, link, len(buf) - link)
        struct.pack_into('<II', meta, track+32, len(buf)+4, len(snd))
        meta[entry:entry+8] = meta[track+32:track+40]
        # Keep the template's authored per-track gain. The previous role-based
        # attenuation cut the exterior induction boost from 6.3096 to 0.3
        # (-26.5 dB) and made camera-dependent mixes inaudible.
        buf.extend(struct.pack('<I', len(snd)))
        buf.extend(snd)
    for pos in names:
        _rename_prefix(meta, pos, old_name, new_name)
    _require(old_name not in meta, 'Unresolved GTED track name')
    struct.pack_into('<I', buf, 4, len(buf))
    return bytes(meta), bytes(buf), len(tracks), waves


def _encode_start(pcm):
    """Encode 28-sample PS-ADPCM blocks, predictor 1, with decoder feedback."""
    history = 0
    blocks = bytearray()
    for samples in np.pad(pcm, (0, -len(pcm) % 28)).reshape(-1, 28).tolist():
        peak = max(abs(x - ((prev * 60 + 32) >> 6)) for x, prev in zip(samples, [history] + samples))
        step = 1
        shift = 12
        while step * 6 < peak and shift:
            step *= 2
            shift -= 1
        blocks.extend((0x10 | shift, 0))
        for j, sample in enumerate(samples):
            pred = (history * 60 + 32) >> 6
            delta = max(-8, min(7, (sample - pred + step // 2) // step))
            history = max(-32768, min(32767, pred + step * delta))
            if j % 2:
                blocks[-1] |= (delta & 15) << 4
            else:
                blocks.append(delta & 15)
    blocks[-15] = 1
    return blocks


def _name_hash(name):
    h = 0
    for ch in name.encode('ascii'):
        h = (131*h + ch) & 0xffffffff
    return h


def compatible_layout(bank):
    """Select a tested GTES2 container by SNDZ bucket, independent of ENGINE rows."""
    layouts = [i for i in (70141, 70122) if _name_hash(str(i)) % 8 == _name_hash(str(bank)) % 8]
    if len(layouts) != 1:
        raise ValueError('No verified GTES2 container for the allocated bank')
    return layouts[0]


def _startup(layout, bank, path, decoder):
    # GT5 starts are stereo AC-3 in an SGXD envelope. Decode only this
    # one-shot. Running loops never go through a lossy re-encode.
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / 'start.wav'
        subprocess.run([str(decoder), '-i', '-o', str(wav), str(path)],
                       check=True, stdout=subprocess.DEVNULL)
        with wave.open(str(wav), 'rb') as f:
            _require((f.getframerate(), f.getnchannels(), f.getsampwidth()) == (48000, 2, 2),
                     'Expected 48 kHz stereo startup sound')
            pcm = np.frombuffer(f.readframes(f.getnframes()), '<i2').reshape(-1, 2)
            mono = np.rint(pcm.mean(axis=1)).astype(np.int32)
    _require(len(mono) > 0 and np.any(mono), 'Empty GT5 start')
    return _startup_from_pcm(layout, bank, mono, 48000)


def _startup_from_pcm(layout, bank, mono, rate):
    """Encode decoded source PCM as a mono PS-ADPCM startup stream."""
    mono = np.asarray(mono, dtype=np.int32)
    _require(len(mono) > 0 and np.any(mono) and 8000 <= rate <= 192000, 'Invalid startup PCM')
    adpcm = _encode_start(mono)
    (p, name), = wave_rows(layout)
    old = name.removeprefix('#')
    offset = _u32(layout, p+48)
    _require(len(old) == 5 and p == 0x1e8 and offset == 0x10000, 'Unexpected startup bank')
    header = bytearray(layout[:offset])
    # Keep the two SNDZ name-table buckets and replace their stored keys.
    for key in ('', '#'):
        h, new = _name_hash(key+old), _name_hash(key+str(bank))
        _require(h % 8 == new % 8, 'Startup name bucket changed')
        pattern = struct.pack('<I', h)
        _require(header.count(pattern) == 4, 'Unexpected SNDZ lookup table')
        header = header.replace(pattern, struct.pack('<I', new))
    header = header.replace(old.encode(), str(bank).encode())
    struct.pack_into('<BBxx7I', header, p+20, 0x20, 1, rate, len(mono), 0, 0, 0, len(adpcm), offset)
    struct.pack_into('<I', header, 8, len(adpcm))
    return bytes(header + adpcm)


def _verify_gt4_audio(root: Path, manifest: dict, source: int) -> dict[str, str]:
    """Fail-closed GT4 ENGN check: engine/exhaust files must match archived source."""
    entries = manifest.get('audio_sources') or {}
    hashes = manifest.get('file_sha256') or {}
    _require(set(entries) == {'engine', 'exhaust'}, 'GT4 audio sources must be engine and exhaust')
    sound_id = f'{int(source):05}'
    aliases = {}
    for role, entry in sorted(entries.items()):
        rel = f'audio/{role}.engn'
        origin = str(entry.get('source') or '')
        _require(origin in set(manifest.get('audio_files') or []),
                 f'GT4 audio source is not archived: {origin}')
        _require(f'{sound_id}' in re.findall(r'\d{5}', origin),
                 f'GT4 audio source does not carry sound id {sound_id}')
        path = root / rel
        _require(path.is_file(), f'Missing GT4 audio file {rel}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(entry.get('sha256') == digest == hashes.get(rel),
                 f'Stale or mismatched GT4 audio file {rel}')
        _require(entry.get('format') == 'ENGN', f'Unsupported GT4 audio format for {role}')
        aliases[rel] = origin
    return aliases


def _verify_gt6_audio(root: Path, manifest: dict, source: int) -> dict[str, str]:
    """Fail-closed GT6 audio check: aliases must be complete and byte-identical."""
    aliases = manifest.get('audio_aliases') or {}
    _require(set(aliases) == {'engine.esgx', 'exhaust.esgx', 'start.sgd'},
             'GT6 audio aliases must contain engine.esgx, exhaust.esgx and start.sgd')
    listed = set(manifest.get('audio_files') or [])
    hashes = manifest.get('file_sha256') or {}
    sound_id = f'{int(source):05}'
    for canonical, origin in sorted(aliases.items()):
        origin_rel = 'audio/' + origin
        canonical_rel = 'audio/' + canonical
        _require(origin_rel in listed, f'GT6 audio origin not listed: {origin}')
        origin_path, canonical_path = root / origin_rel, root / canonical_rel
        _require(origin_path.is_file() and canonical_path.is_file(), f'Missing GT6 audio alias {canonical}')
        _require(sound_id in re.findall(r'\d{5}', origin), f'GT6 audio origin does not carry sound id {sound_id}')
        origin_hash = hashlib.sha256(origin_path.read_bytes()).hexdigest()
        canonical_hash = hashlib.sha256(canonical_path.read_bytes()).hexdigest()
        _require(hashes.get(origin_rel) == origin_hash, f'Stale GT6 audio origin {origin}')
        _require(origin_hash == canonical_hash, f'GT6 audio alias differs from origin: {canonical}')
        _require(hashes.get(canonical_rel) == canonical_hash, f'Stale GT6 audio alias {canonical}')
    return {canonical: origin for canonical, origin in sorted(aliases.items())}


def compile_audio(vfs, ir, layout_id, bank, runtime=None, *, decoder=None):
    """Return a GT5-only waveform set and the independent overlay paths."""
    _require(10000 <= bank <= 99999, 'Expected a five-digit GTES2 ID')
    root = Path(ir)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    source = json.loads((root/'physics.json').read_text(encoding='utf-8'))['engine']['sound_id']
    audio_sources = None
    source_gen = manifest.get('source_gen', 'gt5')
    gt4_startup = None
    if manifest.get('gt5_asset_sources') is not None:
        for key, filename in [('engine_sound', 'engine.esgx'), ('exhaust_sound', 'exhaust.esgx'),
                              ('engine_start', 'start.sgd')]:
            rel = 'audio/' + filename
            entry = manifest['gt5_asset_sources'].get(key, {})
            _require(Path(entry.get('vfs_path', '')).stem == f'{source:05}'
                     and hashlib.sha256((root/rel).read_bytes()).hexdigest() == manifest['file_sha256'][rel],
                     f'Missing or stale GT5 sound {key}. Re-export the IR.')
    elif source_gen == 'gt6':
        audio_sources = _verify_gt6_audio(root, manifest, source)
        _require(layout_id == compatible_layout(bank), 'GT6 audio layout does not match the bank')
    elif source_gen == 'gt4':
        audio_sources = _verify_gt4_audio(root, manifest, source)
        _require(layout_id == compatible_layout(bank), 'GT4 audio layout does not match the bank')
    else:
        raise ValueError('Unknown audio source generation')
    if source_gen == 'gt4':
        from modkit.frontends.gt4.engn import decode_layer, playback_rate, read_engn
        engn_engine = read_engn((root / 'audio/engine.engn').read_bytes())
        engn_exhaust = read_engn((root / 'audio/exhaust.engn').read_bytes())
        engine = [Loop(l.rpm, l.pitch, l.rate, l.count, l.start, l.payload) for l in engn_engine.layers]
        exhaust = [Loop(l.rpm, l.pitch, l.rate, l.count, l.start, l.payload) for l in engn_exhaust.layers]
        # GT4 has no distinct startup file. Derive a one-shot from the source
        # idle layer's own loop instead of using any GT7 recording.
        idle = engn_engine.layers[0]
        pcm = decode_layer(idle)
        start = int(idle.start)
        wanted = min(len(pcm) - start, 44100)
        if wanted < 28:
            pcm = np.roll(pcm, -start)
            wanted = min(len(pcm), 44100)
        else:
            pcm = pcm[start:start + wanted]
        pcm = pcm.astype(np.int32).copy()
        fade = min(len(pcm) // 4, 2205)
        if fade > 1:
            pcm[-fade:] = np.rint(pcm[-fade:] * np.linspace(1.0, 0.0, fade)).astype(np.int32)
        # ENGN layers are authored at 44.1 kHz but play at pitch/4096.
        # Encoding the excerpt at the source rate made the startup 2.3x fast.
        gt4_startup = (pcm, playback_rate(idle))
    else:
        engine = read_esgx((root/'audio/engine.esgx').read_bytes())
        exhaust = read_esgx((root/'audio/exhaust.esgx').read_bytes())
    if runtime is None:
        meta, streams, startup = (vfs.read_node(vfs.lookup(p)[2]) for p in bank_paths(layout_id))
    else:
        meta, streams, startup = (runtime[f'{layout_id}/{part}'] for part in ('control', 'streams', 'start'))
    meta, streams, tracks, waves = _running_sound(meta, streams, bank, engine, exhaust)
    if gt4_startup is not None:
        start = _startup_from_pcm(startup, bank, gt4_startup[0], gt4_startup[1])
    else:
        if decoder is None:
            from modkit.config import ConfigError, get_config
            decoder = get_config().tools.vgmstream
            if decoder is None:
                raise ConfigError('tools.vgmstream is not configured; install vgmstream-cli and set [tools] vgmstream')
        if not Path(decoder).is_file():
            raise FileNotFoundError(f'vgmstream-cli not found: {decoder}')
        start = _startup(startup, bank, root/'audio/start.sgd', str(decoder))
    report = {
        'source_id': source, 'sound_bank_id': bank, 'layout_id': layout_id,
        'source_gen': source_gen,
        'tracks': tracks, 'waves': waves,
        'engine_loops': len(engine), 'exhaust_loops': len(exhaust),
    }
    if gt4_startup is not None:
        report['startup_source'] = 'gt4_engine_idle_excerpt'
        report['startup_rate'] = gt4_startup[1]
    if audio_sources is not None:
        report['audio_aliases'] = audio_sources
    return list(zip(bank_paths(bank), (meta, streams, start))), report
