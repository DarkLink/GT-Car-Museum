#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only unified archive reader for GT5 PDIPFS and GT.VOL.

Never modifies original GT5 files (opens GT.VOL strictly in 'rb' mode and uses a
temporary NTFS sparse shadow slice when extracting GT.VOL-only files via GTToolsSharp).
Does not hardcode or store any proprietary keys; relies on a user-supplied key directory
containing key.json at runtime.
"""

from __future__ import annotations

import ctypes
import hashlib
import msvcrt
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from modkit.config import ConfigError, get_config

SECTOR_SIZE = 0x800
FSCTL_SET_SPARSE = 0x000900C4

_LINE_RE = re.compile(
    r'^(?P<path>.+?)\s+-\s+Flags:\s+(?P<flags>[^|]+?)\s+\|\s+'
    r'FileIndex:\s+(?P<fi>\d+)\s+\((?P<rel>[^)]+)\)\s+\|\s+'
    r'SegIndex:\s+(?P<seg>\d+),\s+ZSize:\s+(?P<zsize>[0-9A-Fa-f]+)\s+\|\s+'
    r'Size:\s+(?P<size>[0-9A-Fa-f]+)'
)


def align_up(value: int, align: int = SECTOR_SIZE) -> int:
    return (value + align - 1) & ~(align - 1)


@dataclass(frozen=True)
class ArchiveEntry:
    path: str
    file_index: int
    cache_rel: str
    seg_index: int
    zsize: int
    size: int
    compressed: bool
    source: str  # 'pdipfs' or 'gtvol'


def parse_listfiles(txt_path: Path, source: str) -> Dict[str, ArchiveEntry]:
    entries: Dict[str, ArchiveEntry] = {}
    with open(txt_path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = _LINE_RE.match(line)
            if not m:
                continue
            p = m.group('path').replace('\\', '/')
            entries[p] = ArchiveEntry(
                path=p,
                file_index=int(m.group('fi')),
                cache_rel=m.group('rel').replace('\\', '/'),
                seg_index=int(m.group('seg')),
                zsize=int(m.group('zsize'), 16),
                size=int(m.group('size'), 16),
                compressed=('Compressed' in m.group('flags')),
                source=source,
            )
    return entries


class Gt5ArchiveReader:
    """Unified read-only extractor across GT5 PDIPFS (v2.11 overlay) and base GT.VOL."""

    def __init__(
        self,
        pdipfs_dir: Path | str | None = None,
        gt_vol_path: Path | str | None = None,
        gttools_exe: Path | str | None = None,
        cache_dir: Path | str | None = None,
        key_dir: Path | str | None = None,
    ) -> None:
        cfg = get_config()
        def required(value, configured, label):
            chosen = value if value is not None else configured
            if chosen is None:
                raise ConfigError(f"{label} is not configured; set it in config.local.toml, "
                                  f"a GTCM_* environment variable, or pass it to Gt5ArchiveReader")
            return Path(chosen)
        self.cfg = cfg
        self.pdipfs_dir = required(pdipfs_dir, cfg.gt5.pdipfs_dir, 'gt5.pdipfs_dir')
        self.gt_vol_path = required(gt_vol_path, cfg.gt5.vol_path, 'gt5.vol_path')
        self.cache_dir = required(cache_dir, cfg.gt5.cache_dir, 'gt5.cache_dir')
        self.key_dir = required(key_dir, cfg.gt5.key_dir, 'gt5.key_dir')
        self.gttools_exe = Path(gttools_exe) if gttools_exe is not None else cfg.tools.gttools
        if cfg.workspace.compat:
            cfg.ensure_output_path(self.cache_dir, label='gt5.cache_dir')
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._pdipfs_entries: Optional[Dict[str, ArchiveEntry]] = None
        self._gtvol_entries: Optional[Dict[str, ArchiveEntry]] = None
        self._pdipfs_physical: Dict[str, bool] = {}
        self._gtvol_base_off: Optional[int] = None
        self._build_info: Optional[dict] = None
        self._added = set()
        self._replaced = set()
        self._backup = self.pdipfs_dir.with_name('PDIPFS_before_mod')
        self._patch_input = self.pdipfs_dir
        marker = self.pdipfs_dir.parent / 'mod_installed.txt'
        if self.pdipfs_dir.name == 'PDIPFS' and marker.is_file():
            for line in marker.read_text(encoding='utf-8-sig').splitlines():
                if line.startswith(('+ ', '* ')):
                    key = line[2:].strip().replace('\\', '/').upper()
                    (self._added if line[0] == '+' else self._replaced).add(key)
            if 'K/4D' not in self._replaced or not (self._backup / 'K/4D').is_file():
                raise ValueError('Installed GT5 mod lacks a restorable original PDIPFS header')
            # Use a private sparse view of the pre-mod files. Never switch the live installation.
            digest = hashlib.sha256((self._backup / 'K/4D').read_bytes()).hexdigest()
            self._patch_input = self.cache_dir.resolve() / 'stock-pdipfs' / digest
            self._stage_patch_file('K/4D')
            toc_file = self._patch_input / 'toc-key.txt'
            if not toc_file.exists():
                probe = self._run_gttools(['listfiles', '-i', str(self._patch_input),
                                           '-o', str(self._patch_input / 'probe.txt')])
                match = re.search(r'Volume Patch Path Table of contents located at: (.+)', probe)
                if not match:
                    raise ValueError('Cannot locate the original GT5 patch directory')
                rel = Path(match[1].strip()).relative_to(self._patch_input).as_posix()
                self._stage_patch_file(rel)
                toc_file.write_text(rel, encoding='ascii')
            else:
                self._stage_patch_file(toc_file.read_text(encoding='ascii'))
        self.patch_sha256 = hashlib.sha256((self._patch_input / 'K/4D').read_bytes()).hexdigest()

    def _patch_file(self, rel: str) -> Optional[Path]:
        if not re.fullmatch(r'[A-Za-z0-9]+(?:/[A-Za-z0-9]+)*', rel):
            raise ValueError(f'Unexpected patch key {rel!r}')
        if rel.upper() in self._added:
            return None
        return (self._backup if rel.upper() in self._replaced else self.pdipfs_dir) / rel

    def _stage_patch_file(self, rel: str) -> None:
        src = self._patch_file(rel)
        if not src or not src.is_file():
            raise FileNotFoundError(f'Original GT5 patch file unavailable: {rel}')
        dst = self._patch_input / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    def _run_gttools(self, args: List[str]) -> str:
        if self.gttools_exe is None:
            raise ConfigError(
                "tools.gttools is not configured; install GTToolsSharp (.NET 10) and set "
                "[tools] gttools = <path to GTToolsSharp.exe or GTToolsSharp.dll>"
            )
        tool = Path(self.gttools_exe)
        if not tool.is_file():
            raise ConfigError(f"GTToolsSharp not found: {tool}")
        if tool.suffix.lower() == '.dll':
            cmd = ['dotnet', str(tool)] + args
        else:
            cmd = [str(tool)] + args
        env = dict(os.environ)
        env.setdefault('DOTNET_ROLL_FORWARD', 'Major')
        res = subprocess.run(
            cmd,
            cwd=str(self.key_dir),
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f'GTToolsSharp failed (rc={res.returncode}): {" ".join(cmd)}\n'
                f'STDOUT: {res.stdout[-1000:]}\nSTDERR: {res.stderr[-1000:]}'
            )
        return res.stdout

    def ensure_indexes(self, force_refresh: bool = False) -> None:
        pdipfs_txt = self.cache_dir.resolve() / f'pdipfs-{self.patch_sha256}.txt'
        gtvol_txt = self.cache_dir / 'gtvol_files.txt'
        meta_json = self.cache_dir / 'vol_meta.json'

        if force_refresh or not pdipfs_txt.exists():
            self._run_gttools(['listfiles', '-i', str(self._patch_input), '-o', str(pdipfs_txt)])
            self._pdipfs_entries = None
            self._pdipfs_physical.clear()

        if force_refresh or not gtvol_txt.exists() or not meta_json.exists():
            head_vol = self.cache_dir / '_gtvol_head.vol'
            try:
                with open(self.gt_vol_path, 'rb') as vf:
                    head_data = vf.read(8 * 1024 * 1024)
                head_vol.write_bytes(head_data)
                stdout = self._run_gttools(['listfiles', '-i', str(head_vol), '-o', str(gtvol_txt)])
            finally:
                if head_vol.exists():
                    head_vol.unlink()

            toc_zsize = 0
            toc_offset = 0x800
            title_id = ''
            pfs_ver = ''
            m_sz = re.search(r'TOC Size:\s*0x([0-9A-Fa-f]+)', stdout)
            if m_sz:
                toc_zsize = int(m_sz.group(1), 16)
            m_off = re.search(r'TOC Entry Index is \d+ \(Offset:\s*0x([0-9A-Fa-f]+)\)', stdout)
            if m_off:
                toc_offset = int(m_off.group(1), 16)
            m_tid = re.search(r"Title ID:\s*'([^']+)'", stdout)
            if m_tid:
                title_id = m_tid.group(1)
            m_ver = re.search(r"PFS Version/Serial No:\s*'([^']+)'", stdout)
            if m_ver:
                pfs_ver = m_ver.group(1)

            gtvol_entries = parse_listfiles(gtvol_txt, 'gtvol')
            min_seg = min((e.seg_index for e in gtvol_entries.values()), default=0)
            base_off = align_up(toc_offset + toc_zsize, SECTOR_SIZE) if min_seg == 0 and toc_zsize > 0 else 0

            import json
            meta = {
                'title_id': title_id,
                'pfs_ver': pfs_ver,
                'toc_offset': toc_offset,
                'toc_zsize': toc_zsize,
                'gtvol_base_off': base_off,
                'gtvol_size': self.gt_vol_path.stat().st_size,
                'gtvol_count': len(gtvol_entries),
            }
            meta_json.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            self._gtvol_entries = gtvol_entries
            self._gtvol_base_off = base_off
            self._build_info = meta
        else:
            import json
            meta = json.loads(meta_json.read_text(encoding='utf-8'))
            self._build_info = meta
            self._gtvol_base_off = int(meta['gtvol_base_off'])

        if self._pdipfs_entries is None:
            self._pdipfs_entries = parse_listfiles(pdipfs_txt, 'pdipfs')
        if self._gtvol_entries is None:
            self._gtvol_entries = parse_listfiles(gtvol_txt, 'gtvol')

    @property
    def pdipfs_entries(self) -> Dict[str, ArchiveEntry]:
        self.ensure_indexes()
        assert self._pdipfs_entries is not None
        return self._pdipfs_entries

    @property
    def gtvol_entries(self) -> Dict[str, ArchiveEntry]:
        self.ensure_indexes()
        assert self._gtvol_entries is not None
        return self._gtvol_entries

    @property
    def build_info(self) -> dict:
        self.ensure_indexes()
        assert self._build_info is not None
        return self._build_info

    def is_in_pdipfs(self, path: str) -> bool:
        norm = path.replace('\\', '/')
        if norm in self._pdipfs_physical:
            return self._pdipfs_physical[norm]
        entry = self.pdipfs_entries.get(norm)
        src = self._patch_file(entry.cache_rel) if entry else None
        present = bool(src and src.is_file())
        self._pdipfs_physical[norm] = present
        return present

    def resolve_source(self, path: str) -> Optional[str]:
        norm = path.replace('\\', '/')
        if self.is_in_pdipfs(norm):
            return 'pdipfs'
        if norm in self.gtvol_entries:
            return 'gtvol'
        return None

    def get_entry(self, path: str) -> Optional[ArchiveEntry]:
        norm = path.replace('\\', '/')
        if self.is_in_pdipfs(norm):
            return self.pdipfs_entries[norm]
        return self.gtvol_entries.get(norm)

    def list_paths(self, prefix: Optional[str] = None) -> List[str]:
        keys = sorted(self.pdipfs_entries.keys())
        if prefix:
            p = prefix.replace('\\', '/')
            return [k for k in keys if k.startswith(p)]
        return keys

    def extract_files(
        self,
        paths: Iterable[str],
        out_dir: Path | str,
        overwrite: bool = False,
    ) -> Dict[str, Path]:
        """Extract files from PDIPFS (preferred) or GT.VOL sparse shadow into out_dir."""
        self.ensure_indexes()
        assert self._gtvol_base_off is not None
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        results: Dict[str, Path] = {}
        pdipfs_batch: List[ArchiveEntry] = []
        gtvol_batch: List[ArchiveEntry] = []

        seen = set()
        for raw_p in paths:
            p = raw_p.replace('\\', '/')
            if p in seen:
                continue
            seen.add(p)
            dest = out_root / p
            if not overwrite and dest.exists() and dest.stat().st_size > 0:
                results[p] = dest
                continue
            if self.is_in_pdipfs(p):
                if self._patch_input != self.pdipfs_dir:
                    self._stage_patch_file(self.pdipfs_entries[p].cache_rel)
                pdipfs_batch.append(self.pdipfs_entries[p])
            elif p in self.gtvol_entries:
                gtvol_batch.append(self.gtvol_entries[p])
            else:
                raise FileNotFoundError(f'Path not found in PDIPFS or GT.VOL: {p}')

        # Extract PDIPFS batch in chunks
        if pdipfs_batch:
            for i in range(0, len(pdipfs_batch), 120):
                chunk = pdipfs_batch[i : i + 120]
                indices = [str(e.file_index) for e in chunk]
                self._run_gttools(
                    ['unpack', '-i', str(self._patch_input), '-o', str(out_root.resolve()), '--no-print', '--indices']
                    + indices
                )

        # Extract GT.VOL-only batch via temporary NTFS sparse shadow
        if gtvol_batch:
            sparse_vol = self.cache_dir / '_sparse_gt.vol'
            vol_size = self.gt_vol_path.stat().st_size
            kernel32 = ctypes.windll.kernel32
            try:
                if sparse_vol.exists():
                    sparse_vol.unlink()
                with open(self.gt_vol_path, 'rb') as src, open(sparse_vol, 'wb') as dst:
                    handle = msvcrt.get_osfhandle(dst.fileno())
                    br = ctypes.c_ulong(0)
                    ok = kernel32.DeviceIoControl(
                        ctypes.c_void_p(handle),
                        FSCTL_SET_SPARSE,
                        None,
                        0,
                        None,
                        0,
                        ctypes.byref(br),
                        None,
                    )
                    if not ok:
                        raise OSError('FSCTL_SET_SPARSE failed on shadow GT.VOL')
                    dst.truncate(vol_size)
                    dst.seek(0)
                    dst.write(src.read(2 * 1024 * 1024))
                    for e in gtvol_batch:
                        off = self._gtvol_base_off + e.seg_index * SECTOR_SIZE
                        length = align_up(max(e.zsize, 1), SECTOR_SIZE) + SECTOR_SIZE
                        src.seek(off)
                        dst.seek(off)
                        dst.write(src.read(length))

                for i in range(0, len(gtvol_batch), 120):
                    chunk = gtvol_batch[i : i + 120]
                    indices = [str(e.file_index) for e in chunk]
                    self._run_gttools(
                        ['unpack', '-i', str(sparse_vol), '-o', str(out_root.resolve()), '--no-print', '--indices']
                        + indices
                    )
            finally:
                if sparse_vol.exists():
                    sparse_vol.unlink()

        for e in pdipfs_batch + gtvol_batch:
            dest = out_root / e.path
            if not dest.exists() or dest.stat().st_size == 0:
                raise RuntimeError(f'Extraction failed or produced 0-byte file: {e.path} (source={e.source})')
            results[e.path] = dest

        return results




def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description='Inspect GT5 PDIPFS/GT.VOL archive indexes (read-only).')
    parser.add_argument('--prefix', help='optional path prefix to list')
    args = parser.parse_args()
    reader = Gt5ArchiveReader()
    reader.ensure_indexes()
    print('GT5 archive reader initialized')
    print('  title_id:', reader.build_info.get('title_id'))
    print('  PDIPFS virtual entries:', len(reader.pdipfs_entries))
    print('  GT.VOL entries:', len(reader.gtvol_entries))
    if args.prefix:
        for path in reader.list_paths(args.prefix):
            print(' ', path)


if __name__ == '__main__':
    main()
