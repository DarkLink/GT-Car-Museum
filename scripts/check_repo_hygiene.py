#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Repository hygiene guard for the public GT-Car-Museum tree.

Scans Git index blobs (default), the HEAD tree (--all), every object reachable
from refs (--history), or an sdist/wheel directory (--sdist) for forbidden
paths, binaries, local paths, secrets, old encrypted-VFS/RT05 code, long hex
constants, and vehicle-specific text. Findings are reported with path/rule and
the process exits non-zero. The guard never edits files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fnmatch
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile

MAX_BYTES = 500 * 1024
ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST_PATH = ROOT / "scripts" / "hygiene_allowlist.toml"

FORBIDDEN_DIRS = {
    ".cache", ".git", "archive", "build", "checkpoints", "data", "diagnostics",
    "dist", "local", "local-plan", "logs", "out", "packs", "plan", "private",
    "screenshots", "scratch", "tmp-import", "tools", "workspace",
}
FORBIDDEN_NAMES = {
    "key.json", "keys.json", "config.local.toml", ".env", ".netrc", ".npmrc",
    ".pypirc", "id_rsa", "id_ed25519", "credentials.json",
}
FORBIDDEN_SUFFIXES = (
    ".pvfs", ".raw", ".idx", ".vol", ".bin", ".elf", ".prx", ".sprx", ".sfo",
    ".plt", ".rt2", ".rtext", ".rt04", ".dmsb", ".gpb", ".gpb4", ".map4", ".m4",
    ".m4b", ".adc", ".dbt", ".sdb", ".idi", ".specdb", ".img", ".txs", ".txs3",
    ".txp", ".jxl", ".dds", ".gnf", ".sepdat", ".mdl3", ".mdl4", ".glb", ".gltf",
    ".gtf", ".esgx", ".sgd", ".sndz", ".sdat", ".trp", ".pkg", ".psarc", ".iso",
    ".pfs", ".rap", ".edat", ".at9", ".szd", ".szd1", ".szd2", ".szd3", ".sqlite",
    ".sqlite3", ".db", ".lib", ".pak", ".dll", ".exe", ".pdb", ".zip", ".7z",
    ".tar", ".gz", ".rar", ".xz", ".tgz", ".npy", ".npz", ".pkl", ".pickle",
    ".parquet", ".ttf", ".otf", ".woff", ".woff2", ".jpg", ".jpeg", ".png",
    ".webp", ".gif", ".bmp", ".tif", ".avif", ".svg", ".mp4", ".webm", ".mkv",
    ".avi", ".wav", ".mp3", ".flac", ".opus", ".ogg", ".m4a", ".aac", ".log",
    ".tmp", ".bak", ".orig", ".csv", ".pyc", ".pyo", ".pem", ".key", ".p12",
    ".pfx", ".jks", ".toml.bak",
)
BINARY_MAGICS = (
    b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"PK\x03\x04", b"\x7fELF",
    b"SQLite format 3\x00", b"IDP0", b"4LDM", b"3SXT", b"PVFS\x01\r\n\x1a",
    b"MDL3", b"RT04", b"GPB4", b"TXS3",
)

# Rules intentionally do not echo matched content in reports.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("user-home-path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]Users[\\/]", re.I)),
    ("absolute-drive-path", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")),
    ("gemini-path", re.compile(r"\.gemini(?:[\\/]|$)", re.I)),
    ("uuid-path", re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("forbidden-identifier", re.compile(
        r"\b(?:CACHE_NAME_LOOKUP_TABLE|CRC32_TABLE|FORMATTER_CODE|chacha20_state_decrypt|"
        r"crc32_decrypt|extract_keys_from_eboot|extract_rt05_key_from_eboot|Rt05Editor|"
        r"rt05_writer|ChaCha20|Salsa20|gt7_vfs|patch_gt_idx_with_inserts|gt7_rt05)\b")),
    ("private-boundary", re.compile(r"workspace[/\\]private|private[/\\]legacy_gt7", re.I)),
    ("legacy-repo-name", re.compile(r"GT7-Museum")),
    ("legacy-encrypted-vfs-api", re.compile(r"\bbuild_delta_vol\b")),
    ("long-hex", re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64,}(?![0-9a-fA-F])")),
    ("vehicle-specific-text", re.compile(
        r"furai_concept_08|dome_zero_78|elise_111r_04|_908_hdi_fap|ford_gt_06_t|"
        r"Furai|DOME-ZERO|Elise 111R|Peugeot\s*908|908\s*HDi|Ford\s*GT\s*LM", re.I)),
]
CODE_SUFFIXES = {".py", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".ps1", ".sh"}
GENERIC_ALLOWED_SUFFIXES = {".py", ".md", ".toml", ".txt", ".yml", ".yaml"}
GENERIC_ALLOWED_NAMES = {
    ".gitignore", ".gitattributes", ".editorconfig", "CODEOWNERS", "LICENSE", "MANIFEST.in",
}
GENERIC_ALLOWED_PREFIXES = (
    ".github/", "examples/packs/example/", "LICENSES/", "docs/", "modkit/", "scripts/",
)
VCS_MAGIC_MODE = {"120000", "160000"}


@dataclass(frozen=True)
class AllowEntry:
    path: str
    rules: frozenset[str]
    match: str | None
    reason: str
    reviewer: str
    date: str


@dataclass(frozen=True)
class Candidate:
    path: str
    data: bytes
    mode: str = "100644"
    source: str = "index"


@dataclass(frozen=True)
class Violation:
    path: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.path}: [{self.rule}] {self.detail}"


class GuardError(RuntimeError):
    pass


def load_allowlist(path: Path = ALLOWLIST_PATH) -> list[AllowEntry]:
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    entries: list[AllowEntry] = []
    for number, item in enumerate(raw.get("allow", []), 1):
        missing = [k for k in ("path", "rules", "reason", "reviewer", "date") if not item.get(k)]
        if missing:
            raise GuardError(f"allowlist entry {number} missing {', '.join(missing)}")
        rules = item["rules"]
        if isinstance(rules, str):
            rules = [rules]
        if not rules:
            raise GuardError(f"allowlist entry {number} has no rules")
        entries.append(AllowEntry(
            path=str(item["path"]),
            rules=frozenset(str(r) for r in rules),
            match=None if item.get("match") is None else str(item["match"]),
            reason=str(item["reason"]),
            reviewer=str(item["reviewer"]),
            date=str(item["date"]),
        ))
    return entries


def normalize_repo_path(path: str) -> str:
    text = path.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text.lstrip("/")


def path_allowed_by_shape(path: str) -> bool:
    p = PurePosixPath(path)
    name = p.name
    if name in GENERIC_ALLOWED_NAMES:
        return True
    if path.startswith(GENERIC_ALLOWED_PREFIXES):
        return p.suffix in GENERIC_ALLOWED_SUFFIXES or (
            path.startswith("examples/packs/example/") and p.suffix == ".json"
        ) or (path.startswith(".github/") and p.suffix in {".md", ".yml", ".yaml"})
    return p.suffix in GENERIC_ALLOWED_SUFFIXES and "/" not in path


def is_allowlisted(entry: AllowEntry, path: str, rule: str, match_text: str | None = None) -> bool:
    if not fnmatch.fnmatchcase(path, entry.path):
        return False
    if rule not in entry.rules and "*" not in entry.rules:
        return False
    if entry.match is not None:
        if match_text is None:
            return False
        return entry.match in match_text
    return True


def allowlisted(path: str, rule: str, allow: list[AllowEntry], match_text: str | None = None) -> bool:
    return any(is_allowlisted(e, path, rule, match_text) for e in allow)


def check_path(path: str, allow: list[AllowEntry]) -> list[Violation]:
    path = normalize_repo_path(path)
    out: list[Violation] = []
    parts = [p.lower() for p in PurePosixPath(path).parts]
    example_pack = path.startswith("examples/packs/example/")
    for part in parts[:-1]:
        if part in FORBIDDEN_DIRS and not example_pack:
            rule = "forbidden-directory"
            if not allowlisted(path, rule, allow, part):
                out.append(Violation(path, rule, f"directory {part!r} is forbidden"))
    lower_name = parts[-1] if parts else ""
    if lower_name in FORBIDDEN_NAMES:
        rule = "forbidden-filename"
        if not allowlisted(path, rule, allow, lower_name):
            out.append(Violation(path, rule, "local key/config filename is forbidden"))
    for suffix in FORBIDDEN_SUFFIXES:
        if lower_name.endswith(suffix):
            rule = "forbidden-extension"
            if not allowlisted(path, rule, allow, suffix):
                out.append(Violation(path, rule, f"extension {suffix!r} is forbidden"))
            break
    if path.lower().startswith(".git/") or "/.git/" in path.lower():
        out.append(Violation(path, "forbidden-directory", ".git internals are never scanned as content"))
    return out


def check_shape(path: str, allow: list[AllowEntry]) -> list[Violation]:
    if path_allowed_by_shape(path):
        return []
    rule = "unreviewed-file-type"
    if allowlisted(path, rule, allow, path):
        return []
    return [Violation(path, rule, "path/extension is not in the reviewed public allowlist")]


def looks_binary(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return True
    return any(data.startswith(magic) for magic in BINARY_MAGICS)


def check_content(path: str, data: bytes, allow: list[AllowEntry], *, code_only: bool = False) -> list[Violation]:
    path = normalize_repo_path(path)
    out: list[Violation] = []
    if len(data) > MAX_BYTES:
        rule = "oversize-file"
        if not allowlisted(path, rule, allow, str(len(data))):
            out.append(Violation(path, rule, f"{len(data)} bytes exceeds {MAX_BYTES}"))
    if looks_binary(data):
        rule = "binary-content"
        if not allowlisted(path, rule, allow, path):
            out.append(Violation(path, rule, "binary magic or NUL byte detected"))
        return out
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        rule = "non-utf8-text"
        if not allowlisted(path, rule, allow, path):
            out.append(Violation(path, rule, "text file is not valid UTF-8"))
        return out
    suffix = PurePosixPath(path).suffix.lower()
    for rule, pattern in PATTERNS:
        # Vehicle-specific text is banned in source/config; docs may describe
        # known issues once reviewed and allowlisted.
        if rule == "vehicle-specific-text" and code_only and suffix not in CODE_SUFFIXES:
            continue
        for match in pattern.finditer(text):
            matched = match.group(0)
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.end())
            if line_end == -1:
                line_end = len(text)
            line = text[line_start:line_end]
            if not allowlisted(path, rule, allow, line):
                out.append(Violation(path, rule, f"matched {len(matched)}-char token"))
                break
    return out


def scan_candidates(candidates: list[Candidate], allow: list[AllowEntry]) -> list[Violation]:
    violations: list[Violation] = []
    for item in candidates:
        path = normalize_repo_path(item.path)
        if item.mode in VCS_MAGIC_MODE:
            violations.append(Violation(path, "vcs-link", f"git mode {item.mode} (symlink/submodule) is forbidden"))
            continue
        violations.extend(check_path(path, allow))
        violations.extend(check_shape(path, allow))
        violations.extend(check_content(path, item.data, allow, code_only=True))
    return violations


def _run_git(args: list[str], *, text: bool = False) -> bytes | str:
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=text,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", b"")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        raise GuardError(f"git {' '.join(args)} failed: {stderr.strip() or exc}") from exc
    return result.stdout


def git_has_head() -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _read_blob(oid: str) -> bytes:
    return _run_git(["cat-file", "-p", oid])  # type: ignore[return-value]


def index_candidates() -> list[Candidate]:
    raw = _run_git(["ls-files", "--stage", "-z"])
    assert isinstance(raw, bytes)
    out: list[Candidate] = []
    for record in raw.split(b"\x00"):
        if not record:
            continue
        meta, path_bytes = record.split(b"\t", 1)
        mode, oid, _stage = meta.decode("ascii").split()
        if _stage != "0":
            continue
        out.append(Candidate(path_bytes.decode("utf-8", "surrogateescape"), _read_blob(oid), mode, "index"))
    return out


def head_candidates() -> list[Candidate]:
    raw = _run_git(["ls-tree", "-r", "-z", "HEAD"])
    assert isinstance(raw, bytes)
    out: list[Candidate] = []
    for record in raw.split(b"\x00"):
        if not record:
            continue
        meta, path_bytes = record.split(b"\t", 1)
        mode, kind, oid = meta.decode("ascii").split()
        path = path_bytes.decode("utf-8", "surrogateescape")
        if kind != "blob":
            out.append(Candidate(path, b"", mode, "HEAD"))
            continue
        out.append(Candidate(path, _read_blob(oid), mode, "HEAD"))
    return out


def history_candidates() -> list[Candidate]:
    out: list[Candidate] = []
    # Commit and tag messages are scanned even though they have no tree path.
    commits = _run_git(["rev-list", "--all"]).decode("ascii").split()  # type: ignore[union-attr]
    for oid in commits:
        out.extend(_message_candidates(oid, "commit", oid))
    tags = _run_git(["tag", "--list"]).decode("utf-8", "replace").split()  # type: ignore[union-attr]
    for tag in tags:
        tag_oid = _run_git(["rev-parse", tag]).decode("ascii").strip()  # type: ignore[union-attr]
        out.extend(_message_candidates(tag_oid, "tag", tag))
    raw = _run_git(["rev-list", "--objects", "--all"])
    assert isinstance(raw, bytes)
    objects: list[tuple[str, str]] = []
    for line in raw.decode("utf-8", "replace").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2:
            objects.append((parts[0], parts[1]))
    # Batch-check object types/sizes to avoid loading trees.
    if not objects:
        return out
    check_input = "\n".join(oid for oid, _ in objects).encode() + b"\n"
    proc = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize)"],
        cwd=ROOT, input=check_input, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    for (oid, path), info in zip(objects, proc.stdout.decode().splitlines()):
        fields = info.split()
        if len(fields) != 3:
            continue
        kind = fields[0]
        if kind == "blob":
            out.append(Candidate(path, _read_blob(oid), "100644", f"history:{oid[:12]}"))
    return out


_MESSAGE_OBJECT_ID_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64,}(?![0-9a-fA-F])")


def _git_object_exists(oid: str) -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", oid],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _sanitize_message_for_scan(text: str) -> str:
    """Allow full object IDs in SHA-256 merge/tag messages, not random digests."""
    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        return "x" * len(token) if _git_object_exists(token) else token
    return _MESSAGE_OBJECT_ID_RE.sub(repl, text)


def _message_candidates(oid: str, kind: str, label: str) -> list[Candidate]:
    text = _run_git(["cat-file", "-p", oid], text=True)
    assert isinstance(text, str)
    body = text.split("\n\n", 1)[1] if "\n\n" in text else text
    body = _sanitize_message_for_scan(body)
    path = f"<{kind}-message:{label}:{oid[:12]}>"
    return [Candidate(path, body.encode("utf-8"), "100644", f"history:{kind}")]


def sdist_candidates(directory: Path) -> list[Candidate]:
    out: list[Candidate] = []
    for archive in sorted(directory.iterdir()):
        if archive.suffix == ".whl" and zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = _strip_sdist_prefix(info.filename)
                    if _is_sdist_metadata(rel):
                        continue
                    out.append(Candidate(rel, zf.read(info), "100644", archive.name))
        elif archive.name.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(archive, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    rel = _strip_sdist_prefix(member.name)
                    if _is_sdist_metadata(rel):
                        continue
                    out.append(Candidate(rel, extracted.read(), "100644", archive.name))
        elif archive.is_file():
            out.append(Candidate(archive.name, archive.read_bytes(), "100644", "sdist-dir"))
    return out


def _strip_sdist_prefix(name: str) -> str:
    parts = PurePosixPath(name).parts
    if len(parts) > 1 and parts[0].startswith(("gt_car_museum-", "gt-car-museum-")):
        return "/".join(parts[1:])
    return name


def _is_sdist_metadata(path: str) -> bool:
    """Standard build-generated metadata derives from audited source files."""
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    if parts[0] in {"PKG-INFO", "setup.cfg"}:
        return True
    return parts[0].endswith(".egg-info")


def staged_or_worktree_check(git_mode: str) -> list[Candidate]:
    if git_mode == "index":
        return index_candidates()
    if git_mode == "all":
        return head_candidates() if git_has_head() else index_candidates()
    if git_mode == "history":
        if not git_has_head():
            return index_candidates()
        return history_candidates()
    raise GuardError(f"unknown mode {git_mode}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="scan the committed HEAD tree (or index if unborn)")
    group.add_argument("--history", action="store_true", help="scan every object and message reachable from refs")
    group.add_argument("--sdist", type=Path, metavar="DIR", help="audit built archives in DIR")
    parser.add_argument("--allowlist", type=Path, default=ALLOWLIST_PATH)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        allow = load_allowlist(args.allowlist)
        if args.sdist is not None:
            if not args.sdist.is_dir():
                raise GuardError(f"sdist directory not found: {args.sdist}")
            candidates = sdist_candidates(args.sdist)
            label = f"sdist:{args.sdist}"
        elif args.history:
            candidates = staged_or_worktree_check("history")
            label = "history"
        elif args.all:
            candidates = staged_or_worktree_check("all")
            label = "HEAD tree"
        else:
            candidates = staged_or_worktree_check("index")
            label = "index"
        if not candidates:
            raise GuardError(f"no files found to scan ({label})")
        # History message candidates use synthetic <commit-message:...> paths;
        # those bypass path/shape checks and are content-scanned only.
        violations: list[Violation] = []
        for item in candidates:
            if item.path.startswith("<"):
                violations.extend(check_content(item.path, item.data, allow, code_only=True))
            else:
                violations.extend(scan_candidates([item], allow))
    except (GuardError, tomllib.TOMLDecodeError) as exc:
        print(f"hygiene guard error: {exc}", file=sys.stderr)
        return 2
    if violations:
        for violation in violations:
            print(violation, file=sys.stderr)
        print(f"hygiene guard: {len(violations)} violation(s) in {label} ({len(candidates)} object(s))", file=sys.stderr)
        return 1
    if not args.quiet:
        print(f"hygiene guard: OK ({len(candidates)} object(s) in {label})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
