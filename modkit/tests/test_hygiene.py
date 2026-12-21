# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Self-tests for the repository hygiene guard (synthetic good/bad samples)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load_guard():
    spec = importlib.util.spec_from_file_location("gtcm_hygiene_guard", ROOT / "scripts" / "check_repo_hygiene.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard = _load_guard()


class TestHygieneGuard(unittest.TestCase):
    def allow(self):
        return guard.load_allowlist()

    def test_good_source_passes(self):
        item = guard.Candidate("modkit/example.py", b"print('hello')\n")
        self.assertEqual(guard.scan_candidates([item], self.allow()), [])

    def test_forbidden_directories_and_extensions(self):
        allow = self.allow()
        self.assertTrue(guard.check_path("local-plan/secret.txt", allow))
        self.assertTrue(guard.check_path("workspace/data.txt", allow))
        self.assertTrue(guard.check_path("packs/six_signals/pack.json", allow))
        self.assertTrue(guard.check_path("private/legacy_gt7/x.py", allow))
        self.assertTrue(guard.check_path("car.pvfs", allow))
        self.assertTrue(guard.check_path("volume.raw", allow))
        self.assertTrue(guard.check_path("key.json", allow))

    def test_unreviewed_file_type_rejected_but_example_pack_allowed(self):
        allow = self.allow()
        self.assertEqual(guard.check_shape("modkit/config.py", allow), [])
        self.assertEqual(guard.check_shape("examples/packs/example/pack.json", allow), [])
        self.assertTrue(guard.check_shape("assets/data.bin", allow))

    def test_local_paths_and_pii_rejected(self):
        sample = (
            b"path = 'C:/Users/example/AppData'\n"
            b"alt = 'D:/Games/example'\n"
            b"gem = 'x/.gemini/scratch/12345678-1234-1234-1234-123456789abc'\n"
        )
        violations = guard.check_content("modkit/example.py", sample, self.allow())
        rules = {v.rule for v in violations}
        self.assertIn("user-home-path", rules)
        self.assertIn("absolute-drive-path", rules)
        self.assertIn("gemini-path", rules)
        self.assertIn("uuid-path", rules)

    def test_binary_magic_rejected(self):
        for data in (b"\x89PNG\r\n\x1a\n" + b"x" * 16, b"abc\x00def", b"PVFS\x01\r\n\x1a" + b"\x00" * 8):
            violations = guard.check_content("modkit/blob.py", data, self.allow())
            self.assertIn("binary-content", {v.rule for v in violations})

    def test_forbidden_identifiers_rejected(self):
        tokens = (
            b"CACHE_NAME_LOOKUP_TABLE = 1\n",
            b"cipher = ChaCha20.new(key=k, nonce=n)\n",
            b"def extract_keys_from_eboot(path): pass\n",
            b"import gt7_vfs\n",
            b"x = workspace/private/legacy\n",
        )
        for data in tokens:
            rules = {v.rule for v in guard.check_content("modkit/example.py", data, self.allow())}
            self.assertTrue(rules & {"forbidden-identifier", "private-boundary"}, data)

    def test_legacy_repo_name_allowlisted_only_where_reviewed(self):
        data = b"# GT7-Museum modkit GT5 MDL3 exporter\n"
        self.assertEqual(guard.check_content("modkit/frontends/gt5/mdl3.py", data, self.allow()), [])
        violations = guard.check_content("modkit/example.py", data, self.allow())
        self.assertIn("legacy-repo-name", {v.rule for v in violations})

    def test_long_hex_allow_and_reject(self):
        random_digest = (b"a1b2c3d4" * 8)
        violations = guard.check_content("modkit/example.py", b"X = '" + random_digest + b"'\n", self.allow())
        self.assertIn("long-hex", {v.rule for v in violations})
        approved = b"X = '2300230020012122000200000028230020012122000000000028230000000000'\n"
        self.assertEqual(guard.check_content("modkit/targets/gt7/mdl4_builder.py", approved, self.allow()), [])

    def test_vehicle_text_rejected(self):
        data = b"names = {'en': \"Furai Concept '08 [GT5]\"}\n"
        rules = {v.rule for v in guard.check_content("modkit/example.py", data, self.allow())}
        self.assertIn("vehicle-specific-text", rules)

    def test_allowlist_entries_require_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "allow.toml"
            bad.write_text('[[allow]]\npath = "x.py"\nrules = ["long-hex"]\n', encoding="utf-8")
            with self.assertRaises(guard.GuardError):
                guard.load_allowlist(bad)

    def test_unborn_head_scans_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            (repo / ".gitignore").write_text("local-plan/\n", encoding="utf-8")
            (repo / "good.py").write_text("print('ok')\n", encoding="utf-8")
            subprocess.run(["git", "add", ".gitignore", "good.py"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with mock.patch.object(guard, "ROOT", repo):
                self.assertFalse(guard.git_has_head())
                candidates = guard.staged_or_worktree_check("all")
            self.assertEqual({c.path for c in candidates}, {".gitignore", "good.py"})

    def test_history_scans_commit_message_and_old_blob(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
            (repo / "bad.py").write_text("import gt7_vfs\n", encoding="utf-8")
            subprocess.run(["git", "add", "bad.py"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "commit", "-m", "add sample"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with mock.patch.object(guard, "ROOT", repo):
                candidates = guard.history_candidates()
            contents = b"\n".join(c.data for c in candidates)
            self.assertIn(b"import gt7_vfs", contents)
            self.assertIn("add sample".encode(), contents)

    def test_history_message_allows_existing_object_ids_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
            (repo / "ok.py").write_text("print('ok')\n", encoding="utf-8")
            subprocess.run(["git", "add", "ok.py"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            oid = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                                 stdout=subprocess.PIPE, text=True).stdout.strip()
            subprocess.run(["git", "commit", "--allow-empty", "-m", f"Merge {oid} into {oid}"], cwd=repo,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            random_digest = "a1b2c3d4" * 8
            subprocess.run(["git", "commit", "--allow-empty", "-m", f"bad {random_digest}"], cwd=repo,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with mock.patch.object(guard, "ROOT", repo):
                candidates = guard.history_candidates()
                merge = [c for c in candidates if c.path.startswith("<commit-message:") and b"Merge " in c.data]
                bad = [c for c in candidates if c.path.startswith("<commit-message:") and b"bad " in c.data]
            self.assertTrue(merge and bad)
            self.assertEqual(
                [v for c in merge for v in guard.check_content(c.path, c.data, self.allow(), code_only=True)
                 if v.rule == "long-hex"], [])
            self.assertIn("long-hex", {v.rule for c in bad for v in guard.check_content(c.path, c.data, self.allow(), code_only=True)})

    def test_committed_tree_passes_repository_guard(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_repo_hygiene.py"), "--all", "--quiet"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
