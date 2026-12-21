# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Unit tests for the local overlay release-table extractor."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "gtcm_extract_overlay_releases", ROOT / "scripts" / "extract_overlay_releases.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TestOverlayReleaseParser(unittest.TestCase):
    def _ps1(self, h_shared: str, h_dealer: str, h_base: str, h_six: str):
        return f"""
$sharedIndex = '{h_shared}'
$dealerIndex = '{h_dealer}'
$baseShopHash = '{h_base}'
$sixShopHash = '{h_six}'
$releases = [ordered]@{{
    Stable = @('stage-a', '{_hash("a1")}', $sharedIndex)
    Dealers = @('stage-d', '{_hash("d1")}', $dealerIndex)
    SixCars = @('Six1', '{_hash("s1")}', '{_hash("s2")}', '{_hash("s3")}')
    SixSignals = @('SixSignals', '{_hash("t1")}', '{_hash("t2")}', '{_hash("t3")}')
}}
function Get-ShopDigest([string]$Name) {{
    if ($Name -in @('SixCars','SixSignals')) {{ return $sixShopHash }}
    return $baseShopHash
}}
$catalog = if ($Name -in @('SixCars','SixSignals')) {{ 'Six1' }} else {{ 'wheel-motion' }}
"""

    def test_parse_variables_and_shop_mapping(self):
        script = _load_script()
        text = self._ps1("1" * 64, "2" * 64, "3" * 64, "4" * 64)
        data = script.parse_overlay_script(text)
        self.assertEqual(len(data["releases"]), 4)
        self.assertEqual(data["shared_index"], "1" * 64)
        self.assertEqual(data["dealer_index"], "2" * 64)
        self.assertEqual(data["releases"]["Stable"]["gt.idx"], "1" * 64)
        self.assertEqual(data["releases"]["Dealers"]["gt.idx"], "2" * 64)
        self.assertNotIn("gt97.vol", data["releases"]["Stable"])
        self.assertIn("gt97.vol", data["releases"]["SixCars"])
        self.assertEqual(data["releases"]["SixCars"]["shop"], "4" * 64)
        self.assertEqual(data["releases"]["SixCars"]["shop_checkpoint"], "Six1")
        self.assertEqual(data["releases"]["Stable"]["shop"], "3" * 64)
        self.assertEqual(data["releases"]["Stable"]["shop_checkpoint"], "wheel-motion")
        self.assertEqual(data["aliases"], {"Stable": "stage-a", "Dealers": "stage-d", "SixCars": "Six1"})

    def test_verify_checkpoints_and_detect_mismatch(self):
        script = _load_script()
        text = self._ps1("1" * 64, "2" * 64, "3" * 64, "4" * 64)
        data = script.parse_overlay_script(text)
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp)
            # Construct a data table from actual temp file hashes.
            h = {}
            for name, checkpoint in (("Stable", "stage-a"), ("SixCars", "Six1")):
                folder = cp / checkpoint
                folder.mkdir()
                (folder / "gt98.vol").write_bytes((name + "vol").encode())
                (folder / "gt.idx").write_bytes((name + "idx").encode())
                h[name] = (checkpoint, _hash(name + "vol"), _hash(name + "idx"))
                if name == "SixCars":
                    (folder / "gt97.vol").write_bytes((name + "race").encode())
                    h[name] = (*h[name], _hash(name + "race"))
            data = {"releases": {
                "Stable": {"checkpoint": h["Stable"][0], "gt98.vol": h["Stable"][1], "gt.idx": h["Stable"][2]},
                "SixCars": {"checkpoint": h["SixCars"][0], "gt98.vol": h["SixCars"][1],
                            "gt.idx": h["SixCars"][2], "gt97.vol": h["SixCars"][3]},
            }}
            result = script.verify_checkpoints(data, cp)
            self.assertTrue(result["ok"], result)
            (cp / "Six1/gt.idx").write_bytes(b"corrupt")
            result = script.verify_checkpoints(data, cp)
            self.assertFalse(result["ok"])
            self.assertEqual(result["mismatches"][0]["release"], "SixCars")


if __name__ == '__main__':
    unittest.main()
