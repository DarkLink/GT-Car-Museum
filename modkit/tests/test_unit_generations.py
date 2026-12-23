# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Generation metadata, package layout, and parity-guide consistency."""

from __future__ import annotations

from pathlib import Path
import unittest

from modkit.generations import GENERATIONS

ROOT = Path(__file__).resolve().parents[2]


class TestGenerationMetadata(unittest.TestCase):
    def test_supported_generations_have_layout_and_reference_docs(self) -> None:
        for name, gen in GENERATIONS.items():
            with self.subTest(generation=name):
                self.assertTrue((ROOT / "docs" / "reference" / f"{name}.md").is_file())
                if gen.status in ("supported-source", "experimental-source"):
                    self.assertTrue((ROOT / "modkit" / "frontends" / gen.directory / "__init__.py").is_file())
                if gen.status == "supported-target":
                    self.assertTrue((ROOT / "modkit" / "targets" / gen.directory / "__init__.py").is_file())

    def test_source_generation_parity_guide_is_complete(self) -> None:
        guide = (ROOT / "docs" / "guides" / "source-generation-parity.md").read_text(encoding="utf-8")
        for heading in ("## Parity outcomes", "## Rules", "## Parity matrix",
                        "## Silent-default audit", "## Test layers", "## Checklists"):
            with self.subTest(heading=heading):
                self.assertIn(heading, guide)
        for source in ("gt5", "gt6", "gt4"):
            reference = (ROOT / "docs" / "reference" / f"{source}.md").read_text(encoding="utf-8")
            self.assertIn("source-generation-parity", reference)


if __name__ == "__main__":
    unittest.main()
