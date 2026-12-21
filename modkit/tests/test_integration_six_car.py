# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Opt-in local six-car integration verification.

Set GTCM_TEST_SIX_RUN and GTCM_TEST_SIX_OUTPUT to verify an existing local
plaintext six-car output. The test skips otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path
import unittest

INTEGRATION = True


class TestSixCarIntegration(unittest.TestCase):
    def test_six_car_output_from_config(self):
        run = os.environ.get("GTCM_TEST_SIX_RUN")
        output = os.environ.get("GTCM_TEST_SIX_OUTPUT")
        if not run or not output:
            self.skipTest("GTCM_TEST_SIX_RUN and GTCM_TEST_SIX_OUTPUT not set")
        if not Path(output).is_dir():
            self.skipTest("configured six-car output directory missing")
        from modkit.targets.gt7.six_car import verify
        verify(run, output)


if __name__ == "__main__":
    unittest.main()
