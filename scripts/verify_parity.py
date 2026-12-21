#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Thin wrapper around ``python -m modkit.parity``."""

from __future__ import annotations

import sys

from modkit.parity import main

if __name__ == "__main__":
    raise SystemExit(main())
