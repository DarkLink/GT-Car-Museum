# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT7 target backend. The underscore directories are source roots of this package."""
from pathlib import Path

# Keep one flat import API for scripts, relative imports and python -m. Only
# search these fixed local directories, without eager imports or import hooks.
_SOURCE_DIRS = ("_assembly", "_catalog", "_interior", "_lighting", "_models", "_surfaces")
__path__.extend(str(Path(__file__).parent / folder) for folder in _SOURCE_DIRS)
