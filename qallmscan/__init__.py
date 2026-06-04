"""Repository-local package shim for ``python -m qallmscan``."""

from __future__ import annotations

from pathlib import Path

_SRC_PACKAGE_DIR = Path(__file__).resolve().parent.parent / "src" / "qallmscan"

__path__ = [str(_SRC_PACKAGE_DIR)]
__version__ = "0.1.0"
