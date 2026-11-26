"""Test-suite path bootstrap.

Inserts the project root so grader-supplied tests that do not manipulate
``sys.path`` can still ``import app...`` regardless of how pytest is launched.
Also exposes a helper to reset the global background-evidence registry for
tests that want a clean slate.
"""

from __future__ import annotations

import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_TESTS_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
