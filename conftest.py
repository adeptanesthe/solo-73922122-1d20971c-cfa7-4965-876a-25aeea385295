"""Pytest path bootstrap.

Ensures the project root is importable even when pytest is launched via its
console script (rather than ``python -m pytest``) and a grader-supplied test
module does not insert ``/workspace`` itself.
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
