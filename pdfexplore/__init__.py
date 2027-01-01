"""Public package surface for pdfexplore.

This package exports:
- `PdfExploreWindow`: main Qt window class.
- `main`: CLI/launcher entrypoint used by script wrappers.
"""

import sys
from importlib.util import find_spec
from pathlib import Path

# The package `mdexplore_app`, which both programs use, is in the folder of the
# Python mdexplore.
if find_spec("mdexplore_app") is None:
    sys.path.append(str(Path(__file__).resolve().parents[1] / "mdexplore-python"))

from .app import PdfExploreWindow, main  # noqa: E402

__all__ = ["PdfExploreWindow", "main"]
