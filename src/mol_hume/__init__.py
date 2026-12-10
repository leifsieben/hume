"""Compatibility alias for molhume."""

import molhume as _molhume
from molhume import *          # noqa: F401,F403
from molhume import __all__    # noqa: F401

__version__ = getattr(_molhume, "__version__", None)
