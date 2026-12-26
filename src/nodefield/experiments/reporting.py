"""Compatibility import for trusted checkpoints and archived notebooks."""
import sys
from nodefield.study import reporting as _implementation
sys.modules[__name__] = _implementation
