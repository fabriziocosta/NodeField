"""Compatibility import for trusted checkpoints and archived notebooks."""
import sys
from nodefield.study import runner as _implementation
sys.modules[__name__] = _implementation
