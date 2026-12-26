"""Compatibility import for older fitted domain models."""
import sys
from nodefield.compat import molecular_optimization as _implementation
sys.modules[__name__] = _implementation
