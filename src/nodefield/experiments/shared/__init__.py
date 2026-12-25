"""Demo-oriented helpers for notebook workflows.

Exports are loaded lazily so importing a demo submodule does not require every
optional notebook/persistence dependency up front.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "draw_artificial_graphs": "nodefield.domains.artificial.rendering",
    "infer_display_mode": "nodefield.utils.visualization",
    "offset_neg_graphs": "nodefield.utils.visualization",
    "plot_label_histogram_alignment": "nodefield.utils.visualization",
    "plot_networkx_graphs": "nodefield.utils.visualization",
    "plot_sample": "nodefield.utils.visualization",
    "plot_similarity_distribution_with_iqr": "nodefield.utils.visualization",
    "sample_positive_endpoint_pair": "nodefield.utils.visualization",
    "select_pos_neg": "nodefield.utils.visualization",
    "show_molecules": "nodefield.utils.visualization",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load demo exports on first access."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, package=__name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
