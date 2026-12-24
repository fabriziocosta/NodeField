"""Read trusted historical research artifacts after the source-layout migration.

Only load artifacts you trust: pickle can execute arbitrary Python code.
New artifacts use canonical installed module names. The migration is confined
to deserialization, rather than adding a second runtime package namespace.
"""

from __future__ import annotations

import pickle
from typing import BinaryIO, Any


_MOVED_MODULES = {
    "cached_local_node_encoding": "cached_node_encoding",
    "molecular_fast_nsppk": "nsppk_features",
    "graph_condition_predictor": "nsppk_graph_embedding",
    "molecular_nsppk_features": "domains.molecular_features",
    "molecular_additive_nsppk": "domains.molecular_additive_nsppk",
}


class _ArchivedArtifactUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("joblib.externals.cloudpickle"):
            module = module.removeprefix("joblib.externals.")
        prefix = "conditional_node_field_graph_generator."
        if module.startswith("scripts."):
            module = prefix + "experiments." + module.removeprefix("scripts.")
        if module.startswith(prefix + "experiments."):
            old = module.removeprefix(prefix + "experiments.")
            if old in _MOVED_MODULES:
                module = prefix + _MOVED_MODULES[old]
        return super().find_class(module, name)


def load_trusted_artifact(file: BinaryIO) -> Any:
    """Read a trusted cloudpickle/standard pickle stream, migrating old names."""
    return _ArchivedArtifactUnpickler(file).load()
