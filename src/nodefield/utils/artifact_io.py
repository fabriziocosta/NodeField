"""Load trusted current joint-field checkpoints.

Pickle and joblib payloads execute Python code. Load only trusted files.
The sole relocation supports existing joint-field molecular checkpoints;
retired sequential and stationary generator classes are not loaded here.
"""
from __future__ import annotations

import pickle
from typing import Any, BinaryIO


class _JointCheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # The Boolean estimator used by the maintained molecular pipeline
        # was previously defined in the old demo module. Its trained state
        # is unchanged; only the owning class has moved.
        if module == "nodefield.experiments.shared.workflows" and name == "FeasibilityEstimator":
            from nodefield.domains.molecular.feasibility import MolecularFeasibilityEstimator
            return MolecularFeasibilityEstimator
        return super().find_class(module, name)


def load_trusted_artifact(file: BinaryIO) -> Any:
    return _JointCheckpointUnpickler(file).load()
