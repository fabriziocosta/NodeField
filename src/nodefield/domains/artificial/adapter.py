"""Artificial structures: condition adapter and exact-count generic decoder."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from nodefield.domains.artificial.grammar import ArtificialCondition
from nodefield.contracts import RequestPlan


@dataclass(frozen=True)
class ArtificialRequestPlanner:
    """Read graph counts from the four supplied controls, not a target graph."""

    use_motif_inventory: bool = False

    def __call__(self, conditions):
        rows = [ArtificialCondition.from_vector(x) for x in conditions]
        n = np.array([r.node_count for r in rows])
        e = np.array([r.edge_count for r in rows])
        counts = (
            np.asarray([r.component_counts for r in rows]) if self.use_motif_inventory else None
        )
        return RequestPlan(n, e, counts, reverse_target=conditions)


# Generic decoder re-export; this adapter contributes only the condition planner.
from nodefield.reconstruction.typed_reconstruction import (
    GenericTypedDecoder as GenericTypedDecoder,
)
