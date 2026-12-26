"""One sparse connected typed-edge MILP engine.

Domain adapters define variable costs, linear rows, allowed categories and an
optional validity predicate; this engine owns solving, connectivity cuts and
rejection of invalid integer assignments.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Sequence
import time
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack, csr_matrix
from scipy.sparse.csgraph import connected_components
from nodefield.utils.highs_output import filter_highs_output

Row = tuple[np.ndarray, np.ndarray, float, float]


def sparse_rows(rows: Sequence[Row], width: int):
    lengths = np.asarray([len(row[0]) for row in rows], dtype=int)
    matrix = coo_matrix(
        (
            np.concatenate([row[1] for row in rows]),
            (np.repeat(np.arange(len(rows)), lengths), np.concatenate([row[0] for row in rows])),
        ),
        shape=(len(rows), width),
    ).tocsr()
    return matrix, np.asarray([r[2] for r in rows]), np.asarray([r[3] for r in rows])


@dataclass(frozen=True)
class ConnectedMILPResult:
    adjacency: np.ndarray | None
    calls: int


def solve_connected_milp(
    *,
    i: np.ndarray,
    j: np.ndarray,
    n: int,
    variables: np.ndarray,
    edge_values: np.ndarray,
    cost: np.ndarray,
    bounds: Bounds,
    integrality: np.ndarray,
    rows: Sequence[Row],
    deadline: float,
    max_iterations: int,
    relative_gap: float,
    validity: Callable[[np.ndarray], bool] | None = None,
    base_matrix: csr_matrix | None = None,
    base_lower: np.ndarray | None = None,
    base_upper: np.ndarray | None = None,
) -> ConnectedMILPResult:
    """Solve pair-indexed binary choices with lazy connectivity/no-good cuts.

    `variables` is (pairs, alternatives), `edge_values` is broadcastable to
    that shape. A single alternative can encode the head's most likely label;
    multiple alternatives allow domain constraints to select a different type.
    """
    matrix, lower, upper = sparse_rows(rows, len(cost))
    if base_matrix is not None:
        matrix = vstack([base_matrix, matrix], format="csr")
        lower = np.r_[base_lower, lower]
        upper = np.r_[base_upper, upper]
    calls = 0
    for _ in range(max_iterations):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        calls += 1
        with warnings.catch_warnings(), filter_highs_output():
            warnings.filterwarnings("ignore", message="Unrecognized options detected")
            result = milp(
                cost,
                integrality=integrality,
                bounds=bounds,
                constraints=LinearConstraint(matrix, lower, upper),
                options={"time_limit": remaining, "mip_rel_gap": relative_gap, "threads": 1},
            )
        if result.x is None:
            break
        x = result.x[variables]
        rounded = np.rint(x)
        if np.max(np.abs(x - rounded)) > 1e-5:
            break
        adjacency = np.zeros((n, n), dtype=np.int8)
        adjacency[i, j] = np.sum(rounded * edge_values, axis=1).astype(np.int8)
        adjacency[j, i] = adjacency[i, j]
        count, labels = connected_components(adjacency > 0, directed=False)
        cuts: list[Row] = []
        if count > 1:
            for component in range(count):
                ids = variables[(labels[i] == component) ^ (labels[j] == component)].ravel()
                cuts.append((ids, np.ones(len(ids)), 1, np.inf))
        elif validity is None or validity(adjacency):
            return ConnectedMILPResult(adjacency, calls)
        else:
            chosen = variables[rounded.astype(bool)]
            if not len(chosen):
                break
            cuts.append((chosen, np.ones(len(chosen)), 0, len(chosen) - 1))
        block, lo, hi = sparse_rows(cuts, len(cost))
        matrix = vstack([matrix, block], format="csr")
        lower = np.r_[lower, lo]
        upper = np.r_[upper, hi]
    return ConnectedMILPResult(None, calls)
