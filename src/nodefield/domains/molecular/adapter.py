"""Molecular graph feasibility and domain constraints for the shared MILP."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import Bounds, linear_sum_assignment
from rdkit import Chem, rdBase
from nodefield.domains.molecular.features import BONDS, ELEMENTS, MAX_VALENCE, typed_graph
from nodefield.pipeline import RequestPlan, GraphCandidate, NodeProposal

BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


@dataclass
class MoleculeCase:
    smiles: str
    atoms: np.ndarray
    adjacency: np.ndarray


def molecule(atoms, a, *, allow_aromatic=True):
    """Hard universal domain constraints; no target-specific inventory."""
    if a is None or np.any(a.sum(1) > MAX_VALENCE[atoms]):
        return None
    try:
        rw = Chem.RWMol()
        for t in atoms:
            rw.AddAtom(Chem.Atom(ELEMENTS[int(t)]))
        for i, j in zip(*np.where(np.triu(a, 1))):
            rw.AddBond(int(i), int(j), BOND_TYPES[int(a[i, j])])
        mol = rw.GetMol()
        with rdBase.BlockLogs():
            Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        if any(
            x.GetFormalCharge()
            or x.GetNumRadicalElectrons()
            or (x.GetIsAromatic() and not allow_aromatic)
            for x in mol.GetAtoms()
        ):
            return None
        return mol
    except (ValueError, RuntimeError, KeyError):
        return None


def molecule_from_graph(graph):
    """Interpret an atom/bond-labelled graph regardless of node identifiers."""
    nodes = list(graph)
    positions = {node: i for i, node in enumerate(nodes)}
    atoms = np.array([ELEMENTS.index(graph.nodes[node]["label"]) for node in nodes])
    types = {label: order for order, label in BONDS.items()}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=int)
    for u, v, attributes in graph.edges(data=True):
        i, j = positions[u], positions[v]
        adjacency[i, j] = adjacency[j, i] = types[attributes["label"]]
    return molecule(atoms, adjacency)


def valid_molecular_graph(graph):
    """Independent chemistry check of a completed typed graph."""
    return molecule_from_graph(graph) is not None


def make_generic_molecular_decoder():
    """Shared graph decoder with label vocabulary and independent validation only."""
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
    return GenericTypedDecoder(
        enforce_node_inventory=True, enforce_edge_inventory=False,
        node_labels=tuple(ELEMENTS), edge_labels=tuple(BONDS.values()),
        graph_validator=valid_molecular_graph,
    )


def canonical_molecular_identity(graph):
    """Exact identity in this non-stereochemical molecular representation."""
    mol = molecule_from_graph(graph)
    if mol is None:
        raise ValueError("Cannot deduplicate an invalid molecular graph")
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def case_from_mol(mol, min_size=6, max_size=20, *, allow_aromatic=True):
    if (
        mol is None
        or not min_size <= mol.GetNumAtoms() <= max_size
        or len(Chem.GetMolFrags(mol)) != 1
    ):
        return None
    if any(
        x.GetSymbol() not in ELEMENTS
        or x.GetFormalCharge()
        or x.GetNumRadicalElectrons()
        or x.GetIsotope()
        for x in mol.GetAtoms()
    ):
        return None
    canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except (ValueError, RuntimeError):
        return None
    atoms = np.array([ELEMENTS.index(x.GetSymbol()) for x in mol.GetAtoms()], dtype=int)
    a = np.zeros((len(atoms), len(atoms)), np.int8)
    for bond in mol.GetBonds():
        order = int(bond.GetBondTypeAsDouble())
        if order not in BOND_TYPES:
            return None
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a[i, j] = a[j, i] = order
    rebuilt = molecule(atoms, a, allow_aromatic=allow_aromatic)
    if rebuilt is None or Chem.MolToSmiles(rebuilt, isomericSmiles=False) != canonical:
        return None
    return MoleculeCase(canonical, atoms, a)


def _incident_pair_indices(i, j, n):
    """Group pair ids by endpoint without repeatedly scanning all O(N^2) pairs."""
    m = len(i)
    nodes = np.r_[i, j]
    pairs = np.tile(np.arange(m, dtype=np.int64), 2)
    order = np.argsort(nodes, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(nodes, minlength=n))]
    return [np.sort(pairs[order[offsets[k] : offsets[k + 1]]]) for k in range(n)]


def _screen_typed_pairs(i, j, odds, atoms, candidate_limit):
    """A probability-ranked O(N k) candidate graph plus a spanning tree.

    This is an optional approximate restriction, not an equivalence claim.
    Rank only by inferred bond logits and known atom valences. A union of
    top-k incident pairs is supplemented by a maximum-score spanning tree
    to avoid disconnected candidate graphs. The selected *solution* must
    still pass exact connectivity and chemistry.
    """
    from scipy.sparse.csgraph import minimum_spanning_tree

    n = len(atoms)
    allowed = (
        np.arange(1, 4)[None] <= np.minimum(MAX_VALENCE[atoms[i]], MAX_VALENCE[atoms[j]])[:, None]
    )
    score = np.max(np.where(allowed, odds, -np.inf), axis=1)
    keep = np.zeros(len(i), dtype=bool)
    for neighbours in _incident_pair_indices(i, j, n):
        # Stable pair order on equal logits for deterministic replay.
        best = neighbours[np.argsort(-score[neighbours], kind="stable")[:candidate_limit]]
        keep[best] = True
    # Positive distances avoid scipy's zero-as-absent convention, and using
    # an upper-triangular matrix is sufficient for an undirected MST.
    cost = np.max(score) - score + 1.0
    tree = minimum_spanning_tree(coo_matrix((cost, (i, j)), shape=(n, n)).tocsr()).tocoo()
    u = np.minimum(tree.row, tree.col)
    v = np.maximum(tree.row, tree.col)
    tri_index = u * (2 * n - u - 1) // 2 + v - u - 1
    keep[tri_index] = True
    return keep


def solve_typed_graph(
    atoms,
    prob,
    degree_target,
    edge_target,
    *,
    time_limit=3.0,
    bond_count_prior=None,
    required_edge_count=None,
    required_degrees=None,
    neighbor_inventory=None,
    neighbor_inventory_weight=0.5,
    candidate_limit=None,
    candidate_mask=None,
    diagnostics=None,
):
    """Typed chemically constrained graph from learned pair probabilities.

    No target graph information; edge and optional bond inventory priors are soft
    unless explicitly constrained by a separately inferred edge count. The default
    includes every pair, and the sparse assembly changes no feasible solution.
    Optional candidate_limit restricts the candidate graph to top-k incident pairs
    plus an MST. This is an approximate search and falls back to the full graph
    within the reserved time when no valid restricted incumbent is found. An
    externally produced boolean candidate_mask (unordered-pair order) instead
    forbids all omitted pairs, with no fallback because their probabilities
    may not have been computed. The caller can recompute dense logits on
    failure. Optional diagnostics records solver calls and fallback usage.
    """
    atoms = np.asarray(atoms, int)
    n = len(atoms)
    if n < 2:
        return atoms, None
    i, j = np.triu_indices(n, 1)
    all_m = len(i)
    prob = np.asarray(prob, float)
    if prob.shape != (all_m, 4) or not np.isfinite(prob).all():
        raise ValueError("Expected finite nonbond/single/double/triple pair probabilities")
    odds = np.log(np.maximum(prob[:, 1:], 1e-6)) - np.log(np.maximum(prob[:, :1], 1e-6))
    original_prob = prob
    if required_edge_count is not None:
        if (
            not np.isfinite(required_edge_count)
            or int(required_edge_count) != required_edge_count
            or not n - 1 <= required_edge_count <= all_m
        ):
            raise ValueError(
                "Required edge count must be an integer compatible with connectivity and graph size."
            )
    if candidate_mask is not None and candidate_limit is not None:
        raise ValueError("Choose either candidate_limit or an explicit candidate_mask, not both.")
    deadline = time.perf_counter() + time_limit
    restricted = False
    external_mask = candidate_mask is not None
    if external_mask:
        keep = np.asarray(candidate_mask)
        if keep.shape != (all_m,) or keep.dtype.kind != "b":
            raise ValueError(
                "candidate_mask must be a boolean vector in upper-triangular pair order"
            )
        if diagnostics is not None:
            diagnostics.update(
                total_pairs=all_m,
                candidate_pairs=int(keep.sum()),
                restricted=not bool(keep.all()),
                fallback_used=False,
                milp_calls=0,
                valid=False,
            )
        if keep.sum() < max(n - 1, required_edge_count or n - 1):
            return atoms, None
        if not keep.all():
            i, j, odds = i[keep], j[keep], odds[keep]
            restricted = True
            candidate = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
            if connected_components(candidate, directed=False)[0] > 1:
                return atoms, None
    if candidate_limit is not None:
        if not isinstance(candidate_limit, (int, np.integer)) or candidate_limit < 1:
            raise ValueError("candidate_limit must be a positive integer")
        if candidate_limit < n - 1:
            keep = _screen_typed_pairs(i, j, odds, atoms, int(candidate_limit))
            if keep.sum() >= max(n - 1, required_edge_count or n - 1) and not keep.all():
                i, j, odds = i[keep], j[keep], odds[keep]
                restricted = True
    solve_deadline = (
        time.perf_counter() + max(0.0, deadline - time.perf_counter()) * 0.65
        if restricted and not external_mask
        else deadline
    )
    m = len(i)
    ids = np.arange(m * 3).reshape(m, 3)
    if diagnostics is not None:
        diagnostics.update(
            total_pairs=all_m,
            candidate_pairs=m,
            restricted=restricted,
            fallback_used=False,
            milp_calls=0,
            valid=False,
        )
    d = np.clip(np.asarray(degree_target, float), 1, MAX_VALENCE[atoms])
    original_edge_target = edge_target
    edge_target = max(n - 1, float(edge_target))
    extra = 3 if bond_count_prior is not None else 0
    if extra:
        bond_count_prior = np.asarray(bond_count_prior, float)
        if bond_count_prior.shape != (3,) or np.any(bond_count_prior < 0):
            raise ValueError("Expected three nonnegative predicted bond counts")
        edge_target = 0.5 * edge_target + 0.5 * float(bond_count_prior.sum())
    incidence = _incident_pair_indices(i, j, n)
    stub_specs = []
    if neighbor_inventory is not None:
        demands = np.asarray(neighbor_inventory, float)
        if (
            demands.shape != (n, len(ELEMENTS), 3)
            or not np.isfinite(demands).all()
            or np.any(demands < 0)
        ):
            raise ValueError("Expected nonnegative typed neighbor-inventory predictions.")
        if not np.isfinite(neighbor_inventory_weight) or neighbor_inventory_weight < 0:
            raise ValueError("Neighbor inventory weight must be finite and nonnegative.")
        for node, near in enumerate(incidence):
            others = np.where(i[near] == node, j[near], i[near])
            for t in np.unique(atoms):
                use = near[atoms[others] == t]
                if len(use):
                    for b in range(3):
                        stub_specs.append((ids[use, b], demands[node, t, b]))
                elif restricted and np.any((np.arange(n) != node) & (atoms == t)):
                    # The unrestricted problem contains a soft penalty even
                    # when all pairs of that type have been screened away.
                    for b in range(3):
                        stub_specs.append((np.empty(0, int), demands[node, t, b]))
    if required_degrees is not None:
        required_degrees = np.asarray(required_degrees)
        if (
            required_degrees.shape != (n,)
            or not np.isfinite(required_degrees).all()
            or not np.equal(required_degrees, np.rint(required_degrees)).all()
            or np.any(required_degrees < 1)
            or np.any(required_degrees > MAX_VALENCE[atoms])
            or (
                required_edge_count is not None
                and required_degrees.sum() != 2 * required_edge_count
            )
        ):
            raise ValueError(
                "Required degrees must be valid integer degrees consistent with exact edge count."
            )
    cost = np.r_[
        -odds.ravel(),
        np.full(n, 0.75),
        2.0,
        np.full(extra, 0.75),
        np.full(len(stub_specs), neighbor_inventory_weight),
    ]
    edge_slack = m * 3 + n
    size = edge_slack + 1 + extra + len(stub_specs)
    constraints = []

    def add(indices, values, lo, hi):
        constraints.append((np.asarray(indices, int), np.asarray(values, float), lo, hi))

    # Assemble the ubiquitous pair-exclusivity block in one vectorized step,
    # rather than thousands of Python triplet containers.
    pair_matrix = coo_matrix(
        (np.ones(m * 3), (np.repeat(np.arange(m), 3), ids.ravel())), shape=(m, size)
    ).tocsr()
    for node, near in enumerate(incidence):
        incident = ids[near].ravel()
        add(incident, np.tile([1, 2, 3], len(incident) // 3), 1, MAX_VALENCE[atoms[node]])
        add(np.r_[incident, m * 3 + node], np.r_[np.ones(len(incident)), -1.0], -np.inf, d[node])
        add(np.r_[incident, m * 3 + node], np.r_[np.ones(len(incident)), 1.0], d[node], np.inf)
        if required_degrees is not None:
            add(incident, np.ones(len(incident)), required_degrees[node], required_degrees[node])
    add(np.r_[ids.ravel(), edge_slack], np.r_[np.ones(m * 3), -1.0], -np.inf, edge_target)
    add(np.r_[ids.ravel(), edge_slack], np.r_[np.ones(m * 3), 1.0], edge_target, np.inf)
    if required_edge_count is not None:
        if (
            not np.isfinite(required_edge_count)
            or int(required_edge_count) != required_edge_count
            or not n - 1 <= required_edge_count <= all_m
        ):
            raise ValueError(
                "Required edge count must be an integer compatible with connectivity and graph size."
            )
        add(ids.ravel(), np.ones(m * 3), int(required_edge_count), int(required_edge_count))
    if extra:
        for k in range(3):
            slack = edge_slack + 1 + k
            add(np.r_[ids[:, k], slack], np.r_[np.ones(m), -1.0], -np.inf, bond_count_prior[k])
            add(np.r_[ids[:, k], slack], np.r_[np.ones(m), 1.0], bond_count_prior[k], np.inf)
    for k, (neighbor_ids, target) in enumerate(stub_specs):
        slack = edge_slack + 1 + extra + k
        add(np.r_[neighbor_ids, slack], np.r_[np.ones(len(neighbor_ids)), -1.0], -np.inf, target)
        add(np.r_[neighbor_ids, slack], np.r_[np.ones(len(neighbor_ids)), 1.0], target, np.inf)
    # Safe implied variable bounds remove impossible bond orders up front.
    # Each required-degree neighbor consumes at least one unit of valence.
    limit = MAX_VALENCE[atoms]
    if required_degrees is not None:
        limit = limit - required_degrees + 1
    allowed = np.arange(1, 4)[None] <= np.minimum(limit[i], limit[j])[:, None]
    bounds = Bounds(
        np.zeros(size),
        np.r_[
            allowed.ravel().astype(float), np.full(n + 1 + extra + len(stub_specs), max(n * n, 25))
        ],
    )
    integrality = np.r_[np.ones(m * 3), np.zeros(n + 1 + extra + len(stub_specs))]
    from nodefield.reconstruction.connected_milp import solve_connected_milp

    result = solve_connected_milp(
        i=i,
        j=j,
        n=n,
        variables=ids,
        edge_values=np.array([1, 2, 3]),
        cost=cost,
        bounds=bounds,
        integrality=integrality,
        rows=constraints,
        deadline=solve_deadline,
        max_iterations=15,
        relative_gap=0.025,
        validity=lambda a: molecule(atoms, a, allow_aromatic=True) is not None,
        base_matrix=pair_matrix,
        base_lower=np.zeros(m),
        base_upper=np.ones(m),
    )
    if diagnostics is not None:
        diagnostics["milp_calls"] += result.calls
    if result.adjacency is not None:
        if diagnostics is not None:
            diagnostics["valid"] = True
        return atoms, result.adjacency
    if restricted and not external_mask:
        # Failure of the restricted search is not a claim of infeasibility.
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            fallback_info = {} if diagnostics is not None else None
            result = solve_typed_graph(
                atoms,
                original_prob,
                degree_target,
                original_edge_target,
                time_limit=remaining,
                bond_count_prior=bond_count_prior,
                required_edge_count=required_edge_count,
                required_degrees=required_degrees,
                neighbor_inventory=neighbor_inventory,
                neighbor_inventory_weight=neighbor_inventory_weight,
                candidate_limit=None,
                diagnostics=fallback_info,
            )
            if diagnostics is not None:
                diagnostics["fallback_used"] = True
                diagnostics["fallback"] = fallback_info
                diagnostics["valid"] = result[1] is not None
                diagnostics["milp_calls"] += fallback_info.get("milp_calls", 0)
            return result
    return atoms, None


@dataclass(frozen=True)
class MolecularRequestPlanner:
    """Translate raw descriptor requests with a fitted inventory predictor.

    The provided callable returns (node counts, edge counts, atom counts,
    bond counts, additive goals) using only the requested descriptors. The
    same fitted representations are used for generation and training.
    """

    inventory: Callable

    def __call__(self, conditions):
        n, e, counts, _, goal = self.inventory(conditions)
        return RequestPlan(n, e, counts, goal, conditions)


@dataclass(frozen=True)
class MolecularDecoder:
    """Apply chemical valence constraints without any reference molecule."""

    time_limit: float = 3.0
    candidate_limit: int | None = 8
    bond_inventory: Callable | None = None

    def __call__(self, proposal: NodeProposal):
        p = proposal.node_probabilities
        desired = np.repeat(np.arange(len(proposal.inventory)), proposal.inventory.astype(int))
        if len(desired) != proposal.node_count:
            raise ValueError("A molecular decoder needs a predicted atom inventory")
        row, col = linear_sum_assignment(-np.log(np.maximum(p[:, desired], 1e-9)))
        atoms = np.empty(proposal.node_count, dtype=int)
        atoms[row] = desired[col]
        n = proposal.node_count
        u, v = np.triu_indices(n, 1)
        diag = {}
        prior = None if self.bond_inventory is None else self.bond_inventory(proposal.condition)
        atoms, a = solve_typed_graph(
            atoms,
            proposal.edge_probabilities[u, v],
            proposal.degrees,
            proposal.edge_count,
            required_edge_count=proposal.edge_count,
            bond_count_prior=prior,
            time_limit=self.time_limit,
            candidate_limit=self.candidate_limit if n > 20 else None,
            diagnostics=diag,
        )
        if a is None:
            return None
        return GraphCandidate(typed_graph(atoms, a), proposal, diag)
