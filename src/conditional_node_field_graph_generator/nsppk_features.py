"""Exact fast path for the fixed molecular NSPPK descriptors.

The raw additive/root descriptor is unweighted; local features preserve the
actual fitted NodeNSPPK wrapper semantics (including legacy weighting).
The reference encoder also builds provenance node/edge sets for every paired
feature, even when no archive is requested. The molecule encoder needs counts
only. Traverse each root once, build connector-path signatures once per pair,
and share the same structural preparation between the radius-1 local and
radius-2 additive-root views. Hashes and integer counts are unchanged.

Do not use this path for weighted/attributed NSPPK, multigraphs, or feature
archives. The original kernel remains the reference and fallback.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix, vstack
from nsppk import NSPPK, NodeNSPPK, get_structural_node_vectors
from hash import _hash, hash_sequence

_ROOT = dict(radius=2, distance=4, connector=1, nbits=11)
_LOCAL = dict(radius=1, distance=2, connector=0, nbits=10)
_ROOT_DIM = 1 << _ROOT["nbits"]
_LOCAL_DIM = 1 << _LOCAL["nbits"]
_CACHE_SIZE = 32768


@lru_cache(maxsize=128)
def _label_hash(label):
    return _hash(label)


@lru_cache(maxsize=_CACHE_SIZE)
def _integer_sequence_hash(codes):
    return hash_sequence(codes)


@lru_cache(maxsize=_CACHE_SIZE)
def _edge_signature(distance, triplet_hash):
    # The second _hash is the reference hash_value before nbits masking.
    return _hash(hash_sequence((distance, triplet_hash)))


@lru_cache(maxsize=_CACHE_SIZE)
def _pair_signature(left, distance, right, connector=None):
    # The reference stores rooted_graph_hash in an np.zeros(...,dtype=int)
    # array. NumPy scalar repr inside a tuple can differ from Python int repr;
    # preserve that exact signature rather than casting all fields to int.
    prefix = (np.int_(left), distance, np.int_(right))
    signature = prefix if connector is None else prefix + (connector,)
    return _hash(hash_sequence(signature))


@lru_cache(maxsize=_CACHE_SIZE)
def _path_component(distance, root0):
    return hash_sequence((distance, np.int_(root0)))


@lru_cache(maxsize=8192)
def _root_pair_codes(left, distance, right, connector):
    """Cache all 18 exact radius-pair codes in a bounded tuple per pair."""
    mask = _ROOT_DIM - 3
    codes = []
    for a in left:
        for b in right:
            codes.append((_pair_signature(a, distance, b) & mask) + 2)
            codes.append((_pair_signature(a, distance, b, connector) & mask) + 2)
    return tuple(codes)


def clear_hash_caches():
    """Reset only deterministic bounded hash memoization (for benchmarking)."""
    for fn in (
        _label_hash,
        _integer_sequence_hash,
        _edge_signature,
        _pair_signature,
        _path_component,
        _root_pair_codes,
    ):
        fn.cache_clear()


def hash_cache_info():
    return {
        fn.__name__: fn.cache_info()._asdict()
        for fn in (
            _label_hash,
            _integer_sequence_hash,
            _edge_signature,
            _pair_signature,
            _path_component,
            _root_pair_codes,
        )
    }


def _graph_schema_supported(graph):
    # The fast path maps insertion order to contiguous internal indices. It
    # does not depend on the original graph's node IDs, only their labels.
    return (
        not graph.is_directed()
        and not graph.is_multigraph()
        and all(isinstance(d.get("label"), str) for _, d in graph.nodes(data=True))
        and all(u != v and isinstance(d.get("label"), str) for u, v, d in graph.edges(data=True))
    )


def _settings_supported(kernel, expected, *, node=False):
    # Only accelerate known estimator schemas; preserve behavior of user
    # subclasses, custom transforms and fitted attribute-based models.
    expected_type = NodeNSPPK if node else NSPPK
    if type(kernel) is not expected_type or "transform" in vars(kernel):
        return False
    if node and (kernel.nsppk.sigma is not None or not kernel.nsppk.use_edges_as_features):
        return False
    base = kernel.nsppk.base_nsppk if node else kernel.base_nsppk
    return (
        bool(base.is_fitted_)
        and not base.dense
        and not base.parallel
        and not base.use_node_kernel
        and all(getattr(base, k) == v for k, v in expected.items())
        and all(
            getattr(base, k, None) is None
            for k in (
                "weight_key",
                "node_attribute_key",
                "edge_attribute_key",
                "attribute_dim",
                "attribute_alphabet_size",
                "degree_threshold",
                "sigma",
            )
        )
        and base.use_edges_as_features
    )


@lru_cache(maxsize=1)
def _local_sigma_mode():
    """Detect the actual NodeNSPPK local schema, including older ABI quirks.

    The installed NodeNSPPK wrapper passes extra positional arguments through
    paired_node_vector_encoder; for the fitted legacy molecular local view it
    unintentionally selects sigma=1. Matching those actual rows is essential
    to preserve trained embeddings. A fixed future wrapper uses None instead.
    """
    g = nx.path_graph(4)
    nx.set_node_attributes(g, {i: "C" if i != 2 else "O" for i in g}, "label")
    nx.set_edge_attributes(g, "single", "label")
    probe = NodeNSPPK(**_LOCAL, dense=False, parallel=False).fit([g]).transform([g])[0]
    for sigma in (1.0, None):
        ref = get_structural_node_vectors(g, **_LOCAL, sigma=sigma)
        if (probe != ref).nnz == 0:
            return ("gaussian_1" if sigma else "unweighted", sigma)
    return ("unsupported", None)


def local_sigma_mode():
    return _local_sigma_mode()[0]


def supports_local_kernel(kernel):
    return (
        _settings_supported(kernel, _LOCAL, node=True) and _local_sigma_mode()[0] != "unsupported"
    )


def supports_graph_kernel(kernel):
    return _settings_supported(kernel, _ROOT)


def _prepare(graph, cutoff, *, paths):
    """One bounded BFS per source, including all equal-length predecessors.

    Rooted-neighborhood hashes use exactly the original multisets of node
    label hashes (distance zero) and extended node hashes (distance > zero).
    Shortest-path union membership is represented as a Python-int bitset.
    No actual path enumeration, provenance copies or induced-edge sets.
    """
    nodes = list(graph)
    node_index = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    labels = [_label_hash(graph.nodes[u]["label"]) for u in nodes]
    neighbors = [[] for _ in nodes]
    edge_triplets = [[] for _ in nodes]
    ext_components = [[] for _ in nodes]
    for u, v, attr in graph.edges(data=True):
        i, j = node_index[u], node_index[v]
        label = _label_hash(attr["label"])
        neighbors[i].append(j)
        neighbors[j].append(i)
        h = _integer_sequence_hash(tuple(sorted((labels[i], label, labels[j]))))
        edge_triplets[i].append(h)
        edge_triplets[j].append(h)
        ext_components[i].append(_integer_sequence_hash((labels[j], label)))
        ext_components[j].append(_integer_sequence_hash((labels[i], label)))
    ext_hash = [
        _integer_sequence_hash((lab, _integer_sequence_hash(tuple(sorted(comp)))))
        for lab, comp in zip(labels, ext_components)
    ]
    reach = []
    radius = min(2, cutoff - 1)
    rooted = []
    for root in range(n):
        depth = {root: 0}
        frontier = [root]
        layers = [[root]]
        path_union = {root: 1 << root} if paths else None
        for d in range(1, cutoff + 1):
            next_frontier = []
            for u in frontier:
                for v in neighbors[u]:
                    old_depth = depth.get(v)
                    if old_depth is None:
                        depth[v] = d
                        next_frontier.append(v)
                        if paths:
                            path_union[v] = path_union[u] | (1 << v)
                    elif paths and old_depth == d:
                        path_union[v] |= path_union[u]
            if not next_frontier:
                break
            layers.append(next_frontier)
            frontier = next_frontier
        iso = [_integer_sequence_hash((labels[root],))]
        iso.extend(
            _integer_sequence_hash(tuple(sorted(ext_hash[v] for v in layer)))
            for layer in layers[1 : radius + 1]
        )
        # If the connected component has eccentricity less than radius, the
        # original zero-initialized rooted_hashes array retains trailing zeros.
        r = [_integer_sequence_hash(tuple(iso[: i + 1])) for i in range(len(iso))]
        rooted.append(tuple(r + [0] * (radius + 1 - len(r))))
        reach.append((depth, path_union))
    return neighbors, edge_triplets, rooted, reach


def _path_signature(bitset, depth, rooted):
    components = []
    while bitset:
        lsb = bitset & -bitset
        v = lsb.bit_length() - 1
        components.append(_path_component(depth[v], rooted[v][0]))
        bitset ^= lsb
    return _integer_sequence_hash(tuple(sorted(components)))


def _path_signature_prehashed(bitset, components):
    values = []
    while bitset:
        lsb = bitset & -bitset
        values.append(components[lsb.bit_length() - 1])
        bitset ^= lsb
    return _integer_sequence_hash(tuple(sorted(values)))


def _append(counter, row_index, rows, cols, data):
    rows.extend([row_index] * len(counter))
    cols.extend(counter.keys())
    data.extend(counter.values())


def _extract(
    graph, *, local, roots, graph_row, row_indices=None, pair_batch=False, aggregate_graph=False
):
    """Return (local rows, additive rows, summed graph row), as requested."""
    needs_root = roots or graph_row
    if not (local or needs_root):
        raise ValueError("At least one output is required")
    n = len(graph)
    selected = range(n) if row_indices is None else tuple(int(i) for i in row_indices)
    if row_indices is not None and (
        len(set(selected)) != len(selected) or any(i < 0 or i >= n for i in selected)
    ):
        raise ValueError("Invalid selected root indices")
    output_n = len(selected)
    if not _graph_schema_supported(graph):
        l = (
            get_structural_node_vectors(graph, **_LOCAL, sigma=_local_sigma_mode()[1])
            if local
            else None
        )
        r = get_structural_node_vectors(graph, **_ROOT) if needs_root else None
        if row_indices is not None:
            if l is not None:
                l = l[list(selected)]
            if r is not None:
                r = r[list(selected)]
        q = csr_matrix(r.sum(axis=0)) if graph_row else None
        return l, r if roots else None, q
    cutoff = 4 if needs_root else 2
    neighbors, edge_triplets, rooted, reach = _prepare(graph, cutoff, paths=needs_root)
    root_data = ([], [], [])
    local_data = ([], [], [])
    # Batch-count graph-only mode avoids repeatedly merging per-root Counter
    # dictionaries. Flush the bounded list in chunks for large graphs.
    aggregate = bool((pair_batch or aggregate_graph) and graph_row and not roots)
    total = Counter() if graph_row and not aggregate else None
    graph_counts = np.zeros(_ROOT_DIM, dtype=int) if aggregate else None
    aggregate_codes = []
    root_mask = _ROOT_DIM - 3
    local_mask = _LOCAL_DIM - 3
    local_mode, sigma = _local_sigma_mode() if local else (None, None)
    if local and local_mode == "unsupported":
        raise RuntimeError("Unknown NodeNSPPK local schema; use its direct transform")
    weights = [np.exp(-(d**2) / (sigma**2)) for d in range(3)] if sigma else [1] * 3
    for output_i, i in enumerate(selected):
        depth, path_union = reach[i]
        root_codes = []
        ir = rooted[i]
        if needs_root:
            components = (
                {j: _path_component(d, rooted[j][0]) for j, d in depth.items()}
                if pair_batch
                else None
            )
            for j, d in depth.items():
                jr = rooted[j]
                for triplet in edge_triplets[j]:
                    h = _edge_signature(d, triplet)
                    root_codes.append((h & root_mask) + 2)
                if pair_batch:
                    connector = _path_signature_prehashed(path_union[j], components)
                    root_codes.extend(_root_pair_codes(ir, d, jr, connector))
                else:
                    connector = _path_signature(path_union[j], depth, rooted)
                    for a in ir:
                        for b in jr:
                            h = _pair_signature(a, d, b)
                            root_codes.append((h & root_mask) + 2)
                            hc = _pair_signature(a, d, b, connector)
                            root_codes.append((hc & root_mask) + 2)
        degree = len(neighbors[i])
        if local:
            # Preserve even floating-point accumulation order of the legacy
            # sigma=1 local view: edge entries first, then radius_i outermost,
            # followed by nondecreasing distance and radius_j. Graph-root
            # features are integers, so their accumulation order is immaterial.
            counts = defaultdict(float) if sigma else Counter()
            nearby = [(j, d) for j, d in depth.items() if d <= 2]
            for j, d in nearby:
                for triplet in edge_triplets[j]:
                    h = _edge_signature(d, triplet)
                    counts[(h & local_mask) + 2] += weights[d]
            for a in ir[:2]:
                for j, d in nearby:
                    for b in rooted[j][:2]:
                        h = _pair_signature(a, d, b)
                        counts[(h & local_mask) + 2] += weights[d]
            counts[0] = 1.0
            counts[1] = float(degree)
            _append(counts, output_i, *local_data)
        if needs_root:
            if aggregate:
                aggregate_codes.extend(root_codes)
                if len(aggregate_codes) >= 65536:
                    graph_counts += np.bincount(aggregate_codes, minlength=_ROOT_DIM)
                    aggregate_codes.clear()
            else:
                counts = Counter(root_codes)
                counts[0] = 1
                counts[1] = degree
                if roots:
                    _append(counts, output_i, *root_data)
                if graph_row:
                    total.update(counts)
    l = (
        csr_matrix(
            (local_data[2], (local_data[0], local_data[1])),
            shape=(output_n, _LOCAL_DIM),
            dtype=float if sigma else int,
        )
        if local
        else None
    )
    r = (
        csr_matrix(
            (root_data[2], (root_data[0], root_data[1])), shape=(output_n, _ROOT_DIM), dtype=int
        )
        if roots
        else None
    )
    if aggregate:
        if aggregate_codes:
            graph_counts += np.bincount(aggregate_codes, minlength=_ROOT_DIM)
        graph_counts[0] = output_n
        graph_counts[1] = sum(len(neighbors[i]) for i in selected)
        q = csr_matrix(graph_counts[None])
    elif graph_row:
        q = csr_matrix(
            (list(total.values()), ([0] * len(total), list(total.keys()))),
            shape=(1, _ROOT_DIM),
            dtype=int,
        )
        q.eliminate_zeros()
    else:
        q = None
    return l, r, q


def fast_root_rows(graphs, *, pair_batch=False):
    return [
        _extract(g, local=False, roots=True, graph_row=False, pair_batch=pair_batch)[1]
        for g in graphs
    ]


def fast_local_rows(graphs):
    graphs = list(graphs)
    if _local_sigma_mode()[0] == "unsupported":
        return NodeNSPPK(**_LOCAL, dense=False, parallel=False).fit(graphs).transform(graphs)
    return [_extract(g, local=True, roots=False, graph_row=False)[0] for g in graphs]


def fast_local_and_root_rows(graphs, *, pair_batch=False):
    """Exact unprojected views, sharing the bounded BFS and hash preparation."""
    graphs = list(graphs)
    if _local_sigma_mode()[0] == "unsupported":
        return fast_local_rows(graphs), fast_root_rows(graphs, pair_batch=pair_batch)
    pairs = [
        _extract(g, local=True, roots=True, graph_row=False, pair_batch=pair_batch)[:2]
        for g in graphs
    ]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def fast_graph_transform(graphs, graph_kernel, *, pair_batch=False, aggregate_graph=True):
    """Exact raw graph descriptors, with fallback to the supplied estimator.

    Default v2 aggregates graph-only occurrences in bounded count chunks.
    Set aggregate_graph=False for the measured v1 comparison; opt in to
    pair_batch=True for repeated graph-search streams (includes aggregation).
    """
    graphs = list(graphs)
    if not supports_graph_kernel(graph_kernel):
        return graph_kernel.transform(graphs)
    return vstack(
        [
            _extract(
                g,
                local=False,
                roots=False,
                graph_row=True,
                pair_batch=pair_batch,
                aggregate_graph=aggregate_graph,
            )[2]
            for g in graphs
        ]
    ).tocsr()


def fast_selected_rows(graph, indices, *, local=False):
    """Selected exact root rows (in the supplied insertion-order indices).

    Shared structural preparation remains global but expensive feature
    accumulation runs only for selected roots. Intended for incremental
    re-embedding after local edge changes; not an approximate feature mask.
    """
    a, b, _ = _extract(graph, local=local, roots=True, graph_row=False, row_indices=indices)
    return a, b
