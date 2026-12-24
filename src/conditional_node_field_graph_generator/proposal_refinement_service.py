"""Graph proposal refinement; explicit fitted model and encoder dependencies."""
import numpy as np
import networkx as nx

def refine_proposal_graphs(
    field,
    node_encode,
    graph_encode,
    graphs,
    generated_nodes,
    *,
    graph_conditioning=None,
    condition_weight=1.0,
    edge_weight=0.01,
    max_evaluations=1500,
    max_iterations=None,
    beam_width=2,
    allow_node_reassignment=False,
    seed=0,
    degree_weight=0.0,
    embedding_feature_weights=None,
    condition_feature_weights=None,
    graph_validity=None,
    preserve_edge_labels=True,
    extra_edge_attributes=(),
    enforce_connectivity=True,
    fixed_pairs=None,
    batch_size=64,
    neighbors_per_state=64,
    proposal_attempt_factor=5,
    targeting=True,
    exploration_fraction=0.25,
    target_loss=0.0,
    encoder_cache_entries=0,
):
    from .graph_reencoding import reencode_graph

    field._require_proposal_compatible()
    graphs = list(graphs)
    if len(graphs) != len(generated_nodes):
        raise ValueError("Graphs must align one-to-one with generated node batches.")
    if not np.isfinite(condition_weight) or condition_weight < 0:
        raise ValueError("condition_weight must be finite and nonnegative.")
    if graph_conditioning is not None and len(graph_conditioning) != len(graphs):
        raise ValueError("Graph conditioning must align with graph results.")
    condition_targets = None
    if graph_conditioning is not None:
        for counts in (graph_conditioning.node_counts, graph_conditioning.edge_counts):
            count_array = np.asarray(counts)
            if (
                count_array.shape != (len(graphs),)
                or not np.isfinite(count_array).all()
                or (count_array < 0).any()
                or not np.equal(count_array, np.floor(count_array)).all()
            ):
                raise ValueError("Requested node/edge counts must be integer values per graph.")
        condition_targets = field._transform_condition_array(
            field._compose_condition_array(graph_conditioning)
        )
        if condition_targets.ndim != 2:
            raise ValueError("Re-encoding requires vector graph conditioning.")
    if (
        generated_nodes.node_embeddings_list is None
        or generated_nodes.node_presence_mask is None
    ):
        raise ValueError("Re-encoding requires explicit node embeddings and masks.")
    masks = np.asarray(generated_nodes.node_presence_mask)
    if (
        masks.ndim != 2 or masks.dtype != bool or masks.shape[0] != len(graphs)
        or len(generated_nodes.node_embeddings_list) != len(graphs)
    ):
        raise ValueError("Generated embeddings and explicit boolean masks must align.")
    if fixed_pairs is None:
        fixed_masks = [None] * len(graphs)
    elif isinstance(fixed_pairs, np.ndarray) and fixed_pairs.ndim == 2:
        fixed_masks = [fixed_pairs] * len(graphs)
    else:
        fixed_masks = list(fixed_pairs)
        if len(fixed_masks) != len(graphs):
            raise ValueError("Provide one fixed_pairs mask per graph.")
    extra_edge_attributes = tuple(extra_edge_attributes)
    results, reports = [], []
    for i, graph in enumerate(graphs):
        if graph is None:
            results.append(None)
            reports.append(None)
            continue
        slots = np.flatnonzero(masks[i]).tolist()
        if set(slots) != set(graph) or not slots:
            raise ValueError("Graph nodes must match the proposal's explicit active slots.")
        if graph_conditioning is not None and (
            len(graph) != int(graph_conditioning.node_counts[i])
            or graph.number_of_edges() != int(graph_conditioning.edge_counts[i])
        ):
            raise ValueError(
                "Re-encoding preserves counts; initialize with the requested node/edge counts."
            )
        raw = np.asarray(generated_nodes.node_embeddings_list[i], dtype=float)
        if raw.ndim != 2 or raw.shape[0] != len(slots):
            raise ValueError("Embedding rows must align with active slots.")
        target = field.x_scaler.transform(raw)

        def encode_nodes(candidates):
            x = np.stack(node_encode(candidates))
            return field.x_scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)

        def encode_conditions(candidates):
            return field._transform_condition_array(
                field._compose_condition_array(graph_encode(candidates))
            )

        probs = None
        if generated_nodes.edge_probability_matrices is not None:
            p = np.asarray(generated_nodes.edge_probability_matrices[i])
            if p.shape != (masks.shape[1], masks.shape[1]):
                raise ValueError("Generated edge probabilities must align with node slots.")
            probs = p[np.ix_(slots, slots)]
        degree_probs = None
        if generated_nodes.node_degree_probabilities is not None:
            p = np.asarray(generated_nodes.node_degree_probabilities[i])
            if p.ndim != 2 or p.shape[0] != masks.shape[1]:
                raise ValueError("Generated degree probabilities must align with node slots.")
            degree_probs = p[slots]
        refined, report = reencode_graph(
            graph,
            target,
            encode_nodes,
            nodelist=slots,
            condition_target=None if condition_targets is None else condition_targets[i],
            encode_conditions=None if condition_targets is None else encode_conditions,
            condition_weight=condition_weight,
            edge_probabilities=probs,
            edge_weight=edge_weight,
            degree_probabilities=degree_probs,
            degree_weight=degree_weight,
            embedding_feature_weights=embedding_feature_weights,
            condition_feature_weights=condition_feature_weights,
            graph_validity=graph_validity,
            preserve_edge_labels=preserve_edge_labels,
            extra_edge_attributes=extra_edge_attributes,
            enforce_connectivity=enforce_connectivity,
            fixed_pairs=fixed_masks[i],
            max_evaluations=max_evaluations,
            max_iterations=30 if max_iterations is None else max_iterations,
            beam_width=beam_width,
            batch_size=batch_size,
            neighbors_per_state=neighbors_per_state,
            proposal_attempt_factor=proposal_attempt_factor,
            targeting=targeting,
            exploration_fraction=exploration_fraction,
            target_loss=target_loss,
            allow_node_reassignment=allow_node_reassignment,
            encoder_cache_entries=encoder_cache_entries,
            seed=seed + i,
        )
        results.append(refined)
        reports.append(report)
    return results, reports

