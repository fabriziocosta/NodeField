"""Archived binary reconstruction baseline; not a production algorithm switch."""
import numpy as np
import networkx as nx

def historical_binary_refinement(
    self,
    graphs,
    generated_nodes,
    *,
    graph_conditioning=None,
    condition_weight=1.0,
    edge_weight=0.01,
    max_evaluations=1500,
    max_iterations=12,
    beam_width=2,
    allow_node_reassignment=False,
    seed=0,
):
    """Optional bounded topology-only re-encoding search for proposal graphs.

    Keeps node IDs, edge count, node attributes, homogeneous edge attributes
    and connectivity. Reassigning node identities is opt-in and requires
    homogeneous node attributes. If conditioning is provided, also score
    graph-level encoding mismatch (in fitted scaled condition coordinates).
    This does not enforce feasibility or chemistry constraints; do not use
    on heterogeneous edge-labelled graphs. Returns (graphs, solve_reports).
    """
    from nodefield.reconstruction.proposal_reconstruction import refine_embedding_adjacency

    self._require_fitted_for_generation()
    field = self.conditional_node_generator_model
    field._require_proposal_compatible()
    graphs = list(graphs)
    if len(graphs) != len(generated_nodes):
        raise ValueError("Graphs must align one-to-one with generated node batches.")
    if not np.isfinite(condition_weight) or condition_weight < 0:
        raise ValueError("condition_weight must be finite and nonnegative.")
    if graph_conditioning is not None and len(graph_conditioning) != len(graphs):
        raise ValueError("Graph conditioning must align with graph results.")
    condition_targets = None
    if graph_conditioning is not None and condition_weight:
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
    result, reports = [], []
    for i, graph in enumerate(graphs):
        if graph is None:
            result.append(None)
            reports.append(None)
            continue
        if graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError("Re-encoding supports only simple undirected graphs.")
        slots = np.flatnonzero(generated_nodes.node_presence_mask[i]).tolist()
        if set(slots) != set(graph) or len(slots) == 0:
            raise ValueError("Graph nodes must match the proposal's explicit active slots.")
        if graph_conditioning is not None and (
            len(graph) != int(graph_conditioning.node_counts[i])
            or graph.number_of_edges() != int(graph_conditioning.edge_counts[i])
        ):
            raise ValueError(
                "Re-encoding preserves counts; initialize with the requested node/edge counts."
            )
        edge_attrs = [dict(data) for _, _, data in graph.edges(data=True)]
        common_edge = edge_attrs[0] if edge_attrs else {}
        if any(attrs != common_edge for attrs in edge_attrs):
            raise ValueError("Re-encoding requires homogeneous edge attributes.")
        node_attrs = [dict(graph.nodes[j]) for j in slots]
        if allow_node_reassignment and any(attrs != node_attrs[0] for attrs in node_attrs):
            raise ValueError("Node reassignment requires homogeneous node attributes.")
        raw = np.asarray(generated_nodes.node_embeddings_list[i], dtype=float)
        target = field.x_scaler.transform(raw)
        if target.shape[0] != len(slots):
            raise ValueError("Embedding rows must align with active slots.")
        combine = None
        if condition_targets is not None:
            # Normalize by dimensions so the relative conditional/embedding
            # weight is independent of their representation widths.
            multiplier = np.sqrt(
                condition_weight * target.shape[1] / condition_targets.shape[1]
            )
            ctarget = multiplier * condition_targets[i]
            target = np.concatenate(
                [target, np.broadcast_to(ctarget, (len(slots), len(ctarget)))], axis=1
            )
            combine = multiplier

        def build(a):
            g = nx.Graph()
            g.graph.update(graph.graph)
            g.add_nodes_from((j, dict(graph.nodes[j])) for j in slots)
            g.add_edges_from(
                (slots[u], slots[v], dict(common_edge))
                for u, v in zip(*np.where(np.triu(a, 1)))
            )
            return g

        def encode(matrices):
            candidates = [build(a) for a in matrices]
            x = np.stack(self.node_encode(candidates))
            x = field.x_scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
            if combine is not None:
                c = (
                    field._transform_condition_array(
                        field._compose_condition_array(self.graph_encode(candidates))
                    )
                    * combine
                )
                x = np.concatenate(
                    [x, np.broadcast_to(c[:, None], (*x.shape[:2], c.shape[1]))], axis=-1
                )
            return x

        probs = None
        if generated_nodes.edge_probability_matrices is not None:
            p = np.asarray(generated_nodes.edge_probability_matrices[i])
            probs = p[np.ix_(slots, slots)]
        report = refine_embedding_adjacency(
            nx.to_numpy_array(graph, nodelist=slots, weight=None, dtype=int),
            target,
            encode,
            edge_probabilities=probs,
            edge_weight=edge_weight,
            max_evaluations=max_evaluations,
            max_iterations=max_iterations,
            beam_width=beam_width,
            allow_node_reassignment=allow_node_reassignment,
            seed=seed + i,
        )
        result.append(build(report.adjacency))
        reports.append(report)
    return result, reports

