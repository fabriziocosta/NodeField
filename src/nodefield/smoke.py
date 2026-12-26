"""Small deterministic install-only training/generation check for both adapters.

This verifies the public API, not molecular reconstruction quality. It uses
synthetic degree features and a two-dimensional size condition for chemistry.
No local data, pretrained weights or internet access is needed.
"""

from __future__ import annotations

import numpy as np
import torch
import networkx as nx
from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
from nodefield.domains.molecular.features import ELEMENTS, BONDS
from nodefield.pipeline import NodeField
from nodefield.settings import PipelineSettings, TrainingSettings
from nodefield.contracts import RequestPlan, EncodedBatch
from nodefield.generation.joint_set import ConditionalJointSet, slot_labels
from nodefield.reconstruction.typed_graph_head import TypedGraphHead


def _batch(q, graphs, plan, n_types, *, additive=False):
    ns, es = plan.node_counts, plan.edge_counts
    width = int(max(ns))
    x = np.zeros((len(q), width, 2), dtype=np.float32)
    a = np.zeros((len(q), width, width), dtype=np.int64)
    label = np.zeros((len(q), width), dtype=np.int64)
    counts = np.zeros((len(q), n_types), dtype=np.int64)
    counts[:, 0] = ns
    if plan.inventory is not None:
        counts = plan.inventory
    for k, g in enumerate(graphs):
        matrix = nx.to_numpy_array(g, dtype=int)
        a[k, : len(g), : len(g)] = matrix
        x[k, : len(g), 0] = matrix.sum(1) / 4
        x[k, : len(g), 1] = 1.0
    return EncodedBatch(
        q=torch.tensor(q, dtype=torch.float32),
        nodes=torch.from_numpy(x),
        labels=torch.from_numpy(label),
        adjacency=torch.from_numpy(a),
        node_counts=torch.tensor(ns, dtype=torch.long),
        edge_counts=torch.tensor(es, dtype=torch.float32),
        inventory=torch.tensor(counts, dtype=torch.float32),
        slots=torch.tensor(slot_labels(counts, width)),
        goal=torch.tensor(ns[:, None], dtype=torch.float32) if additive else None,
    )


def run_smoke():
    torch.set_num_threads(1)
    torch.manual_seed(914)
    settings = PipelineSettings(training=TrainingSettings(head_steps=3, node_steps=3))
    aq = np.array([[3, 0, 0, 0], [4, 0, 0, 0]], np.float32)
    def planner(q):
        n = q[:, 0].astype(int)
        return RequestPlan(n, n)
    aplan = planner(aq)
    batch = _batch(aq, [nx.cycle_graph(3), nx.cycle_graph(4)], aplan, 1)
    a = NodeField(
        ConditionalJointSet(4, 2, capacity=4, width=16, layers=1, heads=2),
        TypedGraphHead(2, 4, hidden_dim=16, layers=1, heads=2, n_labels=1),
        planner=planner,
        decoder=GenericTypedDecoder(),
        settings=settings,
    )
    ah = a.fit(lambda: [batch])
    artificial = a.generate(aq)

    def mplan(q):
        n = q[:, 0].astype(int)
        e = q[:, 1].astype(int)
        counts = np.zeros((len(q), len(ELEMENTS)), int)
        counts[:, 0] = n
        return RequestPlan(n, e, counts, n[:, None].astype(np.float32))

    mq = np.array([[6, 5], [6, 6]], np.float32)
    batch = _batch(
        mq, [nx.path_graph(6), nx.cycle_graph(6)], mplan(mq), len(ELEMENTS), additive=True
    )
    m = NodeField(
        ConditionalJointSet(
            2, 2, local_dim=1, capacity=6, width=16, layers=1, heads=2, n_types=len(ELEMENTS)
        ),
        TypedGraphHead(2, 2, hidden_dim=16, layers=1, heads=2, n_labels=len(ELEMENTS)),
        planner=mplan,
        decoder=GenericTypedDecoder(enforce_node_inventory=True, enforce_edge_inventory=False,
                                    node_labels=tuple(ELEMENTS), edge_labels=tuple(BONDS.values())),
        settings=settings,
    )
    mh = m.fit(lambda: [batch])
    # The unrestricted decoder returns connected typed graphs, independent of
    # chemical validation (which is performed only in molecular reporting).
    molecular = m.generate(mq, seed=914)
    assert len(ah) == len(mh) == 6
    for candidates, request in ((artificial, aplan), (molecular, mplan(mq))):
        for c, n, e in zip(candidates, request.node_counts, request.edge_counts):
            assert c is not None and len(c.graph) == n and c.graph.number_of_edges() == e
            assert nx.is_connected(c.graph)
    return {
        "artificial": artificial,
        "molecular": molecular,
        "artificial_losses": ah,
        "molecular_losses": mh,
    }


def main():
    result = run_smoke()
    print("Public fit/generate API: 4/4 raw connected count-correct graphs across both domains")
    print(
        "Both training objectives completed:",
        len(result["artificial_losses"]),
        len(result["molecular_losses"]),
    )


if __name__ == "__main__":
    main()
