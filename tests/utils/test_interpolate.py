import numpy as np
import pandas as pd
import pytest

from nodefield.utils.visualization import sample_positive_endpoint_pair


def test_sample_positive_endpoint_pair_returns_positive_graphs():
    np.random.seed(7)
    graphs = ["g0", "g1", "g2", "g3"]
    targets = np.array([0, 1, 1, 0])

    selected_indices, selected_targets, graph_a, graph_b = sample_positive_endpoint_pair(graphs, targets)

    assert len(selected_indices) == 2
    assert graph_a in ("g1", "g2")
    assert graph_b in ("g1", "g2")
    assert selected_targets == [1, 1]
    assert selected_indices[0] != selected_indices[1]


def test_sample_positive_endpoint_pair_raises_with_insufficient_positives():
    with pytest.raises(RuntimeError, match="Need at least two positive"):
        sample_positive_endpoint_pair(["a", "b"], np.array([0, 1]))
