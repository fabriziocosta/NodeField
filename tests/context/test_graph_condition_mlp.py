import numpy as np
import pytest
from scipy.sparse import csr_matrix
import torch

from nodefield import ResidualMLPRegressor, GraphConditionRegressor
from nodefield.context.graph_condition_mlp import ResidualConditionMLP


def test_four_layers_and_residual_dropout():
    m = ResidualConditionMLP(7, 2, width=12, dropout=.2)
    assert sum(isinstance(layer, torch.nn.Linear) for layer in m.modules()) == 5
    assert len(m.blocks) == 3
    assert all(isinstance(block[-1], torch.nn.Dropout) for block in m.blocks)
    assert m(torch.ones(3, 7)).shape == (3, 2)


def test_sparse_multitarget_fit_restore_and_portability():
    import pickle
    torch.set_num_threads(1)
    rng = np.random.default_rng(21)
    x = rng.normal(size=(200, 8)).astype("float32")
    x[np.abs(x) < .5] = 0
    y = np.column_stack([x[:, 0] * 100 + x[:, 1] * 50, x[:, 2]**2, np.ones(len(x))*7])
    reg = ResidualMLPRegressor(width=64, epochs=120, dropout=.05, batch_size=32,
                               patience=15, device="cpu", seed=1)
    reg.fit(csr_matrix(x[:160]), y[:160])
    assert reg.validation_count_ > 0
    assert reg.history_[reg.best_epoch_-1]["validation_loss"] == min(
        row["validation_loss"] for row in reg.history_)
    yp = reg.predict(csr_matrix(x[160:]))
    assert np.mean(np.abs(yp[:, 0] - y[160:, 0])) < 25
    assert np.mean(np.abs(yp[:, 1] - y[160:, 1])) < .7
    np.testing.assert_array_equal(yp[:, 2], 7)
    np.testing.assert_allclose(reg.predict(x[160:]), yp, rtol=1e-6)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(reg)).predict(x[160:]), yp)
    assert next(reg.network_.parameters()).device.type == "cpu"
    assert reg.predict(x[:0]).shape == (0, 3)


def test_single_target_and_shape_errors():
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    reg = ResidualMLPRegressor(width=8, epochs=4, device="cpu")
    reg.fit(x, x[:, 0])
    assert reg.predict(x).shape == (10,)
    with pytest.raises(ValueError, match="width"):
        reg.predict(np.zeros((2, 3)))


def test_observer_default_is_neural():
    import networkx as nx
    from abstractgraph.operators import neighborhood
    obs = GraphConditionRegressor(neighborhood(radius=1), nbits=4, unlabeled=True)
    # Force small CPU test without changing the default regressor definition.
    obs.fit([nx.path_graph(n) for n in range(3, 8)], np.arange(3, 8)[:, None])
    assert isinstance(obs.model.estimator_, ResidualMLPRegressor)
    assert obs.predict([]).shape == (0, 1)
