import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from nodefield.representation.joint_projection import fit_joint_projection


def test_joint_projection_minimizes_balanced_residual_and_preserves_sum():
    # Individual rows vary in a direction which cancels in graph sums.
    nodes = np.array([[3., 1., 1.], [-3., 1., 1.], [2., 2., 0.], [-2., 2., 0.]])
    graphs = nodes.reshape(2, 2, 3).sum(1)
    x, q = csr_matrix(nodes), csr_matrix(graphs)

    def objective(p):
        basis = p.components_
        def relative(m):
            return np.linalg.norm(m - m @ basis.T @ basis)**2 / np.linalg.norm(m)**2
        return .5 * (relative(nodes) + relative(graphs))

    node = fit_joint_projection(x, q, 1, graph_weight=0)
    graph = fit_joint_projection(x, q, 1, graph_weight=1)
    joint = fit_joint_projection(x, q, 1, graph_weight=.5)
    assert objective(joint) <= min(objective(node), objective(graph)) + 1e-10
    np.testing.assert_allclose(joint.transform(x).reshape(2, 2, 1).sum(1), joint.transform(q))
    cov = .5 * (nodes.T @ nodes / np.sum(nodes**2) + graphs.T @ graphs / np.sum(graphs**2))
    assert objective(joint) == pytest.approx(1 - np.linalg.eigvalsh(cov)[-1])
    np.testing.assert_allclose(node.components_, TruncatedSVD(n_components=1, random_state=914).fit(x).components_)
    np.testing.assert_allclose(graph.components_, TruncatedSVD(n_components=1, random_state=914).fit(q).components_)


@pytest.mark.parametrize("weight", [-.1, 1.1, np.nan])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        fit_joint_projection(csr_matrix(np.eye(3)), csr_matrix(np.eye(3)), 1, graph_weight=weight)
