from dataclasses import replace

import torch

from nodefield import EncodedBatch
from nodefield.experiments.shared.reflection_residual_transfer import transfer_correction


def batch(nodes, labels, adjacency):
    return EncodedBatch(
        q=torch.tensor([[2.]]), nodes=torch.tensor([nodes], dtype=torch.float32),
        labels=torch.tensor([labels]), adjacency=torch.tensor([adjacency]),
        node_counts=torch.tensor([3]), edge_counts=torch.tensor([2.]),
        inventory=torch.tensor([[3.]]), slots=torch.zeros((1, 4), dtype=torch.long),
    )


def test_residual_target_matches_both_actual_graphs_and_keeps_corrected_labels_edges():
    proposal = torch.tensor([[[0., 0.], [5., 1.], [10., 2.], [0., 0.]]])
    # Deliberately use two independent orders for the actual graphs.
    initial = batch([[10., 2.], [0., 0.], [5., 1.], [0., 0.]], [2, 0, 1, 0],
                    [[0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
    improved = batch([[5.5, 1.], [.5, 0.], [10.5, 2.], [0., 0.]], [4, 3, 5, 0],
                     [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    target, report = transfer_correction(proposal, initial, improved, beta=.5)
    torch.testing.assert_close(target.nodes, proposal+torch.tensor([[[.25, 0.], [.25, 0.], [.25, 0.], [0., 0.]]]))
    torch.testing.assert_close(target.labels, torch.tensor([[3, 4, 5, 0]]))
    torch.testing.assert_close(target.adjacency, torch.tensor([[
        [0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]]))
    assert report.target_shift_rms > 0 and report.beta == .5


def test_residual_transfer_preserves_exact_sum_and_padding():
    proposal = torch.tensor([[[0., 1.], [5., 2.], [10., 3.], [0., 0.]]])
    initial = batch([[0., 0.], [5., 1.], [10., 2.], [0., 0.]], [0, 1, 2, 0],
                    [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    improved = replace(initial, nodes=initial.nodes+torch.tensor([[[.5, 1.], [.5, 2.], [.5, 3.], [0., 0.]]]),
                       goal=torch.tensor([[6.]]))
    target, _ = transfer_correction(proposal, initial, improved, beta=1, enforce_sum=True, local_dim=1)
    torch.testing.assert_close((target.nodes[..., 1:] * target.mask[..., None]).sum(1), improved.goal)
    assert torch.count_nonzero(target.nodes[~target.mask]) == 0
