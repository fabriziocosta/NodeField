import numpy as np
import torch

from nodefield_notebooks.decoder_fidelity_study import (
    ResidualEmbeddingAdapter, pair_ranking_loss, refine_target_permutation,
)


def test_graph_aware_target_alignment_recovers_labeled_structure():
    # Indistinguishable geometry, but the typed graph teacher identifies a
    # different permutation. Alignment may change order, never graph identity.
    x = np.zeros((3, 2))
    labels = np.array([0, 1, 2])
    a = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    expected = np.array([2, 1, 0])
    node = np.full((3, 3), .005)
    node[np.arange(3), labels[expected]] = .99
    edge = np.full((3, 3, 2), .01)
    edge[np.arange(3)[:, None], np.arange(3)[None, :], a[expected[:, None], expected]] = .99
    order = refine_target_permutation(x, x, labels, a, node, edge, weight=1., passes=4)
    np.testing.assert_array_equal(order, expected)
    np.testing.assert_array_equal(refine_target_permutation(x, x, labels, a, node, edge, weight=0.), np.arange(3))


def test_residual_adapter_starts_identity_and_is_equivariant():
    module = ResidualEmbeddingAdapter(5, width=8)
    x = torch.randn(2, 4, 5)
    torch.testing.assert_close(module(x), x)
    with torch.no_grad():
        module.network[-1].weight.normal_()
    perm = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(module(x[:, perm]), module(x)[:, perm])


def test_graph_balanced_rank_margin_prefers_true_edges():
    pos = torch.tensor([[True, False, False]])
    neg = ~pos
    low = torch.tensor([[0., 0., 0.]])
    high = torch.tensor([[10., 0., 0.]])
    assert pair_ranking_loss(high, low, pos, neg) < pair_ranking_loss(low, low, pos, neg)
    empty = torch.zeros_like(pos)
    assert pair_ranking_loss(high, low, empty, neg).item() == 0.


def test_consistency_is_zero_on_identity_and_differentiable_on_jitter():
    from nodefield.reconstruction.typed_graph_head import TypedGraphHead
    from nodefield_notebooks.decoder_fidelity_study import local_head_consistency

    torch.manual_seed(2)
    head = TypedGraphHead(4, 2, hidden_dim=8, layers=1, heads=2,
                          n_labels=2, n_edge_types=1)
    head.train()
    clean = torch.randn(2, 4, 4)
    q = torch.randn(2, 2)
    mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    selected = torch.tensor([True, False])
    identity = local_head_consistency(head, clean, clean, q, mask, selected)
    torch.testing.assert_close(identity, torch.tensor(0.))
    assert head.training
    noisy = (clean + .05 * torch.randn_like(clean)).requires_grad_(True)
    loss = local_head_consistency(head, clean, noisy, q, mask, selected)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert noisy.grad[0].abs().sum() > 0 and noisy.grad[1].abs().sum() == 0.
    assert head.training
    bounded = local_head_consistency(head, clean, noisy.detach(), q, mask, selected, mode='probability')
    assert 0 <= bounded <= 4


def test_checkpoint_choice_rejects_better_surrogate_with_bad_structure():
    from nodefield_notebooks.decoder_fidelity_study import checkpoint_choice

    baseline = dict(valid=.8, feasible=.3)
    rows = [dict(step=100, valid=.5, feasible=.25, relative_l2_all=.1, violations_all=4),
            dict(step=200, valid=.79, feasible=.29, relative_l2_all=.4, violations_all=3),
            dict(step=300, valid=.8, feasible=.29, relative_l2_all=.5, violations_all=2)]
    assert checkpoint_choice(rows, baseline)['step'] == 200
