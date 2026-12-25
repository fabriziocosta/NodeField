import torch

from nodefield.generation.conditional_mixture_proposal import ConditionalMixtureProposal
from nodefield.generation.mixture_initialized_field import MixtureInitializedField


def test_mixture_initialization_mask_frozen_and_differentiable_field():
    torch.manual_seed(3)
    proposal = ConditionalMixtureProposal(4, 5, components=4, hidden_dim=8, layers=1, heads=2)
    field = MixtureInitializedField(proposal, q_dim=3, node_dim=4, capacity=5,
                                  width=8, layers=1, heads=2)
    q = torch.rand(2, 3)
    n = torch.tensor([2, 4])
    e = n.float() - 1
    counts = n.float()[:, None]
    slots = torch.zeros(2, 4, dtype=torch.long)
    field._proposal_cache = {}
    z, mask = field(q, None, n, e, counts, slots)
    assert z.shape == (2, 4, 4)
    assert mask.sum().item() == 6
    assert torch.count_nonzero(z[~mask]) == 0
    assert len(field._proposal_cache) == 2
    assert all(not p.requires_grad for p in field.mixture.parameters())
    z[mask].square().mean().backward()
    assert field.initial_projection.weight.grad is not None
    assert all(p.grad is None for p in field.mixture.parameters())
    field._proposal_cache = None
    field.eval()
    torch.manual_seed(5)
    a, _ = field(q, None, n, e, counts, slots)
    torch.manual_seed(5)
    b, _ = field(q, None, n, e, counts, slots)
    torch.testing.assert_close(a, b)
