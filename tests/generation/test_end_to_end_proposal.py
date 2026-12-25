import torch
from nodefield.generation.conditional_mixture_proposal import ConditionalMixtureProposal
from nodefield.generation.mixture_initialized_field import MixtureInitializedField


def test_prefix_logits_match_masked_full_context():
    torch.manual_seed(31)
    m = ConditionalMixtureProposal(4, 3, components=5, hidden_dim=8, layers=1, heads=2).eval()
    q = torch.rand(2, 3)
    x = torch.randn(2, 5, 4)
    n = torch.tensor([2, 5])
    presence = torch.arange(5)[None] < n[:, None]
    for t in (0, 1, 3):
        visible = presence & (torch.arange(5)[None] < t)
        torch.testing.assert_close(m._prefix_logits(x[:, :t], q, n), m(x, q, visible, presence),
                                   rtol=1e-4, atol=1e-5)


def test_differentiable_hard_forward_and_prefix_gradient():
    torch.manual_seed(2)
    m = ConditionalMixtureProposal(4, 3, components=5, hidden_dim=8, layers=1, heads=2)
    q = torch.rand(3, 3)
    n = torch.tensor([2, 4, 3])
    # Same random draws and hard-forward result at different temperatures.
    torch.manual_seed(6)
    a = m.sample_differentiable(q, n, capacity=5, temperature=.5)
    torch.manual_seed(6)
    b = m.sample_differentiable(q, n, capacity=5, temperature=1.5)
    torch.testing.assert_close(a.embeddings, b.embeddings)
    assert torch.count_nonzero(a.embeddings[~a.presence_mask]) == 0
    a.embeddings[:, 1:].square().sum().backward()
    for module in (m.gate, m.node_encoder, m.query_encoder, m.transformer):
        assert sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None) > 0
    assert m.centers.grad.abs().sum() > 0 and m.raw_scales.grad.abs().sum() > 0


def test_global_context_error_reaches_autoregressor_only_when_enabled():
    torch.manual_seed(3)
    m = ConditionalMixtureProposal(4, 5, components=4, hidden_dim=8, layers=1, heads=2)
    field = MixtureInitializedField(m, q_dim=3, node_dim=4, capacity=5,
                                   width=8, layers=1, heads=2)
    q = torch.rand(2, 3)
    n = torch.tensor([2, 4])
    e = n.float() - 1
    slots = torch.zeros(2, 4, dtype=torch.long)
    context_target = torch.rand(2,4)
    for joint in (False, True):
        field.configure_proposal_training(trainable=joint, temperature=.8)
        field.zero_grad(set_to_none=True)
        field.train()
        z, mask = field(q, None, n, e, n.float()[:, None], slots)
        ((z.sum(1)-context_target)**2).mean().backward()
        assert (m.gate.weight.grad is not None) == joint
        if joint:
            assert m.gate.weight.grad.norm() > 0
        assert field.output[-1].weight.grad.norm() > 0
    with field.hard_proposal_sampling():
        proposal, _ = field(q, None, n, e, n.float()[:,None], slots)
    # Inference can train-mode dropout the field while still avoiding AR gradients.
    assert torch.autograd.grad(proposal.sum(), m.centers, allow_unused=True)[0] is None
    field.configure_proposal_training(trainable=False, temperature=None)
    assert field._proposal_temperature is None
    assert all(not p.requires_grad for p in field.mixture.parameters())
