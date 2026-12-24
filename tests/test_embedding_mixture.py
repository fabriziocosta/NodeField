import pytest
import torch

from conditional_node_field_graph_generator.conditional_node_field_generator import (
    ConditionalNodeFieldGenerator, ConditionalNodeFieldModule,
)
from conditional_node_field_graph_generator.embedding_mixture import DirectionalEmbeddingMixture


def module(weight=0):
    return ConditionalNodeFieldModule(
        number_of_rows_per_example=3, input_feature_dimension=4,
        condition_feature_dimension=3, latent_embedding_dimension=8,
        number_of_transformer_layers=1, transformer_attention_head_count=2,
        transformer_dropout=0, max_degree=3,
        lambda_embedding_mixture_importance=weight, embedding_mixture_components=4,
    )


def test_disabled_preserves_state_and_seed():
    torch.manual_seed(5)
    base = module()
    torch.manual_seed(5)
    active = module(1)
    assert base.embedding_mixture is None
    assert all(not key.startswith("embedding_mixture") for key in base.state_dict())
    for name, value in base.state_dict().items():
        torch.testing.assert_close(value, active.state_dict()[name])


def test_directional_loss_masks_padding_and_stops_target_gradients():
    mixture = DirectionalEmbeddingMixture(8, 4, 3, 16)
    hidden = torch.randn(1, 3, 8, requires_grad=True)
    clean = torch.rand(1, 3, 4, requires_grad=True)
    mask = torch.tensor([[True, False, False]])
    loss = mixture(hidden, clean, mask)
    torch.testing.assert_close(loss, mixture(hidden[:, :1], clean[:, :1]))
    loss.backward()
    assert clean.grad is None
    assert hidden.grad[:, 1:].abs().sum() == 0
    assert mixture.prototypes.grad.abs().sum() > 0
    assert mixture(hidden, clean, torch.zeros_like(mask)).item() == 0


def test_mixture_is_added_to_actual_training_loss_and_shared_encoder():
    torch.manual_seed(1)
    base = module()
    torch.manual_seed(1)
    active = module(0.5)
    x = torch.rand(2, 3, 4)
    c = torch.rand(2, 3)
    kwargs = dict(node_presence_mask=torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool),
                  node_degree_targets=torch.ones(2, 3, dtype=torch.long), create_graph=True)
    torch.manual_seed(42)
    baseline, _ = base._node_field_loss(x, c, **kwargs)
    torch.manual_seed(42)
    augmented, _ = active._node_field_loss(x, c, **kwargs)
    torch.testing.assert_close(augmented["total"], baseline["total"] + 0.5 * augmented["embedding_mixture"])
    augmented["embedding_mixture"].backward()
    assert active.linear_encoder_input_to_latent.weight.grad.abs().sum() > 0
    assert active.embedding_mixture.prototypes.grad.abs().sum() > 0


def test_invalid_configuration():
    with pytest.raises(ValueError, match="baseline"):
        ConditionalNodeFieldGenerator(lambda_embedding_mixture_importance=1,
                                      node_field_mode="recurrent_energy")
    with pytest.raises(ValueError, match="finite"):
        ConditionalNodeFieldGenerator(lambda_embedding_mixture_importance=float("nan"))
    with pytest.raises(ValueError, match="components"):
        ConditionalNodeFieldGenerator(embedding_mixture_components=1)


def test_synthetic_condition_and_metrics():
    from conditional_node_field_graph_generator.extensions.demo.embedding_mixture_experiment import graph_pool, summarize
    graphs = graph_pool(20, 31)
    results = summarize(graphs, 20)
    assert results["support_rate"] == 1
    assert results["tv_distance"] == 0
    assert results["cycle3"] == results["cycle7"] == .5
    assert summarize(graphs[:10], 20)["missing"] == .5
