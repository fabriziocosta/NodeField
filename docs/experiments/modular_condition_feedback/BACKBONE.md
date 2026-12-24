# Common node-set backbone and graph realization head

The shared implementation now lives in `src/conditional_node_field_graph_generator/joint_set.py` and `typed_graph_head.py`. Neither module imports a molecular featurizer, artificial grammar, NSPPK, solver, or critic. Inputs are a domain-adapter-provided arbitrary conditioning vector, active node/edge counts, optional type-count priors and slot type tags. The shared generator produces all active node vectors jointly with self-attention. The typed graph head predicts node category, degree, edge existence and configurable edge categories; legacy tensor names (`atom`, `bond`, etc.) remain unchanged to preserve checkpoints and call signatures.

Three distinct mechanisms must not be conflated:

1. **Condition encoding**: the domain adapter decides what `q` means. Molecular `q` is the supplied NSPPK descriptor; artificial `q` is the four supplied structural parameters. The generic backbone does not compute either.
2. **Optional node-coordinate sum constraint**: for a model with `local_dim < node_dim`, the adapter explicitly supplies a compatible additive-coordinate sum goal. The affine projection enforces it without changing ordinary local coordinates. Default `local_dim=None` declares no additive coordinates and the model accepts `goal=None` (or an empty goal tensor). The artificial model uses this no-projection configuration. A previously sum-conditioned checkpoint still expects its trained goal coordinates as a contextual feature; do not remove those coordinates from the weight matrix or silently substitute zeros. An explicit `context_reconstruction="none"` forward ablation bypasses the hard projection only, while leaving goal conditioning and the learned weights unchanged. This is not the same as a separately trained non-additive backbone.
3. **Graph realization and conditioning feedback**: node prediction/typed graph supervision, graph reconstruction and feedback on the realized graph are separate computations. A conditioning critic can score a graph against its supplied condition even when node vectors have no additive identity. Conversely, an exactly satisfied node-sum constraint is not evidence that a realizable graph has the same condition. Changing a graph-feedback mode must not silently alter the node-sum projection setting.

For example:

```python
from conditional_node_field_graph_generator.joint_set import ConditionalJointSet
from conditional_node_field_graph_generator.typed_graph_head import TypedGraphHead

# Parameter-only model: no additive node coordinate projection.
set_model = ConditionalJointSet(q_dim=4, node_dim=32, n_types=3)
z, active_mask = set_model(q, None, node_counts, edge_counts, type_counts, slots)
head = TypedGraphHead(32, 4, n_labels=9, n_edge_types=3)
node_probs, expected_degree, pair_probs = head.predict(z, q, active_mask)

# A sum-trained checkpoint can be used in a controlled ablation:
projected, mask = trained_set_model(q, goal, n, e, counts, slots)
raw, mask = trained_set_model(q, goal, n, e, counts, slots, context_reconstruction="none")
```

Molecular wrappers retain historical defaults, constructor argument order, module aliases and state-dict keys (`conditional_node_field_graph_generator.experiments.molecular_joint_set_generator.ConditionalJointSet`, `conditional_node_field_graph_generator.experiments.molecular_typed_graph_head.TypedGraphHead`). Artificial models now import the common implementation directly; existing no-projection artificial checkpoint configs and learned tensors remain unchanged. Generic graph-head edge category count defaults to three for compatibility, and may be explicitly changed for a new model. Chemistry and grammar-specific logic remains in domain adapters, not the shared head.

## Compatibility checks

Loaded the actual current Mac expanded molecular `joint_set_realizable.pt` and `typed_proposal_expanded.pt`, and the artificial `joint_matched.pt` and `generic_head.pt` before extraction and after extraction. Evaluated identical deterministic inputs (molecular controlled N=12/20/34/38 tensors; artificial held-out parameter conditions). Generated node coordinates, active masks and all typed node/degree/pair predictions were **bitwise equal**. On the same molecular checkpoint, a controlled projection ablation gave maximum absolute additive sum discrepancy `2.56e-6` with the usual projection and `58.19` with projection disabled, with inactive rows still exactly zero. Re-applying the historical projector to the raw output recovered the default exactly. This is a numerical execution test using controlled conditioning, not a graph-generation quality comparison. Independent unit/regression suite: **33 passed**, including common-backbone optional-projection state-dict equivalence, generic label/edge counts, molecular and artificial model tests, pair screening and expanded/packed representation tests.
