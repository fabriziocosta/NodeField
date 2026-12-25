# Conditional mixture proposals

This is a distinct approach from the [directional auxiliary loss](EMBEDDING_MIXTURE_EXPERIMENT.md). It learns a **distribution of plausible next-node embeddings conditioned on the graph and the nodes already generated**, rather than hoping that an extra loss makes the stationary field discover all modes.

## How it works

1. Encode each training graph using the existing graph and node encoders. Apply the score field's fitted input and condition scalers (do not normalize away the magnitude of each node).
2. Randomly select a subset of its actual nodes to reveal. Padding is never a target. Start with a query token containing the graph conditioning vector, requested node count and visible count; use the other tokens for revealed nodes. The Transformer has no slot position embeddings.
3. Predict the probability weights of a dictionary of learnable embedding prototypes. Each prototype defines a diagonal Gaussian with a learned location and bounded scale. This is a Euclidean extension of the directional likelihood, preserving magnitude as well as direction.
4. Minimize the conditional negative log likelihood of the missing node embeddings. More precisely, for visible set V, condition c, and hidden target x, the density is

   `p(x | V, c) = sum_k pi_k(V, c) Normal(x; mu_k, diag(sigma_k^2))`.

   A random subset of each possible prefix length is used. Averaging over all hidden targets estimates the negative log likelihood of a uniformly selected next node. Each graph receives equal weight. Component initialization uses only training embeddings, without graph family labels.
5. At generation time, start with no revealed nodes (or with supplied visible nodes for completion). Draw a component and embedding, insert that node into the context, and repeat. The generated nodes are statistically dependent: each draw changes the next distribution. Without feedback, even perfect individual-node marginals can produce incompatible sets.
6. Optionally pass the proposed configuration into the existing stationary scalar-energy score field for a small number of refinement steps. The regular structure, presence, degree, label and edge heads then operate as before. The decoder is unchanged.

This is a separate, opt-in model. The score-field training loss, defaults and checkpoints are unchanged; it is not necessary to enable the previous auxiliary loss. The Gaussian dictionary is a deliberate extension: a purely angular mixture cannot recover the scale of general graph embedding vectors.

## Use with a fitted NodeField graph generator

```python
import torch

# Use ONLY the training graphs that define the fitted encoder/scaler schema.
proposal, nll_history = graph_generator.fit_mixture_proposals(
    training_graphs,
    components=48, hidden_dim=64, layers=2, heads=4,
    steps=1500, batch_size=64, seed=11,
)

# No target topology is revealed here. The existing condition encoder
# supplies graph embeddings, requested node counts, and edge counts.
conditions = graph_generator.graph_encode(condition_graphs)

graphs, predecoder = graph_generator.decode_with_mixture_proposals(
    conditions, proposal, refinement_steps=0,  # direct proposals first
    generator=torch.Generator().manual_seed(123),
    return_generated_nodes=True,
)

# Experimental optional joint refinement:
refined = graph_generator.decode_with_mixture_proposals(
    conditions, proposal, refinement_steps=10,
    generator=torch.Generator().manual_seed(123),
    refinement_step_size=0.001, refinement_noise_scale=0.0,
)
```

Use PyTorch's normal `state_dict()` / `load_state_dict()` and `proposal.get_config()` to save and load the separate proposal weights with their constructor parameters. Retrain the proposal when the encoder/scaler schema changes. The fitted facade binds the proposal to a fingerprint of the coordinate scalers and dimensions, rejecting obvious mismatches; the caller must still preserve the encoder semantics. `generator` controls proposal/padding draws; the existing score field's Langevin noise uses PyTorch's ordinary RNG. CPU generators can also be used when the model lives on an accelerator. Direct proposal generation accepts variable node counts; inactive slots are padded with zeros in the proposal model and initialized with standard normal noise if passed to the score field.

For node-level work use `ConditionalMixtureProposal`, `fit_mixture_proposal`, and `ConditionalNodeFieldGenerator.fit_mixture_proposals` / `predict_with_mixture_proposals`. The low-level `ConditionalNodeFieldModule.generate(initial_embeddings=...)` accepts already scaled initial tensors. Zero steps returns those tensors unchanged and can still produce the existing structural head outputs. Optional refinement step size and noise scale override only this call, not the fitted field configuration. The presence head remains authoritative after score refinement; a requested number of proposed nodes does not guarantee the decoded count.

To complete a partially observed node set directly, call `proposal.complete(scaled_nodes, scaled_condition, visible_mask, presence_mask)`; visible entries are preserved exactly. Optional score refinement is a separate operation and does not lock those entries.

Current integration supports baseline stationary mode with vector graph conditioning, without CFG. Recurrent energy mode, tokenized conditioning and CFG require a dedicated follow-up. The graph facade is a one-pass experimental decode, not the normal outer feasibility-filtering/retry loop. Sequential Transformer sampling is more expensive than independent draws for large sets. No default generation method has changed.

## Experiment

See the [reproducible notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/03_conditional_mixture_proposals.ipynb) and [measured results](CONDITIONAL_MIXTURE_PROPOSALS_EXPERIMENT.md).
