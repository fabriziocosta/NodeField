# Conditional mixture proposal results

These are the actual aggregate metrics for each independent data/training seed,
not generated samples, trained checkpoints, or manually transcribed example
outputs. See [the report](../CONDITIONAL_MIXTURE_PROPOSALS_EXPERIMENT.md) and
[the executable notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/03_conditional_mixture_proposals.ipynb)
for definitions and commands.

- `fixed_size.csv`: original two training sizes, five paired seeds, 10 methods.
- `geometry_check.csv`: three fresh small-data paired seeds, with conditional
  held-out NLL and geometry diagnostics.
- `variable_size.csv`: variable-size and count extrapolation experiment.
- `graph_bridge.csv`: actual NodeField graph generation and adjacency control.
- `embedding_oracle.csv`: small exhaustive graph-feature matching diagnostic.
- `gentle_refinement.csv`: exploratory one-seed refinement sensitivity.
- `true_distribution_reference.json`: independently sampled true 2D distribution.

Fractions are in [0,1]. `family_fractions` encodes a JSON array of two rows
(conditions) and three columns (family 0, family 1, invalid). Blank values denote
metrics not applicable to an arm. The original fixed-size run did not use the
corrected marginal held-out NLL evaluation; the NLL comparison is reported only
in `geometry_check.csv`.
