# Modular conditional feedback: matched experimental protocol

The node-set generator, typed graph decoder, and graph reconstruction search are distinct. The same candidate graph can be scored by different condition-feedback modules (or their weighted combination), without changing the generator architecture or regenerating its proposals.

There are two distinct notions that should not be conflated:

1. **A node-coordinate constraint during set generation.** A raw additive NSPPK descriptor supplies an exact global rooted-feature sum; the projected additive coordinates can be constrained to that sum. For an arbitrary semantic condition vector no such sum may exist; ordinary node coordinates then remain unconstrained. This is an optional model/representation assumption, not a requirement of conditional generation.
2. **A graph-level error during discrete reconstruction.** Given a candidate graph and a supplied condition, an exact descriptor loss can compare the actual graph NSPPK to the requested vector. A fitted critic instead estimates a condition-specific loss from candidate graph features and the supplied condition. A hybrid uses both. Neither scorer changes the node population or receives a hidden target graph during inference.

## Molecular experiment

Use the same saved learned molecular node-set proposals and a shared initial graph for each query. Keep immutable atom assignments, exact N/E, chemistry validity, matched candidate-evaluation budget, node-vector guidance and the pre-existing feasibility penalty constant. Change only the conditional score: exact raw NSPPK, learned critic, or hybrid. Evaluate actual independently re-embedded NSPPK cosine/relative L2 and chemistry validity/novelty. Record structural similarity to the source molecule (evaluation-only), learned feasibility checks, and latency. The source molecule is available for critic supervision only on training examples, and for evaluation of held-out reconstructions only after generation.

Any critic target, normalization and hybrid weight must be specified before inspecting held-out results or selected using training-only development examples. The exact descriptor distance need not be statistically independent of the critic: a useful learned conditional score may capture structural compatibility or preferences poorly represented by the raw feature distance, but it may also duplicate or distort it. Improvement means better actual held-out fidelity/feasibility or semantic reconstruction at matched budget, not just a better predicted critic score.

## Artificial experiment regression

The four semantic inputs remain cycle length, path length, number of arms and arm length. There is no direct raw NSPPK condition. The existing learned condition critic and optional exact checker for research controls should use the same graph-feedback protocol; the exact checker is not used in learned inference. Existing behavior, score scales, and search traces should be preserved where the adapters simply replace legacy callbacks.
