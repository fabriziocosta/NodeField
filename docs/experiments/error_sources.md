# Where does NodeField lose information?

The [diagnostic notebook](../../notebooks/experiments/01_error_sources.ipynb)
uses frozen checkpoints and paired held-out references, rather than training
a second, different generator for every intervention.

## Protocol

| Arm | Node embeddings | Inventory | Head |
|---|---|---|---|
| Reference | True | True | Actual graph |
| Oracle head | True | True | Exact node, degree and edge probabilities |
| True nodes | True | True | Fitted head |
| Field, true inventory | Generated | True | Fitted head |
| Field, planned inventory | Generated | Normal planner | Fitted head |

The oracle head is a deterministic sanity check: with perfect information the
generic decoder should recover the actual graph. True inventory includes the
node/edge totals and only those category histograms that the trained model
normally receives. The same condition, fitted head and decoder are used for
every matched field draw; both arms use the same configured dropout and
latent noise. An oracle-inventory intervention is diagnostic, never an inference
method. We do not select best-of-many examples or skip failed decodes.

For true-node and both field arms, compare the exact same initial graph before
and after bounded feasibility repair. Failed repair retains the raw graph only
in the diagnostic analysis, not in the production sampler. All independent
scores (molecular NSPPK error and RDKit validity; artificial grammar error)
are measured on the actual graph. The learned feasibility estimator is
reported separately from chemical/grammar validity.

Permutation-invariant embedding RMSE uses minimum-cost bipartite matching.
At equal node counts, head edge average precision evaluates the probability of
each reference edge after alignment; aligned edge F1 measures the final
discrete graph. Alignment statistics are conditional on equal sizes, but exact
isomorphism, feasibility, and independent graph errors include all requests.
Exact typed isomorphism is stringent and is not the sole success criterion:
one condition can have many valid graph realizations.

The gap between the oracle-head and true-node arms reflects the joint cost of
the compressed representation, learned head, and its discrete realization;
it does not identify irreducible representation loss on its own. The gap
between true-node and oracle-inventory field arms estimates the effect of
replacing observed node embeddings with generated ones. The gap between
oracle-inventory and planned-inventory field arms estimates the contribution
of inventory prediction. Nonlinear interactions mean these are controlled
interventions, not generally additive errors.
