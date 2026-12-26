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

## Results: 26 December 2026

The executed notebook uses 64 molecular references from checkpoint
`20261226T144819-c8442e` (scaffold-disjoint) and 64 artificial references
from checkpoint `20261226T135213-54cd70` (two independent instances per
condition, 32 conditions shared with training). One stochastic draw per
reference, seed 291, repair budget 48. These are paired diagnostic outcomes
for two particular fitted models, not a claim of generalization to unseen
artificial parameter classes.

### Molecular graphs

| Arm (raw) | Edge AP | Aligned edge F1 | Exact typed | NSPPK cosine ↑ | Relative L2 ↓ | RDKit valid | Learned feasible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle head | 1.000 | 1.000 | 64/64 | 1.000 | 0.000 | 64/64 | 64/64 |
| True embeddings, true inventory | 0.955 | 0.926 | 22/64 | 0.928 | 0.305 | 45/64 | 34/64 |
| True embeddings, **training inventory** | 0.955 | 0.926 | 21/64 | 0.923 | 0.320 | 43/64 | 34/64 |
| Field, true inventory | 0.537 | 0.485 | 0/64 | 0.832 | 0.601 | 14/64 | 7/64 |
| Field, training / planned inventory | 0.534 | 0.489 | 0/64 | 0.832 | 0.601 | 16/64 | 8/64 |

Both field arms obtained the correct node and edge totals for all 64 references.
The ordinary node-category inventory differed from truth by only 0.344
counts in L1 on average. Replacing generated embeddings with actual
embeddings while holding the training-time inventory fixed nearly halved
the relative descriptor error (0.601 → 0.320) and raised edge F1 by 0.437.
The head/representation is also imperfect: even its real-embedding input
only reconstructs 21/64 exact typed graphs. The perfect oracle-head result
rules out discrete construction as the principal source of error on this size
range. The exact latent sum constraint was satisfied to displayed precision
even when the decoded graph had substantial NSPPK error. Sum consistency is
not equivalent to correct local structural embeddings.

Repair improved ordinary learned feasibility from 8/64 to 28/64 and RDKit
validity from 16/64 to 30/64; relative descriptor error changed only
0.601 → 0.598. It primarily repairs support, not the large structural
generation error. The diagnostic does not resample rejected structures.
Production generation can return more valid samples by drawing additional
candidates, which must not be confused with per-proposal accuracy.

### Artificial graphs

| Arm (raw) | Edge AP | Aligned edge F1 | Exact topology | Grammar error ↓ | Learned feasible |
|---|---:|---:|---:|---:|---:|
| Oracle head | 1.000 | 1.000 | 64/64 | 0.000 | 64/64 |
| True embeddings, true or training inventory | 0.885 | 0.773 | 62/64 | 0.641 | 62/64 |
| Field, true inventory | 0.476 | 0.439 | 0/64 | 49.953 | 1/64 |
| Field, training / planned inventory | 0.830 | 0.683 | 25/64 | 13.875 | 26/64 |

The matched training-inventory experiment confirms the field is the major
source of error: using true embeddings reduces grammar error 13.875 → 0.641
(95.4%). The exact topology rate rises from 25/64 to 62/64. Exact typed
identity is zero even with true embeddings because the representation
intentionally discards labels, and the condition does not specify arbitrary
within-motif colors. The independent grammar does explicitly check coarse
motif categories; it accepts any label within the required category. Grammar
and topology, rather than recovery of exact random colors, are the
appropriate scores for this configuration.

Surprisingly, providing the **actual** node-label inventory hurts the artificial
field. Its normal label-count inputs are estimated, smoothing unpredictable
labels; their average L1 discrepancy from actual counts is 8.312. Training
sees estimated histograms, so substituting noisy actual histograms changes
its input distribution. The decoder does not enforce node-label histograms
here, and exact edge histograms and sizes agree in all cases. This is not
evidence that inaccurate counts intrinsically help graph construction.
Instead, avoid conditioning on irrelevant or unidentifiable label counts
and make training and generation inputs consistent. The predicted latent
context error is just 0.004 relative while grammar error is 13.875.
Again, context agreement alone is insufficient.

No successful artificial repairs were found at 48 scored edits per starting
candidate. This limited-budget result does not contradict improvements at
larger budgets and should not be generalized to all repair settings.

## Practical next steps

1. Keep the generic MILP decoder. Focus on improving the **joint node field**:
   train with stronger, independently measured decoded-structure fidelity,
   including pair/edge supervision, rather than optimizing only aggregate
   context error. Use matched held-out checks and identical inventories.
2. For molecular experiments, separately quantify losses from the compressed
   node representation versus the learned typed head. True embeddings are
   not sufficient for perfect discrete reconstruction, so a decoder-head
   learning curve remains useful after improving the field.
3. For unlabeled artificial generation, test a neutral node-category inventory
   (or no label conditioning), preserving the estimated edge and node totals.
   Do not feed random ground-truth label frequencies to a model trained on
   smoothed estimates.
4. Repeat on condition-disjoint artificial graphs and several held-out splits,
   and at larger training-set sizes before generalizing the numerical results.
