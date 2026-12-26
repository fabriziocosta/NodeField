# Molecular feasibility-aligned node representation

The hypothesis is that describing candidate molecular nodes using the same
family of structural decompositions as the support estimator can make
unsupported local structures easier to avoid. This does not impose hard
feasibility on the field: the node representation is compressed and the
discrete decoder must still realize the generated set.

## Controlled comparison

Both arms retain the full raw NSPPK conditioning vector, supplied node/bond
totals, inventory policy, independent learned feasibility estimator and direct
NSPPK re-embedding score. Both learn a nonlinear set-to-context map. The
NSPPK arm uses two 32-dimensional projections; the feasibility-aligned
AbstractGraph arm uses one 64-dimensional projection. These give equal
total node dimensions. The latter combines the actual six operators used
by the fitted feasibility estimator, with labeled features where appropriate:
radius-one neighborhoods, cycles, aromatic structure, unlabeled radius-two
structure, cycle compositions and labeled three-edge paths.

Training budgets and splits are the same as the initial
[embedding dimension study](embedding_dimension.md), with the additional
identical learned-context training budget. The exact-sum NSPPK arm from that
study is also reported, but it changes more than the node representation
and therefore is not the controlled comparison. No support filtering, repair
or externally supplied validity target is used during the raw evaluation.

See the [comparison notebook](../../notebooks/experiments/12_feasibility_representation.ipynb)
for results.

## Results with NSPPK as conditioning

On the same 64 held-out reference molecules, every arm decodes all 192 raw
proposals. The true-node control uses the observed node embeddings and sizes,
with estimated category inventories. No candidate is chosen based on its
feasibility.

| Feature representation / context | True-node NSPPK L2 ↓ | True-node RDKit valid | True-node support pass | Generated NSPPK L2 ↓ | Generated RDKit valid | Generated support pass | Mean generated violations ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NSPPK / nonlinear | .474 | 34.4% | 23.4% | .598 | 46.9% | 10.4% | 24.09 |
| AbstractGraph feasibility / nonlinear | .298 | 67.2% | 54.7% | .617 | 24.5% | 3.1% | 39.27 |
| NSPPK / exact sum (additional reference) | .473 | 35.9% | 23.4% | .598 | 30.7% | 8.3% | 29.31 |

The feasibility-aligned node representation is much more informative for
reconstructing real graphs: true-node edge average precision .937 versus
.850, and true-node NSPPK error reduced by 37%. But the stochastic field
does not yet learn this representation well enough. AbstractGraph-minus-
NSPPK (both nonlinear) paired query-bootstrap differences are:

- Actual NSPPK L2: +.0186 (95% interval +.0005 to +.0383).
- RDKit validity: −22.4 percentage points (−32.8 to −11.5).
- Support pass: −7.3 percentage points (−12.5 to −3.1).
- Violation count: +15.18 (+9.67 to +21.14).

The comparator matters: the nonlinear NSPPK control is actually more
RDKit-valid than the exact-sum baseline in this particular finite-budget
experiment. Comparing AbstractGraph nonlinear only against NSPPK sum
would confound the representation with the context model.

### Temperature and local violation diagnosis

Selecting from temperatures .25, .5 and 1 using validation support
chooses 1.0 for both models. A new stochastic test repeat at those selected
settings gives 43.8% RDKit-valid and 9.4% feasible for NSPPK; 27.1% valid
and 2.6% feasible for AbstractGraph. Reducing temperature alone does not
fix the mismatch.

In a separate matched 192-draw repeat (same references, seed 303), break the
mean structural violations down by decomposition:

| Decomposition | NSPPK / nonlinear | AbstractGraph / nonlinear |
|---|---:|---:|
| Radius-one valence | 6.92 | 12.89 |
| Labeled cycles | 5.24 | 4.92 |
| Aromatic structure | 0.00 | 0.00 |
| Unlabeled radius-two structure | 4.89 | 9.95 |
| Cycle composition | 1.03 | 1.70 |
| Labeled three-edge paths | 7.08 | 13.50 |

The same expert decomposition describes real molecular parts better, but
does not guarantee that independently generated parts describe a consistently
realizable whole. The largest remaining errors are local valence, path and
neighborhood structure, not simply the cycle decomposition.
