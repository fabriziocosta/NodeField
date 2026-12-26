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

## Change the conditioning to the AbstractGraph node sum

A further controlled arm eliminates the representation/conditioning mismatch.
The raw condition is the sum of the *same* feasibility-decomposition node
features, using a 2,048-column hash width. The field uses one node-fitted
32-dimensional projection and one graph-sum-fitted 32-dimensional projection,
as in the NSPPK exact-sum arm. The adapter verifies the raw sum and count
coordinates and explicitly supplies the exact total-count callback. Both the
conditioning and additive node coordinates share the same graph projection.
All other data, update counts and raw evaluation budgets match the preceding
arms. The new generic API is `NodeSumCondition(transformer)` and
`context_mode="sum"`; it works with arbitrary compatible node transformers.

| Intervention | Native AbstractGraph L2 ↓ | RDKit valid | Support pass | Violations ↓ | Head edge AP ↑ |
|---|---:|---:|---:|---:|---:|
| True node embeddings | .323 | 62.5% | 54.7% | 11.38 | .924 |
| Generated embeddings | .842 | 18.2% | 3.1% | 40.70 | .423 |

All 192 samples decoded. The two fitted projections retain 84.5% of
held-out node feature energy and 92.2% of graph feature energy.
Native error uses the AbstractGraph descriptor and must not be compared
numerically with native NSPPK error. In a separate cross-descriptor audit
(192 new raw draws and 64 true-node decodes), evaluate both against the
original NSPPK condition:

| Intervention | Native AbstractGraph L2 ↓ | Independent NSPPK L2 ↓ | RDKit valid | Support pass |
|---|---:|---:|---:|---:|
| True node embeddings | .323 | .278 | 62.5% | 54.7% |
| Generated embeddings | .845 | .610 | 18.2% | 2.6% |

The sum of generated embedding coordinates is constrained exactly in the
projected additive space; it is not a guarantee that there exists a discrete
graph realizing those coordinates. The true-node result confirms the
structural information is useful, but neither the shared decomposition
nor the exact additive context is sufficient to learn its feasible joint
distribution at this budget. The next investigation should target generated
node-set realizability and the role of learning from node-local feasibility,
rather than simply replacing NSPPK or maximizing SVD retention. Do **not**
switch the molecular default to this representation based on these results.
