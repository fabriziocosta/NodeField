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
