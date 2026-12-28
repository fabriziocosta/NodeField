# Component-based graph augmentation

28 December 2026. Compare small real training corpora with structurally
supported synthetic graph–condition observations.

The idea is analogous to data augmentation, but a graph substitution need
not preserve the condition: measure the new graph, rather than transferring
the original graph's label. The implementation uses the existing
AbstractGraph conditional component assembler (`ConditionalAutoregressiveGenerator`),
with its documented cycle/tree decomposition and intersection edges. The
assembler selects components of compatible interpretation-node type and
degree and matches their boundary anchors. This is a different mechanism
from arbitrary local edge perturbation, or a NodeField generator learning
from its own output.

The new public `augment_graphs` operation takes a real-only fitted support
estimator and observed graph-to-condition provider. It is disabled by
default (`augmentation_factor=0`); factor 10 requests ten *additional*
accepted graphs per original. The actual number depends on the constrained
generation space and finite attempt cap.

## Protocol

128 real ZINC molecules from the original scaffold-disjoint training
partition, size 15–30. The source model contributes only the configuration
of the graph adapter and decomposition; fit **new** representation, planner
and feasibility estimator on these 128 real molecules. Minimum structural
support is 3. The assembler sees only the real training set. Reject
disconnected/out-of-size graphs, exact typed duplicates, unsupported
fragments and graphs outside the original deterministic training partition.
For this molecular study RDKit is used for the scaffold split measurement
(and independent validity reporting), not during component repair or
generation. Do not admit a molecule whose split membership cannot be
measured; this avoids leakage without giving the assembler access to
validation/test molecules.

For each accepted graph, recompute NSPPK directly, then train in the common
real-fitted embedding space. The learned reverse map does not supply labels.
Compare two models from the same initial checkpoint, identical examples per
epoch and fixed optimizer updates: original repeated examples versus
original plus distinct supported synthetic examples. The control repeats
the original dataset to fill precisely the same number of slots. Both use
the same ordering permutation, fixed real-fitted planner and representation,
400 decoder updates, 800 anchor updates, 600 anchored-flow updates and 200
decoder-adaptation updates. The comparison isolates field/decoder training
from changing the representation or planner. The feasibility estimator is
never refitted on synthetic examples.

Evaluate 64 held-out and 64 validation molecules, four raw draws each, no
repair or feasibility gate at test. Pair differences by query; the
intervals bootstrap 64 queries for one seed, not independent training
replications.

## First bounded-budget pilot

Requested 1,280 additional examples (10×), reserved attempt cap 4,096
(the assembler may finish before its reserved cap on each batch).
512 assembled candidates, rejected 135 by structure/size, 2 exact
duplicates, 226 by learned support, 52 by training-partition membership
(35 held-out, 17 validation, zero unmeasurable). Accepted 97 unique examples:
0.758 additional graphs per original. Equal training size 225, with
128 original observations retained in both arms.

| Held-out metric | Repeated real | Real + 97 synthetic | Paired delta (95% interval) |
|---|---:|---:|---:|
| Mean relative L2 | .55477 | .53827 | −.01649 [−.02729,−.00571] |
| Best-of-four relative L2 | .50371 | .49440 | −.00931 [−.01608,−.00258] |
| Mean fragment violations | 127.84 | 104.94 | −22.90 [−30.98,−14.75] |
| RDKit valid raw draws | 3.13% | 10.55% | +7.42 pp [+3.52,+11.72] |
| Learned support raw draws | 0% | 0% | 0 pp |

On validation, the mean violations fall 127.50→115.01, delta −12.50
[−22.02,−2.55]. Other validation differences are smaller and their intervals
include zero. Training 168.3 vs 226.5 seconds on the concurrent workstation.
This is evidence that the extra structural diversity helps the small-data
model, but the real-only 128-example support distribution still poses a
major barrier to fully feasible raw generation. One seed, a single
scaffold split, and incomplete attainment of the requested factor do not
establish a general default.

The larger attempt-budget experiment retains the same real-only support
level and experimental controls rather than relaxing the support threshold
to improve yield.

## Reproduce

```bash
PYTHONPATH=src:notebooks/src:../abstractgraph-ecosystem/repos/abstractgraph-generative/src \
  python -m nodefield_notebooks.graph_augmentation_study \
  --output .artifacts/experiments/graph_augmentation/20261228/real128_support3 \
  --source .artifacts/runs/molecular/20261227T175812-174ea2 \
  --real-count 128 --augmentation-factor 10 --max-attempts 4096 --min-support 3
```

Raw graph samples, observed condition arrays, protocols, initial checkpoints
and per-draw measurements are retained locally; only report and aggregates
belong in Git.
