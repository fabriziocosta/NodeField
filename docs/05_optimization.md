# Oracle-driven graph optimization

NodeField is a conditional graph generator. Given a context vector, it
predicts a set of node embeddings and reconstructs a graph from them.
Optimization solves a different problem: given an external function that
scores a graph, find graphs that obtain progressively better scores.

The optimizer combines the fitted generator with direct graph-space search
and a learned approximation to the oracle. It is designed for situations
where evaluating the actual oracle is expensive, and its optimum is unknown.

## 1. Inputs and objective

Start with a fitted NodeField model, some seed graphs and a scalar oracle:

```python
result = model.optimize(
    seeds=graphs,
    oracle=score_graph,
    budget=384,
    maximize=True,
)
```

The oracle receives a real graph and returns one finite scalar. The optimizer
does not need to know the meaning of that scalar. Examples are molecular QED,
a structural error function for artificial graphs, or the NSPPK cosine
distance to a hidden molecular target.

The fitted node generator, reconstruction model, graph representations and
reverse-context estimator remain fixed throughout optimization. The only
model fitted online is a small surrogate of the external oracle. The seeds
are actual graphs, not points in a hypothetical latent space.

For consistency, the internal search minimizes a cost: the oracle score
itself for minimization, and its negative for maximization. The returned
scores always retain their original signs and units.

### Needle-in-the-haystack example

The maintained [optimization notebook](../notebooks/05_needle_in_haystack.ipynb)
loads a fitted molecular model, chooses a held-out molecule and ranks its
test-set neighbors using a simulated scalar distance oracle. It withholds
the closest `M` of `K` neighbors; the optimizer receives only the remaining
graphs and their previously measured scores. `NEEDLE_BUDGET` caps new oracle
evaluations, excluding those supplied scores and the initial pool ranking.
A strict win has smaller distance than the nearest withheld neighbor.
Exact labeled isomorphism is reported separately. Neither the hidden target
nor the withheld scores are supplied to the optimizer.

## 2. Two complementary search mechanisms

### Local exploration in graph space

The optimizer maintains an archive of all evaluated graphs and their scores.
It selects up to three promising parent graphs at a time, rewarding good
observed scores while discouraging excessive expansion of a single graph or
a single node-label/edge-count inventory. For minimization, the parent
priority is

```
priority = cost
         + scale * exploration_weight * log(1 + previous_attempts / 12)
         + scale * inventory_diversity * selected_with_same_inventory
```

Here scale is the standard deviation of the initial costs, floored at a
small positive value. The two default weights are 1 and 0.5.

Each parent has a persistent neighborhood iterator. Rather than restarting
random search around the parent each time, it continues enumerating
previously untried alternatives. The generic typed graph mutations include:

- Relocating or adding/removing an edge.
- Swapping endpoints of two edges and changing or swapping edge labels.
- Relabeling a node.
- Inserting or removing a leaf.
- Subdividing an edge by inserting a node, or contracting a degree-two node.

Variable node and edge counts allow the search to discover structures and
inventories that were absent from the seeds. The local iterator interleaves
node and edge edits (35% node moves by default, subject to their availability).
Parents are expanded in round-robin order; exhausted neighborhoods are not
revisited. Newly evaluated graphs can become parents themselves.

The search space enforces size bounds, connectedness, simple-graph structure
and permitted labels. In the molecular domain, chemical validity is checked
as well. No artificial motif-specific search moves are required.

### Global exploration in conditioning space

A local search may get stuck in a region of graph space. The fitted NodeField
generator provides an alternative way to propose graphs, potentially with
more substantial structural changes.

1. Obtain conditioning vectors from the graphs already evaluated. For
   molecules these are raw NSPPK descriptors; for artificial graphs they
   are predictions of the fitted reverse-context model from actual node
   embeddings, not the hidden structural parameters.
2. Select a vector from the eight best archive members. Interpolate or
   moderately extrapolate toward another evaluated member, drawn primarily
   from the elite group with some wider exploration. The mixing coefficient
   ranges from -0.15 to 1.15; the first proposal uses the anchor unchanged.
3. Perturb and repair the request according to the domain's valid condition
   space. For example, molecular count coordinates must describe an
   admissible size and edge count, and artificial controls are rounded and
   bounded.
4. Generate and decode a graph with the already-trained NodeField.
5. Pass the actual graph through the same validation, deduplication and
   oracle-evaluation mechanism as local edits.

A requested conditioning vector is never evaluated as if it were a graph.
The oracle sees the decoded graph, which may not reproduce the requested
vector exactly.

### Adaptive allocation

Local search is the default workhorse. Conditional generation is more
expensive, so global exploration is used selectively.

- **Scheduled exploration:** the default interval is eight batches; on a
  scheduled global batch, about one sixth of the evaluation slots are reserved
  for available global proposals (rounded up).
- **Stagnation:** after four rounds without meaningful improvement, global
  probes can occur after half the current interval and receive at least half
  of that batch's slots.
- **Unproductive probes:** each successive global excursion without a new
  best score lengthens the interval, up to four times its original value.
  A global improvement resets the interval.
- **Local exhaustion:** if local edits cannot supply enough candidates and
  raw proposal budget remains, the adaptive policy can fall back to global
  generation even on an unscheduled round.

These are adaptive heuristics, not an assumption that one search mechanism
is always better. The `strategy` setting can also select local-only or
global-only search.

## 3. Learning which candidates to evaluate

There are two graph representations with distinct purposes:

| Representation | Purpose |
|---|---|
| Conditioning vector | A request to the fitted generator for global exploration. |
| Actual-graph features | Inputs to the learned surrogate that ranks decoded/mutated graphs before external evaluation. |

For molecules the generic features combine raw NSPPK with graph-incidence
statistics: sizes, degrees, labels and typed edge counts. For artificial
graphs they combine pooled node embeddings and structural statistics. The
generic surrogate uses normalized features and a scaled magnitude coordinate,
so absolute graph counts are not simply discarded.

The surrogate is regularized kernel ridge regression, combining a linear
kernel with a degree-two polynomial kernel (default nonlinear weight 0.2,
ridge parameter 0.005). It learns the scalar oracle's cost from measured
graph-cost pairs in the archive. It is refitted when screening is needed,
using at most 192 observations: the best third of that allowance, plus an
evenly spaced sample of the remaining evaluation history.

### Special case: a cosine-distance oracle

When we know the oracle reports cosine distance in the space of the actual
graph descriptors, a more structured surrogate is available. Let `x`
be a unit-normalized candidate descriptor and `t` the unknown
unit-normalized target descriptor. The observed cosine distance is

```
d(x, t) = 1 - dot(x, t)
```

Thus every oracle response provides a linear observation of the hidden
direction: `dot(x, t) = 1 - d(x, t)`. The surrogate estimates a coefficient
vector by regularized linear regression on those scalar observations, using
the normalized seed centroid as its prior. This is more direct than
generic kernel regression, since the functional form is known. The actual
target descriptor is never supplied to the optimizer.

The specialization also supports cosine similarity. Use it only when the
oracle's descriptor coordinates and the surrogate features are the same:

```python
from nodefield import OptimizationSettings

settings = OptimizationSettings(
    strategy="local",
    surrogate="cosine_distance",
    adaptive_screening=False,
)
```

For an arbitrary property, such as QED, the generic surrogate is appropriate
instead.

### Screening and exploration

The optimizer maintains a reserve of feasible, unique candidates that have
not yet received an oracle score. The default screening factor of three
means it tries to maintain three candidates per available oracle slot.
Descriptors are computed on the actual graphs, and the surrogate ranks
the reserve by predicted cost.

The optimizer then selects the planned global quota, where available, before
choosing among the remaining graphs. It queries the highest-ranked fraction
and keeps an exploratory fraction of 25% (rounded down) of the remaining slots
for random selection from other candidates. This avoids treating the surrogate
as an infallible oracle. Unselected candidates remain in the reserve and are
reranked in a later round rather than thrown away.

Screening can be switched off with `screen_factor=1`. In local-only mode
this also avoids computing graph descriptors entirely.

### When the surrogate is unreliable

After obtaining oracle scores, the optimizer compares the predicted ranks
made before the query with the ranks of the actual costs. When at least four
predictions are available, it computes their Spearman rank correlation.
The reliability estimate is an exponentially weighted average with weights
0.65 (previous estimate) and 0.35 (new result).

If two poor ranking results (correlation below 0.1) have accumulated and
the reliability estimate is below 0.15, the screening factor is reduced to
one for the next three rounds. Screening is also temporarily unnecessary
when all observed scores are identical. It resumes later to test whether
the additional observations have made the surrogate more useful.

## 4. Validation, budgets and the search loop

Every proposal source uses one shared candidate pool. Invalid graphs, exact
duplicates and graphs rejected by the optional learned Boolean feasibility
gate do not reach the oracle. Molecules are deduplicated using canonical
non-isomeric SMILES; artificial graphs use hash buckets followed by exact
labeled isomorphism. Feasibility is a Boolean filter, not a score or
a numerical threshold.

The seed graphs count toward the oracle budget unless their scores are
already available and passed in `seed_scores`. Real seeds can explicitly
bypass the learned gate via `filter_seeds=False`; generated candidates must
still pass it. Previously considered duplicate identities are not queried
again.

For example, with `NEEDLE_BUDGET=384`, 15 already-scored visible seeds and
`batch_size=12`:

| Quantity | Meaning |
|---|---|
| 384 | Hard maximum number of new oracle-scored molecules. |
| 12 | Maximum evaluations per batch; 32 full batches if every batch fills. |
| 36 | Usual target reserve size before selecting 12 graphs at screening factor 3. |
| 120 | Default maximum raw proposals attempted in a full batch. |
| 3,840 | Independent hard total raw-proposal cap, including invalid, infeasible and duplicate attempts. |

The reserve is reused across batches. There may be fewer than 12 new scores
in a batch if the proposal cap or feasibility constraints prevent filling it;
it is therefore the number of actual evaluations, not the round count, that
consumes the oracle budget.

The complete algorithm is:

```text
archive = validated, deduplicated and scored seeds
reserve = empty

while query, attempt and optional stopping limits permit:
    determine local/global allocation and screening factor
    generate missing candidates from persistent graph neighborhoods
        and, when scheduled, conditional NodeField generation
    validate and deduplicate all proposals
    add feasible candidates and their actual graph features to reserve
    if screening is active:
        fit surrogate on bounded subset of archive
        rank reserve by predicted cost
    select oracle batch using global quota, exploitation and exploration
    evaluate selected actual graphs with oracle
    move selected graphs from reserve to archive with measured scores
    assess surrogate reliability and global-search success
    update incumbent best and stopping criteria

return best measured graph, observations, history and cost statistics
```

The optimizer stops when the query/attempt cap is reached, neighborhoods and
reserve are exhausted, or an optional observed target, patience or soft
wall-time limit is met. The best evaluated graph is retained, including
a seed if no improvement is found. Estimated scores never enter the archive
as true observations. The generator's learned weights are not updated.

## 5. Why this combination?

Local graph edits make fine-grained changes to actual structures without
depending on the accuracy of a vector-to-graph reconstruction. Variable
inventories let them reach graphs impossible to obtain with bond rewiring
alone. The surrogate can reduce the number of external evaluations wasted
on unpromising edits. Conditional generation offers a complementary way
to explore beyond the current local region.

The appropriate allocation depends on the objective. In the measured
needle benchmark, the explicit cosine surrogate with local search beat the
closest hidden neighbor on 28 of 30 targets within 384 new oracle calls.
The generic adaptive optimizer improved results on both molecular-property
and artificial-topology objectives, but pure conditional generation was
often less economical than local edits. This motivated the conservative
adaptive defaults rather than mandating global generation on every round.

See the [API reference](03_api.md#optimize-an-external-graph-oracle) for all
parameters, [needle-in-the-haystack notebook](../notebooks/05_needle_in_haystack.ipynb) for
executed examples, and the [experimental results](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/experiments/shared/oracle_optimization/README.md)
for measured trade-offs.
