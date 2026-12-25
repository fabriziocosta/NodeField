# Exact artificial graph-class error

## What we are trying to achieve

Learn controlled, compositional graph generation from the original artificial
cycle–path–star family. Each generated graph should be both a valid connected
graph and a member of the *requested* parameter class. A low embedding error
alone is not enough. The independent checker gives us a ground truth for
conditional generation and, in a separate experiment, a structural objective
for graph-space steering.

## Condition and graph membership

The condition order is

```text
(cycle_length, path_length, num_rays, ray_length, num_cycles, n_iterations)
```

The first four coordinates are enough for the original experiment with one
cycle and one iteration. Path length counts newly added path nodes; it does
not include the branching hub. Ray length counts newly added nodes per ray,
after the hub. Fixed count and connectivity, correct node/edge alphabets,
cycle fusion structure, paths, hub/ray lengths, and links are all required.

The exact checker uses the label alphabets to identify motifs (e.g. cycle
labels 0–2, path labels 3–5, star labels 6–8; edge types 0, 1, 2). It does not
read graph metadata, constructor role annotations, or vertex IDs. Within each
motif all permitted labels are accepted. For a fixed condition, it enumerates
the possible component-colored skeletons of the grammar, including fusion
choices and recursive attachments, and verifies exact colored graph
isomorphism. The current default single-unit grammar has one colored shape
per parameter class. Fused/recursive fixed classes may have many. A template
enumeration cap raises an explicit error rather than returning an approximate
membership decision. This is intended for modest artificial graphs, not an
arbitrary large grammar parsing engine.

When using a NodeField GraphConditioningBatch, call `ArtificialCondition.from_graph_conditioning(batch, index)` to read the explicit graph parameter row and independently verify the separately supplied node/edge counts. The internally concatenated model vector must not be mistaken for six structural parameters.

A condition specifies **one fixed tuple for every unit**. An unrestricted
configuration that samples independently different parameter ranges for each
recursive unit is not a fixed parameter class; validating such a range grammar
would require a separate parser or explicit enumeration of its possible
unit-specific tuples. Shared alphabets without motif distinctions are also
outside this checker.

## API

```python
from nodefield.domains.artificial import (
    ArtificialCondition, ArtificialGrammar, generate_cycle_path_star_graph,
)

condition = ArtificialCondition.from_vector([5, 2, 3, 1])
checker = ArtificialGrammar(condition, node_alphabet_size=3, edge_alphabet_size=1)
graph = generate_cycle_path_star_graph(
    cycle_length=5, path_length=2, num_rays=3, ray_length=1,
    node_alphabet_size=3, edge_alphabet_size=1,
)
report = checker.error(graph)
assert report.valid and report.total == 0
print(report.vector)
```

The error is an integer discrepancy with eight components: graph-level
constraints, node labels, typed edges, cycle, path, star, interconnections,
and an exact-topology mismatch flag. Local motif degree profiles, component
sizes/cycle ranks, interface degree profiles, and typed cross-motif edges
provide graded discrepancies. If these invariants all agree, exact colored
isomorphism still decides the zero set. A zero score is an exact certificate
of membership, not an estimate from a learned feasibility model.

An independent structural predicate agreed with the checker on all 780 colored graphs in the six-vertex, six-edge exhaustive graph-atlas audit (13 connected graph shapes × 60 motif assignments). Additional tests exercise relabeled constructors, wrong same-size condition classes, malformed interfaces, typed edge labels, fused cycles, and recursive attachments.

The total is a useful optimization objective, not an exact graph edit
distance. One modification may affect several invariants. Values should be
compared within the same condition and checker settings.

## Conditional-generation experiment

See the dedicated [notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/07_artificial_grammar_generation.ipynb)
and the [measured experiment](ARTIFICIAL_GRAMMAR_EXPERIMENT.md). We deliberately
keep free learned generation distinct from hard motif count projection and
explicit grammar-aware postprocessing; using the grammar to steer the
decoder does not prove the model itself learned the grammar.
