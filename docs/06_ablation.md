# Component ablation

The core is a jointly generated unordered node set and a graph head/connected
decoder. Everything that adds supervision, interpretation, structural
knowledge or search should be measured against that core. A switch can disable
a component without changing its input representation or the independent
evaluation metric. Some switches have prerequisites: feasibility repair
requires a fitted estimator and a Boolean gate; a typed inventory can be
enforced only when its counts were planned.

## Controls

| Component | Training / runtime control | Off or comparison |
|---|---|---|
| Node representation and domain prior | GraphAdapter node transformer / decomposition | NSPPK vs AbstractGraph with matched latent width; toggle decomposition blocks |
| Inventory | GraphAdapter supplied counts; node/edge inventory policies | learned totals vs supplied; off / learn / enforce |
| Joint field | FIELD_MODEL | regression vs pure flow vs anchored flow |
| Graph loss on field | GRAPH_WEIGHT | 0 (head still learns to decode) |
| Distance supervision | PAIR_DISTANCE_WEIGHT | 0 |
| Hard context projection in training | PROJECT_CONTEXT | False (same representation and conditioned input) |
| Learned reverse training loss | REVERSE_WEIGHT | 0 |
| Latent context correction | CORRECT_CONTEXT | False |
| Learned graph observer / graph feedback | TRAIN_GRAPH_OBSERVER, FEEDBACK_MODE | direct / learned / graph / hybrid where applicable |
| Support fitting | FIT_FEASIBILITY | False if no other enabled component needs it |
| Experimental feasibility learning | LEARN_FEASIBILITY | False |
| Graded perturbations | DEGRADED_TO_PRISTINE | 0 (keep the same quality vocabulary and pristine set) |
| Head adaptation | ADAPT_HEAD_ON_SAMPLES | False; or HEAD_ADAPT_FRACTION=0 for matched real-only updates |
| Head refresh | HEAD_REFRESH_INTERVAL | None (fixed snapshot) |
| Verified preferences | LEARN_DECODER_PREFERENCES | False, independently of adaptation |
| Preference feasibility guard / guided direction / trust | PREFERENCE_FEASIBILITY_GUARD, PREFERENCE_CONTEXT_DIRECTIONS, PREFERENCE_TRUST_WEIGHT | False / False / 0 |
| Connected solver | DECODER_STRATEGY or runtime override | greedy spanning tree plus likely edges vs MILP |
| Degree penalty / typed edge odds / certified screen | decoder degree_weight / typed_odds / edge_screening | 0 / False / False (MILP only) |
| Hard typed inventories at inference | ENFORCE_NODE_INVENTORY_OVERRIDE, ENFORCE_EDGE_INVENTORY_OVERRIDE | False |
| Actual graph ranking | RANK_CANDIDATES | False (first accepted draw) |
| Boolean feasibility gate | USE_FEASIBILITY | False |
| Repair | FEASIBILITY_REPAIR_BUDGET, REPAIR_GUIDANCE | 0; gate / count / local at matched budgets |
| Post-selection condition refinement | REFINE_CONDITIONING, CONDITIONING_REFINEMENT_BUDGET | False / 0; independent of feasibility gate |
| Edge edit families | REPAIR_MOVES, REFINEMENT_MOVES | any subset of relocate, swap, swap_labels, relabel |
| Exact typed deduplication | DEDUPLICATE | False |
| Scalar oracle optimization | STRATEGY, USE_SURROGATE, ADAPTIVE_SCREENING, EDGE_MOVES, VARIABLE_NODES, VARIABLE_EDGES | local/global/adaptive, screening/edits separately |

The generation notebooks expose runtime overrides without retraining;
the training notebooks expose training-time settings. The core API uses
the typed settings dataclasses, adapter, and separately callable stages.
For example, `fit_decoder(..., steps=0, preference_settings=...)` runs
preference learning without sampled-head adaptation.

With the feasibility gate disabled, conditioning refinement is a deliberately
ungated condition-only search; it still preserves connectedness, graph
size and enforced inventories. It must not be reported as learned-feasible
unless an independent support measurement passes.

## Protocol: training ablation

1. Fix a training/validation/test partition per domain. Use scaffold-disjoint
   molecular data and a completely condition-disjoint artificial split.
   Fit only on training items; preserve the same pristine corpus even when
   adding degradations. Use a common support estimator fitted on pristine
   training graphs for independent evaluation in every arm.
2. Reuse fitted node coordinates, planner and initial weights for arms that do
   not change representation or training examples. Refit the head from the
   same starting weights when disabling distance prediction. Keep the same
   training budget, initialization and held-out queries. Compare the anchored
   flow to continued regression at the same number of field updates.
3. Train the full recipe and remove one component at a time: graph loss,
   distance prediction, training context feedback, feasibility learning,
   anchored flow, decoder adaptation, verified preferences, and artificial
   degradations. Explicitly distinguish removing a stage (fewer updates)
   from an equal-update real-only continuation control. Report every arm's
   exact update counts and training seconds. Fixed training updates are
   different from fixed wall time; both matter.
4. Evaluate raw draws before rejection/repair and report per-query best-of-N
   as well as mean. Compare within seed, then repeat with more seeds. Never
   select a winning configuration from the test set.

## Protocol: frozen-model inference ablation

Use the same target condition and proposal seed in each arm. Keep the
raw-proposal cap, repair cap and refinement cap explicit. Baseline is
all enabled; compare removing one component. Separately cross feasibility
on/off with condition-only refinement on/off; repair is meaningful only
with the gate enabled. Compare gate/count/local guidance at equal scored
edit budgets. Evaluate the greedy decoder, degree penalty, latent correction,
typed odds, ranking, inventories, edit-family subsets and deduplication
on the same checkpoint. Compare fixed model quality and cost independently
from retraining.

## Measurements

Report every query, including failures, and the number of actual distinct
returned graphs. Primary metrics are independent measured condition
discrepancy (NSPPK relative L2 for molecules; grammar error for artificial),
exact typed isomorphism or exact grammar, structural support rate and
violations, independent RDKit validity, unique structures, edge/node counts,
and elapsed time. Report raw and returned-sample results separately:
rejection can improve the apparent quality simply by returning fewer graphs.
Plot best-of-N quality, success/coverage, and feasibility versus scored edits
and wall time. Paired differences and query-level bootstrap intervals are
more informative than comparing aggregate averages of unmatched draws.
A short fixed-budget ablation is exploratory; replicate promising effects
across seeds and large corpora before making a new default.
