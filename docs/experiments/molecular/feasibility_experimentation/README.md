# Feasibility-guided learning from molecular experiments

[Notebook 12](../../../../notebooks/archive/12_feasibility_experimentation.ipynb) ·
[Experimental-learning API](../../../03_api.md#learn-from-experimentation) ·
[Conceptual framework](../../../04_experimental_learning.md#9-learning-from-feasibility-guided-experiments)

The report covers 18 search arms (290,122 cumulative scored graph
evaluations), 35 validation-learning or inference arms, nine held-out
interpolation-learning comparisons and four ordinary-reference comparisons.
Counts are evaluations, not unique identities across different experiments.

The objective is to use the existing fitted structural-support estimator as
a source of experimental evidence, rather than only as a Boolean rejection
filter. We test two distinct hypotheses:

1. Does graded and node-local feedback improve actual graph search at a fixed
   scored-candidate budget?
2. Does learning from independently verified discoveries improve the neural
   generator without repeating the graph search at inference?

## Fixed pretrained generator and independent splits

The starting checkpoint is `molecular-memory/20261225T164108-ae715a`
(model SHA-256 `d3c292fba7c5a2b8ed255d89da59e1e189a6f96345ca90783456e910275447e3`),
trained by imitation on 44,653 ZINC molecules with 10–22 heavy atoms. Its
fitted support estimator uses those same positive training molecules. The
data split is scaffold-disjoint (unlabeled connectivity hashing for
acyclic molecules). The encoder, planner and feasibility estimator remain
frozen. The five feasibility components are valence neighborhoods, cycles,
aromatic structure, unlabeled radius-two structure and cycle compositions.

The estimator passes 254/256 observed validation molecules and 254/256
observed held-out molecules. Node-local diagnostics exactly decompose the
existing graph-level violation count. These counts are hashed-feature
incidences, not necessarily distinct fragment counts or probabilities.

Train-side hypotheses use 4,096 sampled observed molecules and compatible
node/edge counts. The original interpolation experiment uses 768 local
neighbor pairs; the independent validation panel uses 96 fractional
conditions, and the final held-out panel uses 256. No reference molecule
is assumed for a fractional vector. Real replay and all teacher
acquisition are restricted to the training partition. The full observed
descriptor set is used only to assess distances to known training examples
and select exploratory gaps, not to consult held-out structures.

## 1. Localized feedback improves experimental search

Each request begins with four neural draws and a budget of 48 additional
distinct hard-valid graph evaluations. The same raw conditions, draw seeds,
candidate families, and frozen conditioning discrepancy are used in all
three arms.

- **Gate**: the learned support decision is Boolean; infeasible intermediate
  edits do not become new parents.
- **Count**: all hard-valid intermediates may participate; score is normalized
  squared NSPPK error plus 0.5 times total support violations per node.
- **Local**: the same scalar score, with edit proposals prioritized by the
  node-local attribution of forbidden features (12-state lookahead, 25%
  unguided exploration). Node/edge counts and typed atom inventory remain fixed.

An accepted teaching graph must pass independent Boolean feasibility and
hard chemical validation, reduce the composite error, and preserve fidelity
within the declared 0.025 tolerance. The first draw is measured even when
it fails the support gate.

### Matched search results

| Panel | First draw feasible | Gate | Count | Local |
|---|---:|---:|---:|---:|
| Pilot, 64 training hypotheses | 18 | 51 | 58 | **63** |
| 768 training hypotheses | 193 | 598 | 688 | **729** |
| 256 unseen scaffold-held-out hypotheses | 60 | 185 | 231 | **243** |

On the held-out requests:

| Policy | Mean violations | Mean normalized squared NSPPK error | Scored graphs | Seconds (12 workers) |
|---|---:|---:|---:|---:|
| First draw | 10.457 | 0.2412 | 256 | — |
| Gate | 1.578 | 0.2041 | 13,289 | 117.6 |
| Count | 0.418 | 0.2013 | 13,289 | 127.0 |
| Local | **0.234** | 0.2024 | 13,289 | 137.0 |

Local vs Count improves feasibility by **4.69 percentage points**;
paired query bootstrap 95% CI **[+1.16, +8.20]** points. Local vs Gate:
+22.66 points [17.57, 28.13]. The Local–Count conditioning-error
difference is +0.0010 [−0.0021, +0.0042], so the feasibility gain is
not evidence of a conditioning-fidelity improvement over Count. Both
substantially improve the first draw. All outcomes are independently
scored on actual graphs.

On the first 128 of these held-out queries, 52 neural draws without edit
search produced 103 feasible outputs after selection (5,992 unique scored
graphs). With four draws plus 48 edits, Gate/Count/Local produced 92/115/121
respectively (6,645 unique scored graphs each). Thus graded/localized
search also outperforms additional neural sampling at a comparable
actual-graph evaluation budget, although sampling has slightly lower
conditional error and evaluated fewer unique graphs. Wall times for this
control use a different worker count and are not a matched latency
comparison.

## 2. Why finding a better graph is not necessarily a better lesson

For ordinary near-neighbor interpolation, the closest descriptor in the
entire 44,653-molecule observed training set has mean squared relative
error 0.0351. The 680 accepted Local discoveries have mean error far
above that reference; just **one** is closer than the nearest observed
descriptor. This is an important distinction: many discoveries are new
molecular identities and much better than the generator's initial output,
yet are less accurate as labels for the original hypothesis than an
already observed structure.

We therefore test three additional ways to choose or label experiments:

- **Gap interpolation:** choose moderately separated compatible endpoints
  and retain midpoint hypotheses farthest from observed descriptors.
  The 384 selected hypotheses have nearest-observed mean error 0.1760.
  Local search at budget 64 reaches 372 feasible results from 73 feasible
  first draws, accepts 364 improvements, of which 29 beat the nearest
  observed descriptor.
- **Observed-endpoint seeding:** start with real endpoints of the same
  **planner-predicted** typed inventory (and an optional neural candidate), search using the
  original fractional hypothesis, and accept only novel improvements
  that beat the nearest observed descriptor. At 384 requests and budget
  96, 21 such discoveries qualify (mean improvement 0.0087). The encoded
  replay inventory is predicted, not the actual atom histogram; therefore
  this exploratory control does not guarantee identical true atom inventories
  across its real seeds. The stricter follow-up groups by actual labels and
  also checks the predicted inventory. In a strict actual-inventory follow-up
  of 128 hypotheses and budget 64, 13 discoveries beat every observed
  descriptor; all 128 returned feasible graphs (mean anchor error 0.1279,
  final 0.1263). This is a smaller, separate pilot, not a matched comparison.
- **Neighbor displacement:** transfer the MIMIC A/B/C local change to an
  anchor in raw NSPPK space. Require compatible count groups and mutual
  B–C neighbors; clip negative count coordinates, and record projection
  distortion. Rank hypotheses by distance to the entire observed training
  set before any generated-graph scores are examined. A wide raw-displacement
  run selected 256 hypotheses with mean nearest-observed squared error
  0.2654 and mean projection distortion 0.3980. Search moved 34 feasible
  first draws to 208 feasible results, but the final mean fidelity error
  was 0.4295 and only one of 191 accepted outcomes beat the nearest
  observed descriptor. A larger gap alone does not make a useful hypothesis:
  this extrapolation was too difficult for the fitted generator and search.
  It does not prove that these conditions are intrinsically unrealizable.
  We also test controlled raw displacements and displacement in a 64-dimensional
  PCA geometry while retaining the original anchor residual.

| Displacement policy | Hypotheses | Nearest observed error | Mean projection distortion | Feasible repairs | Accepted | Beat nearest observed | Final error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wide raw | 256 | 0.2654 | 0.3980 | 208 | 191 | 1 | 0.4295 |
| Controlled raw | 192 | 0.1360 | 0.2547 | 175 | 167 | 0 | 0.2952 |
| PCA-64 + anchor residual | 128 | 0.1479 | 0.1785 | 109 | 108 | 1 | 0.2784 |
| Predicted-inventory-compatible anchors (96 edits, pilot) | 64 | 0.1272 | 0.2660 | 64 | 0 | 0 | 0.1382 |
| Actual-inventory-compatible anchors (96 edits, pilot) | 64 | 0.1269 | 0.2631 | 64 | 0 | 0 | 0.1366 |

Controlled raw displacement uses k=12, scales .25/.5/.75/1 and selects
moderate-gap, low-distortion hypotheses instead of maximizing novelty.
PCA displacement transfers a direction in the learned geometry, retains
the anchor's orthogonal residual, and projects negative counts to zero.
The initial anchor pilot groups by predicted inventory and starts from the
actual observed anchor; this does not imply the actual counts of the three
observations are equal. The subsequent strict control groups real atom-label
histograms as well as filtering by the requested planner inventory. These are training-only exploration
panels of different sizes/policies, not paired head-to-head ablations.
They consistently suggest that numerical descriptor transfer is easier
than realizing that transferred direction in an actual molecular graph.
A small structural transfer pilot goes one step further: match actual
nodes within atom types, identify changes between B and C, and apply those
edge changes to A only where A shares B's original edge state. Pair
insertions and deletions to preserve edge count. Out of 64 strictly
actual-inventory-compatible triples, 46 yielded hard-valid distinct
transfers and 34 yielded at least one novel feasible graph (106 novel
feasible candidates across requests). None beat the anchor or nearest
observed descriptor under the intended numerical displacement. Thus
structural transfer can supply real, independently verifiable novel
graphs to observe, but it does not automatically realize the numerical
feature-space displacement. This pilot is an exploration result, not a
trained-generator improvement.

A separate optional label policy retains the experimental request and
its score for verification, but trains the verified graph under its
independently computed achieved condition (hindsight relabeling). This is
particularly attractive when a novel feasible graph is not an exact
realization of its intended fractional descriptor. When no external
condition observer exists, use the original request and an independent
fidelity verifier.

## 3. Transfer to the neural generator

Experimental-learning trials interleave actual verified graph targets with
real replay. They are selected on validation conditions only, and test at
four unassisted draws per condition and two fixed seeds. No graph repair is
used in these student evaluation draws. The primary score is actual NSPPK
cosine similarity of the best feasible draw, with a zero assigned to every
request for which no feasible graph was found.

The auxiliary readout and decoder experiments explicitly distinguish
other paths for learning from experimental evidence. A differentiable risk
readout consumes proposed node embeddings and learns from frozen actual-graph
node violation labels; its gradient is not the exact feasibility estimator.
Decoder-only adaptation teaches actual graph reconstruction from the
neural proposal distribution rather than changing node-field weights.
Neither is part of the default architecture.

### Held-out student results: 256 hypotheses × two draw seeds

The generator is evaluated without graph-space repair, at four draws per
request. The endpoint, gap, light-replay and risk-readout variants were
selected on validation; the fixed matched controls were evaluated
regardless of validation.

| Learning policy | Feasible requests / 512 | All-request strict cosine ↑ | Hard-valid best cosine ↑ |
|---|---:|---:|---:|
| Original generator | 209 | 0.3673 | 0.8997 |
| Extra imitation only, 240 steps | 225 | 0.3962 | 0.9028 |
| Gate teachers, matched 240 steps | 211 | 0.3702 | 0.9011 |
| Count teachers, matched 240 steps | 201 | 0.3540 | 0.9019 |
| Local teachers, matched 240 steps | 204 | 0.3583 | 0.9010 |
| Local teachers, light replay | 218 | 0.3832 | 0.9022 |
| Gap teachers beating all observed descriptors | 205 | 0.3607 | 0.9021 |
| Endpoint discoveries (predicted grouping), achieved conditioning | 206 | 0.3625 | 0.9024 |
| **Learned local feasibility readout + imitation** | **233** | **0.4097** | **0.9030** |

Despite much stronger actual graph repairs, the direct teacher-replay
methods do not improve unassisted generation over matched real-data
continuation. Local and count teacher replay at the fixed 240-step schedule
are worse by −0.0379 [−0.0714, −0.0032] and −0.0423 [−0.0787, −0.0077]
in the strict cosine metric (paired bootstrap). The light-replay variant
reduces the damage but does not establish a benefit. Even choosing
21 verified endpoint discoveries or 29 genuinely better gap discoveries
does not establish held-out student improvement.

Changing labels to the **achieved** descriptor rather than the requested
fractional target is implemented as an optional externally supplied
condition observer. It was exercised on 680 verified experimental
outcomes (all relabeled); validation strict cosine was 0.2625, versus
0.2669 for the unchanged checkpoint. Thus precise relabeling is conceptually
sound, but is not sufficient evidence that experimental data improve generalization.

### Learning feasibility itself: a second kind of experimental feedback

The actual per-node diagnostic labels can supervise a differentiable
permutation-equivariant readout of the generated node set. On 3,066
training-side decoded proposals (query-disjoint fit/development split)
and 383 scaffold-validation proposals, its local node-violation Spearman
correlation is 0.3535 on validation; its graph-risk correlation is 0.3873.
A graph-level count readout achieves graph-risk correlation 0.4120.
This is a moderate learned signal, not an exact differentiable oracle.

Freeze this auxiliary readout after fitting and use its predicted mean
local risk as a small additional loss during ordinary imitation
continuation. The selected local weight 0.2 improves the unchanged
generator by +0.0424 strict cosine (paired 95% CI [0.0013, 0.0837])
and +4.69 percentage points of feasible requests ([0.19, 9.38]).
Against 240 matched extra imitation updates, the gain is +0.0135 cosine
[−0.0213, 0.0498] and +1.56 points feasible [−2.34, 5.66].
**This is encouraging but not a statistically established benefit over
additional real-data fitting.** Hard-valid cosine is maintained.
Large readout-guided inference perturbations, direct head adaptation,
and adding noisy experimental replay to readout-guided learning did
not show a reliable validation advantage. They are research controls,
not enabled by default.

### Non-regression on ordinary observed held-out molecular conditions

A separate 128-molecule scaffold-held-out reference-condition panel, two
seeds and four draws per request, verifies that the selected model is not
only adapted to fractional requests.

| Policy | Feasible / 256 | All-request strict cosine | Hard-valid best cosine |
|---|---:|---:|---:|
| Original generator | 108 | 0.3702 | 0.8801 |
| Extra imitation only | 115 | 0.3954 | 0.8821 |
| Endpoint discoveries (predicted grouping), achieved labels | 108 | 0.3687 | 0.8816 |
| Learned local feasibility readout + imitation | **120** | **0.4111** | 0.8809 |

The readout model's strict-cosine improvement vs the original is +0.0409
[−0.0221, 0.1027], and vs matched imitation is +0.0157 [−0.0417, 0.0720].
The trend is consistent with the interpolation panel but the intervals
include zero. No materially reduced hard-valid fidelity is apparent.

### Conclusions

Use the frozen support estimator's graded and node-local information
during actual graph search. This is the large, reproduced improvement.
Keep Boolean verification at the end and conditioning fidelity separate.
For learning from experiments, prioritize high-quality discoveries over
simply accepting larger numbers of repaired graphs. New conditioning
hypotheses selected by raw/PCA displacement still do not guarantee
realizable structures; the more compelling future hypothesis is to
transfer actual structural transformations and independently observe the
resulting conditioning vectors. Direct self-distillation is not yet
established as a benefit. Learning the local feasibility readout from
generated mistakes is currently the most promising alternative tested,
but its marginal gain over matched imitation remains uncertain.

The compressed `report.json.gz` retains measured rows, source-checkpoint
identity, configuration, paired confidence intervals, novelty, and example
graphs with per-node violation attributions. The notebook displays the
measured transfer outcomes and ablations.

## Reproduce

The experiment entry points live under `src/nodefield/experiments/molecular/`.
With the above run artifact available and `py312` selected:

```bash
CP=.artifacts/runs/molecular-memory/20261225T164108-ae715a/model.pkl
OUT=.artifacts/runs/feasibility-experiment/reproduction
python -m nodefield.experiments.molecular.feasibility_experiment prepare --checkpoint "$CP" --output "$OUT" --queries 768 --test-queries 128
python -m nodefield.experiments.molecular.feasibility_experiment extend_panels --checkpoint "$CP" --output "$OUT" --val-queries 96 --test-queries 256
python -m nodefield.experiments.molecular.feasibility_experiment calibrate --checkpoint "$CP" --output "$OUT"
python -m nodefield.experiments.molecular.feasibility_experiment collect --checkpoint "$CP" --output "$OUT" --budget 48 --workers 12 --tag teacher
python -m nodefield.experiments.molecular.feasibility_experiment collect --checkpoint "$CP" --output "$OUT" --panel test --limit 256 --budget 48 --workers 12 --tag testteacher
python -m nodefield.experiments.molecular.feasibility_experiment gap_hypotheses --checkpoint "$CP" --output "$OUT" --gap-queries 384
python -m nodefield.experiments.molecular.feasibility_experiment displacement_hypotheses --checkpoint "$CP" --output "$OUT" --gap-queries 256
python -m nodefield.experiments.molecular.feasibility_experiment displacement_hypotheses --checkpoint "$CP" --output "$OUT" --gap-queries 192 --displacement-policy controlled
python -m nodefield.experiments.molecular.feasibility_experiment pca_displacement_hypotheses --checkpoint "$CP" --output "$OUT" --gap-queries 128
```

Use `collect --panel gap` or `--panel displacement` for those experiments,
and `fit`, `grid`, and `evaluate` for student comparisons. The historical endpoint control uses `endpoint_experiments --group-inventory predicted`;
the strict follow-up defaults to actual counts. Similarly
`typed_displacement_hypotheses --typed-inventory predicted` reproduces the
initial planner-grouped pilot; actual inventory is the default corrected protocol.
The
`endpoint_experiments`, `feasibility_readout_study`, and
`decoder_adaptation_study` research modules implement the other controls.
The `structural_displacement_study` module runs the matched-node structural
transfer pilot. All raw caches and fitted checkpoint variants stay in the local run
directory; only measured compact reports and the rendered notebook are
versioned.
