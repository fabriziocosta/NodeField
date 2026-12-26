# Observer coverage and AbstractGraph structural feedback

These supplementary experiments diagnose the *measurement* rather than
changing the trained proposer. They arose from two questions: would more
training examples remove the ambiguity in interpreting a structural
condition, and could a richer, unlabeled AbstractGraph decomposition guide
a generated graph toward the intended topology?

All probes below start from the same wide artificial checkpoint
`20261224T234143-2e6314`, 154 training classes, 10,000 real training
graphs, and 51 validation / 51 test classes. The 48-request teacher
diagnostic chooses distinct classes from the original training partition.
It uses the same three draws, first candidate, seeded generic same-size
moves and 96 graph-score budget as the
[teacher reliability sweep](../reflective_teacher_sweep/README.md).
Only the actual-graph scoring observer changes; the original latent reverse
map inside the frozen proposal remains fixed. These are teacher-quality
diagnostics, not held-out generator-training results.

## 1. Does more real training data solve the observer problem?

The original checkpoint fitted its nonlinear reverse mapper using 2,048
real examples. Refit the same attention readout architecture with nested
balanced samples of 2,048, 10,240 and 30,720 real graphs from the same 154
training classes, keeping the existing node encoder fixed. Use at least
1,000 optimizer updates and at least eight nominal epochs (1,000, 1,280,
3,840 updates respectively), so the larger sample is not penalized by too
few optimization steps. All 204 evaluation graphs are from independent
validation classes (four random labelings per class).

| Actual-graph readout fit | Exact rounded four-parameter predictions on valid graphs / 204 | Mean parameter MAE ↓ | Initial actual grammar error | After optimizing readout ↓ | Worsened / 48 |
|---|---:|---:|---:|---:|---:|
| Original | 183 | .1422 | 62.56 | 73.50 | 35 |
| New 2,048 | 168 | .1482 | 62.56 | 70.46 | 35 |
| New 10,240 | 201 | .0901 | 62.56 | 78.29 | 41 |
| New 30,720 | **204** | **.0523** | 62.56 | **82.46** | 40 |

The larger real dataset solves the supervised inverse problem on *valid
graphs*. It does not solve search-time calibration on malformed graphs.
In fact, optimizing the 30,720-example observer reduced its own proxy
from 1.685 to .211 while the independent grammar discrepancy increased
31.8% from the starting graph. More examples from the same clean manifold
can produce an even more confidently exploitable observer. This comparison
varies training updates with sample count; it does not isolate sample
size at identical optimization compute. It does isolate the essential
distinction between real-graph regression and actual-graph search.

All numerical rows and configurations are in [real_scaling.json.gz](real_scaling.json.gz).
Reproduce by running:
```bash
python -m nodefield.experiments.shared.reflection_observer_scaling \
  --checkpoint "$CHECKPOINT" --output scaling.json \
  --sizes 2048 10240 30720 --device mps
```

## 2. Unlabeled structural decomposition rather than a four-number bottleneck

Replace only the search feedback by a family-normalized distance between
generic structural occurrence descriptors. The implementation uses the
AbstractGraph degree selection, reachable-neighborhood and cycle
decomposition primitives, and a vectorized equivalent of unions of shortest
paths. It includes:

- Degree counts and adjacent degree pairs.
- Radius-one/two ego fragment counts with structural degree/size signatures.
- Cyclic/biconnected block size and attachment-degree signatures.
- Distances and signatures of unions of shortest paths, including their
  overlap with cyclic blocks.

All original labels and metadata are discarded. Each family has its own
normalized L1 discrepancy so the large path family does not overwhelm the
few cycles. No node/edge role or artificial grammar is used by the search.
The independent topology diagnostic uses exact **unlabeled isomorphism**
against a valid reference; the original grammar checker additionally
requires motif-consistent labels.

Compare an exact decomposition reference versus a simple regularized
polynomial q→decomposition predictor trained on one legal graph from each of
the other 106 training classes. The predictor never sees the 48 diagnostic
classes, and the graph scorer needs only q and the candidate graph. Its
mean descriptor error on the 48 expected targets is .5104.

| Teacher feedback | Distance to actual reference decomposition before → after | Exact unlabeled topology before → after / 48 | Original labeled grammar before → after ↓ |
|---|---:|---:|---:|
| Direct abstract structural reference | 1.1090 → .7030 | 0 → **4** | 62.56 → 70.40 |
| Learned expected decomposition from q | 1.1090 → .7211 | 0 → **2** | 62.56 → 71.44 |

Both use 4,752 graph scores. The reference-based structural distance drops
36.6%; the reference-free learned target reduces it by 35.0%. Exact
unlabeled topology recovery improves, but the original label-aware grammar
score worsens: dropping labels cannot certify that the node roles are
assigned the correct label alphabets.

This is positive evidence for explicit structural feedback on topology,
not a demonstration of complete labeled graph recovery or an improved
trained proposer. The four-dimensional intention is still the generator
input. A subsequent experiment separately replaces the **per-node**
representation with the AbstractGraph node transformation while keeping
the NodeField architecture and context prediction unchanged.

Full measurements: [abstract_structure.json.gz](abstract_structure.json.gz).

```bash
python -m nodefield.experiments.shared.reflection_abstract_structure \
  --checkpoint "$CHECKPOINT" --output abstract_structure.json --budget 96
```

For comparison, the [rich concrete NSPPK reference control](../reflective_teacher_sweep/README.md#does-a-richer-concrete-conditioning-description-resolve-the-ambiguity)
reduced exact raw descriptor error by 52%, but its label-aware grammar
error also increased. A feedback representation should therefore be judged
against the particular property it is intended to preserve.

## 3. More data of the right kind: supervised imperfect-graph observer

Fit a generic attention/set regressor on actual node embeddings and the
requested vector, predicting an independently measured scalar discrepancy.
No exact grammar code is called during search. Collect 2,048 real
graphs, 2,048 actual first decoded proposals, and 2,048 each of generic
one-edit and four-edit graph variants. Their error labels are obtained once
for training; there is no quality-based sample selection. Exclude all 48
teacher-diagnostic classes from this observer's training pool (106 remaining
original training classes), and evaluate regression on 512 clean/imperfect
graphs from distinct original validation classes. The generator remains fixed.

| Error-observer examples | Validation MAE ↓ | Validation Spearman ↑ | Independent grammar before → after ↓ | Improved | Worsened |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 5.18 | .953 | 62.56 → 55.06 | 34/48 | 13/48 |
| 8,192 | 4.87 | .961 | 62.56 → 53.00 | 37/48 | 9/48 |

With the same 96-evaluation search, the larger calibrated observer produces
15.3% lower actual structural error instead of the original clean-only
observer's 17.5% deterioration. It still finds no exact labeled grammar
members and its estimated error is overoptimistic under search, but this
is direct evidence that increasing coverage of **imperfect realizations**
is useful. The exact grammar serves as training supervision, not a
hard-coded graph move or inference objective. This is a learned conditional
error critic, distinct from the reverse map that predicts q itself.

Data collection took approximately 301 seconds; the
[measured rows](generated_error_observer.json.gz) include both fitted
observers and same-budget independent grammar measurements.

```bash
python -m nodefield.experiments.shared.reflection_generated_observer \
  --checkpoint "$CHECKPOINT" --output generated_observer.json --requested 2048 --device mps
```

## 4. Directly replace the node feature transformer

A matched retraining experiment uses **3,072 real artificial graphs**, the
same 154 training classes, 51 validation classes and 51 original held-out
classes, identical 32-dimensional node coordinates, 128-wide three-layer
conditional Transformer, head/node schedules of 800/2,000 updates,
1,000 reverse-map updates, loss weights and inference draws. It changes
only the fitted node transform:

- Ordinary NodeNSPPK with the established radius/distance settings.
- Unlabeled `AbstractGraphNodeTransformer` with degree selections,
  radius-one/two neighborhoods, cycles and unions of shortest paths.
  The provided cache matches exact unlabeled topology and remaps rows to
  the candidate's actual node order; it does not use construction metadata.

Both use a learned nonlinear set-to-context network to predict the four
requested structural parameters, the same typed head and connected decoder.
The learned graph-level score still interprets the actual re-embedded
node set. No grammar-aware reconstruction move is introduced.

| Node representation | Matched draws | Exact unlabeled topology / 51 | Exact labeled grammar / 51 | Mean grammar error ↓ |
|---|---:|---:|---:|---:|
| NSPPK | 1 | 0 | 0 | 64.80 |
| AbstractGraph structure | 1 | 2 | 1 | 41.18 |
| NSPPK | 4 | 0 | 0 | 64.71 |
| AbstractGraph structure | 4 | **8** | **3** | **34.49** |

All 51 graphs decode at both budgets. The four-draw mean grammar
improvement is −30.22 (95% paired-query bootstrap −36.29 to −24.08),
46 improved / 5 worsened. Exact unlabeled topology improves by 8/51
(95% paired-query interval +5.9 to +25.5 percentage points).
First-draw grammar improves by −23.63 (−29.31 to −17.86).
Preparation was approximately 20.3s vs 19.4s and training 60.6s vs 56.7s
in this concurrent Mac benchmark. The previous test classes are reused
after the structural-prior hypothesis arose, so this is a promising
exploratory controlled comparison rather than an untouched confirmatory
panel. It concerns the **representation**, not a proven benefit of
reflective pseudo-label training.

This is the first substantial held-out generation improvement in this
study series. The expert prior specifies what fragments and relationships
matter, rather than imposing handcrafted reconstruction rules. The
structural decomposition improves initial and final generation even
without the outer learning loop.

[Recorded graph outputs and training histories](abstract_node_model.json.gz).
Train the matched pair:

```bash
python -m nodefield.experiments.artificial.reflection_abstract_node_model \
  --manifest "$CHECKPOINT_MANIFEST" --output "$OUT" \
  --train-count 3072 --head-steps 800 --node-steps 2000 --device mps
```

### Molecular adapter smoke

The same injectable node-transform API also works with a **labeled**
`AbstractGraphNodeTransformer` on molecules, while keeping the raw NSPPK
conditioning vector opaque to the learned reverse interpreter. A 64-molecule,
16-node-feature smoke fit (100 head, 300 node steps) successfully generated
6/6 held-out chemically valid graphs with mean NSPPK cosine .710. The
condition remained 2,048-dimensional; this is an API/realization smoke,
not a molecular quality comparison. A learned linear or nonlinear context
is required because the substituted node rows need not sum to the raw
NSPPK request. [Smoke records](molecular_custom_smoke.json.gz).

## 5. Opaque conditioning: learn the sum law without being told

For a separate demonstration an external encoder uses the sum of the
24-dimensional projected AbstractGraph node embeddings as its graph-level
conditioning vector. Original four-parameter metadata are deleted.
The training records now contain only the graph and its externally
computed vector. The domain fits its own node projection separately,
learns the graph-size planner from the pairs, and learns an affine
set-to-context map (not an analytic sum projection).

With 1,536 training graphs and 51 held-out classes, the learned planner
predicts both counts correctly for 50/51. On the actual held-out
reference graphs the learned linear readout reconstructs the opaque vector
with mean relative error **0.00630** (0.63%). All 51 requests decode at
both one and four draws; the actual external descriptor of the selected
four-draw graph has mean relative L2 .24483 (three exact unlabeled
topologies). Single-draw error .32524. This is a functional proof that the
condition computation need not be hard-coded, with an exact additive case
recovered approximately by learning. The sample sizes, new condition space
and schedule differ from the four-parameter experiments, so this is not
a matched accuracy comparison.

[Opaque measured rows](opaque_condition.json.gz).

```bash
python -m nodefield.experiments.artificial.reflection_opaque_condition \
  --manifest "$CHECKPOINT_MANIFEST" --output "$OUT" --device mps
```

[Notebook 08](../../../../notebooks/archive/08_abstract_structure_conditioning.ipynb)
shows the direct transformer API, independent observer diagnostics,
structural prior comparison, opaque conditioning proof and molecular smoke.
