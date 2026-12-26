# Conditional equivariant node-set flow matching

This study asks whether stochastic transport can avoid the incompatible
averages induced by regression on conditions with multiple realizations.
The implementation is described in [architecture](../02_architecture.md)
and is selectable alongside the direct regression field in the training
notebooks. Both use the same fitted representation, context reconstruction,
inventory planner, typed head, and unrestricted decoder.

## Practical recommendation and runnable models

The efficient conditional flow is now a supported alternative, but an independent
Gaussian source is not a reliable replacement for the fitted point field on
these graph tasks. The strongest stochastic configuration uses a **frozen
joint point field → equivariant anchored flow → mixed-head adaptation**, followed
by the existing context scoring and generic discrete decoder.

For molecules, this is a useful choice when sampling several diverse,
chemically valid candidates. The direct regression with the same mixed-head
adaptation remains a strong, simpler baseline. For artificial graphs the two
adapted approaches are comparable on known conditions; the direct regression
has stronger results on the small bounded-sampling panel. Neither establishes
reliable generation on unseen parameter combinations. Regression therefore
remains an important comparison baseline. From 26 December, the maintained
notebooks default to anchored flow plus mixed-head adaptation in both domains,
as a research workflow choice rather than a claim of universal superiority.

Four loadable research checkpoints are saved on the Mac, separate from
the existing production latest runs. The generation notebooks now select
the most recent saved anchored-flow run automatically. To pin one of the
research checkpoints explicitly, in either generation notebook choose:

    RUN_DIRECTORY = RUN_ROOT / RUN_NAME / "flow-anchored-20261226"

or the mixed-head direct-regression comparison:

    RUN_DIRECTORY = RUN_ROOT / RUN_NAME / "regression-mixed-head-20261226"

Here RUN_NAME is already "molecular" in notebook 02 and "artificial" in notebook
04. The anchored checkpoints use four Euler steps, anchor noise 0.5, temperature
1.0 for molecules and 0.25 for artificial graphs, followed by 800 mixed-head
updates. Existing latest pointers were not changed. Both generation notebooks
and both anchored-training + mixed-head workflows were smoke-tested on Apple
Metal with Python 3.12.

To train from scratch, retain the new defaults FIELD_MODEL="anchored_flow"
and ADAPT_HEAD_ON_SAMPLES=True in the corresponding training notebook, or use
the direct class calls `model.fit_flow(...)` and `model.fit_head_on_samples(...)`.
All remaining parameters, including steps, solver, temperature, and budgets,
are explicit. The experiments below are the evidence for these decisions.

## Controlled ambiguity test

The [executed flow notebook](../../notebooks/experiments/03_conditional_flow.ipynb)
uses a two-node set with exactly zero sum. Horizontal and vertical arrangements
are equally probable. Both fields train for 1,200 updates on the same
balanced, slightly perturbed observations with the same condition. In 1,024
draws, a sample hits a mode when its permutation-invariant RMSE is below 0.2.

| Sampler | Velocity evaluations | Mean RMSE ↓ | Mode hit | Horizontal | Vertical |
|---|---:|---:|---:|---:|---:|
| Regression | 1 point prediction | 0.490 | 0.0% | 0.0% | 0.0% |
| Euler 2 | 2 | 0.161 | 65.0% | 35.1% | 29.9% |
| Euler 4 | 4 | 0.050 | 92.8% | 47.4% | 45.4% |
| Euler 8 | 8 | 0.028 | 97.5% | 49.1% | 48.3% |
| Heun 4 | 8 | 0.051 | 98.7% | 49.2% | 49.5% |
| Heun 8 | 16 | 0.030 | 99.5% | 49.7% | 49.8% |

This establishes the mechanism on a deliberately ambiguous set distribution;
it does not establish an improvement in molecular or graph reconstruction.

## Initial matched graph comparison

Both fields start from fresh weights, use the same frozen fitted encoder,
head, conditioning readout, and inventory planner, and train on 11,179 ZINC
molecules or 1,000 artificial graphs for 1,600 updates. Here the artificial
split is instance-disjoint (not class-disjoint). Four raw draws for each of
64 held-out references are evaluated; no sampling rejection, repair, or
test-directed candidate selection is used.

| Domain / field | Mean independent error ↓ | Best of 4 ↓ | Any feasible / 64 | Embedding spread | Exact grammar |
|---|---:|---:|---:|---:|---:|
| Molecular regression | 0.597 | 0.558 | 8 | 0.141 | — |
| Molecular global flow (Euler 6) | 0.623 | 0.569 | 9 | 0.755 | — |
| Molecular conditional-mean flow | 0.626 | 0.574 | 8 | 0.761 | — |
| Molecular typed conditional flow | 0.614 | 0.564 | 12 | 0.746 | — |
| Artificial regression | 11.871 | 4.688 | 39 | 0.037 | 41.0% |
| Artificial global flow | 50.418 | 34.688 | 0 | 0.098 | 0.0% |
| Artificial conditional-mean flow | 48.191 | 35.031 | 2 | 0.095 | 0.0% |
| Artificial global raw-loss flow | 49.523 | 35.328 | 0 | 0.096 | 0.0% |
| Artificial conditional-mean raw-loss flow | 49.012 | 35.359 | 0 | 0.094 | 0.0% |

Mean error is relative NSPPK L2 for molecules, and independent grammar error
for artificial graphs. Embedding spread is pairwise optimal-matching RMSE
within the four draws for a condition. The initial flow substantially
increases spread and graph diversity, but not sufficiently *useful* diversity.
The unconditional/global prior, learned conditional mean and raw-coordinate
velocity loss do not solve the artificial failure. The typed prior is a
modest molecular improvement over the global prior, not a clear win over
regression.

See also [conditional prior](../../notebooks/experiments/04_conditional_flow_prior.ipynb)
and [flow refinements](../../notebooks/experiments/05_flow_refinements.ipynb).

## Efficiency: batch nearby populations

For 256 MPS proposals sampled with the same noise and fitted field,
size grouping with at least 80% quadratic attention utilization reduced
the number of sequential solver groups. Median of four warm timed passes
(excludes discrete decoding and repair).

| Domain | Exact sizes | Padded groups | Exact-size proposal time | Bucketed proposal time |
|---|---:|---:|---:|---:|
| Molecular | 4 | 1 | 0.220 s | 0.207 s |
| Artificial | 12 | 3 | 1.447 s | 0.427 s |

The maximum node-coordinate discrepancies were 7.6e-6 and 3.1e-4 respectively,
and all 24 matched decoder outputs per domain were identical. MPS
floating-point roundoff and learned context correction can differ slightly
with batch shape. These are measured proposal timings under concurrent Mac
workloads, not full-generation or universal speedup claims.

## Anchored stochastic flow

The [anchored-flow experiment](../../notebooks/experiments/06_anchored_flow.ipynb)
begins with the already trained joint regression proposal as a frozen
conditional source. Gaussian perturbations are attached to its centers using
independent assignment keys and a category-wise permutation; the transition
field is pathwise permutation-equivariant. Its velocity field trains for
1,600 additional steps. Compare with 1,600 additional steps of regression and
global-prior flow (3,200 total field training updates for each path). The head
remains fixed. Anchored flow uses four Euler steps plus one anchor evaluation.

| Domain / field (test) | Independent error ↓ | Best of 4 ↓ | Any feasible / 64 | Embedding RMSE ↓ | Embedding spread | Exact grammar |
|---|---:|---:|---:|---:|---:|---:|
| Molecular regression continued | 0.603 | 0.561 | 6 | 0.630 | 0.156 | — |
| Molecular global flow continued | 0.617 | 0.563 | 9 | 0.800 | 0.698 | — |
| Molecular anchored flow | 0.602 | 0.553 | 11 | 0.745 | 0.616 | — |
| Artificial regression continued | 12.969 | 6.891 | 31 | 0.078 | 0.035 | 39.5% |
| Artificial global flow continued | 47.922 | 34.109 | 1 | 0.094 | 0.090 | 0.0% |
| Artificial anchored flow | 13.191 | 7.109 | 36 | 0.056 | 0.045 | 43.0% |

For artificial graphs, transporting a structured source rather than independent
global Gaussian particles restores useful generation. It reduces embedding
RMSE 28% versus the matched continued regression and modestly improves
exact grammar rate and feasible-query coverage, although mean grammar error
and the best-of-four error are fractionally worse. Because the grammar checks
coarse motif categories, the exact-topology and exact-grammar scopes should
not be conflated with matching every arbitrary within-motif color.

A validation-selected sampling-budget/temperature study on 48 molecular
validation queries chose four Euler steps and temperature one. On two
independent stochastic repeats over the same 64 test queries:

| Seed | Regression mean / best-of-4 L2 | Anchored mean / best-of-4 L2 | Regression any feasible | Anchored any feasible |
|---|---:|---:|---:|---:|
| 291 | 0.603 / 0.561 | 0.602 / 0.553 | 6/64 | 11/64 |
| 292 | 0.596 / 0.550 | 0.603 / 0.558 | 12/64 | 12/64 |

The molecular anchor provides greater node-set diversity at similar fidelity;
these paired stochastic repeats do not establish a consistent fidelity win.
The simple regression remains a comparison baseline. The `NodeField.fit_flow`
method, now used by default in the workflow notebooks, trains an anchored
flow with the existing fitted decoder and representation.

## Matched head adaptation and temperature selection

Training the head on a balanced mixture of real and actually sampled node
embeddings (800 head-only updates, 4,096 molecular training examples, fixed
field) is a more effective way to use stochastic proposals than simply making
a stronger point-regression head. The new public API is
`model.fit_head_on_samples(train_batches, steps=800, generated_fraction=.5)`.
This stage changes only the typed head; it is distinct from learning better
node embeddings.

### Molecular confirmation (continued and equally adapted fields)

| Test seed | Regression relative L2 | Anchored relative L2 | Regression RDKit validity | Anchored RDKit validity | Regression any feasible | Anchored any feasible |
|---|---:|---:|---:|---:|---:|---:|
| 291 | 0.588 | 0.583 | 25.4% | 39.8% | 15/64 | 19/64 |
| 292 | 0.585 | 0.578 | 28.5% | 41.0% | 19/64 | 16/64 |

The two-seed paired bootstrap (64 reference clusters, 10,000 resamples)
gives an anchored-minus-regression RDKit-validity difference of **+13.5
percentage points** (95% interval +6.8 to +20.1). Mean relative L2 difference
is −0.0066 (−0.0155 to +0.0022), so a fidelity improvement is not established.
Learned-support difference is +0.4 points (−4.9 to +5.5). Training the
anchored head on generated plus real samples, versus equal additional
true-only head training, reduces descriptor error by 0.0263 (0.0165–0.0362)
and adds 22.7 points of RDKit validity (16.0–28.9) on seed 291.
The field embeddings are unchanged by this decoder intervention.

### Artificial validation-selected temperature

Lowering the anchored flow's inference temperature to 0.25 and integrating
four Euler steps was selected by a separate 48-condition validation study.
The same two test seeds gave:

| Seed | Regression grammar error | Anchored grammar error | Regression exact grammar | Anchored exact grammar |
|---|---:|---:|---:|---:|
| 291 | 12.969 | 10.105 | 39.5% | 43.8% |
| 292 | 15.387 | 10.023 | 36.7% | 45.3% |

Paired bootstrap across the 32 distinct structural parameter classes
(two held-out instances per class) gives a grammar-error difference of
**−4.11** (95% interval −7.56 to −0.98). Exact grammar rate differs by +6.4
points (0.0 to +14.1). The interval measures reference-class variation for
these fixed checkpoints and draw seeds, not uncertainty across model
initializations. No test query was used to select the temperature.

### Genuinely unseen artificial conditions

A larger [condition-disjoint experiment](../../notebooks/experiments/08_flow_condition_disjoint.ipynb)
uses 3,696 training graphs and 102 unseen test parameter classes
(64 classes evaluated, four draws each), with a fresh shared representation,
head, and planner. Both continued methods use the same total field updates.

| Field | Test grammar error ↓ | Test exact grammar | Feasible |
|---|---:|---:|---:|
| Base regression | 46.227 | 1.2% | 14.5% |
| Pure typed flow | 53.293 | 0.8% | 10.9% |
| Continued regression | 45.699 | 0.4% | 12.5% |
| Anchored flow | 44.617 | 2.3% | 14.1% |

The anchored grammar-error difference versus continued regression is −1.08
(95% interval −4.39 to +2.19). Exact recovery remains very low, despite
the modest increase. This fresh split demonstrates that learning new
structural combinations remains a fundamental open problem, not one solved
by increasing stochastic diversity.

### Actual bounded sampling

The [sampling notebook](../../notebooks/experiments/10_flow_sampling.ipynb)
contains rendered graphs from predetermined held-out requests. At identical
raw proposal caps and 48 scored edits per attempted repair:

| Domain / field | Requested | Returned | Independently valid | Repair evaluations | Wall time |
|---|---:|---:|---:|---:|---:|
| Molecular regression | 32 | 23 | 23 RDKit | 6,344 | 123.7 s |
| Molecular anchored | 32 | 28 | 28 RDKit | 3,248 | 105.5 s |
| Artificial regression | 16 | 9 | 4 grammar | 5,864 | 160.2 s |
| Artificial anchored | 16 | 12 | 9 grammar | 1,880 | 58.1 s |
| Molecular mixed-head regression | 32 | 28 | 28 RDKit | 2,848 | 82.0 s |
| Molecular mixed-head anchored | 32 | 31 | 31 RDKit | 2,280 | 99.3 s |

Molecular rows use eight requests, artificial four. All methods use 32 raw
proposals per request and four-way CPU repair. The mixed-head anchored method
returns more molecules with fewer repair evaluations but was slower in this
particular concurrent-workload timing. Do not compare average returned-graph
errors without also considering failures, or claim universal speed gains from
these small panels.


## Final follow-up checks

### Narrower anchor and typed artificial source

Training a new anchored field around the same regression with noise scale
0.2 (rather than 0.5) gives molecular test L2 0.599 and embedding spread 0.530.
On the artificial instances it achieves grammar error 10.684, best-of-four
5.031, exact grammar 46.5%, and 61% any-feasible coverage. This is a useful
alternative tradeoff; the temperature-selected 0.5 anchor was retained for
the confirmed mixed-head checkpoints. A pure typed conditional flow on the
artificial task with type matching cost 0.1 improved the initial error only
to 46.777 (exact 0.8%), so a category-aware Gaussian prior alone is insufficient.

### Selected artificial flow with its own adapted head

Adapt the head at the validation-selected temperature 0.25. At two test
seeds the matched regression mixed head obtains grammar errors 7.719 and
7.301; the flow mixed head 7.844 and 7.625. The feasible-query coverage is
67.2% and 65.6% versus 78.1% and 76.6%. A paired condition-cluster bootstrap
of the mean grammar difference gives +0.225 (95% interval −1.84 to +2.56);
the exact grammar difference is +0.98 points (−6.45 to +7.62). Thus decoder
adaptation is valuable for **both** fields; anchored flow is not reliably
more accurate on this split, though its useful query coverage is higher.

In the four-request adapted artificial bounded-sampling panel regression
returned 16/16 graphs (15 grammar-valid) in 15.9 seconds, with 160 scored
repair edits. The anchored flow returned 12/16 (10 grammar-valid) in 22.1
seconds with 416 edits. This small practical test reverses the anchor's
earlier win over a non-adapted regression head, so the evidence does not
establish the flow as a superior artificial generator. The new notebook
default is intended to facilitate further controlled studies.

### Independent unseen-condition diagnosis and decoder adaptation

For the 64 unseen artificial parameter classes, the same fitted head and
training-time inventory produce grammar error 6.719 from real node embeddings
and 42.438 from generated embeddings (82.8% versus 1.6% exact grammar).
The field remains the major bottleneck even when the held-out conditions
are completely new. The context error is near zero for generated embeddings,
so the learned reverse loss does not resolve the structural mismatch.

After a matched additional 800 mixed-head updates on the 3,696 training
graphs, continued regression and anchored flow achieve test grammar errors
37.652 and 39.492, exact recovery 3.5% and 4.3%, and learned feasibility
18.0% and 21.9%, respectively. The flow-minus-regression paired grammar
difference is +1.84 (95% interval −1.23 to +4.92). The head intervention
helps both, but better out-of-condition generalization of the field itself
is still needed.

All current experiments and rendered sample comparisons are saved in
[the numbered research notebooks](../../notebooks/experiments/).
