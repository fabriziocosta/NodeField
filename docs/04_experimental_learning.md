# Learning from imitation and experimentation

## Idea

Imitation teaches NodeField to reconstruct observed graph structures from their
paired conditioning vectors. Experimentation asks a different question: what
happens when we propose a new condition, generate alternatives, and evaluate
them? If a proposed structure is independently verified as a useful outcome,
the generator can assimilate it as an additional example alongside real data.

Repairing a graph and learning from its repair are different. Repair improves
a particular inference result without changing model weights. Experimental
learning changes the distribution of future proposals. An oracle optimization
run also retains the generator's weights unless the user separately requests
learning.

## Learning by imitation

The normal training procedure prepares the representation, inventory and
reverse context map from real training graphs. It first learns a graph head
from observed node embeddings and adjacency. Then it trains the joint field
with permutation-invariant assignment, node reconstruction, graph realization
and, when appropriate, context reconstruction losses. Validation selects
the best model without access to the test set.

This is the baseline against which experimental learning should be tested.
Simply comparing an extended run with an earlier checkpoint confounds extra
training with the utility of discoveries.

## Hypotheses, verification and assimilation

1. Start with training-side conditioning vectors. Hypotheses may be observed
   conditions or new vectors produced by interpolation or neighbor displacement.
2. Produce a baseline graph and alternative candidates with the fitted joint
   field and generic decoder.
3. Score the actual graph. A fitted condition scorer can guide exploration,
   but an independent verifier is preferable when the condition is opaque.
4. Optionally search the discrete local graph neighborhood for verified
   improvements, preserving inventory when required. Use learned structural
   support to reject unsupported graphs.
5. Re-encode accepted outcomes and train the joint field on mixtures of
   real and experimental examples. Real replay reduces drift; condition
   fidelity remains part of the training objective.
6. Assess the resulting generator under matched inference and training
   budgets on untouched conditions.

The `learn_from_experiments` API exposes explicit hypotheses, a separate
verifier, teacher search budget, acceptance gain, student steps and replay
fraction. A verified graph can be associated with the original requested
condition, or with its independently observed achieved condition using the
optional condition observer. These alternatives correspond to different
hypotheses about how to retain experimental information.

## Where experimental learning changes the model

| Mechanism | What is evaluated | Weights updated |
|---|---|---|
| Interleaved feasibility | Node-local unsupported fragments of actual decoded graphs | Feasibility readout, then point field |
| Sampled-node decoder adaptation | Real graph targets aligned to generated node embeddings | Graph head only |
| Verified decoder preferences | Actual conditioning error of counterfactual reconstructions, with a feasibility guard | Graph head only |
| Explicit discovery and assimilation | Independently verified generated or repaired graphs | Node field, with real replay |
| Graded counterexamples | Remeasured parameters and quality of deliberately degraded graphs | Ordinary field, graph head and configured context learners |

The first three are enabled in the maintained molecular training notebook.
With the default warm-up of 500 steps, the first mechanism explores 32
training conditions with two draws every 250 point-field updates. Its readout
is not refreshed during anchored flow training. The final decoder preference
stage keeps the field frozen: its expensive **Decode / score experimental
alternatives** progress bar measures real discrete graph proposals before
the preference updates. It does not yet teach the field which embedding
perturbations produced better reconstructions. Explicit experimental
assimilation is a separate callable, not automatically run by that stage.
Molecular training currently uses the real corpus, not a graded degraded
augmentation corpus. Artificial training includes such augmentation.

## Interleaving learned feasibility with ordinary training

The structural support estimator learns which fragments appear in real
training graphs. It is Boolean, but also returns exact local violation counts.
This is valuable supervision: the unsupported structures are associated
with particular nodes, not merely with a global reject flag.

The optional interleaved policy trains a permutation-equivariant readout
to predict normalized node-local violations from the field's generated node
embeddings and masks.

- Begin with imitation during a configured warm-up.
- Periodically draw proposals under training-batch conditions, decode them
  and measure exact structural violations on the actual graphs.
- Update the feasibility readout on a replay buffer containing generated
  examples, including both feasible and infeasible candidates.
- Freeze the readout while updating the field with imitation losses plus
  its weighted predicted-feasibility penalty. This lets gradients reach
  the continuous node embeddings without differentiating through
  the discrete decoder.
- Select checkpoints on a separate validation partition using measured
  conditioning and feasibility outcomes, rather than relying solely on
  the changing readout's own predictions.

The readout approximates the fixed independent estimator. It is not a
replacement for the evaluation of an actual graph. The standard training
notebooks expose this policy through `FeasibilityLearningSettings`.
The ordinary interleaved loop uses training conditions; new interpolation
and displacement hypotheses are supplied through the distinct explicit
experimental-learning interface.

## Verified graph preferences

A discrete decoder can change several graph relationships when the
continuous node embeddings move only slightly. Consequently, improving
a differentiable condition proxy is not necessarily improving the
realized graph. When an independent condition or scalar score is
observable, an alternative is to sample a small set of counterfactual
reconstructions, identify a better graph, and teach the decoder to
rank that graph above the original at the same generated embeddings.
The preference signal can be proportional to the measured improvement;
ordinary real-graph imitation and a trust term preserve the decoder's
existing knowledge. This is learning from experimentation, not
hard copying of a generated pseudo-label.

The [conditioning fidelity experiments](experiments/conditioning_fidelity.md)
compare hard distillation, learned-proxy feedback and actual verified
preference training. The latter improves conditioning fidelity against
matched imitation and trust-only controls on both tested molecular
panels. It is now enabled in the standard post-field decoder training schedule
through `model.fit_decoder`. Both training notebooks expose the budget and
independent verifier; the artificial notebook uses the actual grammar error.
The molecular study provides evidence for the approach; the general-purpose
production probe schedule and artificial results still require matched
quality evaluations. The method requires an independently observable quality
score; opaque conditions need a supplied verifier. Establishing useful
preferences can cost many graph decodes, so measure that budget separately
from neural optimizer updates.

## Evidence and research questions

The previous matched experiments established that node-local feasibility
guidance can improve inference-time search compared with global violation
counts or Boolean rejection. In one molecular benchmark, node-local repair
met learned support in 243/256 requests, compared with 231/256 using global
counts and 185/256 using Boolean-only guidance. This was measured using an
earlier decoder configuration; it is motivating evidence, not a performance
claim about the clean v5 release.

Experiments on training the field with predicted feasibility gave a promising
but inconclusive improvement over additional matched imitation. A good
teacher can improve a particular candidate without necessarily improving
unassisted held-out generation. Test that claim with the same training steps,
validation rule, initial checkpoint, generation budget and untouched test
queries. Measure independent conditioning fidelity, feasibility, novelty and
time separately.

The full historical white paper, numerical records, hypothesis interpolation
and displacement results are available in the [research archive](https://github.com/fabriziocosta/NodeField/blob/pre-clean-break-20261226/docs/04_experimental_learning.md).
The current release contains the general experimental-learning and
feasibility-supervision algorithms; it does not retain experimental model
variants or their checkpoints.

See [the API](03_api.md#learn-from-experimentation), [architecture](02_architecture.md#learning-from-imitation-and-experimentation),
and [oracle optimization](05_optimization.md).

## Graded counterexamples and per-parameter structural support

A graph with a damaged cycle or unequal-length arms is informative, rather
than simply a negative example to reject. A domain can measure its achieved
structural parameters and supply a quality score for each parameter. In the
one-unit artificial graph case, the observed parameters are mean cycle length,
path length, branching factor, mean arm length and optionally number of cycles.
Intrinsic scores assess elementary cycles, simple chains, and branching
uniformity (one minus normalized entropy of arm lengths). Requested count
and length deviations are separate from intrinsic quality: the same realized
graph must have the same observed conditioning vector regardless of the
hypothesis that produced it.

The optional `ParameterQualityEstimator` assigns named AbstractGraph
decompositions to individual condition coordinates. Fit each decomposition's
positive support **only on pristine training graphs**. Its score is
`1 / (1 + violations / graph_size)`, so new unsupported fragments lower the
quality estimate. A missing fragment need not produce a violation, so the
artificial observer also has an optional shape/presence gate. These are
learned plausibility scores, not exact grammar or physical-validity oracles.

The artificial notebook exposes `QUALITY_MODE="support"` (one quality
coordinate per parameter), `"intrinsic"` (three component-quality
coordinates), and `"off"` (original metadata condition). The default
support mode exposes `DEGRADED_TO_PRISTINE = 3.0` (three degraded examples per pristine graph, 75% of the mixed training set), with configurable
edit counts. `QUALITY_PERTURBATIONS = ("edge_swap", "node_delete")` selects
local endpoint exchange and connected node deletion. `QUALITY_MAX_SWAP_DISTANCE = 4`
requires **both** new edges to span at most four hops in the original graph of
that edit. The exchange preserves degrees and the node/edge inventory; deletion
removes a non-articulation vertex and its incident edges, retaining connectivity
and at least two vertices. Neither operation changes surviving labels. Other
selectable moves are edge relocation, node-label exchange and edge-label change.
For condition-disjoint splits, `QUALITY_EXCLUDE_HELDOUT_BASE = True` rejects
and resamples any counterexample whose measured base parameter tuple is in the
reserved validation or test class set. This preserves the separation of
conditions even when a perturbation happens to produce a different pristine
class; instance-disjoint experiments intentionally do not apply this filter.
Correct and deliberately degraded graphs train the conditional
field, the set-to-context observer and graph-to-condition regressor; the
positive feasibility estimator sees only the original pristine corpus.
All degraded targets are remeasured, never copied from the original
graph's condition. Generation requests ideal qualities by default.

### Evidence at scale

In the [matched-pristine augmentation study](experiments/quality_scaling.md),
both arms retained the same 10,000 pristine training examples. Adding 30,000
local perturbations, with fourfold configured update budgets to approximately
match exposure to pristine graphs, improved independent best-of-eight grammar
error on 102 strictly unseen conditions from **34.20 to 28.43** (−16.9%;
paired 95% CI for the difference [−9.33, −2.07]). Exact grammar recoveries
increased from 3 to 6; mean unsupported fragments fell from 74.76 to 55.15.
The prior fixed-total comparison, replacing 7,500 positives with degraded
graphs, worsened average error. Keep the pristine corpus and add experiments.

At fixed unseen base parameters, raising the requested quality from 0.25 to
1.00 raised mean realized quality from 0.329 to 0.603 in the augmented model.
Both clean and augmented models showed a response, however, and the difference
in their response slopes was not significant. Training time was 14.4 versus
66.7 minutes; a compute-matched clean control is still necessary to isolate
the value of augmentation from the benefit of extra training. This evidence
is for graded imitation on measured counterexamples, not field assimilation
from verified decoder preferences. The latter remains a separate question.
