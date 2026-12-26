# Full component ablation

> **Historical experiment.** The sequential graph-generation implementation
> has been retired. Training commands below refer to the [archived source revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c);
> the linked notebook reads the preserved measurement records.

[Notebook 10](../../../../notebooks/archive/10_component_ablation.ipynb) evaluates the
joint field and constrained graph decoder with three independently toggled
extensions. The encoder, inventory estimator, graph head, decoder and
domain validity / Boolean feasibility decisions are held fixed within each
domain. This is a controlled field-side ablation rather than an end-to-end
refit of the representation and decoder.

## Experimental design

| Factor | Off | On |
|---|---|---|
| A: autoregressive initialization | Ordinary conditional set Transformer | A pretrained orderless mixture Transformer samples node embeddings sequentially; a residual version of the same joint field then revises the entire configuration |
| F: conditioning feedback | No reverse-context loss, no latent projection/correction or graph reranking | Learned reverse-context loss during training, correction of the latent node set at inference, and realized-graph ranking |
| D: outer learning | Continued real-only supervised training | Verified improved actual graphs mixed with 80% real-data replay |

The two D arms start from exactly the same freshly fitted A × F field,
then get a matched nominal update budget, independently restored by
validation. Four frozen fields are evaluated before either continuation.
All eight combinations are evaluated, without choosing a winning model
using test results. D1 requires a teacher objective even in F0:
"feedback off" means feedback is not used by ordinary training and
inference, not that the optional teacher cannot verify improved graphs.

Both domains use the fixed representation, head and planner from the
prior [representation-priority benchmark](../abstractgraph_priority/README.md):
structural AbstractGraph for artificial graphs, NSPPK with a learned
reverse map for molecules. The artificial teacher uses the independent
grammar error and the molecular teacher uses actual NSPPK relative L2.
These are evaluation objectives, not graph construction templates.

The same 3,072 training-only replay graphs in each domain fit the fresh
field (up to 1,200 updates). The conditional mixture fits on the same
examples for 700 additional updates and is frozen. It feeds its samples
into the joint field as a residual initialization; the cache stores
condition-only proposals for the training/validation requests, never real
target embeddings. It is cleared for teacher search and held-out
generation. The extra parameters and cost of the proposal are explicit.
A supplementary matched-width F1 frozen field samples from the same trained
mixture but with an empty prefix at every step, so that earlier draws have no
influence on later draws. This separates sequential dependence from merely
adding a learned stochastic initialization.
Self-distillation uses 96 training-only conditions, two draws and up to
eight local graph scores per decoded request, with up to 120 student
updates. A real-only continuation uses the same optimizer budget and
independent validation. The sequential mixture itself is not fine-tuned
by reflection in this experiment; the joint field is.

Artificial held-out: 51 disjoint parameter classes. Molecular held-out:
64 scaffold-disjoint molecules sampled from the 100-reference panel.
Two fixed generation seeds, four proposal attempts per request, shared
Boolean feasibility gate for molecules. A feedback-free portfolio returns
the first accepted graph rather than choosing with a hidden oracle.
Feedback arms also record the first accepted graph in their ranked
portfolio, allowing a same-candidate-set comparison of ranking. Additional
evaluations remove latent correction and ranking from the feedback-trained
frozen field to isolate training-time versus inference-time feedback.

The primary quality measures are independent grammar error (artificial)
and all-request raw NSPPK cosine (molecular, zero for failed/rejected
requests). Exact unlabeled topology, exact labeled grammar, exact
non-stereochemical molecular identity, accepted and hard-valid counts,
ungated molecular cosine and cost are separate outcomes. Main effects
average paired contrasts for each factor across the four combinations
of the other factors. Query-cluster bootstrap intervals use 2,000
resamples; they account for dependent seeds but not between-training-seed
uncertainty. One independently trained field per configuration is not a
population-level estimate of training stability.

## Reproduction

The study and reporting code are under `src/nodefield/experiments/shared/`.
Run each domain separately, using the locally saved prior study checkpoints.

```bash
python -m nodefield.experiments.shared.component_ablation \
  --checkpoint .artifacts/runs/abstract-priority/20261225T151500/artificial_wide \
  --output .artifacts/runs/component-ablation/artificial \
  --teacher-count 96 --workers 4

python -m nodefield.experiments.shared.component_ablation \
  --checkpoint .artifacts/runs/abstract-priority/20261225T151500/nsppk_learned \
  --output .artifacts/runs/component-ablation/molecular \
  --teacher-count 96 --workers 4 --test-count 64
```

For the independent-sampling companion, repeat the relevant command with
`--independent-control` once the sequential F1 frozen checkpoint exists.
If a fully trained study is interrupted during evaluation,
`--resume-evaluation` uses the recorded settings and saved models to finish
only the missing evaluations. Notebook 10 defaults to reading the executed
reports; use the archived revision to reproduce training.

## Molecular results

128 requests (64 distinct held-out molecules, two seeds), with four
proposals per request.

| A | F | D | Accepted /128 | All-request cosine ↑ | Ungated cosine ↑ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 46 | .3013 | .8332 |
| 0 | 0 | 1 | 48 | .3124 | .8278 |
| 0 | 1 | 0 | 55 | .3566 | .8441 |
| 0 | 1 | 1 | 49 | .3162 | .8415 |
| 1 | 0 | 0 | 42 | .2667 | .8202 |
| 1 | 0 | 1 | 42 | .2681 | .8208 |
| 1 | 1 | 0 | 45 | .2881 | .8339 |
| 1 | 1 | 1 | 56 | .3626 | .8312 |

The factorial mean effects on all-request cosine are:

| Factor | Initial graph effect [95% CI] | Final graph effect [95% CI] |
|---|---:|---:|
| Autoregression | −.0266 [−.0421, −.0147] | −.0252 [−.0877, .0340] |
| Feedback | +.0005 [−.0057, .0070] | +.0437 [−.0179, .1002] |
| Self-distillation | −.0074 [−.0142, −.0021] | +.0116 [−.0238, .0491] |

The first-graph results indicate that neither the sequential initializer nor
reflective learning made the initial molecular proposal more faithful on
average. The full-system configuration has higher final acceptance than
several alternatives, but the uncertainty and interactions do not justify
promoting it to the default. No exact reference molecule was recovered.

The **uncontinued** ordinary field provides a clean feedback comparison:
without feedback .2682 all-request cosine (41/128 accepted); feedback
training only .3499 (54/128); training plus latent correction, without
ranking, .3631 (56/128); full feedback .3644 (56/128). The full vs
feedback-free paired gain is .0963 [95% CI .0021, .1920], and the ungated
gain is .0122 [.0085, .0165]. Most of the improvement in this setting
comes from learning the context objective and the latent correction,
not ranking the four realized graphs.

For the frozen F1 warm starts, sequential versus independently sampled
initializations yielded .3200 versus .2691 all-request cosine. The
difference of .0509 has an interval of −.0512 to .1496; ungated cosine
was .8335 versus .8351. Thus the sequential dependence did not establish a
reliable improvement over an independent learned initialization. Moreover,
the ordinary joint field with feedback reached .3644 (.8441 ungated),
higher than either warm start.

The teacher improved its directly verified training examples and accepted
39–46 of 96 per reflection arm. The validation-selected student did not
consistently improve final molecular generation; the A1F1 reflective arm
had .3626 all-request cosine versus .2881 for its matched real-only
continuation, while A0F1 decreased from .3566 to .3162. Those divergent
effects make a one-number claim for reflection misleading. The preferred
molecular model here remains the ordinary jointly generated field with
feedback, with no mandatory sequential initializer or self-distillation.

## Artificial results

102 requests (51 distinct parameter classes, two seeds), all decoded and
accepted. The requested structural parameters remain unchanged.

| A | F | D | Grammar error ↓ | Exact topology /102 | Exact labeled grammar /102 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 47.98 | 1 | 0 |
| 0 | 0 | 1 | 53.66 | 0 | 0 |
| 0 | 1 | 0 | **42.06** | 2 | 1 |
| 0 | 1 | 1 | 46.32 | 4 | 0 |
| 1 | 0 | 0 | 56.05 | 1 | 0 |
| 1 | 0 | 1 | 59.22 | 0 | 0 |
| 1 | 1 | 0 | 52.08 | 4 | 0 |
| 1 | 1 | 1 | 53.94 | 5 | 0 |

The factorial contrasts below express improvement (positive means lower
grammar error).

| Factor | Initial graph improvement [95% CI] | Final graph improvement [95% CI] |
|---|---:|---:|
| Autoregression | −7.00 [−9.93, −3.89] | −7.82 [−10.50, −5.00] |
| Feedback | +3.64 [1.85, 5.45] | +5.63 [3.33, 7.76] |
| Self-distillation | −2.85 [−4.26, −1.33] | −3.74 [−5.44, −1.88] |

Feedback improves the independent criterion across the factorial on this
panel; the sequential initialization and reflective continuation worsen
mean error. Interactions have intervals that include zero. On the 51
held-out classes, the uncontinued core gives 53.62 without feedback,
47.60 with training feedback only, 48.21 with training plus latent
correction and first-accepted selection, and 46.32 with full feedback.
The final versus feedback-free error difference is −7.29 [−11.51, −2.93].
For the sequential field the corresponding scores are 54.56, 54.53,
53.10 and 49.17. The learned reverse-map correction alone is not
uniformly helpful; actual-graph ranking contributes in the artificial
domain, despite not directly using the independent grammar score.

Sequential vs independent warm starts (F1 frozen) produce 49.17 vs
54.59 independent grammar error, a paired difference of −5.42
[−10.04, −0.96]. So there is evidence that sequential dependence helps
relative to an independently sampled mixture, but it does not beat the
simpler ordinary joint field (46.32). The uncontinued sequential F1
field produces 6/102 exact unlabeled topologies and 2/102 exact labeled
graphs versus 4/102 and 0/102 for the uncontinued ordinary F1 field.
This is a possible diversity/precision trade-off, not a win on the
primary mean error criterion.

Teachers accepted 61–69 of 96 training-only requests, reducing their
mean independently measured grammar errors by 7–9 points. Nevertheless
both ordinary-field reflective continuations restored the starting
checkpoint (best validation step zero), while matched real-only
continuation improved the held-out result. The sequential-field
reflective arms also did not beat their matched controls on mean grammar
error. The teacher's ability to repair a graph is not evidence that
distilling the repair improves the model.

## Cross-domain conclusion

Keep conditioning, a jointly organized node set, the discrete decoder
and modular feedback as the normal architecture. In this controlled
field-side study, feedback is the most consistently beneficial extension.
The tested autoregressive initializer adds complexity and can improve
some outcomes relative to independent sampling, but is not an improvement
over the ordinary joint field on the primary criteria. Reflective
self-distillation is optional: its promising isolated molecular
interaction does not overcome the lack of consistent transfer or the
negative artificial results. These conclusions hold for the tested
training scale, representation, fixed decoder and one trained model per
configuration; they do not rule out better end-to-end sequential learning
or better teacher objectives.

All 26 fitted checkpoints are saved locally under
`.artifacts/runs/component-ablation/20261225T163700/`, with no changes
to the original latest-run pointers. The four compressed per-query
reports and the executed notebook record the complete evaluation,
training histories, confidence intervals, cost accounting and example
graphs. Timing is wall-clock on a shared Mac; some evaluations were run
concurrently, so timings should not be interpreted as isolated latency
benchmarks.
