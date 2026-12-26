# End-to-end gradient through autoregressive proposals

> **Historical experiment.** The sequential graph-generation implementation
> has been retired. Training commands below refer to the [archived source revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c);
> the linked notebook reads the preserved measurement records.

[Notebook 11](../../../../notebooks/archive/11_end_to_end_proposal.ipynb) investigates
whether an autoregressive initializer improves after the shared node, graph
and context losses are allowed to train it. The previous
[full ablation](../component_ablation/README.md) used a separately fitted
and frozen mixture Transformer; the sampled nodes had no differentiable
path back into that network.

## Mechanism

At each sequential step, the existing permutation-invariant
`ConditionalMixtureProposal` computes mixture logits using only the
condition, planned inventory and previously sampled node embeddings. A
Gumbel-max draw selects a single actual Gaussian component during the
forward pass; a straight-through softmax at temperature 0.8 supplies a
surrogate derivative for the categorical choice. The Gaussian sample is
reparameterized via its center, scale and independent noise. The sampled
prefix remains attached to the computation graph, so a later decision can
affect the earlier ones through backpropagation. The prefix-only attention
computation preserves the original masked full-context model's logits
while avoiding attention over the entire padded suffix on each step.

The existing residual joint field sees the generated embeddings and
corrects them collectively. During training the usual node matching,
typed graph-head and reverse-context objectives are evaluated after the
field; gradients can now reach the gate, prefix encoder, query encoder,
Transformer, centers and scales of the sequential proposal. The graph
head and context interpreter remain frozen but differentiable with
respect to their inputs. The **discrete graph decoder is still outside
the gradient path**; actual graph scores remain held-out evaluation
criteria.

The straight-through estimator is biased, but its hard forward pass
retains actual component sampling rather than averaging all components
into a potentially unrealistic embedding. Ordinary inference deliberately
retains the original hard sampling method. Existing frozen checkpoints
are unchanged unless proposal training is explicitly configured.

## Matched experiment

The uncontinued ordinary joint field and hybrid sequential field from the
full component ablation are the starting points. Their original results
are retained under `joint_start` and `mixture_start`.

| Arm | Initialization | Parameters optimized |
|---|---|---|
| joint_only | Ordinary F1 joint field | Joint field |
| frozen_mixture | A1F1 sequentially initialized field | Joint field, frozen mixture |
| end_to_end | Same A1F1 checkpoint | Joint field and autoregressive mixture |
| context_balanced | Same A1F1 checkpoint | Joint field and AR mixture, with an enlarged AR-only context gradient |

Each arm has up to 240 updates, batch 24, field LR 1e-4, AR LR 5e-5,
clipped gradient norm 2 and validation every 40 steps. The frozen mixture
control uses the same hard-forward straight-through sampling policy as
the trainable arm but freezes every autoregressive parameter. Training
examples, initial states, loss weights, random seed schedule, validation
protocol, and inference budget are fixed. The starting weights are
eligible for restoration; validation seeds are fixed independently of
training. The mixture's ordinary NLL pretraining and the original joint
field's fit were performed before these continuations.

The node encoders, conditioning vectors, planner, fitted context reader,
typed graph head, discrete decoder and molecular Boolean feasibility gate
are unchanged within each domain. The tests reuse the exact panel from
Notebook 10: 51 artificial conditions and 64 scaffold-held-out ZINC
molecules, two evaluation seeds and four draws per request. Independent
grammar error and actual raw NSPPK cosine are reported, with exact
topology/label, feasibility and initial-vs-final results.

The supplementary context-balanced arm is calibrated **without test
outcomes**: use the isolated gradients on the first training batch and
target an AR-only weighted context-gradient norm equal to one half of the
weighted graph-gradient norm. A constant multiplier is limited to
[1, 1000]. The field receives its standard objective gradient, and all
parameters still share the same clipping rule. This deliberately changes
the relative AR task gradient, not the shared objective for the field.
It is included because the standard weighted context gradient was much
smaller than the weighted graph gradient, especially for molecules.

The comparison is a test of continued joint learning from the existing
hybrid, not of end-to-end training from scratch, unconstrained parameter
capacity, or a new autoregressive architecture. Confidence intervals are
query-cluster bootstraps of the two-seed test panel; they do not estimate
variation over independently fitted training seeds.

## Reproduction

```bash
python -m nodefield.experiments.shared.end_to_end_proposal \
  --checkpoints .artifacts/runs/component-ablation/20261225T163700/artificial \
  --source-report docs/experiments/shared/component_ablation/artificial.json.gz \
  --output .artifacts/runs/end-to-end-proposal/artificial \
  --steps 240 --batch-size 24 --workers 4
```

Repeat for the molecular directory and report. After the main run has
written its training report, repeat with `--balance-context` for the
supplementary arm. Notebook 11 defaults to reading saved measured outputs;
use the archived revision to reproduce training.

## Gradient verification

The following are L2 norms of the isolated gradients on the same initial
training batch used for calibrating the supplementary arm. Raw context
gradient is nonzero in both domains. The frozen mixture has exactly zero
AR gradients and zero parameter displacement.

| Domain | Loss | Raw AR gradient | Raw field gradient | Weighted AR gradient |
|---|---|---:|---:|---:|
| Artificial | Node | .02496 | .24274 | .02496 |
| Artificial | Graph | 4.59392 | 6.94874 | .16079 |
| Artificial | Context | 2.11792 | 18.05511 | .01059 |
| Molecular | Node | .08703 | .60666 | .08703 |
| Molecular | Graph | 3.73967 | 18.57700 | .13089 |
| Molecular | Context | .04141 | .99895 | .000207 |

All three objectives reach the AR gate, prefix encoder, query encoder,
Transformer, Gaussian centers and scales. The parameter L2 displacement
after restoring the best validation model was .408 for artificial and
.436 for molecular end-to-end proposals (zero for both frozen controls).
This establishes the differentiable learning path, rather than merely
establishing that the code instantiates an autoregressive module.

The weighted context gradient is about 15 times smaller than the weighted
graph gradient for artificial graphs and about 632 times smaller for
molecules. The training-batch-calibrated AR-only multipliers for the
additional control are 7.592 and 316.061, respectively. Gradient norms
are isolated contributions; the total gradient is their vector sum, so
these are not additive measures of the update.

## Molecular held-out results

128 requests (64 distinct molecules, two fixed seeds), four draws each.

| Arm | Accepted /128 | All-request cosine ↑ | Ungated cosine ↑ |
|---|---:|---:|---:|
| Joint start | 56 | .3644 | .8441 |
| Mixture start | 50 | .3200 | .8335 |
| Joint continuation | 49 | .3183 | .8416 |
| Frozen-mixture continuation | 53 | .3382 | .8325 |
| End-to-end continuation | 50 | .3247 | .8332 |
| AR-only context-balanced | 43 | .2767 | .8356 |

End-to-end minus frozen-mixture all-request cosine is −.0135
[paired 95% query-bootstrap interval −.1042, .0882]; the ungated
difference is +.0006 [−.0024, .0039]. The ordinary joint continuation
retains better ungated cosine than end-to-end by .0084
[.0034, .0132]. A discrepancy in all-request scores largely reflects
different Boolean feasibility coverage; no exact unseen target was
reconstructed by these variants.

Strengthening the AR-only context gradient increases ungated cosine
by .0025 relative to ordinary end-to-end training
[−.0015, .0064], but decreases all-request cosine by .0480
[−.1472, .0563] and returns only 43 instead of 50 feasible requests.
The stronger context signal does improve supervised validation loss
(.6825 vs .6884 for end-to-end and .6889 for frozen), yet does not establish
better held-out generation or feasible coverage. This specifically
challenges the hypothesis that a small context gradient alone explains the
sequential initializer's poor performance.

## Artificial held-out results

102 requests (51 distinct conditions, two fixed seeds), four draws each;
all decoded.

| Arm | Independent grammar error ↓ | Exact unlabeled topology /102 | Exact labeled grammar /102 |
|---|---:|---:|---:|
| Joint start | 46.32 | 4 | 0 |
| Mixture start | 49.17 | 6 | 2 |
| Joint continuation | **43.91** | 1 | 0 |
| Frozen-mixture continuation | 53.57 | 1 | 0 |
| End-to-end continuation | 52.05 | 5 | 0 |
| AR-only context-balanced | 49.50 | 0 | 0 |

End-to-end minus frozen-mixture grammar error was −1.52 [95% interval
−5.50, 2.46], an improvement that is not reliable on the test panel.
The trainable initializer still decodes graphs with 8.14 [3.19, 13.02]
more grammar error than the ordinary joint continuation.

Balancing the context gradient improves the mean grammar error of
the hybrid to 49.50, a paired −4.07 [−8.25, −0.14] versus the frozen
mixture. Its improvement over the standard end-to-end system is
−2.55 [−6.24, 1.00], with an interval including zero. It also loses
the exact topology recoveries of the end-to-end model and still trails
the ordinary joint continuation by 5.59 [1.37, 9.77] grammar error.
The stronger condition signal thus partially helps the hybrid on the
mean structural criterion but does not establish an improvement over
the simpler architecture.

## Validation and the current architectural interpretation

The ordinary field already starts with much lower validation objective
than the hybrid on each domain: .0954 vs .1681 (artificial),
.5599 vs .7189 (molecular). End-to-end gradients reduced the hybrid
validation objective to .1544 and .6884, compared with .1550 and .6889
for the frozen-mixture continuation. The best ordinary joint validation
objectives were .0894 and .5439. Despite successful parameter updates,
the extra initialization imposes a reconstruction burden on the field
that is not eliminated by this amount of joint fine-tuning.

These results distinguish three issues:

1. **Gradient connectivity.** This was a genuine limitation of the
   frozen proposal, and has now been addressed and verified.
2. **Relative gradient strength.** Context gradients entering the AR
   module are weak under ordinary weighting. Increasing their influence
   can improve some hybrid metrics, but the feasibility and exact topology
   tradeoffs mean it is not a general solution.
3. **The quality of the initialization itself.** A joint Transformer can
   produce a coherent collection directly. A noisy sequential mixture
   is not necessarily a useful inductive bias or warm start, even when
   both modules can learn together. The tested hybrid starts with a
   worse objective and does not close the gap in 240 matched updates.
   This remains a hypothesis about the mechanism, not proof that any
   autoregressive architecture must fail.

Keep the plain joint field with feedback as the normal generation method.
The differentiated sequential variant is now available experimentally and
can be improved without changing the rest of the pipeline. A subsequent
study could fit the hybrid jointly from an earlier initialization with
more data and a learned gating mechanism that lets the field ignore
unhelpful proposed nodes. This study tests matched continuation of the
existing hybrid, not that larger training experiment.

The four compressed reports include measured gradients, validation
histories, parameter changes, timings and per-request graph outcomes.
All eight continuation checkpoints are saved separately under
`.artifacts/runs/end-to-end-proposal/20261225T171100/` on the Mac; previous
latest pointers are unchanged.
