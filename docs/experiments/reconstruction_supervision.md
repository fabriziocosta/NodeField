# Does stronger graph reconstruction supervision improve the field?

See the executed [reconstruction supervision notebook](../../notebooks/experiments/02_reconstruction_supervision.ipynb).

## Protocol and result

Frozen trained representations, head, context readout, planner and decoder.
Continue the same starting field for 400 updates at learning rate 0.0002
and batch size 128, using 4,096 training molecules or all 1,000 training
artificial graphs. Compare graph-loss weights 0.035 (matched continuation
control), 0.2 and 1.0; disable experimental learning for every arm, and hold
all other training options fixed. The original model is a zero-update
reference, not the equal-training-effort control. Independent validation
and test each have 64 requests, one raw draw per request, seed 291. Saved
checkpoints and splits are the same as the earlier [error-source study](error_sources.md).

| Model | Molecular validation L2 ↓ | Molecular test L2 ↓ | Molecular test feasible | Artificial validation grammar error ↓ | Artificial test grammar error ↓ | Artificial test exact topology |
|---|---:|---:|---:|---:|---:|---:|
| Saved | 0.579 | 0.601 | 8/64 | 13.766 | 13.875 | 25/64 |
| Matched continuation, 0.035 | 0.577 | 0.586 | 6/64 | 12.516 | 11.453 | 26/64 |
| Weight 0.2 | 0.575 | 0.584 | 8/64 | 12.781 | 10.812 | 29/64 |
| Weight 1.0 | 0.587 | 0.592 | 12/64 | 13.984 | 12.828 | 25/64 |

The validation-selected weight is 0.2 for molecular fidelity and the original
0.035 for artificial grammar error. The 0.2 artificial test improvement is
exploratory, not an independently validated gain. Strengthening supervision can
shift the quality/feasibility tradeoff, but it does not close the major
real-embedding versus generated-embedding performance gap.

The graph coefficient alone is misleading. The actually measured weighted
graph gradient norm divided by the node gradient norm is 0.57–0.64 for
molecules and 1.29–2.04 for artificial graphs in the first three replay
batches. Thus graph supervision already contributes strongly; for artificial
graphs it is larger than the node MSE gradient. The loss gradients are nearly
orthogonal for molecules (cosine −0.007 to 0.077), and mildly aligned for
artificial graphs (0.18–0.26).

We retain the previous defaults. A more promising change is to learn a
conditional distribution of coherent node sets rather than optimize a
largely regression-based point estimate more aggressively.
