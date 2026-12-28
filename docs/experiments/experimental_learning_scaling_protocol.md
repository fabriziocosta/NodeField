# Sequential experimental-learning scaling protocol

The short-budget component ablation did not establish a consistent additional
benefit from interleaved feasibility learning or verified decoder preferences.
This follow-up isolates both effects in a matched factorial design, including
a decoder control with the same number of extra optimizer updates but only
imitation supervision.

## Scale ladder

| Rung | Molecular training | Artificial pristine | Artificial degraded | Anchor updates | Flow updates | Preference examples / updates |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,096 | 2,048 | 6,144 | 1,600 | 1,200 | 384 / 200 |
| 1 | 8,192 | 4,096 | 12,288 | 3,200 | 2,400 | 768 / 400 |
| 2 | 16,384 | 8,192 | 24,576 | 6,400 | 4,800 | 1,536 / 800 |

Continue doubling on inconclusive evidence, subject to available examples and
the experimental compute window. Double the head, adaptation and
representation-fitting sample budgets too, to avoid comparing larger corpora
at progressively lower exposure. Keep the decomposition, minimum fragment
support (3), optimizer settings, capacity and train/validation/test partition
fixed. In each rung, all arms share exactly the same data and initial weights;
repeat on another seed when feasible. Do not select hyperparameters on the
test set. For the molecular split, enlarge the test cohort by adding distinct
scaffold-held-out references to the existing cohort. For artificial graphs,
keep every unseen parameter combination; further specimens of an already
held-out condition are not new independent conditions. Bootstrap at the
condition level in that case.

## Comparisons and interpretation

Raw generated graphs are evaluated before any feasibility gate, repairs or
best-of-many acceptance can mask the effect of training. Primary comparisons:

- Interleaved feasibility learning: reduction of independent structural
  support violations and improvement in raw support, with no meaningful
  degradation of actual condition fidelity. Check the anchor and the final
  adapted model separately.
- Verified preferences: improvement of independent best-of-four condition
  error over the extra-imitation control, with no meaningful deterioration of
  support/validity. Compare with the unchanged decoder as a secondary control.
- Interaction: compare the preference improvement when feasibility learning
  is enabled and disabled.

Use per-query paired bootstrap intervals and disclose decoded coverage,
diversity, training and evaluation cost. For a practical decision, use a 5%
relative change in mean best-of-four condition error, a 5 percentage-point
change in support/validity rate, and a 10% relative change in mean violations
as reference margins. Small effects entirely within the relevant margins are
practically equivalent, not unresolved forever. An interval spanning both
a practically important improvement and its absence is inconclusive.
Mixed trade-offs should be reported, not hidden by a single composite score.

Repeated looks at the same test data are exploratory; an isolated nominal
95% interval excluding zero is not a confirmatory stopping rule. Require
consistent evidence on a separate seed or independently sampled held-out
cohort before declaring a benefit, or report the result as provisional.
If the compute window ends before a complete larger rung, preserve the
completed comparisons and state which rung remains unfinished.

## Runner

`experimental_learning_factorial.py` and
`experimental_learning_summary.py` in `notebooks/src/nodefield_notebooks`
produce stage checkpoints, independent raw-draw metrics, and paired
contrasts. Pass the next rung's training counts, head/anchor/flow/adaptation
steps, preference example/update counts, representation examples and larger
test/validation counts explicitly. Use a new output directory for each rung.
