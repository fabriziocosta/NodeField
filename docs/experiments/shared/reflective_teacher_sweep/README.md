# When reflective search optimizes the wrong notion of intent

This is a **teacher-quality diagnosis**, separate from any student fitting or
held-out generation experiment. It tests whether improving the fitted
condition observer really improves the structure being observed.

## Matched protocol

- Source: the same fitted artificial NodeField checkpoint
  `20261224T234143-2e6314` (SHA-256
  `31ec480ce85948ab155e3dba6ede66b9dba21f1760aaf4f664b3cc4270552014`),
  trained on 154 condition classes. The four-component condition specifies a
  cycle length, path length, number of branching arms and arm length.
- Draw 48 distinct **training** classes from the saved training-class list,
  in order, using NumPy seed 271828. No validation or held-out classes enter
  this study. Teacher seed 9783, three ordinary generator draws (including
  first-draw baseline), inference population batches of 16, one CPU worker
  per arm. Model weights, planner, representation, readout and head stay
  fixed. All recorded initial per-class learned and independent scores match
  across the six arms.
- Compare generic connected fixed-node-count/fixed-edge-count local edits.
  In the relabel arms, untyped slots additionally permit same-size node
  relabeling from the domain's label alphabet; no cycle/path/branch
  construction is supplied. The extra budget counts actual candidate scores
  after the initial draws. Raw attempts also include unsuccessful proposals.
- **Learned objective:** rank actual graphs by the fitted nonlinear
  reverse-map discrepancy; the exact grammar is used only to audit initial
  and final actual graphs.
- **Independent objective:** explicitly give the same generic teacher the
  exact grammar error as its scoring oracle. This is an oracle-assisted
  diagnostic, not evidence of learned-only control. The fitted observer
  still scores the endpoints for comparison.

The underlying observer measures normalized reconstruction error from
re-embedded actual graph-node features. The independent grammar error checks
the actual typed structure, including its cycle, path, branching, connections,
labels and exact membership. Lower is better in both cases, but the two
numbers are in different units.

## Results: same 48 starting conditions

All arms start at mean learned discrepancy **1.4200** and mean independent
grammar error **62.56**. None starts with an exact graph.

| Teacher objective | Relabel | Extra scores / class | Actual objective scores | Raw attempts | Accepted by teacher | Learned discrepancy after | Grammar error after | Grammar improved / worsened |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Learned observer | No | 12 | 720 | 892 | 47/48 | .7374 | 60.52 | 23 / 20 |
| Independent grammar | No | 24 | 1,296 | 1,643 | 43/48 | 1.1680 | 50.71 | 43 / 0 |
| Independent grammar | Yes | 24 | 1,296 | 1,558 | 45/48 | 1.1435 | 48.00 | 45 / 0 |
| Independent grammar | Yes | 48 | 2,448 | 2,928 | 48/48 | 1.1045 | 45.15 | 48 / 0 |
| Learned observer | Yes | 96 | 4,752 | 5,594 | 48/48 | **.2440** | **73.50** | 12 / 35 |
| Independent grammar | Yes | 96 | 4,752 | 5,694 | 48/48 | 1.0808 | **41.58** | 48 / 0 |

The remaining classes in the last column tied. All six arms ended with
**0/48 exact grammar matches**. Objective scores include the three initial
draws and successful local scores; diagnostic endpoint scores from the other
measure are separate. Recorded wall times (21–36 seconds) arose while arms
ran concurrently, and are descriptive rather than a speed benchmark.

### Interpretation

At the same 96-score local budget and the same generic node-relabel freedom,
the learned teacher reduces its own error by **82.8%** while increasing the
actual grammar error by **17.5%**. It accepts every candidate pair despite
35 of 48 becoming structurally worse. The independent teacher instead
reduces grammar error by **33.5%**, improves all 48 and worsens none, with
a much smaller improvement in the learned measure.

This shows the danger of **optimizing an imperfect observer off its
training distribution**: a better score in the learned feedback loop can
mean a worse graph. Increasing search effort is not the solution to an
unreliable objective. The comparison against independent grammar scoring at
the same 96-score budget isolates that reliability issue. The lower-budget
learned arm is useful for diagnosis, but comparing it directly with the
96-score learned arm also changes the available label edits.

With the independent teacher, same-size relabeling helps at budget 24 and
increasing the budget 24 → 48 → 96 progressively reduces real grammar error.
Yet absence of exact recoveries indicates that even those teachers remain
far from the requested structural family. Distillation of such outputs
cannot automatically be expected to improve the generator.

This is **not** a held-out generalization result and makes no claim of
student improvement. It measures the potential training examples that a
reflective loop could choose. A stronger structural observer and more
effective generic edit proposals remain important for the artificial case.

## Reproduce and inspect

The [raw per-class records](teacher_sweep.json) are the original six-arm
measurements, including the complete ordered panel, both initial/final
discrepancies, accepted flags, raw proposal counts, scored-candidate counts,
source checksum and seeds. The original measurement retained scores, not
graph identities; equality of starting conditions and endpoint baseline
scores is verified, but this alone is not a proof of identical graph
identity across solver runs.

From the repository root, using the saved pinned model and py312:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m nodefield.experiments.shared.reflection_teacher_sweep \
  --checkpoint .artifacts/runs/artificial/20261224T234143-2e6314/model.pkl \
  --output /tmp/reflective_teacher_sweep.json
```

The experiment reloads the same checkpoint for every arm, asserts that its
proposer is unchanged, and stops before student training. To inspect the
actual graph realizations as well as scores, add `--include-graphs`. One
or more `--arm` options can select individual arms for a quick check. The
runner verifies the source model checksum unless another checkpoint is
explicitly marked as exploratory. Numerical and solver replay can vary
slightly on other hardware.

A full replay of the learned relabel96 arm through this entry point reproduced
all 48 original per-class rows exactly, including both errors, acceptance
flags, scored-candidate counts and raw attempts (wall time changed to 38 s).

## Does a richer concrete conditioning description resolve the ambiguity?

A further matched diagnostic keeps the same four-parameter generator and
initial proposals. For each of the same 48 training classes, construct one
valid labeled reference graph with independent seed 20261225. Sum its raw
rooted NSPPK rows before the fitted SVD; use the resulting exact concrete
descriptor, rather than a learned four-parameter readout or grammar error,
as the external teacher objective. The same 96-score budget and generic
same-size relabeling apply. All 48 reference graphs satisfy the requested
grammar. No generator weights are fitted or reference descriptors supplied
to its initial proposal.

| Teacher objective | Actual grammar before → after | Learned proxy before → after | Concrete NSPPK squared relative error before → after |
|---|---:|---:|---:|
| Rich exact reference NSPPK | 62.56 → 68.50 | 1.420 → 1.079 | .3364 → .1627 |

All 48 teacher pairs were accepted by the concrete descriptor, with 4,752
score evaluations and 5,661 raw attempts. Actual grammar improved in 16
cases and worsened in 31; none was exact. The recorded initial proxy and
grammar scores match the preceding sweep in all 48 cases. Optimizing the
richer, exact descriptor of a legal reference cut that particular error
by 51.6%, but the abstract structural error increased 9.5%.

This control does **not** retrain the generator with a high-dimensional
condition. It separates the specificity of the *teacher feedback* from
the architecture. A descriptor's proximity need not correspond to
membership in a sharply defined structural grammar, which is one reason
just adding dimensions or switching to an exact descriptor is not a
complete solution.

Reproduce using the same pinned checkpoint:
```bash
python -m nodefield.experiments.shared.reflection_rich_feedback \
  --checkpoint "$CHECKPOINT" --output rich_feedback.json \
  --original-sweep docs/experiments/shared/reflective_teacher_sweep/teacher_sweep.json
```
Full measured rows and concrete reference graphs:
[rich_descriptor_feedback.json.gz](rich_descriptor_feedback.json.gz).
