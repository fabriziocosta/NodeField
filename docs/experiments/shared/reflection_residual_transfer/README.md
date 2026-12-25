# Distill a graph correction as a residual direction

This experimental student target addresses a possible mismatch between a
generator's latent proposal and the actual graph obtained by decoding it.
Ordinary reflective distillation uses the re-embedded corrected graph as
the positive node target. A residual alternative preserves the proposal's
latent position and transfers the observed improvement.

For the initial proposed node set `z0`, the initial decoded graph `g0`,
and its verified improvement `g1`, obtain actual node representations
`E(g0)` and `E(g1)` using the frozen fitted encoder. Hungarian-match
each actual set **independently** to the same proposal `z0`, giving aligned
sets `x0` and `x1`. Train on

```text
z_teacher = z0 + beta * (x1 - x0)
```

The corrected graph's actual labels and adjacency matrices are aligned to
the same positive rows. Padding remains zero. For molecular sum-conditioned
NodeField, project the additive block back onto the original requested
condition's exact sum, so the residual cannot violate that continuous
conservation constraint. No new graph search or oracle information is
introduced. The real replay and existing frozen-head graph loss remain
unchanged. The experiment-only implementation is
[`reflection_residual_transfer.py`](../../../../src/nodefield/experiments/shared/reflection_residual_transfer.py);
it is not a new generation default.

## Molecular development comparison (validation only)

Same 13,722-training-molecule checkpoint `20261225T013706-48e207` and
same previously generated 512-condition teacher cache used by the
[molecular reflective-learning study](../reflective_learning/README.md).
Both residual strengths use **the exact 84 accepted pairs** of the
`reflective_quality` arm after its real relative-gain and maximum-error
filter. They use the same 3,072 real replay molecules, 200 optimizer
updates, learning rate .00005, batch 64, 80% real replay, supervised
validation checkpoint restoration, and identical 32 validation queries,
seed 7431 and four candidate draws. No held-out queries were evaluated for
this standalone validation comparison.

| Target | Accepted final requests /32 | Final gated cosine, all 32 | Final relative L2, valid only | Final ungated cosine | Initial cosine |
|---|---:|---:|---:|---:|---:|
| Original unchanged generator | 14 | .372184 | .568525 | — | .842114 |
| Ordinary quality-filtered reflective teacher | 16 | .426968 | .562595 | **.860061** | **.846818** |
| Residual teacher, beta=.5 | **17** | **.455824** | **.544090** | .857629 | .845752 |
| Residual teacher, beta=1 | 14 | .371248 | .588712 | .852617 | .845879 |

Gated cosine assigns zero to requests for which no feasible final
candidate is returned; valid-only relative L2 excludes those failures.
Hence the first two final columns combine feasibility and fidelity, and
valid-only errors compare potentially different successful subset sizes.
The ungated four-draw metric is an important separate reconstruction
check. Raw initial graph validity was 32/32 in all arms.

The verified actual node correction had mean graph-balanced RMS .9621.
Residual transfer produced effective RMS shifts .4641 and .9281 for half
and full strength after exact sum projection. Both ran 200 updates; the
selected supervised validation checkpoints were step 150 for the ordinary
quality teacher and half residual, and step 50 for the full residual.
The supervised validation objective was .48579 initially and .47311,
.47169, .47485 respectively after restoring these selected states.

Half-strength transfer is a promising **development** result for feasible
conditional generation: one extra feasible validation request and lower
accepted-graph discrepancy than the ordinary teacher, at matched student
budget. It does not improve ungated reconstruction over that teacher.
Full residual transfer is worse, consistent with overcorrection when the
actual graph's feature direction is applied too strongly to a latent
proposal. This 32-condition exploratory comparison is not sufficient to
establish generalization or select a new default without separate
held-out evidence.

## Reproduce

The [standalone raw validation report](molecular_validation.json.gz)
contains both arms' optimizer histories, teacher diagnostics and graph
measurements. It reuses the trusted local teacher cache and study protocol
from the previous experiment (the exact source checkpoint remains frozen
until student-only training):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m nodefield.experiments.shared.reflection_residual_transfer \
  --checkpoint .artifacts/runs/molecular-memory/20261225T013706-48e207 \
  --source-report /tmp/reflect_mol_dev.json.gz \
  --teacher-cache /tmp/reflect_dev_models/molecular/verified_teacher.pkl \
  --output /tmp/reflect_mol_residual_dev.json.gz \
  --save-dir /tmp/reflect_dev_models
```

The command evaluates only the source protocol's validation partition. It
does not modify the original study report or use the held-out test panel.
