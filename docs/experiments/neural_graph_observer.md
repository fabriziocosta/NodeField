# Neural graph-to-condition observer

December 27, 2026. Matched comparison of a 128-tree random forest and the
native four-hidden-layer residual MLP (width 256, dropout 0.1, AdamW, standardized
targets, patience 20, best-checkpoint restoration). Both received the same
unprojected 5,120-dimensional graph moments from the AbstractGraph node
decomposition and the same measured ten-dimensional targets: five actual
structural parameters and five parameter-specific support/shape grades.
The 4,620 training pairs comprise 3,696 pristine cases and 924 independently
measured generated counterexamples. Neither observer used the external
validation/test sets for fitting. The MLP used an internal condition-grouped
validation split, restored epoch 1, and stopped after epoch 21; the forest used
the full supplied training matrix.

Each external split contains 51 requested base conditions with eight fixed
decoded graphs per condition. Ranking uses the same standardized squared
condition discrepancy for both observers. The actual grammar error and
feasibility counts independently evaluate the selected graph. Some realized
training counterexamples overlap requested evaluation base classes, so the
strict audit removes these entire requests (47 validation, 41 test). This is
an audit of **requested base conditions**, not a claim that every realized
candidate is a novel graph or realized condition.

## Test results

| Measure | Forest | Residual MLP |
|---|---:|---:|
| Parameter MAE, all 408 candidates | 1.231 | 1.249 |
| Grade MAE, all 408 candidates | 0.249 | 0.222 |
| Selected grammar error, 51 queries | 29.41 | 29.90 |
| Exact selected, 51 queries | 8 | 8 |
| Feasible selected, 51 queries | 20 | 21 |
| Mean violations of selected graphs | 28.08 | 20.59 |
| Strict 41-query parameter MAE | 1.171 | 1.198 |
| Strict 41-query grade MAE | 0.231 | 0.217 |
| Strict selected grammar error | 30.07 | 32.17 |
| Strict exact selected | 6 | 6 |
| Strict feasible selected | 16 | 16 |
| Strict mean violations | 30.15 | 23.15 |

The paired query bootstrap 95% interval for MLP minus forest grammar error is
[-3.00, 3.96] on all 51 and [-1.07, 5.56] on the strict subset. Validation
favored the forest for grammar ranking (strict difference +3.15,
95% interval [0.87, 5.72]). The MLP predicts grades better and selects graphs
with fewer violations, but there is no demonstrated improvement in structural
parameter fidelity or exact recovery. The early best epoch suggests investigating
regularization, balanced graded examples and validation composition rather than
simply training longer. On this Mac, CPU fit took 5.12 s (forest) and 6.96 s
(MLP), excluding shared feature extraction. Batched prediction of 408 test
feature rows took 11.8 ms and 5.4 ms, respectively; single-run timings under
concurrent workloads are illustrative.

## Reproduce

From the repository root, with the original experiment artifacts present:

```python
from nodefield_notebooks.quality_observer_study import (
    neural_observer_study, audit_neural_observer_split,
)

root = ".artifacts/experiments"
manifest = f"{root}/conditional_flow_disjoint/base/manifest.json"
pool = f"{root}/graph_condition/refinement_disjoint"
output = f"{root}/graph_condition/neural_observer"
neural_observer_study(
    f"{root}/conditional_flow_disjoint_head/anchored_flow.pkl",
    manifest, pool, output, workers=4,
)
audit_neural_observer_split(manifest, pool, output)
```

Use `PYTHONPATH=notebooks/src:src` when running outside the notebooks.
The core neural implementation is in `src/nodefield/context/graph_condition_mlp.py`.
