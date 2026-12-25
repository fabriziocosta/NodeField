# Experiments

The [numbered notebooks](../../notebooks/README.md) form the recommended
reading sequence: setup, shared pipeline, artificial conditioning, molecular
conditioning, molecular interpolation, scaling, oracle optimization and
experimental learning.

## Measured results

- **Feasibility-guided experimentation:** [molecular hypothesis exploration and localized support feedback](molecular/feasibility_experimentation/README.md), [Notebook 12](../../notebooks/12_feasibility_experimentation.ipynb).

- **End-to-end autoregressive learning:** [controlled gradient-flow experiment](shared/end_to_end_proposal/README.md), [Notebook 11](../../notebooks/11_end_to_end_proposal.ipynb).

- **Full component ablation:** [matched factorial study](shared/component_ablation/README.md), [Notebook 10](../../notebooks/10_component_ablation.ipynb).

- **Representation priorities:** [wide artificial and matched molecular comparison](shared/abstractgraph_priority/README.md), [Notebook 09](../../notebooks/09_abstractgraph_priority.ipynb).

- **Structural priors and opaque context:** [observer/data scaling, generated-error calibration, AbstractGraph decomposition and matched node-transformer replacement](shared/reflective_observer_diagnostics/README.md), [Notebook 08](../../notebooks/08_abstract_structure_conditioning.ipynb).

- **Shared:** [reverse conditioning](shared/condition_reverse_mapping/README.md),
  [direct/learned/hybrid feedback](shared/modular_condition_feedback/README.md),
  [refactor equivalence](shared/shared_pipeline_refactor/manifest.json),
  [oracle optimization](shared/oracle_optimization/README.md),
  [experimental learning: historical correction-only studies](shared/reflective_learning/README.md),
  [teacher observer sweep](shared/reflective_teacher_sweep/README.md),
  [residual transfer ablation](shared/reflection_residual_transfer/README.md).
- **Artificial:** [joint-set conditioning](artificial/artificial_joint_set/README.md),
  [grammar generation](artificial/ARTIFICIAL_GRAMMAR_EXPERIMENT.md).
- **Molecular:** [vector-only generation](molecular/molecular_nsppk_conditioning/README.md),
  [joint-set realizability](molecular/JOINT_SET_REALIZABILITY.md),
  [algorithm comparison](molecular/MOLECULAR_ALGORITHMS.md),
  [scaling](molecular/molecular_size_scaling/README.md),
  [reflective interpolation](molecular/reflective_interpolation/),
  [larger molecular checkpoint](molecular/reflective_latest_molecular/).

Each domain folder contains the original detailed study reports, numerical
tables and validation records. Each study records its own data split, budget
and metrics; do not compare incompatible protocols as matched experiments.

The [molecular notebooks](../../notebooks/molecular/) contain data preparation, shared joint-set training (in-memory/streaming),
generation and evaluation workflows. [Notebook 06](../../notebooks/molecular/06_needle_in_haystack.ipynb) tests oracle-guided synthesis against deliberately hidden nearest neighbors. [Notebook 07](../../notebooks/molecular/07_pca_cma_needle_search.ipynb) tests PCA-constrained CMA-ES and matched search controls. [Notebook 08](../../notebooks/molecular/08_needle_search_pareto.ipynb) studies the query/time/accuracy Pareto frontier with persistent variable graph edits. The [artificial notebooks](../../notebooks/artificial/)
cover their equivalents. Earlier generator notebooks are in
[Git history](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments).

Local data and trained weights stay outside version control in `.artifacts/`.
The sequential, stationary-score, recurrent-energy and autonomous campaign
generators have been retired. Their source, tests and original notebooks
remain at [the archived revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c). The numbered ablation notebooks
10 and 11 remain as executed measurement viewers, not training entry points
for retired models. Historical reports below may contain commands and
interface names that were valid at their original revision.

For new development: [architecture](../ARCHITECTURE.md) and [API](../API.md).
See [retired experiments](retired_drivers.md) for archival/reproduction guidance.
