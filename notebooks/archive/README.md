# Archived notebooks

Historical research notebooks and superseded workflows, retained with their
original saved results and numbered names. They are not maintained entry
points; some require old model checkpoints, datasets or code revisions.
The historical implementations and their corresponding regression tests
are archived in [commit bcc8eb0](https://github.com/fabriziocosta/NodeField/tree/bcc8eb0bc608b22aef18fd51e9e5ddf20b688829).
To rerun an old experiment, use that revision in a separate Git worktree.
The current installed package contains only maintained workflows and
trusted fitted-checkpoint compatibility.

The five current notebooks are listed in [the notebook index](../README.md).
The independent numerical records and protocols remain in
[experiment reports](../../docs/experiments/README.md).

## Shared and cross-domain studies

- [Setup](00_setup.ipynb)
- [Shared pipeline](01_shared_pipeline.ipynb)
- [Artificial conditioning](02_artificial_conditioning.ipynb)
- [Molecular conditioning](03_molecular_conditioning.ipynb)
- [Molecular interpolation](04_molecular_interpolation.ipynb)
- [Molecular scaling](05_molecular_scaling.ipynb)
- [Oracle optimization (all examples)](06_oracle_optimization.ipynb)
- [Learning from experimentation](07_experimental_learning.ipynb)
- [AbstractGraph structural priors](08_abstract_structure_conditioning.ipynb)
- [Representation priorities](09_abstractgraph_priority.ipynb)
- [Component ablation](10_component_ablation.ipynb)
- [End-to-end autoregressive proposal](11_end_to_end_proposal.ipynb)
- [Feasibility experimentation](12_feasibility_experimentation.ipynb)

## Domain-specific studies

- [Artificial diagnostics](artificial/): parameter matching, reconstruction, overfitting.
- [Molecular diagnostics and historical workflows](molecular/): preparation, streaming training, feasibility evaluation, needle search, PCA/CMA-ES and Pareto experiments.

The current molecular training notebook supports streaming directly.
For older retired generators, see [the historical revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c).
