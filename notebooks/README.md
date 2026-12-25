# Notebooks

Read in order, using the py312 kernel:

1. [00 – Setup](00_setup.ipynb)
2. [01 – Shared pipeline](01_shared_pipeline.ipynb)
3. [02 – Artificial conditioning](02_artificial_conditioning.ipynb)
4. [03 – Molecular conditioning](03_molecular_conditioning.ipynb)
5. [04 – Molecular interpolation](04_molecular_interpolation.ipynb)
6. [05 – Molecular scaling](05_molecular_scaling.ipynb)
7. [06 – Oracle optimization](06_oracle_optimization.ipynb): optimize arbitrary graph scores with one public API in both domains.
8. [07 – Learning from experimentation](07_experimental_learning.ipynb): interleave imitation with verified experiments; historical correction-only ablations.
9. [08 – AbstractGraph structural priors](08_abstract_structure_conditioning.ipynb): specified node transformers, learned opaque conditioning, and matched representation comparison.
10. [09 – Prioritize the node representation](09_abstractgraph_priority.ipynb): full-size artificial and matched molecular comparisons.
11. [10 – Full component ablation](10_component_ablation.ipynb): historical factorial results (read-only).
12. [11 – End-to-end proposal learning](11_end_to_end_proposal.ipynb): historical end-to-end results (read-only).
13. [12 – Feasibility-guided experimental learning](12_feasibility_experimentation.ipynb): hypothesis interpolation, graded and localized repairs, and generator-learning ablations.

[Molecular workflows](molecular/) and [artificial workflows](artificial/) contain
dataset preparation, training, sampling and evaluation notebooks. Earlier generator notebooks are available at [the archived revision](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments).

All implementation is installed from `src/nodefield/`. Local datasets, weights
and outputs live under `.artifacts/`. See [experiment reports](../docs/experiments/README.md).

## Train and generate from ZINC

1. [02 – Train ZINC](molecular/02_train_zinc.ipynb): set inclusive
   `MIN_NODES`, `MAX_NODES`, training count, budget and `VERBOSE` (0 silent, 1 progress bar, 2 per-step loss). The notebook calls `NodeField.fit()` and `NodeField.save()` directly. Node representation is selectable; exact-sum NSPPK remains the baseline and labeled AbstractGraph uses learned context. The fitted joint-set
   model and provenance are saved to a timestamped run.
2. [04 – Generate](molecular/04_generate.ipynb): load the saved `NodeField`, randomly
   sample one molecule from its original held-out size range, embed that
   reference once and generate multiple molecules from the NSPPK vector.
   The notebook renders the reference, generated molecules and fidelity metrics.
3. [06 – Needle in the haystack](molecular/06_needle_in_haystack.ipynb): compare fixed and iterative synthesis against a deliberately withheld nearest neighbor.
4. [07 – PCA–CMA-ES conditioning search](molecular/07_pca_cma_needle_search.ipynb): optimize conditioning vectors in a training-only PCA chart using actual generated graphs and scalar oracle scores.
5. [08 – Needle-search Pareto frontier](molecular/08_needle_search_pareto.ipynb): compare larger oracle budgets, persistent and variable local edits, learned oracle screening and cost/quality trade-offs.

Set `SMOKE_TEST = False` for the full training schedule. The executed notebook
outputs are smoke checks, not full-scale quality estimates.

Training notebooks reserve a separate validation partition and expose
`PATIENCE`, `VALIDATION_INTERVAL` and `RESTORE_BEST`. The molecular workflow
uses roughly one validation check per training epoch (eight checks of patience
for full training). The final held-out partition is not used for weight selection.


## Train and generate artificial graphs

1. [01 – Train artificial](artificial/01_train.ipynb): defaults to the unlabeled AbstractGraph structural decomposition; select independent cycle sizes, path lengths, branching factors and branch lengths, plus the budget; call `NodeField.fit()` with independent validation,
   then `NodeField.save()`.
2. [02 – Generate artificial](artificial/02_generate.ipynb): call
   `NodeField.load()` and `NodeField.generate()` for an explicit four-element
   structural condition (or a random held-out class). Inspect the generated
   graphs, exact structural error and class-matching rate.

The remaining artificial notebooks are supplementary diagnostics.
