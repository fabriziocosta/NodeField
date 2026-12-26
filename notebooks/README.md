# Notebooks

Use Python 3.12 (the `py312` kernel on the research Mac). The five current notebooks are:

1. [Train molecular graphs (ZINC)](01_train_mol.ipynb)
2. [Generate molecular graphs](02_generate_mol.ipynb)
3. [Train artificial graphs](03_train_artificial.ipynb)
4. [Generate artificial graphs](04_generate_artificial.ipynb)
5. [Optimize: needle in the haystack](05_needle_in_haystack.ipynb)

Train a fresh v5 model before generating. Models and manifests are saved in
`.artifacts/runs/`; ZINC uses `.artifacts/datasets/zinc/zinc.csv`.
The training notebooks expose the same configuration and fitting cells;
only data, representation and domain settings differ.

Current research diagnostics (separate from the five main workflow notebooks):

- [Error-source experiment](experiments/01_error_sources.ipynb): isolate inventory, field, head/decoder, and feasibility-repair errors on frozen models.
- [Reconstruction supervision](experiments/02_reconstruction_supervision.ipynb): compare stronger graph loss against matched additional imitation training.
- [Conditional flow matching](experiments/03_conditional_flow.ipynb): test stochastic equivariant particle transport, diversity and integration steps.
- [Conditional flow prior](experiments/04_conditional_flow_prior.ipynb): test a learned request-dependent Gaussian source.
- [Flow refinements](experiments/05_flow_refinements.ipynb): category-aware source and velocity loss units.
- [Anchored flow](experiments/06_anchored_flow.ipynb): stochastic transport from a frozen joint point field.
- [Flow temperature](experiments/07_flow_temperature.ipynb): validation-selected accuracy, diversity and integration budget.
- [Unseen structural conditions](experiments/08_flow_condition_disjoint.ipynb): larger condition-disjoint artificial corpus.
- [Robust graph head](experiments/09_flow_head_adaptation.ipynb): matched head-only adaptation on generated states.
- [Accepted sampling](experiments/10_flow_sampling.ipynb): bounded end-to-end generation, including rendered graphs.

The earlier research notebooks and scientific results are at the
[pre-clean-break Git tag](https://github.com/fabriziocosta/NodeField/tree/pre-clean-break-20261226/notebooks).
They are not installed runtime dependencies.

See [installation and overview](../README.md) and the [documentation index](../docs/README.md).

Dataset sampling, setup and rendering live in `src/nodefield_notebooks/`, outside the installed NodeField library.
