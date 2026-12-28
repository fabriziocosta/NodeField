# Notebooks

Use Python 3.12 (the `py312` kernel on the research Mac). The five current notebooks are:

1. [Train molecular graphs (ZINC)](01_train_mol.ipynb)
2. [Generate molecular graphs](02_generate_mol.ipynb)
3. [Train artificial graphs](03_train_artificial.ipynb)
4. [Generate artificial graphs](04_generate_artificial.ipynb)
5. [Optimize: needle in the haystack](05_needle_in_haystack.ipynb)

Models and manifests are saved in `.artifacts/runs/`; ZINC uses
`.artifacts/datasets/zinc/zinc.csv`. The training notebooks share the same
configuration and fitting cells. Their default is `FIELD_MODEL = 'anchored_flow'`:
fit the joint regression anchor, train a four-step Euler flow around it, and
adapt the typed graph head on a 50/50 mixture of real and sampled embeddings
(`ADAPT_HEAD_ON_SAMPLES = True`). The sampling temperature is 1.0 for molecules
and 0.25 for artificial graphs. Both training stages and adaptation budgets
are explicit. Direct regression and pure flow are comparison options.

Molecular training exposes `AUGMENTATION_FACTOR` in the data settings of
notebook 01. A factor of 0 disables it; 10 requests ten additional
component-swapped graphs per original. Start with a small training corpus
and set `AUGMENTATION_MAX_ATTEMPTS` to bound preparation time. Install
`pip install -e '.[augmentation]'` to enable it. Accepted graphs must
pass real-only fragment support and the original training-scaffold split;
their actual conditioning vectors are measured again. The representation,
planner, observer and feasibility estimator are fitted on the original
corpus only. The neural training batches then mix original and accepted
synthetic graphs, with unchanged validation/test partitions and optimizer
budgets. The manifest records the requested and achieved augmentation.
RDKit is used for split assignment, not as a decoder repair rule.

The generation notebooks and needle optimization select the most recent
saved run of the requested `FIELD_MODEL` (anchored flow by default). A fresh
anchored training run is selected automatically; if the latest registered run
is a different variant, the matching saved research run can be used instead.
On a new checkout without a matching checkpoint, train first or specify
`RUN_DIRECTORY` explicitly. The selected checkpoint's own solver, steps and
temperature are retained unless overwritten by the generation settings.
See the [flow experiments](../docs/experiments/conditional_flow.md) for evidence
and limitations.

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
- [Embedding dimension](experiments/11_embedding_dimension.ipynb): matched SVD width sweep, representation/head versus field quality, and oxygen-ring diagnostic.
- [Feasibility-aligned representation](experiments/12_feasibility_representation.ipynb): compare raw molecular support with NSPPK and AbstractGraph decompositions.
- [Long-range AbstractGraph anchors](experiments/13_abstract_graph_anchors.ipynb): distance-indexed node features, pair-distance supervision and field refinement.
- [Learning curve](experiments/14_learning_curve.ipynb): matched data size, model width, optimization effort and on-policy trajectory supervision.
- [Unlabeled shortest-path unions](experiments/15_shortest_path_unions.ipynb): independent operator blocks for global structural localization.
- [Conditioning fidelity](experiments/16_conditioning_fidelity.ipynb): gradient balance, decoder synchronization and the discrete feedback bottleneck.

The earlier research notebooks and scientific results are at the
[pre-clean-break Git tag](https://github.com/fabriziocosta/NodeField/tree/pre-clean-break-20261226/notebooks).
They are not installed runtime dependencies.

See [installation and overview](../README.md) and the [documentation index](../docs/README.md).

Dataset sampling, setup and rendering live in `src/nodefield_notebooks/`, outside the installed NodeField library.
