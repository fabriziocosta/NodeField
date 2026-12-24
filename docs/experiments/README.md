# Experiments

Start with [00 – setup](../../notebooks/00_setup.ipynb). Use the same py312
environment. The measured notebooks retain their rendered outputs; large
data and weights remain in local `.artifacts/`.

## Current shared architecture

| Notebook | Study |
|---|---|
| [21 – Shared pipeline](../../notebooks/experiments/21_shared_pipeline.ipynb) | Public fit/generate API, artifact-free training smoke and real checkpoint replay |
| [19 – Artificial reverse conditioning](../../notebooks/experiments/19_general_reverse_conditioning_artificial.ipynb) | Learned reverse map, parameter fidelity, diverse candidates and distilled denoising |
| [20 – Molecular reverse conditioning](../../notebooks/experiments/20_general_reverse_conditioning_molecular.ipynb) | Learned linear sum law, nonlinear correction, exact NSPPK feedback |

The corresponding [reverse-conditioning results](condition_reverse_mapping/README.md)
and [refactor regression](shared_pipeline_refactor/manifest.json) are portable.

## Artificial graphs and foundational methods

| Notebook | Study |
|---|---|
| [01](../../notebooks/experiments/01_synthetic_embedding_mixture.ipynb) | Node embedding mixtures |
| [02](../../notebooks/experiments/02_embedding_mixture.ipynb) | Learned directional mixtures |
| [03](../../notebooks/experiments/03_conditional_mixture_proposals.ipynb) | Sequential proposals |
| [04](../../notebooks/experiments/04_proposal_reconstruction.ipynb) | Learned graph reconstruction |
| [05](../../notebooks/experiments/05_reencoding_graphs.ipynb) | Re-encoding search |
| [06](../../notebooks/experiments/06_reencoding_nsppk.ipynb) | Actual NSPPK graph reconstruction |
| [07](../../notebooks/experiments/07_artificial_grammar_generation.ipynb) | Exact cycle/path/star parameter-class recovery |
| [17](../../notebooks/experiments/17_artificial_joint_set_conditioning.ipynb) | Joint conditional sets and structural measurements |
| [18](../../notebooks/experiments/18_modular_condition_feedback.ipynb) | Direct, learned and hybrid feedback |

Reports: [grammar](ARTIFICIAL_GRAMMAR_EXPERIMENT.md),
[proposal reconstruction](PROPOSAL_RECONSTRUCTION_EXPERIMENT.md),
[graph re-encoding](REENCODING_GRAPH_EXPERIMENT.md),
[NSPPK reconstruction](NSPPK_REENCODING_EXPERIMENT.md),
[artificial joint sets](artificial_joint_set/README.md).

## Molecules

| Notebook | Study |
|---|---|
| [08](../../notebooks/experiments/08_molecular_reencoding.ipynb) | Typed reconstruction and validity |
| [09](../../notebooks/experiments/09_zinc_generation.ipynb) | ZINC generation |
| [10](../../notebooks/experiments/10_guidance_cycles.ipynb) | Guided sampling |
| [11](../../notebooks/experiments/11_target_similarity.ipynb) | Similarity objectives |
| [12](../../notebooks/experiments/12_molecular_nsppk_conditioning.ipynb) | Scaffold-held-out vector-only generation |
| [13](../../notebooks/experiments/13_molecular_additive_conditioning.ipynb) | Additive node representation |
| [14](../../notebooks/experiments/14_molecular_arc_interpolation.ipynb) | Interpolation and condition fidelity |
| [15](../../notebooks/experiments/15_molecular_joint_set_realizability.ipynb) | Coherent joint node sets |
| [16](../../notebooks/experiments/16_molecular_size_scaling.ipynb) | Scaling by graph size and training-set size |
| [22](../../notebooks/experiments/22_tune_zinc.ipynb) | Optional manual hyperparameter study |

Reports: [molecular re-encoding](MOLECULAR_REENCODING.md),
[joint-set realizability](JOINT_SET_REALIZABILITY.md),
[molecular algorithm comparison](MOLECULAR_ALGORITHMS.md),
[scaling](molecular_size_scaling/README.md).

The full result archives are in the study subdirectories here. Each study
records its own data split, budget and metrics; do not compare incompatible
protocols as matched experiments. The older stationary-field notebooks under
[synthetic](../../notebooks/synthetic/) and [molecular](../../notebooks/molecular/)
are available for established workflows. The recurrent-energy and autonomous
campaign studies have been retired; their history is preserved in Git.

For new development: [architecture](../ARCHITECTURE.md) and [API](../API.md).
