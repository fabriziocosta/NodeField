# NodeField notebooks

Start with [00_setup.ipynb](00_setup.ipynb) to install dependencies. Restart the kernel afterward,
then select the same Python environment in the notebook you want to run.

Each folder uses two-digit prefixes for the recommended reading order. Start at 00, then choose a workflow. The numbered experiments 01–07 form the artificial-graph research sequence; [07: exact grammar generation](experiments/07_artificial_grammar_generation.ipynb) contains the historical measured results and parameter-control plots. The latest general reverse-conditioning experiments are [19: artificial graphs](experiments/19_general_reverse_conditioning_artificial.ipynb) and [20: real molecules](experiments/20_general_reverse_conditioning_molecular.ipynb). Each notebook explains its prerequisites, settings, next steps,
and outputs. Review data sizes and training budgets before running training cells.

## Standalone notebooks

- [01 Recurrent NodeField ablation](01_recurrent_energy_nodefield_ablation.ipynb): optional model-architecture experiment.
- [02 Campaign best-model samples](02_campaign_best_model_samples.ipynb): inspect existing campaign results after running a campaign.

## Synthetic graphs

| Task | Before you start | Results |
| --- | --- | --- |
| [Train a synthetic graph model](synthetic/01_train.ipynb) | NSPPK; generated data | Saved model, dataset configuration, and sample plots |
| [Sample a synthetic graph model](synthetic/02_sample.ipynb) | Saved synthetic model and dataset configuration | Sample plots and feasibility comparisons |
| [Evaluate structural conditioning](synthetic/03_evaluate_conditioning.ipynb) | Saved synthetic model and dataset configuration | Structure and label comparisons |
| [Reconstruct partial graphs](synthetic/04_reconstruct.ipynb) | NSPPK; generated data | Reconstruction comparisons |
| [Deliberate overfitting diagnostic](synthetic/05_overfit.ipynb) | NSPPK; tiny generated split | Memorization and conditioning-sensitivity checks |

## Molecules

| Task | Before you start | Results |
| --- | --- | --- |
| [Prepare ZINC data](molecular/01_prepare_zinc.ipynb) | RDKit; network access if the source data is missing | Filtered ZINC CSV files |
| [Train on ZINC in memory](molecular/02_train_zinc.ipynb) | NSPPK, RDKit, and a ZINC CSV; sufficient RAM for selected data | Model and training progress artifacts |
| [Train on a ZINC stream](molecular/03_train_zinc_streaming.ipynb) | Alternative to 02; NSPPK, RDKit, and the selected ZINC CSV | Model, streaming statistics, and sample plots |
| [Generate and compare molecules](molecular/04_generate.ipynb) | NSPPK, RDKit, and access to PubChem data | Trained model, molecule samples, and interpolation plots |
| [Evaluate molecular feasibility](molecular/05_evaluate_feasibility.ipynb) | Saved molecular model and matching ZINC data | Decode traces, score comparisons, and interpolation plots |

## Campaigns

| Task | Before you start | Results |
| --- | --- | --- |
| [Tune a ZINC model](campaigns/01_tune_zinc.ipynb) | ZINC data, molecular dependencies, and a search configuration | Trial results, best model, and sample comparisons |
| [Monitor a campaign](campaigns/02_monitor.ipynb) | Existing campaign state; Graphviz support for relationship diagrams | Interactive campaign dashboard |
| [Review the best campaign trial](campaigns/03_review_best_trial.ipynb) | Completed campaign trials and saved model artifacts | Trial ranking and generated molecule review |

## Experiments

| Task | Before you start | Results |
| --- | --- | --- |
| [Graph-free synthetic embedding distributions](experiments/01_synthetic_embedding_mixture.ipynb) | PyTorch; no external dataset | Directional likelihood versus score matching |
| [Compare directional embedding mixtures](experiments/02_embedding_mixture.ipynb) | Training dependencies; no external dataset | Paired synthetic graph distribution and feasibility comparison |
| [Conditional sequential mixture proposals](experiments/03_conditional_mixture_proposals.ipynb) | PyTorch, training extras for score-field comparison; no external dataset | Conditional joint set generation, warm-start refinement, variable-size and optional graph diagnostics |
| [Reconstruct graphs from mixture proposals](experiments/04_proposal_reconstruction.ipynb) | Training extras; no external dataset | Decoder oracles, robust topology heads, structural consistency and conditional distributions |
| [Modular graph re-encoding across families](experiments/05_reencoding_graphs.ipynb) | Training extras; archived data for plotting | Graph renders, conditioning fidelity, exact oracle, scaling and initialization checks |
| [Re-encoding with NSPPK](experiments/06_reencoding_nsppk.ipynb) | NSPPK and training extras for rerun | Graph Atlas holdout, real kernel reconstruction, explicit condition steering and isomorphism cache costs |
| [Exact artificial grammar generation](experiments/07_artificial_grammar_generation.ipynb) | NSPPK and training extras; recorded data for visualization | Exact conditional cycle/path/star parameter-class recovery and directed refinement |
| [Re-encoding real molecular graphs](experiments/08_molecular_reencoding.ipynb) | RDKit; archived results for plotting | Chemical validity, typed reconstruction, molecular renders and conditioning sweeps |
| [Experiment with ZINC generation](experiments/09_zinc_generation.ipynb) | NSPPK, RDKit, and ZINC data | Development model, sampling and interpolation comparisons |
| [Experiment with guidance cycles](experiments/10_guidance_cycles.ipynb) | NSPPK, RDKit, ZINC data, and a saved model or training budget | Guidance cycle summaries and sample comparisons |
| [Optimize graph similarity](experiments/11_target_similarity.ipynb) | NSPPK, RDKit, and access to the selected dataset | Saved model and similarity-guidance comparisons |
| [Real molecular NSPPK-vector-only generation](experiments/12_molecular_nsppk_conditioning.ipynb) | Local ZINC data for training; archived results for visualization | Scaffold-disjoint 1k/4k/16k learning curve, chemical validity, NSPPK agreement, novelty, and molecular renders |
| [Molecular additive conditioning and reconstruction](experiments/13_molecular_additive_conditioning.ipynb) | Training-only fitted root and neural models; validated experiment archives | Exact graph counts, additive node vectors, joint refinement, typed compatibility, reconstruction-aware energy, and 30k held-out molecular generation |
| [Molecular NSPPK arc interpolation](experiments/14_molecular_arc_interpolation.ipynb) | Local validated arc experiment archives | Magnitude-aware spherical and linear interpolation, fidelity to each requested vector, monotonic progress, validity, novelty, and molecular trajectories |
| [Learning coherent molecular node sets](experiments/15_molecular_joint_set_realizability.ipynb) | Local training models and validated held-out archives | Joint parallel set generation, graph-aware matching, realization supervision, actual graph rewards, raw root allocation, and final confirmation |

| [Molecular graph-size scaling](experiments/16_molecular_size_scaling.ipynb) | Validated local archives and compact reports | Training/generation throughput, graph-size scaling and adaptive decoding |
| [Artificial joint-set conditioning](experiments/17_artificial_joint_set_conditioning.ipynb) | Recorded graph results | Transfer of joint-set generation to explicit structural conditions, parameter correlations and learned critic |
| [Modular condition feedback](experiments/18_modular_condition_feedback.ipynb) | Recorded molecular and artificial comparisons | Direct, learned and hybrid graph feedback |
| [General reverse conditioning: artificial graphs](experiments/19_general_reverse_conditioning_artificial.ipynb) | Portable measured tables and rendered outputs; local artifacts for rerun | Differentiable reverse map, projection, candidate diversity, real graph scores and distilled reconstruction |
| [General reverse conditioning: molecules](experiments/20_general_reverse_conditioning_molecular.ipynb) | Portable measured results and rendered outputs; local artifacts for rerun | Learned affine sum law, nonlinear feedback, matched molecular generation and chemistry metrics |

| [Unified NodeField pipeline](experiments/21_shared_pipeline.ipynb) | Install-only smoke plus local trained checkpoints for replay | Shared public fit/generate API; rendered artificial and molecular outputs |

## Validation

| Task | Before you start | Results |
| --- | --- | --- |
| [Validate node-order equivariance](validation/01_node_order_equivariance.ipynb) | NSPPK; generated data | Permutation checks and diagnostic output |

## Files and conventions

- `configs/` contains shared workflow settings; generated synthetic configurations go in `configs/artificial_datasets/`.
- `datasets/` contains input data. Moving a notebook does not move its data.
- `.artifacts/` at the project root contains models and training outputs; campaigns use `artifact/`.
- Prefixes indicate recommended reading order within each folder, not a requirement to train every model. Follow each notebook’s stated prerequisites; 02/03 molecular training are alternatives.
- Keep reusable computation and plotting helpers in the package. Keep notebook settings and explanations near the steps they control.
- Keep measured outputs for notebooks intended for visual review; save large reusable datasets and checkpoints in the artifact folders.

The in-memory and streaming ZINC training notebooks remain separate because their
model settings, preprocessing, and training interfaces differ. Sampling a saved
synthetic model has its own notebook so it does not require training again.
