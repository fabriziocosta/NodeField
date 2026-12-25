# Graph-free directional embedding experiment (23 December 2026)

[Reproduce with the notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/01_synthetic_embedding_mixture.ipynb).

## Question and protocol

The production NodeField graph experiment did not improve when the directional likelihood was added as an auxiliary. Here we remove the graph encoder, Transformer and ILP decoder. Clean samples are two-dimensional points from balanced Gaussian mixtures with 2, 4 or 8 centers on a unit circle and within-cluster standard deviation 0.08. The models are one-hidden-layer tanh networks (width 16 or 64); the score is the gradient of a noise-conditioned scalar energy. The auxiliary uses the same angular likelihood as NodeField, with 16 learned directions, concentration 16 and weight 1. The baseline MSE model predicts one clean point directly; the other two use the same reverse VE sampler, with the true high-noise marginal as a shared start. The oracle is the exact score for the synthetic density.

The primary grid comprises 60 paired fits (3 mode counts × 2 training sizes × 2 widths × 5 seeds); each method is trained for 900 steps with batch size 128. Each fitted model generates 1,500 points. Seeds are the independent replicates, not the generated points. Standard-normal noise samples are drawn identically for paired fits; the same initialization is used in the score-model pair. All results below are arithmetic means, equally weighting the grid conditions. Sliced W1 approximates Wasserstein-1 distance using 64 projections. Support means being within 0.24 of a true center. Mode TV includes an outside-support bin.

## 1. Unconditional reverse sampling

| Model | Sliced W1 ↓ | In support ↑ | Mode TV ↓ |
|---|---:|---:|---:|
| regression | 0.441 | 1.4% | 0.986 |
| score | 0.232 | 19.7% | 0.803 |
| mixture | 0.268 | 15.2% | 0.848 |
| oracle | 0.026 | 99.8% | 0.020 |

The auxiliary **worsened** sliced W1 on 58/60 paired fits (mean increase 0.0353). Score error against the analytic oracle also increased at each of the four measured noise scales. The exact-score oracle demonstrates that the sampling protocol itself can represent these clusters. Both trained scalar energy models are underfit; these are intentionally small proxies, not a general finding about score matching. Wider networks improve W1 but still do not resolve the narrow clusters.

| Clean samples | Width | Score W1 | Auxiliary W1 |
|---:|---:|---:|---:|
| 32 | 16 | 0.265 | 0.300 |
| 32 | 64 | 0.238 | 0.267 |
| 512 | 16 | 0.236 | 0.282 |
| 512 | 64 | 0.190 | 0.221 |

## 2. Exploratory diagnostic: directly sample the mixture

At a deliberately ambiguous noisy observation (0, 0) with noise SD 4, all directions are equally plausible under the true model. The conditional clean distribution is almost identical to the clean prior (center shrinkage about 0.04%). In this additional experiment, train on 32 samples with width 16; use the same five seeds per mode count. The directional head samples a component according to its predicted probabilities, then a von Mises direction, at fixed radius 1. This is a known structural prior and the comparison is about angular multimodality, not unrestricted Euclidean density. The Gaussian comparison uses oracle conditional mean and covariance.

| Method | Sliced W1 ↓ | In support ↑ | Mode TV ↓ |
|---|---:|---:|---:|
| Direct MSE | 0.652 | 0.0% | 1.000 |
| Oracle single Gaussian | 0.218 | 16.1% | 0.839 |
| Score reverse sampling | 0.259 | 16.6% | 0.834 |
| Score + auxiliary reverse sampling | 0.291 | 12.3% | 0.877 |
| Direct mixture, joint training | 0.279 | 66.8% | 0.410 |
| Direct mixture, sole objective | 0.273 | 66.8% | 0.401 |

Direct sampling with the mixture as sole objective recovered on average 2/2, 4/4, and 6.4/8 modes respectively (a mode is recovered if it receives at least 2.5% of all samples inside its support). MSE emitted no supported points. Direct mixture sampling substantially improves support precision and mode TV, including over the oracle single Gaussian. It does **not** win on W1 against that Gaussian or the baseline score sampler; imbalance between modes and fixed directional concentration matter. The score auxiliary does not transfer the direct-head advantage.

## Conclusion

The useful signal is that **using the learned mixture as a sampler** helps preserve alternative directions, rather than using its likelihood merely to regularize a score network. For NodeField, this motivates evaluating a learned conditional mixture as a direct proposal mechanism, with the existing score field or feasibility decoder evaluating those proposals. It does not yet justify changing the default generation path. A next experiment should use actual multivariate structural embeddings, learn radial magnitude or use a full covariance/Euclidean mixture, compare to parameter- and compute-matched score and distributional baselines, and measure effects before graph decoding.

Verification: analytic gradients matched centered finite differences for all four training objectives (tolerance 1e-6); the full main grid and all conditional diagnostics completed using Python/NumPy/SciPy. Notebook cells compile; the training routines and plotting/aggregation were checked outside a Jupyter kernel.
