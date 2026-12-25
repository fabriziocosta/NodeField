# Directional embedding-mixture experiment — 23 December 2026

## Question

Does adding a LeT-inspired directional distribution prediction objective improve the stationary conditional NodeField generator? The baseline is already a distributional model; the extra objective is a representation-learning auxiliary task, not a replacement for score matching.

Implementation: [e2e07c2](https://github.com/fabriziocosta/NodeField/commit/e2e07c2f187ff60a6ea74f91e906571bf674ac86).
Reproduce with [02_embedding_mixture.ipynb](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/02_embedding_mixture.ipynb).

## Protocol

- Three paired independent seeds (11, 29, 47). Each arm sees the same 200 synthetic graphs per seed. All graphs have 8 nodes and 8 edges; half contain a 3-cycle and half a 7-cycle, with randomly attached trees and randomized node order.
- Fixed local structural count embeddings; global condition is size only. This deliberately hides the cycle mode and tests recovery of a known multimodal population, not memorization or generalization to NSPPK or real graphs.
- Two Transformer layers, width 32, 30 epochs, batch size 32, 100 sampling steps. Baseline mixture weight 0; challenger weight 1, 16 directional components, concentration 16. Shared parameters initialized identically; sampling seeds reset per pair. Same ILP decoder.
- 80 requested decoded graphs per fitted model, 240 per arm. All requested samples are included in the metrics, including wrong-size and off-support graphs.
- Python 3.12, PyTorch 2.16.0 CPU, PuLP 3.3.2. Every notebook code cell was executed sequentially; the sandbox did not permit the Jupyter kernel messaging transport. Notebook outputs are intentionally cleared in Git.

## Results

| Metric | Baseline | Mixture | Change |
|---|---:|---:|---:|
| Total variation distance to 50:50 target (lower better) | 0.4750 | 0.4792 | +0.0042 |
| Fraction in either target family | 77.5% | 67.5% | −10.0 pp |
| Correct size and connected | 94.2% | 80.8% | −13.3 pp |
| 3-cycle fraction | 75.0% | 65.4% | −9.6 pp |
| 7-cycle fraction | 2.5% | 2.1% | −0.4 pp |
| Mean distinct in-support isomorphism classes | 21.67 | 20.33 | −1.34 |

| Seed | Baseline TV | Mixture TV | Baseline support | Mixture support | Baseline correct size + connected | Mixture correct size + connected |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 0.4875 | 0.5000 | 78.75% | 52.50% | 93.75% | 55.00% |
| 29 | 0.4625 | 0.4750 | 72.50% | 80.00% | 91.25% | 95.00% |
| 47 | 0.4750 | 0.4625 | 81.25% | 70.00% | 97.50% | 92.50% |

## Interpretation

The tested auxiliary objective does not improve the main distribution metric; it worsens it slightly on average and reduces the fraction of target-family graphs and valid size-connected outputs. Both arms strongly underrepresent the 7-cycle family. The evidence does not justify enabling the mixture by default, nor establishing that it can never help. The three paired fits are the units of comparison; the 240 decoded graphs per arm are not independent model-training replicates.

Next: separate the score-field and decoder failure modes by inspecting generated embeddings and degree/edge predictions before decoding; only then compare smaller mixture weights (e.g. 0.1 and 0.25), broader graph families and actual NSPPK embeddings on fresh paired seeds. Avoid tuning against this same evaluation alone.

## Verification

45 focused tests passed. The broader selected run produced 238 passed, 1 skipped and 6 failures; all six failures were reproduced on the unchanged parent checkout (including a missing optional graphicalizer dependency). A PuLP <4 compatibility bound was added because the current ILP decoder uses API symbols removed in PuLP 4.4.0.
