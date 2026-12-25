# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | Training neighbor, exact N/E | Raw NSPPK + feasibility only | 96/96 | 0.857 | 0.518 | 95.8% | 97.9% | 97.9% | 2.66 | 0.00 |
| 16,000 | Training neighbor, exact N/E | Initial | 96/96 | 0.841 | 0.547 | 0.0% | 97.9% | 97.9% | 2.66 | 0.00 |
| 16,000 | Training neighbor, inferred inventory | Raw NSPPK + feasibility only | 96/96 | 0.849 | 0.536 | 97.9% | 97.9% | 97.9% | 1.91 | 0.04 |
| 16,000 | Training neighbor, inferred inventory | Initial | 96/96 | 0.829 | 0.575 | 0.0% | 97.9% | 97.9% | 1.91 | 0.00 |
| 16,000 | Training-neighbor seed | Raw NSPPK + feasibility only | 96/96 | 0.876 | 0.484 | 87.5% | 17.7% | 54.2% | 2.66 | 0.03 |
| 16,000 | Training-neighbor seed | Initial | 96/96 | 0.865 | 0.506 | 0.0% | 17.7% | 54.2% | 2.66 | 0.00 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
