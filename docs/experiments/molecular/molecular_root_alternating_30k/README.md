# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | Conditional root-sum dictionary | Alternating projection 1 | 96/96 | 0.913 | 0.331 | 100.0% | 100.0% | 100.0% | 0.31 | 0.44 |
| 30,000 | Conditional root-sum dictionary | Alternating projection 2 | 96/96 | 0.923 | 0.298 | 100.0% | 100.0% | 100.0% | 0.33 | 0.35 |
| 30,000 | Conditional root-sum dictionary | Initial | 96/96 | 0.898 | 0.369 | 100.0% | 100.0% | 100.0% | 0.29 | 1.03 |
| 30,000 | Conditional root-sum dictionary | More graph re-encoding | 96/96 | 0.921 | 0.301 | 100.0% | 100.0% | 100.0% | 0.29 | 0.50 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
