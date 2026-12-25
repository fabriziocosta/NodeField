# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_matched | Raw NSPPK + feasibility only | 62/64 | 0.840 | 0.509 | 96.9% | 96.9% | 96.9% | 0.13 | 2.05 |
| 16,000 | joint_set_matched | Node + raw NSPPK + feasibility | 62/64 | 0.841 | 0.501 | 96.9% | 96.9% | 96.9% | 0.13 | 4.21 |
| 16,000 | joint_set_matched | Initial | 62/64 | 0.819 | 0.556 | 96.9% | 96.9% | 96.9% | 0.13 | 11.97 |
| 16,000 | residual_previous_0 | Raw NSPPK + feasibility only | 64/64 | 0.847 | 0.548 | 100.0% | 100.0% | 100.0% | 0.12 | 2.95 |
| 16,000 | residual_previous_0 | Node + raw NSPPK + feasibility | 64/64 | 0.852 | 0.533 | 100.0% | 100.0% | 100.0% | 0.12 | 5.69 |
| 16,000 | residual_previous_0 | Initial | 64/64 | 0.825 | 0.597 | 100.0% | 100.0% | 100.0% | 0.12 | 15.61 |
| 16,000 | residual_previous_5 | Raw NSPPK + feasibility only | 62/64 | 0.820 | 0.543 | 96.9% | 96.9% | 96.9% | 0.13 | 3.31 |
| 16,000 | residual_previous_5 | Node + raw NSPPK + feasibility | 62/64 | 0.820 | 0.543 | 96.9% | 96.9% | 96.9% | 0.13 | 5.39 |
| 16,000 | residual_previous_5 | Initial | 62/64 | 0.798 | 0.590 | 96.9% | 96.9% | 96.9% | 0.13 | 19.58 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
