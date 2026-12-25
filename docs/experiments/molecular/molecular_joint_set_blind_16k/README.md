# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_matched | Raw NSPPK + feasibility only | 96/96 | 0.866 | 0.510 | 100.0% | 100.0% | 100.0% | 0.21 | 2.24 |
| 16,000 | joint_set_matched | Node + raw NSPPK + feasibility | 96/96 | 0.866 | 0.497 | 100.0% | 100.0% | 100.0% | 0.21 | 3.78 |
| 16,000 | joint_set_matched | Initial | 96/96 | 0.845 | 0.555 | 100.0% | 100.0% | 100.0% | 0.21 | 15.07 |
| 16,000 | joint_set_realizable | Raw NSPPK + feasibility only | 94/96 | 0.848 | 0.504 | 97.9% | 97.9% | 97.9% | 0.21 | 2.37 |
| 16,000 | joint_set_realizable | Node + raw NSPPK + feasibility | 94/96 | 0.854 | 0.476 | 97.9% | 97.9% | 97.9% | 0.21 | 4.13 |
| 16,000 | joint_set_realizable | Initial | 94/96 | 0.829 | 0.558 | 97.9% | 97.9% | 97.9% | 0.21 | 15.84 |
| 16,000 | residual_previous_0 | Raw NSPPK + feasibility only | 94/96 | 0.835 | 0.530 | 97.9% | 97.9% | 97.9% | 0.21 | 3.39 |
| 16,000 | residual_previous_0 | Node + raw NSPPK + feasibility | 94/96 | 0.832 | 0.538 | 97.9% | 97.9% | 97.9% | 0.21 | 4.63 |
| 16,000 | residual_previous_0 | Initial | 94/96 | 0.815 | 0.579 | 97.9% | 97.9% | 97.9% | 0.21 | 15.70 |
| 16,000 | residual_previous_5 | Raw NSPPK + feasibility only | 93/96 | 0.827 | 0.537 | 96.9% | 96.9% | 96.9% | 0.22 | 3.61 |
| 16,000 | residual_previous_5 | Node + raw NSPPK + feasibility | 93/96 | 0.823 | 0.542 | 96.9% | 96.9% | 96.9% | 0.22 | 5.22 |
| 16,000 | residual_previous_5 | Initial | 93/96 | 0.804 | 0.589 | 96.9% | 96.9% | 96.9% | 0.22 | 18.54 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
