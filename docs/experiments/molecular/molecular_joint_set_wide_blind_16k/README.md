# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_matched_wide | Raw NSPPK + feasibility only | 93/96 | 0.843 | 0.498 | 96.9% | 96.9% | 96.9% | 0.22 | 1.55 |
| 16,000 | joint_set_matched_wide | Node + raw NSPPK + feasibility | 93/96 | 0.845 | 0.489 | 96.9% | 96.9% | 96.9% | 0.22 | 2.44 |
| 16,000 | joint_set_matched_wide | Initial | 93/96 | 0.823 | 0.545 | 96.9% | 96.9% | 96.9% | 0.22 | 15.23 |
| 16,000 | joint_set_realizable_wide | Raw NSPPK + feasibility only | 92/96 | 0.831 | 0.501 | 95.8% | 95.8% | 95.8% | 0.22 | 2.50 |
| 16,000 | joint_set_realizable_wide | Node + raw NSPPK + feasibility | 92/96 | 0.833 | 0.494 | 95.8% | 95.8% | 95.8% | 0.22 | 3.97 |
| 16,000 | joint_set_realizable_wide | Initial | 92/96 | 0.811 | 0.554 | 95.8% | 95.8% | 95.8% | 0.22 | 17.71 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
