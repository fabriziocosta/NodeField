# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | joint_set_matched_30k | Raw NSPPK + feasibility only | 94/96 | 0.857 | 0.488 | 97.9% | 97.9% | 97.9% | 0.26 | 1.98 |
| 30,000 | joint_set_matched_30k | Node + raw NSPPK + feasibility | 94/96 | 0.862 | 0.469 | 97.9% | 97.9% | 97.9% | 0.26 | 3.28 |
| 30,000 | joint_set_matched_30k | Initial | 94/96 | 0.839 | 0.535 | 97.9% | 97.9% | 97.9% | 0.26 | 14.54 |
| 30,000 | joint_set_realizable_30k | Raw NSPPK + feasibility only | 96/96 | 0.878 | 0.475 | 100.0% | 100.0% | 100.0% | 0.25 | 1.62 |
| 30,000 | joint_set_realizable_30k | Node + raw NSPPK + feasibility | 96/96 | 0.881 | 0.464 | 100.0% | 100.0% | 100.0% | 0.25 | 3.00 |
| 30,000 | joint_set_realizable_30k | Initial | 96/96 | 0.860 | 0.525 | 100.0% | 100.0% | 100.0% | 0.25 | 13.46 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
