# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | joint_set_matched_30k | Raw NSPPK + feasibility only | 63/64 | 0.855 | 0.505 | 98.4% | 98.4% | 98.4% | 0.13 | 2.41 |
| 30,000 | joint_set_matched_30k | Node + raw NSPPK + feasibility | 63/64 | 0.862 | 0.482 | 98.4% | 98.4% | 98.4% | 0.13 | 2.79 |
| 30,000 | joint_set_matched_30k | Initial | 63/64 | 0.839 | 0.548 | 98.4% | 98.4% | 98.4% | 0.13 | 12.65 |
| 30,000 | joint_set_realizable_30k | Raw NSPPK + feasibility only | 64/64 | 0.872 | 0.488 | 100.0% | 100.0% | 100.0% | 0.12 | 2.64 |
| 30,000 | joint_set_realizable_30k | Node + raw NSPPK + feasibility | 64/64 | 0.888 | 0.442 | 100.0% | 100.0% | 100.0% | 0.12 | 3.58 |
| 30,000 | joint_set_realizable_30k | Initial | 64/64 | 0.855 | 0.530 | 100.0% | 100.0% | 100.0% | 0.12 | 10.72 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
