# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | raw_allocation_matched | Raw NSPPK + feasibility only | 94/96 | 0.850 | 0.496 | 97.9% | 97.9% | 97.9% | 0.21 | 1.98 |
| 16,000 | raw_allocation_matched | Node + raw NSPPK + feasibility | 94/96 | 0.852 | 0.481 | 97.9% | 97.9% | 97.9% | 0.21 | 3.02 |
| 16,000 | raw_allocation_matched | Initial | 94/96 | 0.829 | 0.557 | 97.9% | 97.9% | 97.9% | 0.21 | 15.35 |
| 16,000 | raw_allocation_realizable | Raw NSPPK + feasibility only | 95/96 | 0.857 | 0.503 | 99.0% | 99.0% | 99.0% | 0.21 | 2.05 |
| 16,000 | raw_allocation_realizable | Node + raw NSPPK + feasibility | 95/96 | 0.862 | 0.486 | 99.0% | 99.0% | 99.0% | 0.21 | 3.19 |
| 16,000 | raw_allocation_realizable | Initial | 95/96 | 0.840 | 0.542 | 99.0% | 99.0% | 99.0% | 0.21 | 13.18 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 15](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/15_molecular_joint_set_realizability.ipynb).
