# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | raw_allocation_base | Raw NSPPK + feasibility only | 96/96 | 0.870 | 0.490 | 100.0% | 100.0% | 100.0% | 0.21 | 1.61 |
| 16,000 | raw_allocation_base | Node + raw NSPPK + feasibility | 96/96 | 0.868 | 0.491 | 100.0% | 100.0% | 100.0% | 0.21 | 2.73 |
| 16,000 | raw_allocation_base | Initial | 96/96 | 0.849 | 0.549 | 100.0% | 100.0% | 100.0% | 0.21 | 12.70 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 15](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/15_molecular_joint_set_realizability.ipynb).
