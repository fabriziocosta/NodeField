# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_structural | Raw NSPPK + feasibility only | 95/96 | 0.860 | 0.499 | 99.0% | 99.0% | 99.0% | 0.21 | 1.73 |
| 16,000 | joint_set_structural | Node + raw NSPPK + feasibility | 95/96 | 0.866 | 0.473 | 99.0% | 99.0% | 99.0% | 0.21 | 3.65 |
| 16,000 | joint_set_structural | Initial | 95/96 | 0.837 | 0.558 | 99.0% | 99.0% | 99.0% | 0.21 | 12.39 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
