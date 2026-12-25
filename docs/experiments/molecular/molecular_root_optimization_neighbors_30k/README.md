# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | root_sum_globalized_neighbors | Initial | 48/48 | 0.886 | 0.403 | 100.0% | 100.0% | 100.0% | 0.29 | 6.31 |
| 30,000 | root_sum_globalized_neighbors | Node + raw NSPPK + feasibility | 48/48 | 0.902 | 0.360 | 100.0% | 100.0% | 100.0% | 0.29 | 1.79 |
| 30,000 | root_sum_globalized_neighbors | Raw NSPPK + feasibility only | 48/48 | 0.898 | 0.374 | 100.0% | 100.0% | 100.0% | 0.29 | 0.65 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
