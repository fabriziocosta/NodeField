# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | root_sum_globalized | Initial | 48/48 | 0.867 | 0.461 | 100.0% | 100.0% | 100.0% | 0.29 | 7.69 |
| 30,000 | root_sum_globalized | Node + raw NSPPK + feasibility | 48/48 | 0.887 | 0.408 | 100.0% | 100.0% | 100.0% | 0.29 | 2.15 |
| 30,000 | root_sum_globalized | Raw NSPPK + feasibility only | 48/48 | 0.885 | 0.415 | 100.0% | 100.0% | 100.0% | 0.29 | 1.29 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
