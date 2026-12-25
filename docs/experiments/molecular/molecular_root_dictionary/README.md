# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | Training-neighbor seed | Raw NSPPK + feasibility only | 32/32 | 0.840 | 0.537 | 81.2% | 1.28 | 3.47 | 0.00 |
| 4,000 | Training-neighbor seed | Node + raw NSPPK + feasibility | 32/32 | 0.827 | 0.561 | 0.0% | 1.28 | 3.47 | 0.00 |
| 4,000 | Training-neighbor seed | Initial | 32/32 | 0.827 | 0.561 | 0.0% | 1.28 | 3.47 | 0.00 |
| 4,000 | root_sum | Raw NSPPK + feasibility only | 32/32 | 0.850 | 0.533 | 100.0% | 0.00 | 0.62 | 2.34 |
| 4,000 | root_sum | Node + raw NSPPK + feasibility | 32/32 | 0.850 | 0.535 | 100.0% | 0.00 | 0.62 | 2.59 |
| 4,000 | root_sum | Initial | 32/32 | 0.823 | 0.591 | 100.0% | 0.00 | 0.62 | 8.09 |
| 4,000 | root_sum_degree | Raw NSPPK + feasibility only | 32/32 | 0.840 | 0.554 | 100.0% | 0.00 | 0.62 | 2.44 |
| 4,000 | root_sum_degree | Node + raw NSPPK + feasibility | 32/32 | 0.849 | 0.516 | 100.0% | 0.00 | 0.62 | 1.81 |
| 4,000 | root_sum_degree | Initial | 32/32 | 0.808 | 0.604 | 100.0% | 0.00 | 0.62 | 11.19 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
