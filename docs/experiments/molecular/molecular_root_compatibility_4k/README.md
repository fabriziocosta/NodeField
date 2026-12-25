# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | Training neighbor, exact N/E | Raw NSPPK + feasibility only | 32/32 | 0.826 | 0.573 | 93.8% | 100.0% | 100.0% | 3.25 | 0.00 |
| 4,000 | Training neighbor, exact N/E | Node + raw NSPPK + feasibility | 32/32 | 0.806 | 0.609 | 0.0% | 100.0% | 100.0% | 3.25 | 0.00 |
| 4,000 | Training neighbor, exact N/E | Initial | 32/32 | 0.806 | 0.609 | 0.0% | 100.0% | 100.0% | 3.25 | 0.00 |
| 4,000 | Conditional root-sum dictionary | Raw NSPPK + feasibility only | 32/32 | 0.850 | 0.533 | 100.0% | 100.0% | 100.0% | 0.62 | 2.34 |
| 4,000 | Conditional root-sum dictionary | Node + raw NSPPK + feasibility | 32/32 | 0.850 | 0.535 | 100.0% | 100.0% | 100.0% | 0.62 | 2.59 |
| 4,000 | Conditional root-sum dictionary | Initial | 32/32 | 0.823 | 0.591 | 100.0% | 100.0% | 100.0% | 0.62 | 8.09 |
| 4,000 | root_sum_compat | Raw NSPPK + feasibility only | 32/32 | 0.841 | 0.544 | 100.0% | 100.0% | 100.0% | 0.62 | 1.12 |
| 4,000 | root_sum_compat | Node + raw NSPPK + feasibility | 32/32 | 0.840 | 0.541 | 100.0% | 100.0% | 100.0% | 0.62 | 2.78 |
| 4,000 | root_sum_compat | Initial | 32/32 | 0.806 | 0.624 | 100.0% | 100.0% | 100.0% | 0.62 | 12.59 |
| 4,000 | root_sum_compat_hard_degree | Raw NSPPK + feasibility only | 32/32 | 0.843 | 0.539 | 100.0% | 100.0% | 100.0% | 0.62 | 1.91 |
| 4,000 | root_sum_compat_hard_degree | Node + raw NSPPK + feasibility | 32/32 | 0.842 | 0.534 | 100.0% | 100.0% | 100.0% | 0.62 | 1.41 |
| 4,000 | root_sum_compat_hard_degree | Initial | 32/32 | 0.808 | 0.626 | 100.0% | 100.0% | 100.0% | 0.62 | 14.12 |
| 4,000 | Root-sum, exact degree sum | Raw NSPPK + feasibility only | 32/32 | 0.840 | 0.554 | 100.0% | 100.0% | 100.0% | 0.62 | 2.44 |
| 4,000 | Root-sum, exact degree sum | Node + raw NSPPK + feasibility | 32/32 | 0.849 | 0.516 | 100.0% | 100.0% | 100.0% | 0.62 | 1.81 |
| 4,000 | Root-sum, exact degree sum | Initial | 32/32 | 0.808 | 0.604 | 100.0% | 100.0% | 100.0% | 0.62 | 11.19 |
| 4,000 | root_sum_degree_neighbor | Raw NSPPK + feasibility only | 32/32 | 0.843 | 0.551 | 100.0% | 100.0% | 100.0% | 0.62 | 1.88 |
| 4,000 | root_sum_degree_neighbor | Node + raw NSPPK + feasibility | 32/32 | 0.860 | 0.486 | 100.0% | 100.0% | 100.0% | 0.62 | 2.94 |
| 4,000 | root_sum_degree_neighbor | Initial | 32/32 | 0.815 | 0.594 | 100.0% | 100.0% | 100.0% | 0.62 | 10.44 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
