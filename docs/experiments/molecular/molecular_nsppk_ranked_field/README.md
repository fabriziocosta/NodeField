# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | Same topology head, joint 0 steps | Raw NSPPK + feasibility only | 32/32 | 0.826 | 0.577 | 100.0% | 0.00 | 0.50 | 1.72 |
| 16,000 | Same topology head, joint 0 steps | Node + raw NSPPK + feasibility | 32/32 | 0.821 | 0.590 | 100.0% | 0.00 | 0.50 | 3.28 |
| 16,000 | Same topology head, joint 0 steps | Initial | 32/32 | 0.799 | 0.639 | 100.0% | 0.00 | 0.50 | 10.16 |
| 16,000 | Exact predicted rank, joint 0 steps | Raw NSPPK + feasibility only | 32/32 | 0.829 | 0.583 | 100.0% | 0.00 | 0.50 | 2.38 |
| 16,000 | Exact predicted rank, joint 0 steps | Node + raw NSPPK + feasibility | 32/32 | 0.824 | 0.597 | 100.0% | 0.00 | 0.50 | 4.03 |
| 16,000 | Exact predicted rank, joint 0 steps | Initial | 32/32 | 0.803 | 0.645 | 100.0% | 0.00 | 0.50 | 14.88 |
| 16,000 | Same topology head, joint 1 steps | Raw NSPPK + feasibility only | 32/32 | 0.830 | 0.574 | 100.0% | 0.00 | 0.50 | 2.75 |
| 16,000 | Same topology head, joint 1 steps | Node + raw NSPPK + feasibility | 32/32 | 0.820 | 0.595 | 100.0% | 0.00 | 0.50 | 2.81 |
| 16,000 | Same topology head, joint 1 steps | Initial | 32/32 | 0.805 | 0.639 | 100.0% | 0.00 | 0.50 | 10.00 |
| 16,000 | Exact predicted rank, joint 1 steps | Raw NSPPK + feasibility only | 32/32 | 0.831 | 0.579 | 100.0% | 0.00 | 0.50 | 2.75 |
| 16,000 | Exact predicted rank, joint 1 steps | Node + raw NSPPK + feasibility | 32/32 | 0.823 | 0.597 | 100.0% | 0.00 | 0.50 | 3.06 |
| 16,000 | Exact predicted rank, joint 1 steps | Initial | 32/32 | 0.807 | 0.639 | 100.0% | 0.00 | 0.50 | 12.56 |
| 16,000 | Same topology head, joint 20 steps | Raw NSPPK + feasibility only | 30/32 | 0.778 | 0.577 | 93.8% | 0.00 | 0.53 | 2.70 |
| 16,000 | Same topology head, joint 20 steps | Node + raw NSPPK + feasibility | 30/32 | 0.770 | 0.590 | 93.8% | 0.00 | 0.53 | 3.63 |
| 16,000 | Same topology head, joint 20 steps | Initial | 30/32 | 0.750 | 0.629 | 93.8% | 0.00 | 0.53 | 10.17 |
| 16,000 | Exact predicted rank, joint 20 steps | Raw NSPPK + feasibility only | 30/32 | 0.776 | 0.585 | 93.8% | 0.00 | 0.53 | 3.37 |
| 16,000 | Exact predicted rank, joint 20 steps | Node + raw NSPPK + feasibility | 30/32 | 0.769 | 0.598 | 93.8% | 0.00 | 0.53 | 4.07 |
| 16,000 | Exact predicted rank, joint 20 steps | Initial | 30/32 | 0.747 | 0.639 | 93.8% | 0.00 | 0.53 | 13.97 |
| 16,000 | Same topology head, joint 5 steps | Raw NSPPK + feasibility only | 31/32 | 0.800 | 0.584 | 96.9% | 0.00 | 0.52 | 1.68 |
| 16,000 | Same topology head, joint 5 steps | Node + raw NSPPK + feasibility | 31/32 | 0.799 | 0.591 | 96.9% | 0.00 | 0.52 | 3.13 |
| 16,000 | Same topology head, joint 5 steps | Initial | 31/32 | 0.778 | 0.638 | 96.9% | 0.00 | 0.52 | 9.52 |
| 16,000 | Same topology head, joint 50 steps | Raw NSPPK + feasibility only | 31/32 | 0.803 | 0.574 | 96.9% | 0.00 | 0.52 | 2.00 |
| 16,000 | Same topology head, joint 50 steps | Node + raw NSPPK + feasibility | 31/32 | 0.797 | 0.590 | 96.9% | 0.00 | 0.52 | 2.06 |
| 16,000 | Same topology head, joint 50 steps | Initial | 31/32 | 0.780 | 0.626 | 96.9% | 0.00 | 0.52 | 7.10 |
| 16,000 | Exact predicted rank, joint 50 steps | Raw NSPPK + feasibility only | 31/32 | 0.801 | 0.585 | 96.9% | 0.00 | 0.52 | 2.39 |
| 16,000 | Exact predicted rank, joint 50 steps | Node + raw NSPPK + feasibility | 31/32 | 0.794 | 0.602 | 96.9% | 0.00 | 0.52 | 2.77 |
| 16,000 | Exact predicted rank, joint 50 steps | Initial | 31/32 | 0.780 | 0.632 | 96.9% | 0.00 | 0.52 | 11.23 |
| 16,000 | Exact predicted rank, joint 5 steps | Raw NSPPK + feasibility only | 32/32 | 0.826 | 0.584 | 100.0% | 0.00 | 0.50 | 2.81 |
| 16,000 | Exact predicted rank, joint 5 steps | Node + raw NSPPK + feasibility | 32/32 | 0.826 | 0.592 | 100.0% | 0.00 | 0.50 | 4.19 |
| 16,000 | Exact predicted rank, joint 5 steps | Initial | 32/32 | 0.808 | 0.634 | 100.0% | 0.00 | 0.50 | 13.34 |
| 16,000 | NodeField score sampler, fixed population | Raw NSPPK + feasibility only | 32/32 | 0.831 | 0.574 | 100.0% | 0.00 | 0.50 | 2.91 |
| 16,000 | NodeField score sampler, fixed population | Node + raw NSPPK + feasibility | 32/32 | 0.815 | 0.615 | 100.0% | 0.00 | 0.50 | 9.31 |
| 16,000 | NodeField score sampler, fixed population | Initial | 32/32 | 0.802 | 0.633 | 100.0% | 0.00 | 0.50 | 13.00 |
| 16,000 | Fixed-population score sampler, exact predicted rank | Raw NSPPK + feasibility only | 32/32 | 0.831 | 0.574 | 100.0% | 0.00 | 0.50 | 2.91 |
| 16,000 | Fixed-population score sampler, exact predicted rank | Node + raw NSPPK + feasibility | 32/32 | 0.815 | 0.615 | 100.0% | 0.00 | 0.50 | 9.31 |
| 16,000 | Fixed-population score sampler, exact predicted rank | Initial | 32/32 | 0.802 | 0.633 | 100.0% | 0.00 | 0.50 | 13.00 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
