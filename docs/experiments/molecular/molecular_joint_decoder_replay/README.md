# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | additive_projected_0_exact_rank_joint_hard_inventory_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.826 | 0.584 | 100.0% | 0.00 | 0.62 | 4.75 |
| 4,000 | additive_projected_0_exact_rank_joint_hard_inventory_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.823 | 0.582 | 100.0% | 0.00 | 0.62 | 4.72 |
| 4,000 | additive_projected_0_exact_rank_joint_hard_inventory_exact_rank | Initial | 32/32 | 0.795 | 0.629 | 100.0% | 0.00 | 0.62 | 18.94 |
| 4,000 | additive_projected_0_exact_rank_joint_soft_inventory_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.815 | 0.600 | 100.0% | 0.00 | 2.44 | 3.66 |
| 4,000 | additive_projected_0_exact_rank_joint_soft_inventory_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.812 | 0.596 | 100.0% | 0.00 | 2.44 | 8.44 |
| 4,000 | additive_projected_0_exact_rank_joint_soft_inventory_exact_rank | Initial | 32/32 | 0.786 | 0.643 | 100.0% | 0.00 | 2.44 | 17.94 |
| 4,000 | additive_projected_0_exact_rank_separate_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.827 | 0.583 | 100.0% | 0.00 | 0.62 | 4.91 |
| 4,000 | additive_projected_0_exact_rank_separate_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.823 | 0.583 | 100.0% | 0.00 | 0.62 | 4.81 |
| 4,000 | additive_projected_0_exact_rank_separate_exact_rank | Initial | 32/32 | 0.795 | 0.630 | 100.0% | 0.00 | 0.62 | 18.81 |
| 4,000 | residual_projected_0_exact_rank_joint_hard_inventory_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.831 | 0.572 | 100.0% | 0.00 | 0.62 | 4.22 |
| 4,000 | residual_projected_0_exact_rank_joint_hard_inventory_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.825 | 0.575 | 100.0% | 0.00 | 0.62 | 5.62 |
| 4,000 | residual_projected_0_exact_rank_joint_hard_inventory_exact_rank | Initial | 32/32 | 0.802 | 0.610 | 100.0% | 0.00 | 0.62 | 17.22 |
| 4,000 | residual_projected_0_exact_rank_joint_soft_inventory_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.812 | 0.601 | 100.0% | 0.00 | 2.75 | 5.66 |
| 4,000 | residual_projected_0_exact_rank_joint_soft_inventory_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.805 | 0.607 | 100.0% | 0.00 | 2.75 | 6.22 |
| 4,000 | residual_projected_0_exact_rank_joint_soft_inventory_exact_rank | Initial | 32/32 | 0.780 | 0.649 | 100.0% | 0.00 | 2.75 | 17.41 |
| 4,000 | residual_projected_0_exact_rank_separate_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.829 | 0.575 | 100.0% | 0.00 | 0.62 | 3.72 |
| 4,000 | residual_projected_0_exact_rank_separate_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.824 | 0.577 | 100.0% | 0.00 | 0.62 | 4.78 |
| 4,000 | residual_projected_0_exact_rank_separate_exact_rank | Initial | 32/32 | 0.803 | 0.611 | 100.0% | 0.00 | 0.62 | 16.38 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
