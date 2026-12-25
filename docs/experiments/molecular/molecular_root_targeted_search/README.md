# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | residual_projected_0_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.839 | 0.557 | 100.0% | 0.00 | 0.62 | 1.91 |
| 4,000 | residual_projected_0_exact_rank | Initial | 32/32 | 0.803 | 0.611 | 100.0% | 0.00 | 0.62 | 16.38 |
| 4,000 | residual_projected_0_exact_rank | Root residual targeted | 32/32 | 0.835 | 0.563 | 100.0% | 0.00 | 0.62 | 2.62 |
| 4,000 | residual_projected_0_exact_rank | Root residual + node consistency | 32/32 | 0.843 | 0.535 | 100.0% | 0.00 | 0.62 | 3.06 |
| 4,000 | residual_projected_0_exact_rank | Root residual + sqrt counts | 32/32 | 0.835 | 0.561 | 100.0% | 0.00 | 0.62 | 3.03 |
| 4,000 | residual_projected_0_exact_rank | Uniform root objective | 32/32 | 0.839 | 0.557 | 100.0% | 0.00 | 0.62 | 1.91 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
