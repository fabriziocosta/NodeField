# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | additive_projected_0_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.827 | 0.583 | 100.0% | 100.0% | 100.0% | 0.62 | 4.91 |
| 4,000 | additive_projected_0_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.823 | 0.583 | 100.0% | 100.0% | 100.0% | 0.62 | 4.81 |
| 4,000 | additive_projected_0_exact_rank | Initial | 32/32 | 0.795 | 0.630 | 100.0% | 100.0% | 100.0% | 0.62 | 18.81 |
| 4,000 | additive_projected_1_exact_rank | Raw NSPPK + feasibility only | 30/32 | 0.769 | 0.591 | 93.8% | 93.8% | 93.8% | 0.67 | 5.30 |
| 4,000 | additive_projected_1_exact_rank | Node + raw NSPPK + feasibility | 30/32 | 0.769 | 0.590 | 93.8% | 93.8% | 93.8% | 0.67 | 6.20 |
| 4,000 | additive_projected_1_exact_rank | Initial | 30/32 | 0.745 | 0.631 | 93.8% | 93.8% | 93.8% | 0.67 | 21.17 |
| 4,000 | additive_projected_20_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.797 | 0.584 | 96.9% | 96.9% | 96.9% | 0.65 | 5.03 |
| 4,000 | additive_projected_20_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.794 | 0.584 | 96.9% | 96.9% | 96.9% | 0.65 | 7.19 |
| 4,000 | additive_projected_20_exact_rank | Initial | 31/32 | 0.761 | 0.647 | 96.9% | 96.9% | 96.9% | 0.65 | 15.35 |
| 4,000 | additive_projected_50_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.815 | 0.593 | 100.0% | 100.0% | 100.0% | 0.62 | 7.72 |
| 4,000 | additive_projected_50_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.807 | 0.600 | 100.0% | 100.0% | 100.0% | 0.62 | 9.28 |
| 4,000 | additive_projected_50_exact_rank | Initial | 32/32 | 0.771 | 0.664 | 100.0% | 100.0% | 100.0% | 0.62 | 22.31 |
| 4,000 | additive_projected_5_exact_rank | Raw NSPPK + feasibility only | 30/32 | 0.772 | 0.584 | 93.8% | 93.8% | 93.8% | 0.67 | 5.00 |
| 4,000 | additive_projected_5_exact_rank | Node + raw NSPPK + feasibility | 30/32 | 0.765 | 0.591 | 93.8% | 93.8% | 93.8% | 0.67 | 6.70 |
| 4,000 | additive_projected_5_exact_rank | Initial | 30/32 | 0.744 | 0.639 | 93.8% | 93.8% | 93.8% | 0.67 | 20.20 |
| 4,000 | Exact predicted rank, joint 0 steps | Raw NSPPK + feasibility only | 31/32 | 0.801 | 0.583 | 96.9% | 96.9% | 96.9% | 0.65 | 5.26 |
| 4,000 | Exact predicted rank, joint 0 steps | Node + raw NSPPK + feasibility | 31/32 | 0.795 | 0.585 | 96.9% | 96.9% | 96.9% | 0.65 | 6.42 |
| 4,000 | Exact predicted rank, joint 0 steps | Initial | 31/32 | 0.769 | 0.633 | 96.9% | 96.9% | 96.9% | 0.65 | 18.10 |
| 4,000 | Exact predicted rank, joint 1 steps | Raw NSPPK + feasibility only | 31/32 | 0.795 | 0.591 | 96.9% | 96.9% | 96.9% | 0.65 | 5.35 |
| 4,000 | Exact predicted rank, joint 1 steps | Node + raw NSPPK + feasibility | 31/32 | 0.795 | 0.584 | 96.9% | 96.9% | 96.9% | 0.65 | 6.52 |
| 4,000 | Exact predicted rank, joint 1 steps | Initial | 31/32 | 0.765 | 0.644 | 96.9% | 96.9% | 96.9% | 0.65 | 20.84 |
| 4,000 | Exact predicted rank, joint 20 steps | Raw NSPPK + feasibility only | 32/32 | 0.824 | 0.576 | 100.0% | 100.0% | 100.0% | 0.62 | 6.03 |
| 4,000 | Exact predicted rank, joint 20 steps | Node + raw NSPPK + feasibility | 32/32 | 0.818 | 0.585 | 100.0% | 100.0% | 100.0% | 0.62 | 7.75 |
| 4,000 | Exact predicted rank, joint 20 steps | Initial | 32/32 | 0.787 | 0.645 | 100.0% | 100.0% | 100.0% | 0.62 | 17.72 |
| 4,000 | Exact predicted rank, joint 50 steps | Raw NSPPK + feasibility only | 32/32 | 0.815 | 0.590 | 100.0% | 100.0% | 100.0% | 0.62 | 7.22 |
| 4,000 | Exact predicted rank, joint 50 steps | Node + raw NSPPK + feasibility | 32/32 | 0.806 | 0.602 | 100.0% | 100.0% | 100.0% | 0.62 | 10.16 |
| 4,000 | Exact predicted rank, joint 50 steps | Initial | 32/32 | 0.772 | 0.667 | 100.0% | 100.0% | 100.0% | 0.62 | 25.53 |
| 4,000 | Exact predicted rank, joint 5 steps | Raw NSPPK + feasibility only | 32/32 | 0.828 | 0.578 | 100.0% | 100.0% | 100.0% | 0.62 | 5.75 |
| 4,000 | Exact predicted rank, joint 5 steps | Node + raw NSPPK + feasibility | 32/32 | 0.820 | 0.583 | 100.0% | 100.0% | 100.0% | 0.62 | 6.84 |
| 4,000 | Exact predicted rank, joint 5 steps | Initial | 32/32 | 0.795 | 0.637 | 100.0% | 100.0% | 100.0% | 0.62 | 23.00 |
| 4,000 | residual_direct_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.800 | 0.577 | 96.9% | 96.9% | 96.9% | 0.65 | 3.65 |
| 4,000 | residual_direct_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.793 | 0.584 | 96.9% | 96.9% | 96.9% | 0.65 | 4.61 |
| 4,000 | residual_direct_exact_rank | Initial | 31/32 | 0.775 | 0.616 | 96.9% | 96.9% | 96.9% | 0.65 | 16.23 |
| 4,000 | residual_projected_0_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.829 | 0.575 | 100.0% | 100.0% | 100.0% | 0.62 | 3.72 |
| 4,000 | residual_projected_0_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.824 | 0.577 | 100.0% | 100.0% | 100.0% | 0.62 | 4.78 |
| 4,000 | residual_projected_0_exact_rank | Initial | 32/32 | 0.803 | 0.611 | 100.0% | 100.0% | 100.0% | 0.62 | 16.38 |
| 4,000 | residual_projected_1_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.827 | 0.580 | 100.0% | 100.0% | 100.0% | 0.62 | 4.38 |
| 4,000 | residual_projected_1_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.829 | 0.572 | 100.0% | 100.0% | 100.0% | 0.62 | 6.09 |
| 4,000 | residual_projected_1_exact_rank | Initial | 32/32 | 0.804 | 0.619 | 100.0% | 100.0% | 100.0% | 0.62 | 18.09 |
| 4,000 | residual_projected_20_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.791 | 0.596 | 96.9% | 96.9% | 96.9% | 0.65 | 6.52 |
| 4,000 | residual_projected_20_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.795 | 0.585 | 96.9% | 96.9% | 96.9% | 0.65 | 6.55 |
| 4,000 | residual_projected_20_exact_rank | Initial | 31/32 | 0.758 | 0.656 | 96.9% | 96.9% | 96.9% | 0.65 | 17.16 |
| 4,000 | residual_projected_50_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.815 | 0.596 | 100.0% | 100.0% | 100.0% | 0.62 | 4.88 |
| 4,000 | residual_projected_50_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.813 | 0.596 | 100.0% | 100.0% | 100.0% | 0.62 | 6.47 |
| 4,000 | residual_projected_50_exact_rank | Initial | 32/32 | 0.780 | 0.660 | 100.0% | 100.0% | 100.0% | 0.62 | 20.62 |
| 4,000 | residual_projected_5_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.801 | 0.574 | 96.9% | 96.9% | 96.9% | 0.65 | 3.58 |
| 4,000 | residual_projected_5_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.801 | 0.572 | 96.9% | 96.9% | 96.9% | 0.65 | 4.81 |
| 4,000 | residual_projected_5_exact_rank | Initial | 31/32 | 0.776 | 0.619 | 96.9% | 96.9% | 96.9% | 0.65 | 16.68 |
| 4,000 | Fixed-population score sampler, exact predicted rank | Raw NSPPK + feasibility only | 32/32 | 0.825 | 0.586 | 100.0% | 100.0% | 100.0% | 0.62 | 4.81 |
| 4,000 | Fixed-population score sampler, exact predicted rank | Node + raw NSPPK + feasibility | 32/32 | 0.803 | 0.629 | 100.0% | 100.0% | 100.0% | 0.62 | 10.78 |
| 4,000 | Fixed-population score sampler, exact predicted rank | Initial | 32/32 | 0.796 | 0.647 | 100.0% | 100.0% | 100.0% | 0.62 | 19.12 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
