# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | additive_projected_0_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.836 | 0.556 | 100.0% | 100.0% | 100.0% | 0.62 | 4.75 |
| 4,000 | additive_projected_0_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.832 | 0.559 | 100.0% | 100.0% | 100.0% | 0.62 | 5.16 |
| 4,000 | additive_projected_0_exact_rank | Initial | 32/32 | 0.799 | 0.623 | 100.0% | 100.0% | 100.0% | 0.62 | 16.84 |
| 4,000 | additive_projected_5_exact_rank | Raw NSPPK + feasibility only | 30/32 | 0.773 | 0.579 | 93.8% | 93.8% | 93.8% | 0.67 | 6.23 |
| 4,000 | additive_projected_5_exact_rank | Node + raw NSPPK + feasibility | 30/32 | 0.769 | 0.585 | 93.8% | 93.8% | 93.8% | 0.67 | 5.63 |
| 4,000 | additive_projected_5_exact_rank | Initial | 30/32 | 0.746 | 0.627 | 93.8% | 93.8% | 93.8% | 0.67 | 20.63 |
| 4,000 | residual_projected_0_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.802 | 0.576 | 96.9% | 96.9% | 96.9% | 0.65 | 5.90 |
| 4,000 | residual_projected_0_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.795 | 0.584 | 96.9% | 96.9% | 96.9% | 0.65 | 6.77 |
| 4,000 | residual_projected_0_exact_rank | Initial | 31/32 | 0.776 | 0.621 | 96.9% | 96.9% | 96.9% | 0.65 | 17.77 |
| 4,000 | residual_projected_5_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.803 | 0.572 | 96.9% | 96.9% | 96.9% | 0.65 | 6.26 |
| 4,000 | residual_projected_5_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.801 | 0.573 | 96.9% | 96.9% | 96.9% | 0.65 | 6.65 |
| 4,000 | residual_projected_5_exact_rank | Initial | 31/32 | 0.772 | 0.621 | 96.9% | 96.9% | 96.9% | 0.65 | 15.90 |
| 4,000 | surrogate_mixture_20_g0.3_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.819 | 0.586 | 100.0% | 100.0% | 100.0% | 0.62 | 11.66 |
| 4,000 | surrogate_mixture_20_g0.3_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.817 | 0.591 | 100.0% | 100.0% | 100.0% | 0.62 | 10.94 |
| 4,000 | surrogate_mixture_20_g0.3_exact_rank | Initial | 32/32 | 0.780 | 0.668 | 100.0% | 100.0% | 100.0% | 0.62 | 24.91 |
| 4,000 | surrogate_mixture_5_g0.3_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.799 | 0.579 | 96.9% | 96.9% | 96.9% | 0.65 | 5.03 |
| 4,000 | surrogate_mixture_5_g0.3_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.795 | 0.582 | 96.9% | 96.9% | 96.9% | 0.65 | 4.90 |
| 4,000 | surrogate_mixture_5_g0.3_exact_rank | Initial | 31/32 | 0.775 | 0.622 | 96.9% | 96.9% | 96.9% | 0.65 | 18.06 |
| 4,000 | surrogate_mixture_5_g1_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.804 | 0.574 | 96.9% | 96.9% | 96.9% | 0.65 | 3.84 |
| 4,000 | surrogate_mixture_5_g1_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.806 | 0.566 | 96.9% | 96.9% | 96.9% | 0.65 | 5.81 |
| 4,000 | surrogate_mixture_5_g1_exact_rank | Initial | 31/32 | 0.776 | 0.617 | 96.9% | 96.9% | 96.9% | 0.65 | 16.13 |
| 4,000 | surrogate_residual_20_g1_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.797 | 0.584 | 96.9% | 96.9% | 96.9% | 0.65 | 4.55 |
| 4,000 | surrogate_residual_20_g1_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.792 | 0.591 | 96.9% | 96.9% | 96.9% | 0.65 | 7.87 |
| 4,000 | surrogate_residual_20_g1_exact_rank | Initial | 31/32 | 0.768 | 0.645 | 96.9% | 96.9% | 96.9% | 0.65 | 16.71 |
| 4,000 | surrogate_residual_5_g0.3_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.802 | 0.578 | 96.9% | 96.9% | 96.9% | 0.65 | 5.35 |
| 4,000 | surrogate_residual_5_g0.3_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.796 | 0.581 | 96.9% | 96.9% | 96.9% | 0.65 | 6.71 |
| 4,000 | surrogate_residual_5_g0.3_exact_rank | Initial | 31/32 | 0.768 | 0.634 | 96.9% | 96.9% | 96.9% | 0.65 | 17.55 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
