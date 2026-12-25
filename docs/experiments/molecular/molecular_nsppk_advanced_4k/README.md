# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | gaussian_refiner_1_exact_rank | Raw NSPPK + feasibility only | 30/32 | 0.772 | 0.579 | 93.8% | 0.00 | 0.67 | 4.07 |
| 4,000 | gaussian_refiner_1_exact_rank | Node + raw NSPPK + feasibility | 30/32 | 0.760 | 0.602 | 93.8% | 0.00 | 0.67 | 6.83 |
| 4,000 | gaussian_refiner_1_exact_rank | Initial | 30/32 | 0.743 | 0.635 | 93.8% | 0.00 | 0.67 | 20.30 |
| 4,000 | gaussian_refiner_20_exact_rank | Raw NSPPK + feasibility only | 28/32 | 0.711 | 0.601 | 87.5% | 0.00 | 0.71 | 5.50 |
| 4,000 | gaussian_refiner_20_exact_rank | Node + raw NSPPK + feasibility | 28/32 | 0.706 | 0.618 | 87.5% | 0.00 | 0.71 | 7.64 |
| 4,000 | gaussian_refiner_20_exact_rank | Initial | 28/32 | 0.686 | 0.648 | 87.5% | 0.00 | 0.71 | 22.96 |
| 4,000 | gaussian_refiner_50_exact_rank | Raw NSPPK + feasibility only | 29/32 | 0.730 | 0.608 | 90.6% | 0.00 | 0.69 | 7.90 |
| 4,000 | gaussian_refiner_50_exact_rank | Node + raw NSPPK + feasibility | 29/32 | 0.725 | 0.617 | 90.6% | 0.00 | 0.69 | 10.21 |
| 4,000 | gaussian_refiner_50_exact_rank | Initial | 29/32 | 0.697 | 0.675 | 90.6% | 0.00 | 0.69 | 27.76 |
| 4,000 | gaussian_refiner_5_exact_rank | Raw NSPPK + feasibility only | 30/32 | 0.772 | 0.582 | 93.8% | 0.00 | 0.67 | 4.83 |
| 4,000 | gaussian_refiner_5_exact_rank | Node + raw NSPPK + feasibility | 30/32 | 0.763 | 0.596 | 93.8% | 0.00 | 0.67 | 6.60 |
| 4,000 | gaussian_refiner_5_exact_rank | Initial | 30/32 | 0.744 | 0.630 | 93.8% | 0.00 | 0.67 | 17.33 |
| 4,000 | Exact predicted rank, joint 0 steps | Raw NSPPK + feasibility only | 31/32 | 0.799 | 0.579 | 96.9% | 0.00 | 0.65 | 4.19 |
| 4,000 | Exact predicted rank, joint 0 steps | Node + raw NSPPK + feasibility | 31/32 | 0.787 | 0.602 | 96.9% | 0.00 | 0.65 | 7.06 |
| 4,000 | Exact predicted rank, joint 0 steps | Initial | 31/32 | 0.770 | 0.630 | 96.9% | 0.00 | 0.65 | 20.23 |
| 4,000 | Exact predicted rank, joint 1 steps | Raw NSPPK + feasibility only | 32/32 | 0.820 | 0.587 | 100.0% | 0.00 | 0.62 | 5.06 |
| 4,000 | Exact predicted rank, joint 1 steps | Node + raw NSPPK + feasibility | 32/32 | 0.815 | 0.598 | 100.0% | 0.00 | 0.62 | 7.41 |
| 4,000 | Exact predicted rank, joint 1 steps | Initial | 32/32 | 0.794 | 0.632 | 100.0% | 0.00 | 0.62 | 16.25 |
| 4,000 | Exact predicted rank, joint 20 steps | Raw NSPPK + feasibility only | 30/32 | 0.766 | 0.590 | 93.8% | 0.00 | 0.67 | 5.17 |
| 4,000 | Exact predicted rank, joint 20 steps | Node + raw NSPPK + feasibility | 30/32 | 0.765 | 0.595 | 93.8% | 0.00 | 0.67 | 7.23 |
| 4,000 | Exact predicted rank, joint 20 steps | Initial | 30/32 | 0.739 | 0.637 | 93.8% | 0.00 | 0.67 | 19.57 |
| 4,000 | Exact predicted rank, joint 50 steps | Raw NSPPK + feasibility only | 28/32 | 0.712 | 0.597 | 87.5% | 0.00 | 0.71 | 5.11 |
| 4,000 | Exact predicted rank, joint 50 steps | Node + raw NSPPK + feasibility | 28/32 | 0.705 | 0.615 | 87.5% | 0.00 | 0.71 | 7.21 |
| 4,000 | Exact predicted rank, joint 50 steps | Initial | 28/32 | 0.685 | 0.647 | 87.5% | 0.00 | 0.71 | 18.25 |
| 4,000 | Exact predicted rank, joint 5 steps | Raw NSPPK + feasibility only | 31/32 | 0.798 | 0.575 | 96.9% | 0.00 | 0.65 | 4.48 |
| 4,000 | Exact predicted rank, joint 5 steps | Node + raw NSPPK + feasibility | 31/32 | 0.787 | 0.601 | 96.9% | 0.00 | 0.65 | 5.84 |
| 4,000 | Exact predicted rank, joint 5 steps | Initial | 31/32 | 0.765 | 0.640 | 96.9% | 0.00 | 0.65 | 14.71 |
| 4,000 | proposal_aware_1_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.800 | 0.579 | 96.9% | 0.00 | 0.65 | 4.29 |
| 4,000 | proposal_aware_1_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.793 | 0.591 | 96.9% | 0.00 | 0.65 | 7.13 |
| 4,000 | proposal_aware_1_exact_rank | Initial | 31/32 | 0.771 | 0.630 | 96.9% | 0.00 | 0.65 | 19.13 |
| 4,000 | proposal_aware_20_exact_rank | Raw NSPPK + feasibility only | 29/32 | 0.742 | 0.596 | 90.6% | 0.00 | 0.69 | 4.97 |
| 4,000 | proposal_aware_20_exact_rank | Node + raw NSPPK + feasibility | 29/32 | 0.739 | 0.605 | 90.6% | 0.00 | 0.69 | 7.03 |
| 4,000 | proposal_aware_20_exact_rank | Initial | 29/32 | 0.712 | 0.654 | 90.6% | 0.00 | 0.69 | 17.21 |
| 4,000 | proposal_aware_50_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.796 | 0.596 | 96.9% | 0.00 | 0.65 | 4.90 |
| 4,000 | proposal_aware_50_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.789 | 0.616 | 96.9% | 0.00 | 0.65 | 6.94 |
| 4,000 | proposal_aware_50_exact_rank | Initial | 31/32 | 0.767 | 0.649 | 96.9% | 0.00 | 0.65 | 21.58 |
| 4,000 | proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.799 | 0.584 | 96.9% | 0.00 | 0.65 | 5.23 |
| 4,000 | proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.796 | 0.599 | 96.9% | 0.00 | 0.65 | 6.71 |
| 4,000 | proposal_aware_5_exact_rank | Initial | 31/32 | 0.769 | 0.644 | 96.9% | 0.00 | 0.65 | 18.10 |
| 4,000 | Fixed-population score sampler, exact predicted rank | Raw NSPPK + feasibility only | 32/32 | 0.826 | 0.591 | 100.0% | 0.00 | 0.62 | 2.94 |
| 4,000 | Fixed-population score sampler, exact predicted rank | Node + raw NSPPK + feasibility | 32/32 | 0.809 | 0.630 | 100.0% | 0.00 | 0.62 | 9.41 |
| 4,000 | Fixed-population score sampler, exact predicted rank | Initial | 32/32 | 0.800 | 0.646 | 100.0% | 0.00 | 0.62 | 14.00 |
| 4,000 | typed_clean_mixture_fixed_head_0_exact_rank | Raw NSPPK + feasibility only | 30/32 | 0.770 | 0.595 | 93.8% | 0.00 | 0.67 | 3.73 |
| 4,000 | typed_clean_mixture_fixed_head_0_exact_rank | Node + raw NSPPK + feasibility | 30/32 | 0.764 | 0.600 | 93.8% | 0.00 | 0.67 | 6.20 |
| 4,000 | typed_clean_mixture_fixed_head_0_exact_rank | Initial | 30/32 | 0.742 | 0.647 | 93.8% | 0.00 | 0.67 | 15.77 |
| 4,000 | typed_clean_proposal_aware_20_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.803 | 0.585 | 96.9% | 0.00 | 0.65 | 3.26 |
| 4,000 | typed_clean_proposal_aware_20_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.793 | 0.610 | 96.9% | 0.00 | 0.65 | 4.03 |
| 4,000 | typed_clean_proposal_aware_20_exact_rank | Initial | 31/32 | 0.773 | 0.675 | 96.9% | 0.00 | 0.65 | 13.68 |
| 4,000 | typed_clean_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.799 | 0.583 | 96.9% | 0.00 | 0.65 | 4.03 |
| 4,000 | typed_clean_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.794 | 0.591 | 96.9% | 0.00 | 0.65 | 5.42 |
| 4,000 | typed_clean_proposal_aware_5_exact_rank | Initial | 31/32 | 0.775 | 0.637 | 96.9% | 0.00 | 0.65 | 16.26 |
| 4,000 | typed_proposal_mixture_fixed_head_0_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.828 | 0.574 | 100.0% | 0.00 | 0.62 | 4.19 |
| 4,000 | typed_proposal_mixture_fixed_head_0_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.820 | 0.589 | 100.0% | 0.00 | 0.62 | 5.22 |
| 4,000 | typed_proposal_mixture_fixed_head_0_exact_rank | Initial | 32/32 | 0.802 | 0.626 | 100.0% | 0.00 | 0.62 | 13.12 |
| 4,000 | typed_proposal_proposal_aware_20_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.799 | 0.588 | 96.9% | 0.00 | 0.65 | 3.19 |
| 4,000 | typed_proposal_proposal_aware_20_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.797 | 0.598 | 96.9% | 0.00 | 0.65 | 4.58 |
| 4,000 | typed_proposal_proposal_aware_20_exact_rank | Initial | 31/32 | 0.777 | 0.644 | 96.9% | 0.00 | 0.65 | 13.97 |
| 4,000 | typed_proposal_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.832 | 0.563 | 100.0% | 0.00 | 0.62 | 3.53 |
| 4,000 | typed_proposal_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.824 | 0.587 | 100.0% | 0.00 | 0.62 | 4.56 |
| 4,000 | typed_proposal_proposal_aware_5_exact_rank | Initial | 32/32 | 0.804 | 0.626 | 100.0% | 0.00 | 0.62 | 12.50 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
