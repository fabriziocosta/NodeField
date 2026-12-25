# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | additive_projected_0_exact_rank | Raw NSPPK + feasibility only | 96/96 | 0.836 | 0.569 | 100.0% | 100.0% | 100.0% | 0.29 | 4.01 |
| 16,000 | additive_projected_0_exact_rank | Node + raw NSPPK + feasibility | 96/96 | 0.835 | 0.567 | 100.0% | 100.0% | 100.0% | 0.29 | 5.81 |
| 16,000 | additive_projected_0_exact_rank | Initial | 96/96 | 0.814 | 0.614 | 100.0% | 100.0% | 100.0% | 0.29 | 17.90 |
| 16,000 | additive_projected_5_exact_rank | Raw NSPPK + feasibility only | 95/96 | 0.831 | 0.561 | 99.0% | 99.0% | 99.0% | 0.29 | 3.71 |
| 16,000 | additive_projected_5_exact_rank | Node + raw NSPPK + feasibility | 95/96 | 0.831 | 0.561 | 99.0% | 99.0% | 99.0% | 0.29 | 5.13 |
| 16,000 | additive_projected_5_exact_rank | Initial | 95/96 | 0.808 | 0.616 | 99.0% | 99.0% | 99.0% | 0.29 | 17.64 |
| 16,000 | additive_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 95/96 | 0.834 | 0.553 | 99.0% | 99.0% | 99.0% | 0.29 | 3.60 |
| 16,000 | additive_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 95/96 | 0.830 | 0.555 | 99.0% | 99.0% | 99.0% | 0.29 | 6.34 |
| 16,000 | additive_proposal_aware_5_exact_rank | Initial | 95/96 | 0.810 | 0.606 | 99.0% | 99.0% | 99.0% | 0.29 | 16.97 |
| 16,000 | dictionary_direct_0_exact_rank | Raw NSPPK + feasibility only | 96/96 | 0.874 | 0.470 | 100.0% | 100.0% | 100.0% | 0.29 | 1.64 |
| 16,000 | dictionary_direct_0_exact_rank | Node + raw NSPPK + feasibility | 96/96 | 0.876 | 0.456 | 100.0% | 100.0% | 100.0% | 0.29 | 3.57 |
| 16,000 | dictionary_direct_0_exact_rank | Initial | 96/96 | 0.853 | 0.520 | 100.0% | 100.0% | 100.0% | 0.29 | 10.92 |
| 16,000 | dictionary_prior_projected_5_exact_rank | Raw NSPPK + feasibility only | 95/96 | 0.849 | 0.522 | 99.0% | 99.0% | 99.0% | 0.29 | 2.26 |
| 16,000 | dictionary_prior_projected_5_exact_rank | Node + raw NSPPK + feasibility | 95/96 | 0.852 | 0.511 | 99.0% | 99.0% | 99.0% | 0.29 | 3.74 |
| 16,000 | dictionary_prior_projected_5_exact_rank | Initial | 95/96 | 0.823 | 0.586 | 99.0% | 99.0% | 99.0% | 0.29 | 13.57 |
| 16,000 | Exact predicted rank, joint 0 steps | Raw NSPPK + feasibility only | 96/96 | 0.838 | 0.565 | 100.0% | 100.0% | 100.0% | 0.29 | 4.47 |
| 16,000 | Exact predicted rank, joint 0 steps | Node + raw NSPPK + feasibility | 96/96 | 0.835 | 0.565 | 100.0% | 100.0% | 100.0% | 0.29 | 5.70 |
| 16,000 | Exact predicted rank, joint 0 steps | Initial | 96/96 | 0.814 | 0.616 | 100.0% | 100.0% | 100.0% | 0.29 | 17.10 |
| 16,000 | residual_projected_5_exact_rank | Raw NSPPK + feasibility only | 95/96 | 0.833 | 0.550 | 99.0% | 99.0% | 99.0% | 0.27 | 3.34 |
| 16,000 | residual_projected_5_exact_rank | Node + raw NSPPK + feasibility | 95/96 | 0.830 | 0.557 | 99.0% | 99.0% | 99.0% | 0.27 | 5.84 |
| 16,000 | residual_projected_5_exact_rank | Initial | 95/96 | 0.806 | 0.613 | 99.0% | 99.0% | 99.0% | 0.27 | 15.80 |
| 16,000 | Fixed-population score sampler, exact predicted rank | Raw NSPPK + feasibility only | 96/96 | 0.847 | 0.537 | 100.0% | 100.0% | 100.0% | 0.29 | 3.15 |
| 16,000 | Fixed-population score sampler, exact predicted rank | Node + raw NSPPK + feasibility | 96/96 | 0.827 | 0.588 | 100.0% | 100.0% | 100.0% | 0.29 | 9.12 |
| 16,000 | Fixed-population score sampler, exact predicted rank | Initial | 96/96 | 0.819 | 0.600 | 100.0% | 100.0% | 100.0% | 0.29 | 14.34 |
| 16,000 | typed_proposal_additive_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 96/96 | 0.846 | 0.544 | 100.0% | 100.0% | 100.0% | 0.29 | 2.64 |
| 16,000 | typed_proposal_additive_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 96/96 | 0.846 | 0.538 | 100.0% | 100.0% | 100.0% | 0.29 | 4.74 |
| 16,000 | typed_proposal_additive_proposal_aware_5_exact_rank | Initial | 96/96 | 0.822 | 0.596 | 100.0% | 100.0% | 100.0% | 0.29 | 14.72 |
| 16,000 | typed_proposal_dictionary_projected_0_exact_rank | Raw NSPPK + feasibility only | 96/96 | 0.882 | 0.437 | 100.0% | 100.0% | 100.0% | 0.29 | 1.58 |
| 16,000 | typed_proposal_dictionary_projected_0_exact_rank | Node + raw NSPPK + feasibility | 96/96 | 0.882 | 0.441 | 100.0% | 100.0% | 100.0% | 0.29 | 2.73 |
| 16,000 | typed_proposal_dictionary_projected_0_exact_rank | Initial | 96/96 | 0.855 | 0.509 | 100.0% | 100.0% | 100.0% | 0.29 | 10.06 |
| 16,000 | typed_proposal_mixture_fixed_head_0_exact_rank | Raw NSPPK + feasibility only | 95/96 | 0.835 | 0.544 | 99.0% | 99.0% | 99.0% | 0.29 | 2.99 |
| 16,000 | typed_proposal_mixture_fixed_head_0_exact_rank | Node + raw NSPPK + feasibility | 95/96 | 0.830 | 0.555 | 99.0% | 99.0% | 99.0% | 0.29 | 4.80 |
| 16,000 | typed_proposal_mixture_fixed_head_0_exact_rank | Initial | 95/96 | 0.811 | 0.597 | 99.0% | 99.0% | 99.0% | 0.29 | 14.53 |
| 16,000 | typed_proposal_residual_projected_5_exact_rank | Raw NSPPK + feasibility only | 96/96 | 0.844 | 0.551 | 100.0% | 100.0% | 100.0% | 0.29 | 3.40 |
| 16,000 | typed_proposal_residual_projected_5_exact_rank | Node + raw NSPPK + feasibility | 96/96 | 0.840 | 0.556 | 100.0% | 100.0% | 100.0% | 0.29 | 5.15 |
| 16,000 | typed_proposal_residual_projected_5_exact_rank | Initial | 96/96 | 0.817 | 0.610 | 100.0% | 100.0% | 100.0% | 0.29 | 17.45 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
