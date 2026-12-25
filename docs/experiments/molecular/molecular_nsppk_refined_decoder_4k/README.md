# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | additive_projected_0_exact_rank | Raw NSPPK + feasibility only | 31/32 | 0.798 | 0.583 | 96.9% | 96.9% | 96.9% | 0.65 | 4.55 |
| 4,000 | additive_projected_0_exact_rank | Node + raw NSPPK + feasibility | 31/32 | 0.806 | 0.559 | 96.9% | 96.9% | 96.9% | 0.65 | 5.58 |
| 4,000 | additive_projected_0_exact_rank | Initial | 31/32 | 0.770 | 0.630 | 96.9% | 96.9% | 96.9% | 0.65 | 17.52 |
| 4,000 | additive_proposal_aware_20_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.837 | 0.559 | 100.0% | 100.0% | 100.0% | 0.62 | 3.88 |
| 4,000 | additive_proposal_aware_20_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.837 | 0.558 | 100.0% | 100.0% | 100.0% | 0.62 | 4.78 |
| 4,000 | additive_proposal_aware_20_exact_rank | Initial | 32/32 | 0.810 | 0.606 | 100.0% | 100.0% | 100.0% | 0.62 | 14.53 |
| 4,000 | additive_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.834 | 0.568 | 100.0% | 100.0% | 100.0% | 0.62 | 3.72 |
| 4,000 | additive_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.829 | 0.574 | 100.0% | 100.0% | 100.0% | 0.62 | 5.12 |
| 4,000 | additive_proposal_aware_5_exact_rank | Initial | 32/32 | 0.804 | 0.619 | 100.0% | 100.0% | 100.0% | 0.62 | 14.56 |
| 4,000 | typed_proposal_additive_proposal_aware_20_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.832 | 0.570 | 100.0% | 100.0% | 100.0% | 0.62 | 3.34 |
| 4,000 | typed_proposal_additive_proposal_aware_20_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.829 | 0.580 | 100.0% | 100.0% | 100.0% | 0.62 | 3.47 |
| 4,000 | typed_proposal_additive_proposal_aware_20_exact_rank | Initial | 32/32 | 0.803 | 0.624 | 100.0% | 100.0% | 100.0% | 0.62 | 14.94 |
| 4,000 | typed_proposal_additive_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.832 | 0.569 | 100.0% | 100.0% | 100.0% | 0.62 | 3.94 |
| 4,000 | typed_proposal_additive_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.830 | 0.571 | 100.0% | 100.0% | 100.0% | 0.62 | 4.75 |
| 4,000 | typed_proposal_additive_proposal_aware_5_exact_rank | Initial | 32/32 | 0.808 | 0.618 | 100.0% | 100.0% | 100.0% | 0.62 | 12.91 |
| 4,000 | typed_refined_additive_proposal_aware_20_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.836 | 0.563 | 100.0% | 100.0% | 100.0% | 0.62 | 3.03 |
| 4,000 | typed_refined_additive_proposal_aware_20_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.832 | 0.567 | 100.0% | 100.0% | 100.0% | 0.62 | 3.62 |
| 4,000 | typed_refined_additive_proposal_aware_20_exact_rank | Initial | 32/32 | 0.803 | 0.620 | 100.0% | 100.0% | 100.0% | 0.62 | 14.25 |
| 4,000 | typed_refined_additive_proposal_aware_5_exact_rank | Raw NSPPK + feasibility only | 32/32 | 0.832 | 0.568 | 100.0% | 100.0% | 100.0% | 0.62 | 2.72 |
| 4,000 | typed_refined_additive_proposal_aware_5_exact_rank | Node + raw NSPPK + feasibility | 32/32 | 0.829 | 0.570 | 100.0% | 100.0% | 100.0% | 0.62 | 4.53 |
| 4,000 | typed_refined_additive_proposal_aware_5_exact_rank | Initial | 32/32 | 0.805 | 0.615 | 100.0% | 100.0% | 100.0% | 0.62 | 13.81 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
