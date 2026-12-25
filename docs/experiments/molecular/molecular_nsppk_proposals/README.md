# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | Condition-local codebook | Raw NSPPK + feasibility only | 43/48 | 0.759 | 0.538 | 89.6% | 0.25 | 0.58 | 1.79 |
| 16,000 | Condition-local codebook | Node + raw NSPPK + feasibility | 43/48 | 0.757 | 0.550 | 89.6% | 0.25 | 0.58 | 4.05 |
| 16,000 | Condition-local codebook | Initial | 43/48 | 0.739 | 0.588 | 89.6% | 0.25 | 0.58 | 10.40 |
| 16,000 | Empirical codebook | Raw NSPPK + feasibility only | 47/48 | 0.838 | 0.529 | 97.9% | 0.25 | 0.60 | 2.74 |
| 16,000 | Empirical codebook | Node + raw NSPPK + feasibility | 47/48 | 0.834 | 0.551 | 97.9% | 0.25 | 0.60 | 3.51 |
| 16,000 | Empirical codebook | Initial | 47/48 | 0.814 | 0.587 | 97.9% | 0.25 | 0.60 | 14.30 |
| 16,000 | Mixture 256 | Raw NSPPK + feasibility only | 48/48 | 0.852 | 0.530 | 100.0% | 0.25 | 0.58 | 2.67 |
| 16,000 | Mixture 256 | Node + raw NSPPK + feasibility | 48/48 | 0.854 | 0.529 | 100.0% | 0.25 | 0.58 | 5.29 |
| 16,000 | Mixture 256 | Initial | 48/48 | 0.833 | 0.572 | 100.0% | 0.25 | 0.58 | 13.25 |
| 16,000 | Mixture 64 | Raw NSPPK + feasibility only | 48/48 | 0.856 | 0.528 | 100.0% | 0.25 | 0.58 | 1.62 |
| 16,000 | Mixture 64 | Node + raw NSPPK + feasibility | 48/48 | 0.856 | 0.535 | 100.0% | 0.25 | 0.58 | 5.08 |
| 16,000 | Mixture 64 | Initial | 48/48 | 0.840 | 0.570 | 100.0% | 0.25 | 0.58 | 13.71 |
| 16,000 | Training-neighbor seed | Raw NSPPK + feasibility only | 48/48 | 0.894 | 0.448 | 75.0% | 1.19 | 2.56 | 0.00 |
| 16,000 | Training-neighbor seed | Node + raw NSPPK + feasibility | 48/48 | 0.884 | 0.468 | 0.0% | 1.19 | 2.56 | 0.00 |
| 16,000 | Training-neighbor seed | Initial | 48/48 | 0.884 | 0.468 | 0.0% | 1.19 | 2.56 | 0.00 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
