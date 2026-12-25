# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | reward_best | Raw NSPPK + feasibility only | 95/96 | 0.860 | 0.499 | 99.0% | 99.0% | 99.0% | 0.21 | 2.22 |
| 16,000 | reward_best | Node + raw NSPPK + feasibility | 95/96 | 0.866 | 0.478 | 99.0% | 99.0% | 99.0% | 0.21 | 2.85 |
| 16,000 | reward_best | Initial | 95/96 | 0.841 | 0.546 | 99.0% | 99.0% | 99.0% | 0.21 | 14.85 |
| 16,000 | reward_control | Raw NSPPK + feasibility only | 95/96 | 0.858 | 0.502 | 99.0% | 99.0% | 99.0% | 0.21 | 2.09 |
| 16,000 | reward_control | Node + raw NSPPK + feasibility | 95/96 | 0.859 | 0.498 | 99.0% | 99.0% | 99.0% | 0.21 | 3.69 |
| 16,000 | reward_control | Initial | 95/96 | 0.841 | 0.543 | 99.0% | 99.0% | 99.0% | 0.21 | 14.36 |
| 16,000 | reward_random | Raw NSPPK + feasibility only | 95/96 | 0.861 | 0.491 | 99.0% | 99.0% | 99.0% | 0.21 | 2.39 |
| 16,000 | reward_random | Node + raw NSPPK + feasibility | 95/96 | 0.863 | 0.483 | 99.0% | 99.0% | 99.0% | 0.21 | 3.26 |
| 16,000 | reward_random | Initial | 95/96 | 0.839 | 0.549 | 99.0% | 99.0% | 99.0% | 0.21 | 14.60 |
| 16,000 | reward_realized | Raw NSPPK + feasibility only | 95/96 | 0.859 | 0.498 | 99.0% | 99.0% | 99.0% | 0.21 | 1.89 |
| 16,000 | reward_realized | Node + raw NSPPK + feasibility | 95/96 | 0.862 | 0.486 | 99.0% | 99.0% | 99.0% | 0.21 | 3.18 |
| 16,000 | reward_realized | Initial | 95/96 | 0.839 | 0.555 | 99.0% | 99.0% | 99.0% | 0.21 | 14.87 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
