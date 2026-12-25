# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | NodeField direct mixture + head | Raw NSPPK + feasibility only | 47/48 | 0.799 | 0.580 | 97.9% | 0.56 | 1.21 | 2.17 |
| 16,000 | NodeField direct mixture + head | Node + raw NSPPK + feasibility | 47/48 | 0.791 | 0.593 | 97.9% | 0.56 | 1.21 | 3.53 |
| 16,000 | NodeField direct mixture + head | Initial | 47/48 | 0.767 | 0.645 | 97.9% | 0.56 | 1.21 | 8.96 |
| 16,000 | Sequential + joint 0 steps | Raw NSPPK + feasibility only | 42/48 | 0.731 | 0.847 | 87.5% | 0.56 | 5.86 | 4.69 |
| 16,000 | Sequential + joint 0 steps | Node + raw NSPPK + feasibility | 42/48 | 0.727 | 0.874 | 87.5% | 0.56 | 5.86 | 5.71 |
| 16,000 | Sequential + joint 0 steps | Initial | 42/48 | 0.716 | 0.977 | 87.5% | 0.56 | 5.86 | 8.76 |
| 16,000 | Sequential + joint 20 steps | Raw NSPPK + feasibility only | 34/48 | 0.591 | 0.842 | 70.8% | 0.56 | 5.65 | 4.24 |
| 16,000 | Sequential + joint 20 steps | Node + raw NSPPK + feasibility | 34/48 | 0.588 | 0.858 | 70.8% | 0.56 | 5.65 | 5.88 |
| 16,000 | Sequential + joint 20 steps | Initial | 34/48 | 0.578 | 0.968 | 70.8% | 0.56 | 5.65 | 9.47 |
| 16,000 | Sequential + joint 5 steps | Raw NSPPK + feasibility only | 27/48 | 0.475 | 0.687 | 56.2% | 0.56 | 4.70 | 3.67 |
| 16,000 | Sequential + joint 5 steps | Node + raw NSPPK + feasibility | 27/48 | 0.469 | 0.723 | 56.2% | 0.56 | 4.70 | 5.44 |
| 16,000 | Sequential + joint 5 steps | Initial | 27/48 | 0.464 | 0.767 | 56.2% | 0.56 | 4.70 | 8.33 |
| 16,000 | Sequential + joint 50 steps | Raw NSPPK + feasibility only | 29/48 | 0.507 | 0.873 | 60.4% | 0.56 | 5.93 | 6.86 |
| 16,000 | Sequential + joint 50 steps | Node + raw NSPPK + feasibility | 29/48 | 0.504 | 0.939 | 60.4% | 0.56 | 5.93 | 8.38 |
| 16,000 | Sequential + joint 50 steps | Initial | 29/48 | 0.498 | 1.017 | 60.4% | 0.56 | 5.93 | 11.76 |
| 16,000 | NodeField score sampler | Raw NSPPK + feasibility only | 37/48 | 0.644 | 0.831 | 77.1% | 0.56 | 5.54 | 5.65 |
| 16,000 | NodeField score sampler | Node + raw NSPPK + feasibility | 37/48 | 0.638 | 0.887 | 77.1% | 0.56 | 5.54 | 8.03 |
| 16,000 | NodeField score sampler | Initial | 37/48 | 0.631 | 0.964 | 77.1% | 0.56 | 5.54 | 7.62 |
| 4,000 | NodeField direct mixture + head | Raw NSPPK + feasibility only | 47/48 | 0.799 | 0.583 | 97.9% | 0.62 | 1.38 | 4.55 |
| 4,000 | NodeField direct mixture + head | Node + raw NSPPK + feasibility | 47/48 | 0.792 | 0.598 | 97.9% | 0.62 | 1.38 | 6.96 |
| 4,000 | NodeField direct mixture + head | Initial | 47/48 | 0.762 | 0.645 | 97.9% | 0.62 | 1.38 | 16.68 |
| 4,000 | NodeField mixture warm-start | Raw NSPPK + feasibility only | 26/48 | 0.459 | 0.764 | 54.2% | 0.62 | 5.12 | 6.12 |
| 4,000 | NodeField mixture warm-start | Node + raw NSPPK + feasibility | 26/48 | 0.451 | 0.814 | 54.2% | 0.62 | 5.12 | 7.08 |
| 4,000 | NodeField mixture warm-start | Initial | 26/48 | 0.447 | 0.863 | 54.2% | 0.62 | 5.12 | 11.77 |
| 4,000 | NodeField score sampler | Raw NSPPK + feasibility only | 31/48 | 0.542 | 0.741 | 64.6% | 0.62 | 4.45 | 6.16 |
| 4,000 | NodeField score sampler | Node + raw NSPPK + feasibility | 31/48 | 0.540 | 0.783 | 64.6% | 0.62 | 4.45 | 9.74 |
| 4,000 | NodeField score sampler | Initial | 31/48 | 0.531 | 0.830 | 64.6% | 0.62 | 4.45 | 11.13 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
