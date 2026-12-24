# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | NodeField direct mixture + head | Raw NSPPK + feasibility only | 47/48 | 0.799 | 0.583 | 97.9% | 0.62 | 1.38 | 4.55 |
| 4,000 | NodeField direct mixture + head | Node + raw NSPPK + feasibility | 47/48 | 0.792 | 0.598 | 97.9% | 0.62 | 1.38 | 6.96 |
| 4,000 | NodeField direct mixture + head | Initial | 47/48 | 0.762 | 0.645 | 97.9% | 0.62 | 1.38 | 16.68 |
| 4,000 | NodeField mixture warm-start | Raw NSPPK + feasibility only | 26/48 | 0.459 | 0.764 | 54.2% | 0.62 | 5.12 | 6.12 |
| 4,000 | NodeField mixture warm-start | Node + raw NSPPK + feasibility | 26/48 | 0.451 | 0.814 | 54.2% | 0.62 | 5.12 | 7.08 |
| 4,000 | NodeField mixture warm-start | Initial | 26/48 | 0.447 | 0.863 | 54.2% | 0.62 | 5.12 | 11.77 |
| 4,000 | NodeField score sampler | Raw NSPPK + feasibility only | 31/48 | 0.542 | 0.741 | 64.6% | 0.62 | 4.45 | 6.16 |
| 4,000 | NodeField score sampler | Node + raw NSPPK + feasibility | 31/48 | 0.540 | 0.783 | 64.6% | 0.62 | 4.45 | 9.74 |
| 4,000 | NodeField score sampler | Initial | 31/48 | 0.531 | 0.830 | 64.6% | 0.62 | 4.45 | 11.13 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](../../../notebooks/experiments/12_molecular_nsppk_conditioning.ipynb).
