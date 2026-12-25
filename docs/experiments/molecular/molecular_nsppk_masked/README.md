# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Maintained NodeField comparison on the fixed learning-curve targets.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,000 | NodeField direct mixture + head | Raw NSPPK + feasibility only | 31/32 | 0.795 | 0.573 | 96.9% | 0.62 | 1.39 | 4.32 |
| 4,000 | NodeField direct mixture + head | Node + raw NSPPK + feasibility | 31/32 | 0.786 | 0.585 | 96.9% | 0.62 | 1.39 | 5.13 |
| 4,000 | NodeField direct mixture + head | Initial | 31/32 | 0.760 | 0.630 | 96.9% | 0.62 | 1.39 | 15.48 |
| 4,000 | Sequential + joint 0 steps | Raw NSPPK + feasibility only | 20/32 | 0.516 | 0.837 | 62.5% | 0.62 | 5.20 | 8.05 |
| 4,000 | Sequential + joint 0 steps | Node + raw NSPPK + feasibility | 20/32 | 0.510 | 0.883 | 62.5% | 0.62 | 5.20 | 9.35 |
| 4,000 | Sequential + joint 0 steps | Initial | 20/32 | 0.502 | 0.946 | 62.5% | 0.62 | 5.20 | 14.15 |
| 4,000 | Sequential + joint 20 steps | Raw NSPPK + feasibility only | 18/32 | 0.469 | 0.767 | 56.2% | 0.62 | 5.22 | 3.61 |
| 4,000 | Sequential + joint 20 steps | Node + raw NSPPK + feasibility | 18/32 | 0.461 | 0.813 | 56.2% | 0.62 | 5.22 | 7.06 |
| 4,000 | Sequential + joint 20 steps | Initial | 18/32 | 0.455 | 0.873 | 56.2% | 0.62 | 5.22 | 9.61 |
| 4,000 | Sequential + joint 5 steps | Raw NSPPK + feasibility only | 19/32 | 0.494 | 0.813 | 59.4% | 0.62 | 5.32 | 7.68 |
| 4,000 | Sequential + joint 5 steps | Node + raw NSPPK + feasibility | 19/32 | 0.492 | 0.864 | 59.4% | 0.62 | 5.32 | 9.95 |
| 4,000 | Sequential + joint 5 steps | Initial | 19/32 | 0.481 | 0.923 | 59.4% | 0.62 | 5.32 | 12.47 |
| 4,000 | Sequential + joint 50 steps | Raw NSPPK + feasibility only | 18/32 | 0.466 | 0.836 | 56.2% | 0.62 | 5.28 | 10.50 |
| 4,000 | Sequential + joint 50 steps | Node + raw NSPPK + feasibility | 18/32 | 0.461 | 0.885 | 56.2% | 0.62 | 5.28 | 13.78 |
| 4,000 | Sequential + joint 50 steps | Initial | 18/32 | 0.453 | 0.985 | 56.2% | 0.62 | 5.28 | 21.89 |
| 4,000 | Mask-fixed joint 0 steps | Raw NSPPK + feasibility only | 31/32 | 0.791 | 0.578 | 96.9% | 0.62 | 1.39 | 3.87 |
| 4,000 | Mask-fixed joint 0 steps | Node + raw NSPPK + feasibility | 31/32 | 0.786 | 0.586 | 96.9% | 0.62 | 1.39 | 6.48 |
| 4,000 | Mask-fixed joint 0 steps | Initial | 31/32 | 0.761 | 0.628 | 96.9% | 0.62 | 1.39 | 20.61 |
| 4,000 | Mask-fixed joint 20 steps | Raw NSPPK + feasibility only | 31/32 | 0.781 | 0.594 | 96.9% | 0.62 | 1.39 | 4.74 |
| 4,000 | Mask-fixed joint 20 steps | Node + raw NSPPK + feasibility | 31/32 | 0.771 | 0.610 | 96.9% | 0.62 | 1.39 | 7.03 |
| 4,000 | Mask-fixed joint 20 steps | Initial | 31/32 | 0.753 | 0.649 | 96.9% | 0.62 | 1.39 | 16.68 |
| 4,000 | Mask-fixed gentle 20 steps | Raw NSPPK + feasibility only | 31/32 | 0.783 | 0.589 | 96.9% | 0.62 | 1.23 | 3.13 |
| 4,000 | Mask-fixed gentle 20 steps | Node + raw NSPPK + feasibility | 31/32 | 0.775 | 0.603 | 96.9% | 0.62 | 1.23 | 4.81 |
| 4,000 | Mask-fixed gentle 20 steps | Initial | 31/32 | 0.755 | 0.637 | 96.9% | 0.62 | 1.23 | 16.26 |
| 4,000 | Mask-fixed joint 5 steps | Raw NSPPK + feasibility only | 31/32 | 0.786 | 0.588 | 96.9% | 0.62 | 1.23 | 3.97 |
| 4,000 | Mask-fixed joint 5 steps | Node + raw NSPPK + feasibility | 31/32 | 0.777 | 0.602 | 96.9% | 0.62 | 1.23 | 6.13 |
| 4,000 | Mask-fixed joint 5 steps | Initial | 31/32 | 0.754 | 0.638 | 96.9% | 0.62 | 1.23 | 17.19 |
| 4,000 | Mask-fixed joint 50 steps | Raw NSPPK + feasibility only | 30/32 | 0.753 | 0.600 | 93.8% | 0.62 | 1.43 | 5.13 |
| 4,000 | Mask-fixed joint 50 steps | Node + raw NSPPK + feasibility | 30/32 | 0.740 | 0.622 | 93.8% | 0.62 | 1.43 | 6.57 |
| 4,000 | Mask-fixed joint 50 steps | Initial | 30/32 | 0.727 | 0.642 | 93.8% | 0.62 | 1.43 | 18.10 |
| 4,000 | Mask-fixed gentle 50 steps | Raw NSPPK + feasibility only | 31/32 | 0.786 | 0.587 | 96.9% | 0.62 | 1.42 | 3.94 |
| 4,000 | Mask-fixed gentle 50 steps | Node + raw NSPPK + feasibility | 31/32 | 0.775 | 0.606 | 96.9% | 0.62 | 1.42 | 6.03 |
| 4,000 | Mask-fixed gentle 50 steps | Initial | 31/32 | 0.749 | 0.655 | 96.9% | 0.62 | 1.42 | 17.39 |
| 4,000 | NodeField score sampler | Raw NSPPK + feasibility only | 23/32 | 0.594 | 0.852 | 71.9% | 0.62 | 5.87 | 6.78 |
| 4,000 | NodeField score sampler | Node + raw NSPPK + feasibility | 23/32 | 0.584 | 0.903 | 71.9% | 0.62 | 5.87 | 12.70 |
| 4,000 | NodeField score sampler | Initial | 23/32 | 0.579 | 0.964 | 71.9% | 0.62 | 5.87 | 15.52 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
