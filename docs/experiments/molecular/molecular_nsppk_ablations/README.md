# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | Inventory + support | Raw NSPPK + feasibility only | 58/64 | 0.749 | 0.590 | 90.6% | 1.48 | 2.02 | 4.86 |
| 16,000 | Inventory + support | Node + raw NSPPK + feasibility | 58/64 | 0.745 | 0.597 | 90.6% | 1.48 | 2.02 | 6.86 |
| 16,000 | Inventory + support | Initial | 58/64 | 0.724 | 0.642 | 90.6% | 1.48 | 2.02 | 14.69 |
| 16,000 | Learned size + inventory + support | Raw NSPPK + feasibility only | 60/64 | 0.763 | 0.580 | 93.8% | 0.50 | 1.40 | 3.48 |
| 16,000 | Learned size + inventory + support | Node + raw NSPPK + feasibility | 60/64 | 0.758 | 0.587 | 93.8% | 0.50 | 1.40 | 6.02 |
| 16,000 | Learned size + inventory + support | Initial | 60/64 | 0.737 | 0.621 | 93.8% | 0.50 | 1.40 | 13.77 |
| 16,000 | Learned atom/bond inventory | Raw NSPPK + feasibility only | 62/64 | 0.803 | 0.582 | 96.9% | 1.48 | 2.03 | 3.27 |
| 16,000 | Learned atom/bond inventory | Node + raw NSPPK + feasibility | 62/64 | 0.802 | 0.587 | 96.9% | 1.48 | 2.03 | 5.73 |
| 16,000 | Learned atom/bond inventory | Initial | 62/64 | 0.781 | 0.633 | 96.9% | 1.48 | 2.03 | 13.95 |
| 16,000 | Local node support | Raw NSPPK + feasibility only | 61/64 | 0.791 | 0.582 | 95.3% | 1.48 | 3.02 | 2.90 |
| 16,000 | Local node support | Node + raw NSPPK + feasibility | 61/64 | 0.787 | 0.594 | 95.3% | 1.48 | 3.02 | 4.77 |
| 16,000 | Local node support | Initial | 61/64 | 0.764 | 0.642 | 95.3% | 1.48 | 3.02 | 10.95 |
| 16,000 | Raw mixture | Raw NSPPK + feasibility only | 62/64 | 0.804 | 0.584 | 96.9% | 1.48 | 3.06 | 2.31 |
| 16,000 | Raw mixture | Node + raw NSPPK + feasibility | 62/64 | 0.803 | 0.587 | 96.9% | 1.48 | 3.06 | 4.32 |
| 16,000 | Raw mixture | Initial | 62/64 | 0.782 | 0.638 | 96.9% | 1.48 | 3.06 | 9.50 |
| 16,000 | Training-neighbor seed | Raw NSPPK + feasibility only | 64/64 | 0.863 | 0.499 | 81.2% | 1.16 | 3.06 | 0.11 |
| 16,000 | Training-neighbor seed | Node + raw NSPPK + feasibility | 64/64 | 0.852 | 0.521 | 4.7% | 1.16 | 3.06 | 0.00 |
| 16,000 | Training-neighbor seed | Initial | 64/64 | 0.850 | 0.524 | 0.0% | 1.16 | 3.06 | 0.00 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
