# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Size MAE | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | Training-neighbor seed | Raw NSPPK + feasibility only | 64/64 | 0.867 | 0.494 | 89.1% | 1.16 | 3.06 | 0.06 |
| 16,000 | Training-neighbor seed | Node + raw NSPPK + feasibility | 64/64 | 0.850 | 0.524 | 0.0% | 1.16 | 3.06 | 0.00 |
| 16,000 | Training-neighbor seed | Initial | 64/64 | 0.850 | 0.524 | 0.0% | 1.16 | 3.06 | 0.00 |
| 16,000 | Conditional root-sum dictionary | Raw NSPPK + feasibility only | 64/64 | 0.883 | 0.417 | 100.0% | 0.00 | 0.56 | 0.78 |
| 16,000 | Conditional root-sum dictionary | Node + raw NSPPK + feasibility | 64/64 | 0.896 | 0.380 | 100.0% | 0.00 | 0.56 | 1.06 |
| 16,000 | Conditional root-sum dictionary | Initial | 64/64 | 0.843 | 0.517 | 100.0% | 0.00 | 0.56 | 10.16 |
| 16,000 | Root-sum, exact degree sum | Raw NSPPK + feasibility only | 64/64 | 0.852 | 0.515 | 100.0% | 0.00 | 0.56 | 1.47 |
| 16,000 | Root-sum, exact degree sum | Node + raw NSPPK + feasibility | 64/64 | 0.865 | 0.468 | 100.0% | 0.00 | 0.56 | 2.50 |
| 16,000 | Root-sum, exact degree sum | Initial | 64/64 | 0.822 | 0.581 | 100.0% | 0.00 | 0.56 | 11.67 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
