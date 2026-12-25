# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | Training neighbor, exact N/E | Raw NSPPK + feasibility only | 96/96 | 0.864 | 0.505 | 89.6% | 97.9% | 97.9% | 2.53 | 0.08 |
| 30,000 | Training neighbor, exact N/E | Node + raw NSPPK + feasibility | 96/96 | 0.852 | 0.529 | 0.0% | 97.9% | 97.9% | 2.53 | 0.00 |
| 30,000 | Training neighbor, exact N/E | Initial | 96/96 | 0.852 | 0.529 | 0.0% | 97.9% | 97.9% | 2.53 | 0.00 |
| 30,000 | Training neighbor, inferred inventory | Raw NSPPK + feasibility only | 96/96 | 0.853 | 0.527 | 95.8% | 97.9% | 97.9% | 1.78 | 0.14 |
| 30,000 | Training neighbor, inferred inventory | Node + raw NSPPK + feasibility | 96/96 | 0.837 | 0.562 | 0.0% | 97.9% | 97.9% | 1.78 | 0.00 |
| 30,000 | Training neighbor, inferred inventory | Initial | 96/96 | 0.837 | 0.562 | 0.0% | 97.9% | 97.9% | 1.78 | 0.00 |
| 30,000 | Training-neighbor seed | Raw NSPPK + feasibility only | 96/96 | 0.883 | 0.473 | 84.4% | 20.8% | 53.1% | 2.76 | 0.00 |
| 30,000 | Training-neighbor seed | Node + raw NSPPK + feasibility | 96/96 | 0.873 | 0.493 | 0.0% | 20.8% | 53.1% | 2.76 | 0.00 |
| 30,000 | Training-neighbor seed | Initial | 96/96 | 0.873 | 0.493 | 0.0% | 20.8% | 53.1% | 2.76 | 0.00 |
| 30,000 | Conditional root-sum dictionary | Raw NSPPK + feasibility only | 96/96 | 0.889 | 0.400 | 100.0% | 100.0% | 100.0% | 0.29 | 1.31 |
| 30,000 | Conditional root-sum dictionary | Node + raw NSPPK + feasibility | 96/96 | 0.894 | 0.378 | 100.0% | 100.0% | 100.0% | 0.29 | 1.91 |
| 30,000 | Conditional root-sum dictionary | Initial | 96/96 | 0.871 | 0.450 | 100.0% | 100.0% | 100.0% | 0.29 | 8.91 |
| 30,000 | root_sum_compat | Raw NSPPK + feasibility only | 96/96 | 0.854 | 0.524 | 100.0% | 100.0% | 100.0% | 0.29 | 0.81 |
| 30,000 | root_sum_compat | Node + raw NSPPK + feasibility | 96/96 | 0.855 | 0.516 | 100.0% | 100.0% | 100.0% | 0.29 | 2.39 |
| 30,000 | root_sum_compat | Initial | 96/96 | 0.832 | 0.564 | 100.0% | 100.0% | 100.0% | 0.29 | 10.50 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
