# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | root_sum_typed | Initial | 96/96 | 0.883 | 0.424 | 100.0% | 100.0% | 100.0% | 0.29 | 6.36 |
| 30,000 | root_sum_typed | Node + raw NSPPK + feasibility | 96/96 | 0.901 | 0.372 | 100.0% | 100.0% | 100.0% | 0.29 | 1.27 |
| 30,000 | root_sum_typed | Raw NSPPK + feasibility only | 96/96 | 0.900 | 0.376 | 100.0% | 100.0% | 100.0% | 0.29 | 0.91 |
| 30,000 | root_sum_typed_neighbors | Initial | 96/96 | 0.888 | 0.407 | 100.0% | 100.0% | 100.0% | 0.29 | 5.19 |
| 30,000 | root_sum_typed_neighbors | Node + raw NSPPK + feasibility | 96/96 | 0.905 | 0.363 | 100.0% | 100.0% | 100.0% | 0.29 | 0.91 |
| 30,000 | root_sum_typed_neighbors | Raw NSPPK + feasibility only | 96/96 | 0.905 | 0.361 | 100.0% | 100.0% | 100.0% | 0.29 | 0.55 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
