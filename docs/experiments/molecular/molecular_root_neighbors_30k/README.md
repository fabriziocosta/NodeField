# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | root_sum_neighbor_replay | Raw NSPPK + feasibility only | 96/96 | 0.901 | 0.363 | 100.0% | 100.0% | 100.0% | 0.29 | 0.44 |
| 30,000 | root_sum_neighbor_replay | Node + raw NSPPK + feasibility | 96/96 | 0.906 | 0.344 | 100.0% | 100.0% | 100.0% | 0.29 | 1.34 |
| 30,000 | root_sum_neighbor_replay | Initial | 96/96 | 0.885 | 0.412 | 100.0% | 100.0% | 100.0% | 0.29 | 6.30 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
