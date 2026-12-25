# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | joint_set_realizable_30k | Raw NSPPK + feasibility only | 96/96 | 0.872 | 0.482 | 100.0% | 100.0% | 100.0% | 0.29 | 2.12 |
| 30,000 | joint_set_realizable_30k | Node + raw NSPPK + feasibility | 96/96 | 0.874 | 0.470 | 100.0% | 100.0% | 100.0% | 0.29 | 2.77 |
| 30,000 | joint_set_realizable_30k | Initial | 96/96 | 0.849 | 0.534 | 100.0% | 100.0% | 100.0% | 0.29 | 11.93 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
