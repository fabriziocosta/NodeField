# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_realizable_adapted | Raw NSPPK + feasibility only | 93/96 | 0.844 | 0.490 | 96.9% | 96.9% | 96.9% | 0.22 | 2.27 |
| 16,000 | joint_set_realizable_adapted | Node + raw NSPPK + feasibility | 93/96 | 0.846 | 0.482 | 96.9% | 96.9% | 96.9% | 0.22 | 3.34 |
| 16,000 | joint_set_realizable_adapted | Initial | 93/96 | 0.825 | 0.542 | 96.9% | 96.9% | 96.9% | 0.22 | 11.28 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
