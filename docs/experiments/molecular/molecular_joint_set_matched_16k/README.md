# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_base | Raw NSPPK + feasibility only | 96/96 | 0.861 | 0.511 | 100.0% | 100.0% | 100.0% | 0.29 | 2.73 |
| 16,000 | joint_set_base | Node + raw NSPPK + feasibility | 96/96 | 0.860 | 0.514 | 100.0% | 100.0% | 100.0% | 0.29 | 3.58 |
| 16,000 | joint_set_base | Initial | 96/96 | 0.835 | 0.567 | 100.0% | 100.0% | 100.0% | 0.29 | 13.73 |
| 16,000 | joint_set_matched | Raw NSPPK + feasibility only | 96/96 | 0.863 | 0.506 | 100.0% | 100.0% | 100.0% | 0.29 | 2.48 |
| 16,000 | joint_set_matched | Node + raw NSPPK + feasibility | 96/96 | 0.865 | 0.502 | 100.0% | 100.0% | 100.0% | 0.29 | 3.99 |
| 16,000 | joint_set_matched | Initial | 96/96 | 0.837 | 0.571 | 100.0% | 100.0% | 100.0% | 0.29 | 12.40 |
| 16,000 | joint_set_realizable | Raw NSPPK + feasibility only | 96/96 | 0.864 | 0.499 | 100.0% | 100.0% | 100.0% | 0.29 | 1.73 |
| 16,000 | joint_set_realizable | Node + raw NSPPK + feasibility | 96/96 | 0.864 | 0.497 | 100.0% | 100.0% | 100.0% | 0.29 | 3.22 |
| 16,000 | joint_set_realizable | Initial | 96/96 | 0.837 | 0.559 | 100.0% | 100.0% | 100.0% | 0.29 | 11.25 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
