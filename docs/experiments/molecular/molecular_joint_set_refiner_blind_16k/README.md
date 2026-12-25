# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_matched_learned_refiner_matched | Raw NSPPK + feasibility only | 96/96 | 0.865 | 0.512 | 100.0% | 100.0% | 100.0% | 0.21 | 2.01 |
| 16,000 | joint_set_matched_learned_refiner_matched | Node + raw NSPPK + feasibility | 96/96 | 0.868 | 0.495 | 100.0% | 100.0% | 100.0% | 0.21 | 3.77 |
| 16,000 | joint_set_matched_learned_refiner_matched | Initial | 96/96 | 0.845 | 0.555 | 100.0% | 100.0% | 100.0% | 0.21 | 15.04 |
| 16,000 | residual_previous_0_learned_refiner_matched | Raw NSPPK + feasibility only | 93/96 | 0.831 | 0.525 | 96.9% | 96.9% | 96.9% | 0.22 | 3.96 |
| 16,000 | residual_previous_0_learned_refiner_matched | Node + raw NSPPK + feasibility | 93/96 | 0.825 | 0.536 | 96.9% | 96.9% | 96.9% | 0.22 | 5.25 |
| 16,000 | residual_previous_0_learned_refiner_matched | Initial | 93/96 | 0.808 | 0.576 | 96.9% | 96.9% | 96.9% | 0.22 | 17.00 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
