# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | joint_set_codebook_support | Raw NSPPK + feasibility only | 95/96 | 0.858 | 0.499 | 99.0% | 99.0% | 99.0% | 0.21 | 1.92 |
| 16,000 | joint_set_codebook_support | Node + raw NSPPK + feasibility | 95/96 | 0.862 | 0.485 | 99.0% | 99.0% | 99.0% | 0.21 | 3.96 |
| 16,000 | joint_set_codebook_support | Initial | 95/96 | 0.838 | 0.543 | 99.0% | 99.0% | 99.0% | 0.21 | 14.55 |
| 16,000 | joint_set_realizable_support | Raw NSPPK + feasibility only | 96/96 | 0.868 | 0.498 | 100.0% | 100.0% | 100.0% | 0.21 | 2.64 |
| 16,000 | joint_set_realizable_support | Node + raw NSPPK + feasibility | 96/96 | 0.866 | 0.500 | 100.0% | 100.0% | 100.0% | 0.21 | 4.45 |
| 16,000 | joint_set_realizable_support | Initial | 96/96 | 0.842 | 0.557 | 100.0% | 100.0% | 100.0% | 0.21 | 15.45 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
