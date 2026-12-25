# Molecular vector-only proposal ablation

All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | field_feedback_raw_only | Initial | 48/48 | 0.895 | 0.377 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |
| 30,000 | field_feedback_raw_only | Matched field-guided graph re-encoding | 48/48 | 0.913 | 0.328 | 100.0% | 100.0% | 100.0% | 0.29 | 0.77 |
| 30,000 | field_feedback_projection | Initial | 48/48 | 0.895 | 0.377 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |
| 30,000 | field_feedback_projection | Matched field-guided graph re-encoding | 48/48 | 0.899 | 0.364 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |
| 30,000 | field_feedback_5 | Initial | 48/48 | 0.895 | 0.377 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |
| 30,000 | field_feedback_5 | Matched field-guided graph re-encoding | 48/48 | 0.903 | 0.346 | 100.0% | 100.0% | 100.0% | 0.29 | 3.17 |
| 30,000 | field_feedback_20 | Initial | 48/48 | 0.895 | 0.377 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |
| 30,000 | field_feedback_20 | Matched field-guided graph re-encoding | 48/48 | 0.903 | 0.352 | 100.0% | 100.0% | 100.0% | 0.29 | 2.65 |
| 30,000 | field_feedback_current_nodes | Initial | 48/48 | 0.895 | 0.377 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |
| 30,000 | field_feedback_current_nodes | Matched field-guided graph re-encoding | 48/48 | 0.899 | 0.364 | 100.0% | 100.0% | 100.0% | 0.29 | 3.33 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
