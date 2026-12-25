# Diagnostic upper bound: true node embeddings (not a generative result)

This is deliberately an oracle reconstruction diagnostic: the held-out target node vectors are supplied to the same trained typed decoder. The atom inventory is inferred from the raw NSPPK vector. These are not results of vector-only generation. Chemistry validity and raw/vector similarity are independently recomputed.
Fresh scaffold-heldout challenge with targets not used in the original learning curve.

| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,000 | oracle_nodes_typed_decoder | Initial | 48/48 | 0.935 | 0.274 | 100.0% | 100.0% | 100.0% | 0.29 | 5.44 |
| 16,000 | oracle_nodes_typed_decoder | Node + raw NSPPK + feasibility | 48/48 | 0.964 | 0.163 | 100.0% | 100.0% | 100.0% | 0.29 | 0.60 |
| 16,000 | oracle_nodes_typed_decoder | Raw NSPPK + feasibility only | 48/48 | 0.954 | 0.207 | 100.0% | 100.0% | 100.0% | 0.29 | 0.44 |

[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb).
