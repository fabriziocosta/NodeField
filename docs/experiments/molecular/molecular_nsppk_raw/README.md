# Real molecular NSPPK-vector-only benchmark

Molecular generation receives only the target graph NSPPK descriptor. It predicts the number of atoms, their labels and typed bonds; no target atom/bond inventory, degree, topology, branch count or target node embeddings are supplied. Known node embeddings are a separate oracle reconstruction diagnostic.

ZINC cohort: 22,000 deduplicated molecules, 17,600 training candidates, 4,400 held-out, 16 fixed queries. Domain: neutral C/N/O/F/P/S/Cl/Br/I, 6–20 heavy atoms, canonical nonstereo Kekule typed graphs. Groups: typed Murcko scaffold; acyclic connectivity WL group.

Complete nested training sizes: 1,000, 4,000, 16,000.

| Training | Method | Valid / requests | Mean cosine (all) | Mean cosine (valid) | ≥0.90 / all | Valid novel / all | Size MAE | Violations (valid) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | Node + graph NSPPK | 47/48 | 0.803 | 0.820 | 0.685 | 0.0% | 97.9% | 2.19 | 12.60 |
| 1,000 | Node + graph + feasibility | 47/48 | 0.798 | 0.815 | 0.695 | 0.0% | 97.9% | 2.19 | 4.81 |
| 1,000 | Node + raw graph | 47/48 | 0.800 | 0.817 | 0.654 | 0.0% | 97.9% | 2.19 | 10.81 |
| 1,000 | Raw graph + feasibility (no node loss) | 47/48 | 0.803 | 0.820 | 0.645 | 0.0% | 97.9% | 2.19 | 4.38 |
| 1,000 | Node + raw graph + feasibility | 47/48 | 0.798 | 0.815 | 0.657 | 0.0% | 97.9% | 2.19 | 5.13 |
| 1,000 | Native learned | 47/48 | 0.779 | 0.795 | 0.718 | 0.0% | 97.9% | 2.19 | 13.57 |
| 1,000 | Node re-embedding | 47/48 | 0.786 | 0.803 | 0.708 | 0.0% | 97.9% | 2.19 | 11.23 |
| 1,000 | Nearest training molecule | 16/16 | 0.854 | 0.854 | 0.896 | 12.5% | 0.0% | 4.56 | 0.00 |
| 4,000 | Node + graph NSPPK | 45/48 | 0.769 | 0.821 | 0.678 | 2.1% | 93.8% | 2.12 | 7.20 |
| 4,000 | Node + graph + feasibility | 45/48 | 0.767 | 0.818 | 0.675 | 4.2% | 93.8% | 2.12 | 1.84 |
| 4,000 | Node + raw graph | 45/48 | 0.769 | 0.820 | 0.651 | 4.2% | 93.8% | 2.12 | 5.78 |
| 4,000 | Raw graph + feasibility (no node loss) | 45/48 | 0.774 | 0.826 | 0.633 | 8.3% | 93.8% | 2.12 | 1.47 |
| 4,000 | Node + raw graph + feasibility | 45/48 | 0.767 | 0.818 | 0.655 | 2.1% | 93.8% | 2.12 | 2.58 |
| 4,000 | Native learned | 45/48 | 0.750 | 0.800 | 0.725 | 2.1% | 93.8% | 2.12 | 8.60 |
| 4,000 | Node re-embedding | 45/48 | 0.757 | 0.807 | 0.701 | 0.0% | 93.8% | 2.12 | 8.93 |
| 4,000 | Nearest training molecule | 16/16 | 0.867 | 0.867 | 0.813 | 31.2% | 0.0% | 3.88 | 0.00 |
| 16,000 | Node + graph NSPPK | 46/48 | 0.789 | 0.824 | 0.639 | 4.2% | 95.8% | 1.79 | 6.00 |
| 16,000 | Node + graph + feasibility | 46/48 | 0.788 | 0.822 | 0.643 | 4.2% | 95.8% | 1.79 | 1.80 |
| 16,000 | Node + raw graph | 46/48 | 0.786 | 0.820 | 0.618 | 4.2% | 95.8% | 1.79 | 5.87 |
| 16,000 | Raw graph + feasibility (no node loss) | 46/48 | 0.792 | 0.826 | 0.609 | 6.2% | 95.8% | 1.79 | 1.57 |
| 16,000 | Node + raw graph + feasibility | 46/48 | 0.785 | 0.819 | 0.622 | 4.2% | 95.8% | 1.79 | 2.39 |
| 16,000 | Native learned | 46/48 | 0.768 | 0.801 | 0.678 | 2.1% | 95.8% | 1.79 | 5.65 |
| 16,000 | Node re-embedding | 46/48 | 0.777 | 0.811 | 0.662 | 0.0% | 95.8% | 1.79 | 5.98 |
| 16,000 | Nearest training molecule | 16/16 | 0.884 | 0.884 | 0.768 | 50.0% | 0.0% | 3.62 | 0.00 |

The all-request cosine score assigns 0 to invalid outputs; validity and valid-only similarity are also reported separately. A high NSPPK cosine does not establish molecular identity. The nearest-training baseline is retrieval, not generation. Chemical validity is RDKit sanitization plus the stated domain, not a guarantee of stability, synthesis or biological utility.

## Drawings and detailed results

See the [executed notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb) for learning curves, oracle diagnostics and fixed-ID molecule galleries. Visuals regenerate locally, with saved outputs embedded in the notebook.

- [Summary metrics](summary.csv.gz)
- [Per-query statistics](by_target.csv.gz)
- [Independent validation of complete runs](validation.json)
- [Nested scaffold-disjoint cohort manifest](cohort.json.gz)

Raw per-size archives contain the actual atom labels, typed adjacency and canonical SMILES. A complete result is independently reconstructed and re-encoded prior to being included.
