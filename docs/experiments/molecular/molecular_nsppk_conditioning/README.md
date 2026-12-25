# Real molecular NSPPK-vector-only benchmark

Molecular generation receives only the target graph NSPPK descriptor. It predicts the number of atoms, their labels and typed bonds; no target atom/bond inventory, degree, topology, branch count or target node embeddings are supplied. Known node embeddings are a separate oracle reconstruction diagnostic.

ZINC cohort: 22,000 deduplicated molecules, 17,600 training candidates, 4,400 held-out, 16 fixed queries. Domain: neutral C/N/O/F/P/S/Cl/Br/I, 6–20 heavy atoms, canonical nonstereo Kekule typed graphs. Groups: typed Murcko scaffold; acyclic connectivity WL group.

Complete nested training sizes: 1,000, 4,000, 16,000.

| Training | Method | Valid / requests | Mean cosine (all) | Mean cosine (valid) | ≥0.90 / all | Valid novel / all | Size MAE | Violations (valid) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | Node + graph NSPPK | 47/48 | 0.801 | 0.818 | 0.884 | 2.1% | 97.9% | 3.69 | 21.36 |
| 1,000 | Node + graph + feasibility | 47/48 | 0.797 | 0.814 | 0.859 | 2.1% | 97.9% | 3.69 | 7.77 |
| 1,000 | Native learned | 47/48 | 0.776 | 0.792 | 0.917 | 0.0% | 97.9% | 3.69 | 22.81 |
| 1,000 | Node re-embedding | 47/48 | 0.783 | 0.800 | 0.942 | 0.0% | 97.9% | 3.69 | 20.26 |
| 1,000 | Nearest training molecule | 16/16 | 0.854 | 0.854 | 0.896 | 12.5% | 0.0% | 4.56 | 0.00 |
| 4,000 | Node + graph NSPPK | 46/48 | 0.787 | 0.821 | 0.873 | 2.1% | 95.8% | 3.40 | 8.00 |
| 4,000 | Node + graph + feasibility | 46/48 | 0.785 | 0.819 | 0.879 | 2.1% | 95.8% | 3.40 | 3.70 |
| 4,000 | Native learned | 46/48 | 0.769 | 0.802 | 0.910 | 0.0% | 95.8% | 3.40 | 10.30 |
| 4,000 | Node re-embedding | 46/48 | 0.776 | 0.810 | 0.923 | 0.0% | 95.8% | 3.40 | 10.22 |
| 4,000 | Nearest training molecule | 16/16 | 0.867 | 0.867 | 0.813 | 31.2% | 0.0% | 3.88 | 0.00 |
| 16,000 | Node + graph NSPPK | 47/48 | 0.810 | 0.827 | 0.794 | 4.2% | 97.9% | 3.17 | 7.09 |
| 16,000 | Node + graph + feasibility | 47/48 | 0.807 | 0.824 | 0.798 | 4.2% | 97.9% | 3.17 | 1.98 |
| 16,000 | Native learned | 47/48 | 0.786 | 0.803 | 0.833 | 0.0% | 97.9% | 3.17 | 6.51 |
| 16,000 | Node re-embedding | 47/48 | 0.794 | 0.811 | 0.836 | 2.1% | 97.9% | 3.17 | 7.89 |
| 16,000 | Nearest training molecule | 16/16 | 0.884 | 0.884 | 0.768 | 50.0% | 0.0% | 3.62 | 0.00 |

The all-request cosine score assigns 0 to invalid outputs; validity and valid-only similarity are also reported separately. A high NSPPK cosine does not establish molecular identity. The nearest-training baseline is retrieval, not generation. Chemical validity is RDKit sanitization plus the stated domain, not a guarantee of stability, synthesis or biological utility.

## Drawings and detailed results

See the [executed notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/molecular/12_molecular_nsppk_conditioning.ipynb) for learning curves, oracle diagnostics and fixed-ID molecule galleries. Visuals regenerate locally, with saved outputs embedded in the notebook.

- [Summary metrics](summary.csv.gz)
- [Per-query statistics](by_target.csv.gz)
- [Independent validation of complete runs](validation.json)
- [Nested scaffold-disjoint cohort manifest](cohort.json.gz)

Raw per-size archives contain the actual atom labels, typed adjacency and canonical SMILES. A complete result is independently reconstructed and re-encoded prior to being included.
