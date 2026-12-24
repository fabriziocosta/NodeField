# Real molecular NSPPK-vector-only benchmark

Molecular generation receives only the target graph NSPPK descriptor. It predicts the number of atoms, their labels and typed bonds; no target atom/bond inventory, degree, topology, branch count or target node embeddings are supplied. Known node embeddings are a separate oracle reconstruction diagnostic.

ZINC cohort: 22,000 deduplicated molecules, 17,600 training candidates, 4,400 held-out, 16 fixed queries. Domain: neutral C/N/O/F/P/S/Cl/Br/I, 6–20 heavy atoms, canonical nonstereo Kekule typed graphs. Groups: typed Murcko scaffold; acyclic connectivity WL group.

Complete nested training sizes: 1,000.

| Training | Method | Valid / requests | Mean cosine (all) | Mean cosine (valid) | ≥0.90 / all | Valid novel / all | Size MAE | Violations (valid) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | Node + graph NSPPK | 47/48 | 0.801 | 0.818 | 2.1% | 97.9% | 3.69 | 21.36 |
| 1,000 | Node + graph + feasibility | 47/48 | 0.797 | 0.814 | 2.1% | 97.9% | 3.69 | 7.77 |
| 1,000 | Native learned | 47/48 | 0.776 | 0.792 | 0.0% | 97.9% | 3.69 | 22.81 |
| 1,000 | Node re-embedding | 47/48 | 0.783 | 0.800 | 0.0% | 97.9% | 3.69 | 20.26 |
| 1,000 | Nearest training molecule | 16/16 | 0.854 | 0.854 | 12.5% | 0.0% | 4.56 | 0.00 |

The all-request cosine score assigns 0 to invalid outputs; validity and valid-only similarity are also reported separately. A high NSPPK cosine does not establish molecular identity. The nearest-training baseline is retrieval, not generation. Chemical validity is RDKit sanitization plus the stated domain, not a guarantee of stability, synthesis or biological utility.

## Drawings and detailed results

See the [executed notebook](../../../notebooks/experiments/12_molecular_nsppk_conditioning.ipynb) for learning curves, oracle diagnostics and fixed-ID molecule galleries. Visuals regenerate locally, with saved outputs embedded in the notebook.

- [Summary metrics](summary.csv.gz)
- [Per-query statistics](by_target.csv.gz)
- [Independent validation of complete runs](validation.json)
- [Nested scaffold-disjoint cohort manifest](cohort.json.gz)

Raw per-size archives contain the actual atom labels, typed adjacency and canonical SMILES. A complete result is independently reconstructed and re-encoded prior to being included.
