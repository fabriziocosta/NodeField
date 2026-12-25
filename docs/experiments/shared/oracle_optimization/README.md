# Unified oracle optimization API

[Notebook 06](../../../../notebooks/06_oracle_optimization.ipynb) demonstrates the public method on a molecular property and an artificial graph topology objective. Both use identical search mechanics and return actual scored graphs.

```python
result = model.optimize(seeds, oracle, budget=384, maximize=True)
best = result.best_graph
```

The initial comparison used the same ZINC checkpoint (13,722 training molecules, 10–18 heavy atoms) and the earlier 30 hidden targets with their 15 known visible seed scores. The general optimizer achieved 25/30 strict wins with local search and 26/30 with adaptive conditional exploration at 384 new oracle calls. The objective was raw NSPPK cosine distance, but the general surrogate received only actual measured scalar observations.

On independent deterministic QED and logP property objectives, all 12 trials of the initial adaptive variant improved their starting scores; on the generic artificial topology objective all 12 improved as well. The tuned policy tests adaptive screening and an explicit optional known-cosine surrogate, alongside controls. These results are preliminary until the remaining paired evaluations complete.

The report files record actual budgets, every measured score, histories and settings. Times are measured on the same Mac under concurrent workloads and are descriptive rather than controlled hardware benchmarks. Needle strict wins mean beating the nearest removed neighbor, not necessarily exact recovery. Arbitrary property objectives instead measure improvement over the best starting graph.

- [Budget comparison](budget_summary.csv)
- [Individual runs](runs.csv)
- [Observed graphs and scores](observations.csv.gz)
- [Search batch histories](rounds.csv.gz)
- [Policy settings and seeds](run_configurations.json)
