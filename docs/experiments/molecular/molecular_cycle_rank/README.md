# Recovering independent cycles directly from NSPPK

For a connected graph, cycle rank is E−N+1. The original 16 queries are all cyclic, mean 1.5625. A raw linear ridge model selected on a scaffold-disjoint development split (99.6% exact) recovered every cycle count in both the original query set and the broader 512 held-out set. No target topology, counts or inventory is passed to the model. The earlier inventory difference separately rounded E and N.

| Model | Split | N | MAE | Exact | Mean predicted | Mean actual |
|---|---|---:|---:|---:|---:|---:|
| direction_ridge | development | 512 | 0.197 | 80.3% | 1.725 | 1.570 |
| raw_ridge | development | 512 | 0.004 | 99.6% | 1.574 | 1.570 |
| raw_logistic | development | 512 | 0.461 | 53.9% | 1.973 | 1.570 |
| raw_forest | development | 512 | 0.598 | 40.2% | 2.020 | 1.570 |
| direction_ridge | fixed_queries | 16 | 0.250 | 75.0% | 1.438 | 1.562 |
| direction_ridge | broader_heldout | 512 | 0.115 | 88.5% | 1.984 | 1.986 |
| raw_ridge | fixed_queries | 16 | 0.000 | 100.0% | 1.562 | 1.562 |
| raw_ridge | broader_heldout | 512 | 0.000 | 100.0% | 1.986 | 1.986 |
| raw_logistic | fixed_queries | 16 | 0.188 | 81.2% | 1.500 | 1.562 |
| raw_logistic | broader_heldout | 512 | 0.117 | 88.7% | 1.986 | 1.986 |
| raw_forest | fixed_queries | 16 | 0.188 | 81.2% | 1.500 | 1.562 |
| raw_forest | broader_heldout | 512 | 0.273 | 72.7% | 1.928 | 1.986 |
| inventory_difference | fixed_queries | 16 | 0.312 | 68.8% | 1.500 | 1.562 |
| inventory_difference | broader_heldout | 512 | 0.225 | 77.5% | 2.023 | 1.986 |

The measured output is local in cycle-rank.json.gz; the rendered notebook records the tables and plots. Cycle rank is a graph invariant, not the count of particular chemical ring structures, and exact rank prediction does not solve topology reconstruction.

## Absolute raw-vector inventory regression

The earlier raw_ridge head used normalized feature direction plus eight magnitude statistics. The new absolute_ridge retains each actual feature magnitude (scaled by per-feature training maximum), plus the same statistics. It was selected on the development split. On the 512 held-out cases, 407 have exactly correct full atom and bond inventory.

| Model | Split | Size exact | Size MAE | Atom L1 | Bond L1 |
|---|---|---:|---:|---:|---:|
| raw_ridge | development | 77.9% | 0.229 | 0.596 | 0.650 |
| absolute_ridge | development | 100.0% | 0.000 | 0.289 | 0.236 |
| raw_ridge | fixed_queries | 56.2% | 0.562 | 1.312 | 1.250 |
| raw_ridge | broader_heldout | 81.8% | 0.186 | 0.502 | 0.469 |
| absolute_ridge | fixed_queries | 100.0% | 0.000 | 0.500 | 0.250 |
| absolute_ridge | broader_heldout | 100.0% | 0.000 | 0.250 | 0.209 |
