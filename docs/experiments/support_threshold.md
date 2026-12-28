# Minimum fragment support

## Question

Can requiring fragments to occur in several independent training-graph observations discourage unusual combinations of rare fragments? The shared AbstractGraph-ML estimator counts each feature at most once per training graph, rather than counting repeated occurrences within a graph. The gate accepts a graph only when every monitored feature reaches the minimum support. The counts describe hashed features; this is evidence of empirical typicality, not chemical validity or a guarantee that a complete graph is realistic.

The default minimum support is now **3**, configurable per decomposition. A value of 1 recovers presence-only behaviour. Frequency-aware repair is separately configurable; it uses the magnitude of local support deficits rather than just the count of unsupported features.

## Matched pilot

Using the same saved molecular generator (20261227T175812-174ea2), fit the support model on 4,096 training graphs and evaluate 32 scaffold-held-out reference molecules and four raw unique proposals per reference (128 total). Thresholds 1, 2, 5, 10 and 20 share one raw pool; the threshold-3 run reuses the fitted support and repeats the same seeded proposal protocol. No generator retraining, conditioning refinement or RDKit-based selection is performed.

For repair, use the first four queries, requesting two unique supported graphs per query, with at most six raw proposals and 24 repair evaluations per proposal. Compare the usual node-local violation-count guidance with graded support-deficit guidance under matched seeds and budgets. RDKit validity is reported independently.

| Minimum support | Held-out real graphs retained | Raw proposals accepted | Returned with local count / 8 requested | Returned with support deficit / 8 requested |
|---:|---:|---:|---:|---:|
| 1 | 31/32 (96.9%) | 0/128 | 3 | 3 |
| 2 | 30/32 (93.8%) | 0/128 | 2 | 2 |
| 3 | 30/32 (93.8%) | 0/128 | 2 | 2 |
| 5 | 29/32 (90.6%) | 0/128 | 2 | 2 |
| 10 | 24/32 (75.0%) | 0/128 | 2 | 2 |
| 20 | 18/32 (56.3%) | 0/128 | 2 | 2 |

All returned molecules passed the independent RDKit validity check. At support 3, both repair methods produced the same number of accepted molecules and mean best relative conditioning L2 of 0.520 among queries yielding a result. The mean best L2 is conditional on successful queries, so it is not a measure of unconditional generation success. Graded support-deficit guidance took approximately 3x as long as local count guidance in this run; timing is indicative only because other training ran concurrently.

## Interpretation

- Raising support makes the gate more selective, including on genuine unseen molecules. In this pilot, threshold 3 retained 30 of 32 real references, compared with 31 at threshold 1. Thresholds 10 and 20 excluded substantially more.
- None of the initial raw proposals passed even threshold 1. Consequently, this pilot cannot establish that a higher threshold improves raw molecular realism or conditioning fidelity. Repair remains essential for this checkpoint.
- Graded support-deficit repair did not increase the number returned under the tested budget. Keep it selectable, rather than replacing local count guidance by default.
- Threshold 3 is a pragmatic typicality prior, not an experimentally established optimum. The appropriate frequency depends on training data size, the decomposition, and fragment rarity. A larger matched study should measure held-out real coverage, accepted unique yield, oracle-measured condition fidelity and independent validity, including rare plausible motifs.

Reproduce with `python -m nodefield_notebooks.support_threshold_study` and the documented command-line options, with `notebooks/src` on the Python path. The runner writes the fitted support model, protocol and per-query results to the chosen output directory. 
