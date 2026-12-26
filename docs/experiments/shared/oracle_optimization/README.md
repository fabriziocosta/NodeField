# Unified oracle optimization API

[Notebook 06](../../../../notebooks/archive/06_oracle_optimization.ipynb) demonstrates the same fitted-class method in both domains. An oracle evaluates actual NetworkX graphs and returns scalar scores; no unknown target graph, descriptor, or speculative fitness enters the optimizer.

```python
result = model.optimize(
    seeds, oracle, budget=384, maximize=True, verbose=1,
)
best_graph, best_score = result.best_graph, result.best_score
top_five = result.top(5)
```

The default adaptive policy combines persistent typed local edits, learned scalar-oracle screening and periodic conditional generation. It backs off unsuccessful global excursions and unreliable pre-query surrogate rankings. Explicit local-only/global-only controls and an optional cosine-distance/similarity surrogate support comparisons without separate public APIs. The latter is valid only when the oracle is known to measure cosine in the exact feature coordinates used by the search space. It does not receive the target vector.

## Protocol

- Molecular checkpoint: 20261225T013706-48e207, SHA256 5d4ab7eee75c04f2e80ed77937364f563f657b45fd006d573288ab7a2d3bdd54; 13,722 training molecules, 10–18 heavy atoms, the saved Boolean feasibility gate, raw NSPPK conditioning. Non-isomeric canonical molecular identity is used for deduplication.
- Artificial checkpoint: 20261224T234143-2e6314, SHA256 31ec480ce85948ab155e3dba6ede66b9dba21f1760aaf4f664b3cc4270552014; 10,000 training graphs in 154 condition classes, 51 held-out classes, 7–31 nodes, nonlinear reverse context. The optimizer uses generic typed edits, not the grammar checker.
- Needle: same 30 predetermined hidden molecules (seed 271828; exclude the five development targets with seed 914), 20 nearest neighbors, hide closest five. Their 15 already-scored real visible neighbors are supplied without buying their scores again; generated graphs always pass the Boolean gate. A strict win means an actual new graph is closer than the closest removed neighbor. Exact canonical identity is separately counted. Additional disjoint original-pool targets use seed 202733 (not used to tune this API); the first 12 original targets receive a longer-budget comparison.
- QED maximization and negative absolute logP error maximization use five randomly drawn eligible held-out seeds per trial, selected without oracle scores. LogP goals are 1.5, 2.0, 2.5 and 3.0, cyclically assigned. Fresh property trials draw five seeds outside the original 100 from a larger 1,000-molecule held-out pool.
- Artificial topology: minimize absolute size and cycle-rank errors, plus 0.5 times diameter error and 0.25 times maximum-degree error, against predetermined targets. The recorded panel equivalently maximizes the negative error. The separate grammar panel minimizes the independent exact grammar error for held-out condition classes. The grammar checker is only an oracle in this comparison, never a source of proposals or conditioning.
- Except for the supplied needle scores, the budget includes accepted initial seeds. Each actual graph evaluation counts once, irrespective of scalar vs batched callable. Shorter policies are not extrapolated to larger budgets. All newly evaluated graphs are deduplicated and pass the domain validity and selected feasibility gate. All experiment proposals have a strict raw-attempt cap.
- The initial policies ("local", "adaptive", "unscreened", "linear", "nonlinear") are from the first public implementation; "_v2" policies add generic incidence features, predictive-reliability backoff and an initial local warm-up. The "cosine_local"/"cosine_adaptive" policies explicitly declare the known distance model. "efficient" is the conservative adaptive configuration with global_interval=8 and global_fraction=0.167. It was evaluated on the further disjoint panels. "global" is pure conditional exploration, capped at 96 queries.
- Runtime is concurrent Mac CPU wall time and includes the actual user oracle. Stage timings are exposed, but wall time across waves is descriptive, not a controlled microbenchmark. Feasibility time is nested within proposal time. No model weights are updated on the benchmark.

## Matched results

The number of fully observed trials is reported on every row. The query cap
tables use conservative completed-batch times; only actual graph scores
contribute to improvements and wins. For non-needle oracles improvement is
the gain over the best evaluated seed in the original score units; exact
identity and hidden-neighbor wins do not apply. A larger mean improvement does
not imply statistical significance.

### needle

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 96 | 30 | 30 | 18 | 0 | 0.0314 | 96.0 | 8.5 |
| adaptive_v2 | 96 | 30 | 30 | 20 | 0 | 0.0330 | 96.0 | 9.4 |
| cosine_adaptive | 96 | 30 | 30 | 22 | 0 | 0.0327 | 96.0 | 9.4 |
| cosine_local | 96 | 30 | 30 | 20 | 0 | 0.0316 | 96.0 | 8.2 |
| efficient | 96 | 30 | 30 | 14 | 0 | 0.0308 | 96.0 | 8.4 |
| local | 96 | 30 | 30 | 17 | 0 | 0.0316 | 96.0 | 6.9 |
| local_v2 | 96 | 30 | 30 | 15 | 0 | 0.0311 | 96.0 | 8.1 |
| adaptive | 192 | 30 | 30 | 23 | 0 | 0.0404 | 192.0 | 16.6 |
| adaptive_v2 | 192 | 30 | 30 | 25 | 0 | 0.0470 | 192.0 | 17.5 |
| cosine_adaptive | 192 | 30 | 30 | 24 | 0 | 0.0423 | 192.0 | 17.7 |
| cosine_local | 192 | 30 | 30 | 22 | 0 | 0.0417 | 192.0 | 14.4 |
| efficient | 192 | 30 | 30 | 23 | 0 | 0.0428 | 192.0 | 14.4 |
| local | 192 | 30 | 30 | 24 | 0 | 0.0424 | 192.0 | 12.3 |
| local_v2 | 192 | 30 | 30 | 24 | 0 | 0.0414 | 192.0 | 14.4 |
| adaptive | 384 | 30 | 30 | 26 | 0 | 0.0527 | 384.0 | 32.7 |
| adaptive_v2 | 384 | 30 | 30 | 26 | 0 | 0.0575 | 384.0 | 34.6 |
| cosine_adaptive | 384 | 30 | 30 | 26 | 0 | 0.0554 | 384.0 | 35.2 |
| cosine_local | 384 | 30 | 30 | 28 | 0 | 0.0579 | 384.0 | 26.6 |
| efficient | 384 | 30 | 30 | 25 | 0 | 0.0532 | 384.0 | 27.0 |
| local | 384 | 30 | 30 | 25 | 0 | 0.0498 | 384.0 | 22.9 |
| local_v2 | 384 | 30 | 30 | 26 | 1 | 0.0579 | 384.0 | 27.1 |

### needledev

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 96 | 5 | 5 | 4 | 0 | 0.0321 | 96.0 | 7.5 |
| nonlinear | 96 | 5 | 5 | 4 | 0 | 0.0294 | 96.0 | 7.3 |
| unscreened | 96 | 5 | 5 | 4 | 0 | 0.0314 | 96.0 | 5.3 |
| linear | 192 | 5 | 5 | 5 | 0 | 0.0437 | 192.0 | 12.8 |
| nonlinear | 192 | 5 | 5 | 4 | 0 | 0.0357 | 192.0 | 13.0 |
| unscreened | 192 | 5 | 5 | 5 | 0 | 0.0445 | 192.0 | 10.3 |
| linear | 384 | 5 | 5 | 5 | 0 | 0.0476 | 384.0 | 23.8 |
| nonlinear | 384 | 5 | 5 | 5 | 0 | 0.0453 | 384.0 | 24.4 |
| unscreened | 384 | 5 | 5 | 5 | 0 | 0.0577 | 384.0 | 21.0 |

### needlefresh

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_v2 | 96 | 20 | 20 | 13 | 0 | 0.0334 | 96.0 | 8.5 |
| cosine_local | 96 | 20 | 20 | 13 | 0 | 0.0321 | 96.0 | 6.4 |
| efficient | 96 | 20 | 20 | 13 | 0 | 0.0341 | 96.0 | 7.6 |
| local_v2 | 96 | 20 | 20 | 13 | 0 | 0.0334 | 96.0 | 6.4 |
| adaptive_v2 | 192 | 20 | 20 | 17 | 0 | 0.0422 | 192.0 | 15.2 |
| cosine_local | 192 | 20 | 20 | 15 | 0 | 0.0398 | 192.0 | 11.2 |
| efficient | 192 | 20 | 20 | 16 | 0 | 0.0432 | 192.0 | 13.1 |
| local_v2 | 192 | 20 | 20 | 15 | 0 | 0.0395 | 192.0 | 11.3 |
| adaptive_v2 | 384 | 20 | 20 | 18 | 0 | 0.0528 | 384.0 | 28.8 |
| cosine_local | 384 | 20 | 20 | 17 | 0 | 0.0498 | 384.0 | 20.8 |
| efficient | 384 | 20 | 20 | 18 | 0 | 0.0512 | 384.0 | 24.7 |
| local_v2 | 384 | 20 | 20 | 17 | 0 | 0.0486 | 384.0 | 21.5 |

### needlelong

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cosine_local | 96 | 12 | 12 | 8 | 0 | 0.0313 | 96.0 | 6.3 |
| cosine_local | 192 | 12 | 12 | 9 | 0 | 0.0445 | 192.0 | 11.0 |
| cosine_local | 384 | 12 | 12 | 12 | 0 | 0.0631 | 384.0 | 20.2 |
| cosine_local | 1536 | 12 | 12 | 12 | 4 | 0.1252 | 1536.0 | 77.8 |

### arttopology

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 96 | 12 | 12 | — | — | 2.2917 | 96.0 | 2.3 |
| adaptive_v2 | 96 | 12 | 12 | — | — | 2.0208 | 96.0 | 3.5 |
| global | 96 | 12 | 11 | — | — | 2.4167 | 96.0 | 19.5 |
| local | 96 | 12 | 12 | — | — | 1.9583 | 96.0 | 0.5 |
| local_v2 | 96 | 12 | 12 | — | — | 2.0625 | 96.0 | 1.1 |
| unscreened | 96 | 12 | 9 | — | — | 0.9375 | 96.0 | 0.5 |
| adaptive | 192 | 12 | 12 | — | — | 2.6667 | 192.0 | 3.2 |
| local | 192 | 12 | 12 | — | — | 2.1458 | 192.0 | 0.9 |
| unscreened | 192 | 12 | 10 | — | — | 1.2917 | 192.0 | 0.8 |

### artgrammar

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 96 | 12 | 6 | — | — | 1.8333 | 96.0 | 3.9 |
| adaptive_v2 | 96 | 12 | 7 | — | — | 2.3333 | 96.0 | 4.5 |
| local | 96 | 12 | 6 | — | — | 3.0000 | 96.0 | 0.6 |
| local_v2 | 96 | 12 | 6 | — | — | 3.0000 | 96.0 | 1.2 |
| adaptive | 192 | 12 | 7 | — | — | 3.1667 | 192.0 | 5.5 |
| adaptive_v2 | 192 | 12 | 7 | — | — | 3.2500 | 192.0 | 6.5 |
| local | 192 | 12 | 6 | — | — | 4.0000 | 192.0 | 1.0 |
| local_v2 | 192 | 12 | 8 | — | — | 5.0000 | 192.0 | 1.7 |

### qed

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 96 | 12 | 12 | — | — | 0.0581 | 96.0 | 8.1 |
| adaptive_v2 | 96 | 12 | 11 | — | — | 0.0545 | 96.0 | 10.4 |
| global | 96 | 12 | 4 | — | — | 0.0122 | 96.0 | 72.0 |
| local | 96 | 12 | 11 | — | — | 0.0538 | 96.0 | 6.2 |
| local_v2 | 96 | 12 | 11 | — | — | 0.0591 | 96.0 | 8.2 |
| unscreened | 96 | 12 | 11 | — | — | 0.0615 | 96.0 | 5.0 |
| adaptive | 192 | 12 | 12 | — | — | 0.0656 | 192.0 | 13.8 |
| adaptive_v2 | 192 | 12 | 11 | — | — | 0.0671 | 192.0 | 18.3 |
| local | 192 | 12 | 12 | — | — | 0.0696 | 192.0 | 10.3 |
| local_v2 | 192 | 12 | 12 | — | — | 0.0820 | 192.0 | 14.1 |
| unscreened | 192 | 12 | 12 | — | — | 0.0705 | 192.0 | 9.7 |

### logp

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 96 | 12 | 12 | — | — | 0.2216 | 96.0 | 8.0 |
| adaptive_v2 | 96 | 12 | 12 | — | — | 0.2216 | 96.0 | 10.8 |
| global | 96 | 12 | 12 | — | — | 0.2152 | 96.0 | 78.0 |
| local | 96 | 12 | 12 | — | — | 0.2207 | 96.0 | 5.4 |
| local_v2 | 96 | 12 | 12 | — | — | 0.2180 | 96.0 | 7.2 |
| unscreened | 96 | 12 | 12 | — | — | 0.2172 | 96.0 | 4.6 |
| adaptive | 192 | 12 | 12 | — | — | 0.2235 | 192.0 | 17.4 |
| adaptive_v2 | 192 | 12 | 12 | — | — | 0.2237 | 192.0 | 23.1 |
| local | 192 | 12 | 12 | — | — | 0.2222 | 192.0 | 8.9 |
| local_v2 | 192 | 12 | 12 | — | — | 0.2208 | 192.0 | 12.1 |
| unscreened | 192 | 12 | 12 | — | — | 0.2224 | 192.0 | 8.6 |

### qedfresh

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_v2 | 96 | 8 | 7 | — | — | 0.0363 | 96.0 | 7.6 |
| efficient | 96 | 8 | 7 | — | — | 0.0446 | 96.0 | 7.8 |
| local_v2 | 96 | 8 | 8 | — | — | 0.0434 | 96.0 | 6.2 |
| unscreened | 96 | 8 | 8 | — | — | 0.0519 | 96.0 | 4.5 |
| adaptive_v2 | 192 | 8 | 8 | — | — | 0.0507 | 192.0 | 13.4 |
| efficient | 192 | 8 | 7 | — | — | 0.0490 | 192.0 | 12.9 |
| local_v2 | 192 | 8 | 8 | — | — | 0.0466 | 192.0 | 10.5 |
| unscreened | 192 | 8 | 8 | — | — | 0.0537 | 192.0 | 8.7 |

### logpfresh

| Policy | Query cap | Trials | Improved | Strict wins | Exact | Mean improvement | Mean actual calls | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_v2 | 96 | 8 | 7 | — | — | 0.2458 | 96.0 | 7.4 |
| efficient | 96 | 8 | 8 | — | — | 0.2478 | 96.0 | 6.8 |
| local_v2 | 96 | 8 | 8 | — | — | 0.2478 | 96.0 | 5.7 |
| unscreened | 96 | 8 | 8 | — | — | 0.2466 | 96.0 | 4.1 |
| adaptive_v2 | 192 | 8 | 8 | — | — | 0.2498 | 192.0 | 13.7 |
| efficient | 192 | 8 | 8 | — | — | 0.2499 | 192.0 | 12.5 |
| local_v2 | 192 | 8 | 8 | — | — | 0.2493 | 192.0 | 9.5 |
| unscreened | 192 | 8 | 8 | — | — | 0.2467 | 192.0 | 7.7 |

## Findings

- The explicit cosine-aware local policy achieves 28/30 strict wins at 384 new calls, matching the best earlier notebook-08 result. The first generic local implementation achieved 25/30; the tuned general local and adaptive policies achieve 26/30 and 26/30. Thus the API retains a strong known-metric option without assuming every oracle is a cosine distance.
- qed: tuned local 12/12 improved, mean improvement 0.082, 14.1 s; tuned adaptive 11/12 improved, mean improvement 0.067, 18.3 s. Global-only is comparatively costly when measured, so adaptive search favors local refinement and uses conditional generation as a bounded exploration mechanism.
- logp: tuned local 12/12 improved, mean improvement 0.221, 12.1 s; tuned adaptive 12/12 improved, mean improvement 0.224, 23.1 s. Global-only is comparatively costly when measured, so adaptive search favors local refinement and uses conditional generation as a bounded exploration mechanism.
- artgrammar: tuned local 8/12 improved, mean improvement 5.000, 1.7 s; tuned adaptive 7/12 improved, mean improvement 3.250, 6.5 s. Global-only is comparatively costly when measured, so adaptive search favors local refinement and uses conditional generation as a bounded exploration mechanism.
- arttopology: tuned local 12/12 improved, mean improvement 2.062, 1.1 s; tuned adaptive 12/12 improved, mean improvement 2.021, 3.5 s. Global-only is comparatively costly when measured, so adaptive search favors local refinement and uses conditional generation as a bounded exploration mechanism.
- Further panel needlefresh: local_v2: 17/20 strict wins, 0/20 exact; adaptive_v2: 18/20 strict wins, 0/20 exact; efficient: 18/20 strict wins, 0/20 exact; cosine_local: 17/20 strict wins, 0/20 exact.
- Further panel needlelong: cosine_local: 12/12 strict wins, 4/12 exact.
- Further panel qedfresh: local_v2: 8/8 improved, mean improvement 0.047, 10.5 s; adaptive_v2: 8/8 improved, mean improvement 0.051, 13.4 s; efficient: 7/8 improved, mean improvement 0.049, 12.9 s; unscreened: 8/8 improved, mean improvement 0.054, 8.7 s.
- Further panel logpfresh: local_v2: 8/8 improved, mean improvement 0.249, 9.5 s; adaptive_v2: 8/8 improved, mean improvement 0.250, 13.7 s; efficient: 8/8 improved, mean improvement 0.250, 12.5 s; unscreened: 8/8 improved, mean improvement 0.247, 7.7 s.
- Screening diagnostics, needle/cosine_local: mean pre-query Spearman correlation 0.88; mean screening factor 3.00. Low reliability triggers temporary backoff rather than assuming every scalar oracle is smoothly predictable.
- Screening diagnostics, needle/local_v2: mean pre-query Spearman correlation 0.70; mean screening factor 2.99. Low reliability triggers temporary backoff rather than assuming every scalar oracle is smoothly predictable.
- Screening diagnostics, qed/local_v2: mean pre-query Spearman correlation 0.45; mean screening factor 2.97. Low reliability triggers temporary backoff rather than assuming every scalar oracle is smoothly predictable.
- Screening diagnostics, logp/local_v2: mean pre-query Spearman correlation 0.10; mean screening factor 2.43. Low reliability triggers temporary backoff rather than assuming every scalar oracle is smoothly predictable.
- The conservative adaptive configuration was selected as the public default: the original matched panel had 25/30 rather than 26/30 wins at 384 calls, with 27.0 versus 34.6 seconds mean search time; on the further disjoint needle panel it won 18/20 versus 18/20 for the more frequent global policy, with mean times 24.7 versus 28.8 seconds. The additional property panels expose the trade-off rather than claiming a single policy always wins; local-only remains an excellent economical choice when the oracle surface is already reachable by nearby edits.

### Efficiency and API safety

The large typed-neighborhood iterator now uses a bounded-memory coprime
permutation for very large move families while retaining the original NumPy
permutation order for ordinary small graphs. In a separate first-1,000-index
microbenchmark, an eight-million-index dense permutation allocated about
61 MiB versus 0.04 MiB for the lazy traversal (0.184 s versus 0.0014 s on that
run). This is a component-level improvement, not an entire-search speedup.
The lazy traversal still visits every index once but is not a uniform shuffle
over all possible permutations.

The API enforces oracle, raw-attempt and graph-identity invariants. Querying an
already-measured starting graph can be avoided by passing its seed score;
solved seed-only runs skip all descriptor work. There is a soft time limit
and observed-score patience, with checks at completed batch boundaries.
For a graph-only search with no representation computations, use
strategy="local", screen_factor=1.

Completed **645 policy/needle or property trials**, 192,768 actual new graph evaluations (including non-pre-scored seeds), and 659,063 raw proposals. Counts are run-local; repeated identities across independent policies/trials are not counted as globally unique.

## Reproduce or inspect

- [Public API reference](../../../03_api.md)
- [Budget summary](budget_summary.csv) and [measured Pareto sets](frontier.csv)
- [Per-policy cost and calibration diagnostics](policy_diagnostics.csv)
- [Individual run summaries](runs.csv) and [policy settings, seeds, targets](run_configurations.json)
- [Actual scores](observations.csv.gz), [search rounds](rounds.csv.gz), [budget prefixes](prefixes.csv.gz)

The notebook can also run an entirely new experiment with the same method
and a user-defined graph oracle. Every score in the archive is either a
measured oracle return or an explicitly supplied real seed score.
