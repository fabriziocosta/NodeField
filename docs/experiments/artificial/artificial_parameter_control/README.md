# Requested versus realized structural parameters

We independently measured all four parameters on the 4,896 archived single-unit graph outputs (19,584 parameter requests). Unlike the exact grammar error, this diagnostic never reads the requested condition to infer actual structure and does not require the entire composite graph to be valid.

## Main finding: motif conditioning learns control

Matched low-budget pilot, 64 requests per proposal, the **native learned decoder only**, without explicit count projection or structural repair:

| Parameter | Whole proposal Pearson r | Motif proposal Pearson r | Motif measurable | Motif exact / all 64 | Motif MAE |
|---|---:|---:|---:|---:|---:|
| Cycle length | 0.22 | **0.97** | 25/64 (39%) | 23/64 (36%) | 0.08 |
| Path length | 0.36 | **1.00** | 44/64 (69%) | 44/64 (69%) | 0.00 |
| Number of arms | 0.07 | **0.84** | 38/64 (59%) | 34/64 (53%) | 0.11 |
| Arm length | 0.69 | **0.93** | 38/64 (59%) | 33/64 (52%) | 0.08 |

Correlations and MAE are conditional on having an identifiable component; exact-match rates count malformed or missing components as failures. The result is evidence of control, not a 97% success rate. Only 16/64 complete native motif composites satisfy the exact grammar, and this is a single-seed pilot. All four desired parameters vary, unlike the simple-family experiment.

Rendered figure: notebook section 11 (also generated locally as `grid_pilot.png`).

## Measured control after grammar-directed search

Two matched seeds (101 and 103; 192 requests per common method; no post-hoc ray balancing):

| Parameter | Native r | Directed r | Directed measurable | Directed exact / all 192 | Directed MAE |
|---|---:|---:|---:|---:|---:|
| Cycle length | 0.55 | 1.00 | 183/192 (95%) | 183/192 (95%) | 0.00 |
| Path length | 0.53 | 1.00 | 192/192 (100%) | 192/192 (100%) | 0.00 |
| Number of arms | 0.50 | 0.95 | 192/192 (100%) | 187/192 (97%) | 0.026 |
| Arm length | 0.77 | 0.94 | 192/192 (100%) | 149/192 (78%) | 0.249 |

Because coverage changes substantially, the conditional errors alone are not fairly comparable. In particular, the native arm-length MAE is 0.240 but applies to only 110/192 graphs, whereas directed search measures every graph. In seed 101, targeted ray balancing improves exact arm-length recovery from 75/96 to 86/96 (78% to 90%), lowering per-arm MAE from 0.245 to 0.113 without extra feature encodings.

Rendered figure: notebook section 11 (also generated locally as `grid_two_seed.png`).

## Measurement definitions and limitations

- **Cycle length:** number of vertices in a single connected 2-regular cycle induced by cycle-labeled nodes. A chorded, broken or disconnected motif is unmeasurable, even if a subcycle exists.
- **Path length:** number of vertices in a single connected nonbranching path induced by path-labeled nodes (including a single vertex). This matches the convention in ArtificialCondition.
- **Arm count:** the number of internally disjoint linear branches of the star-labeled tree. A single branching vertex identifies the hub; for one or two arms, a unique external attachment identifies it. A path-like star without an identifiable hub is unmeasurable.
- **Arm length:** the mean length of the individually measured arms, counting vertices excluding the hub, is used for correlation. MAE is computed per arm then averaged within each graph; exact recovery requires *every* arm to have the requested length. Thus a pair of unequal arms averaging the desired length is not counted as exact. A singleton hub has zero arms and undefined arm length.
- Measurements are label-aware (the three motif alphabets), do not depend on adjacency ordering or constructor metadata, and intentionally ignore edge-type and interface errors when the induced component is still measurable. These errors remain covered by the exact grammar checker.
- Pearson and Spearman correlations are undefined when requested or realized values are constant. The simple family only varies cycle length. Conditional MAE is undefined when nothing is measurable. No missing values are imputed.
- All exact accepted graphs in the saved experiments independently satisfy all four measurements. Unmeasurable graphs are retained in the denominator of coverage and exact recovery.

## Additional figures and raw measurements

- Simple family, two seeds: `simple.png` (generated locally)
- Motif-conditioned simple family: `motif.png` (generated locally)
- Four-parameter grid, seed 101 and ray balancing: `grid.png` (generated locally)
- Four-parameter grid, replication seed 103: `grid_replication.png` (generated locally)
- [Full summary including seen/held-out splits](summary.csv.gz) (Pearson, Spearman, coverage, conditional MAE and unconditional exact rate)
- [Pooled matched grid summary](matched_grid_two_seed.csv.gz)
- [Per-request-value statistics](by_requested_value.csv.gz)
- [Raw measured per-graph parameters](per_graph_parameters.csv.gz), including each arm length and missing-value indicator.

The repository ignores PNG and plain CSV artifacts. Compressed tables and raw measurements are committed, and the two main plots are embedded in the notebook. Reproduce all local PNGs and plain CSVs from the repository root without training:

```sh
python -m nodefield.experiments.artificial.artificial_parameter_control
```

The [experiment notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/07_artificial_grammar_generation.ipynb) section 11 includes the plots and tables.
