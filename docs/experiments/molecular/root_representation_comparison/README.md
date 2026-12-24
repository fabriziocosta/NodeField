# One rooted NSPPK kernel or two?

Matched molecular comparison, 24 Dec 2026. 2,048 training molecules, 128 scaffold-disjoint validation molecules, 64 scaffold-disjoint held-out queries from ZINC (10–20 heavy atoms). Same split, seed 914, 64-dimensional node representations, width 64, 2 layers, batch 32, 500 graph-head and 1,500 node-field optimizer steps. Validate every 100 updates; restore the best validation checkpoint. MPS training and CPU generation (MPS inference dropout unavailable). Four draws per condition; rank by exact raw NSPPK error using the same decoder and inventory.

The raw graph condition is identical in all arms: the sum of unweighted rooted NSPPK rows. For any linear projection P, P(sum r_i) = sum P(r_i), regardless of whether the projection is fitted to individual rows or graph sums.

| Variant | Raw kernels | Projected blocks | Valid /64 | Cosine ↑ | Relative L2 ↓ | Head val loss ↓ | Prep s | Generation s |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| dual_32_32 | 2 | 32 local + 32 graph | 64 | 0.8525 | 0.5286 | 0.2926 | 34.1 | 59.9 |
| shared_32_32 | 1 | 32 node + 32 graph | 64 | 0.8508 | 0.5358 | 0.5437 | 35.0 | 55.1 |
| root_64 | 1 | 64 graph | 62 | 0.8454 | 0.5428 | 0.7416 | 29.3 | 95.1 |
| root_node_64 | 1 | 64 node | 63 | 0.8465 | 0.5408 | 0.4923 | 29.9 | 90.2 |

All four preserve the exact raw NSPPK sum (observed maximum error zero); projected sums agree within 5.4e-5 absolute float32 error. No arm exactly reconstructed the canonical reference SMILES. Means for similarity/error use chemically valid outputs only; all queries remain in the validity denominator.

Paired differences versus the two-kernel baseline, bootstrap over queries valid in both arms (10,000 resamples, seed 42; these intervals capture query variation, not training-seed variation):

| Variant | Paired valid | Δ cosine (95% CI) | Δ relative L2 (95% CI) |
|---|---:|---:|---:|
| shared_32_32 | 64 | -0.0017 [-0.0063, +0.0033] | +0.0073 [-0.0013, +0.0152] |
| root_64 | 62 | -0.0071 [-0.0138, -0.0003] | +0.0144 [+0.0042, +0.0241] |
| root_node_64 | 63 | -0.0065 [-0.0126, -0.0001] | +0.0129 [+0.0026, +0.0227] |

## Interpretation

There is no demonstrated need for two distinct raw kernels. Reusing one rooted NSPPK vector and retaining two projections is essentially competitive on this cohort, although the head reconstructs graphs from true node embeddings less accurately according to its validation loss. Neither single-projection variant matched the two-kernel baseline on this run; fitting the single projection on node rows is better for the head than fitting it to graph sums, but does not close the gap end to end. Retain the existing default until larger multi-seed comparisons; the shared-kernel variant is the most promising simplification. The experiment does not establish statistical equivalence or universal necessity, and timing is a single run with other local CPU work active.

## Repeat

```sh
python -m nodefield.experiments.molecular.root_representation_comparison \
    --csv .artifacts/datasets/zinc/zinc.csv \
    --output .artifacts/root_representation_comparison --workers 6
```

The experiment saves each trained model, full per-query results and training histories locally. The checked-in [queries.csv](queries.csv) contains the paired measured outputs.

**Follow-up decision (24 Dec 2026):** shared raw kernel with two projections is now the default for new molecular training. The separate-kernel ablation remains explicit and reproducible.
