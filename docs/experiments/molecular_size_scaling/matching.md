# Exact node matching: where the Hungarian bottleneck appears

## Protocol

The joint set generator's assignment aligns predicted rooted node vectors with unordered true rows during training. Existing cost is squared 96-D vector distance plus a `.10` atom-label mismatch penalty. NumPy computes costs on CPU (batched for equal sizes ≤64), SciPy `linear_sum_assignment` solves each full bipartite matching, and a tensor gather reorders true rows, atom labels and both adjacency axes. This is a **training-only** matching operation (separate from the smaller predicted atom-inventory assignment at generation).

Compare four possible methods while preserving exactly the same input vectors/labels:

- **Current exact:** production NumPy cost plus full SciPy assignment and reordering. Benchmark reference is independently compared to the actual `assignment()` output before timing.
- **Device cost + exact:** compute batched squared distances in PyTorch on the active tensor device, transfer full matrices to CPU, add the same FP64 type penalty, run exact SciPy and gather. FP32 accumulation order can differ within tiny tolerance; compare reference objective and permutations, not just latency.
- **Sparse union:** construct the same full NumPy costs, retain the union of each row's and column's k least-cost edges, and run SciPy sparse `min_weight_full_bipartite_matching`. If the restricted graph has no full matching, use dense fallback. This ensures a feasible permutation, **not** the optimum of the original dense problem; record exact reference objective gap and fallback frequency. Duplicate row/column candidates are deduplicated so their costs are never summed.
- **Dot-only exact objective (exploratory):** the squared-distance norm terms depend only on a row or column; their sums cancel across one-to-one permutations. Minimize `−2 a_i·b_j/d + .10[type mismatch]` instead. The mathematical optimum is unchanged, but numerical roundoff and tied permutations may differ. This is not merged into the production matcher.

Hardware Mac, py312, MPS with 2 CPU threads or CPU with one thread; synchronized stage times and median of 5 measured calls after 2 warmups, interleaved method order. Costs include host/device transfer, assignment and row/label/adjacency gathering; generated vectors are precomputed. The synthetic inputs outside training capacity measure matching computation, not molecule generation. Absolute timings can vary with concurrent processes and shape-specific initialization.

## Actual frozen expanded generator, real training examples, B64

Seeded fixed-size batches are drawn from the actual 16,084 training examples; frozen generator proposals and true rows used, with slots/true labels and adjacency. Batches at N10 and N38 repeat from their 13 and two available examples respectively. These are matched computation measurements, not new held-out quality claims.

| Nodes | MPS current exact (ms) | MPS device cost + exact | MPS sparse K8 | CPU current exact | CPU device cost + exact |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.781 | 1.831 | 39.802 | .247 | .394 |
| 16 | 1.854 | 1.934 | 6.079 | .318 | .455 |
| 22 | 2.401 | 2.337 | 6.981 | .700 | .760 |
| 28 | 2.696 | 2.733 | 7.719 | .947 | 1.009 |
| 34 | 3.226 | 3.183 | 8.660 | 1.279 | 1.370 |
| 38 | 3.165 | 3.184 | 8.013 | 1.164 | 1.240 |

Device costs yield no material latency benefit at these actual sizes. MPS current N38 timing breaks down approximately 1.38 ms host cost, .47 ms exact solve, 1.32 ms gathering. Device cost differences in the measured real runs are ≤9.54e−7 per cost; reference objective gap at most 5.96e−8 total. N10 has 92.2% identical permutations and 98.44% identical individual rows (near ties); all N16–38 measured in the standard device-cost run have identical permutations. A changed tie can matter for adjacency supervision despite equal cost, so do not silently substitute device cost.

Sparse K8 is slower throughout the real range; its mean reference cost gaps are small but nonzero (e.g. .068% at N16, max individual 4.35%), with 33/64 dense fallbacks at N38. Even equal-optimal sparse costs often return a different permutation. Keep exact default.

## Large controlled shapes, B8, N64/128/256/512

Four scenarios distinguish assignment difficulty rather than assume a universal cubic curve:

1. Independent Gaussian p/x vectors with random labels: deliberately ambiguous, difficult assignment.
2. Real standardized training rows sampled/permuted and perturbed at Gaussian coordinate RMSE=.65 with 5% slot-label changes; resembles node-matching error scale but has mostly nearby true correspondences.
3. Repeated real rows: small repeated prototype vocabulary, permutation with .25 noise, models symmetric/identical root features.
4. Composed actual frozen generated/true row sets: concatenate multiple real proposal/true pairs to larger N, randomly reorder both sets; final truncated fragment retains its actual local optimum. More realistic correlated model error/ambiguity, **not a larger actual molecule**.

### N512 matching time and sparse cost/feasibility (MPS tensors; CPU solver)

| Scenario | Current exact ms | Device cost + exact ms | Sparse K8 ms / gap / fallbacks of 8 | Sparse K16 | Sparse K32 |
|---|---:|---:|---:|---:|---:|
| Independent Gaussian | 88.80 | 88.45 | 52.21 / .371% / 0 | 61.60 / .088% / 0 | 69.97 / .007% / 0 |
| Noisy real permuted | 12.90 | 13.42 | 48.92 / .0003% / 0 | 50.76 / ≈0 / 0 | 60.25 / ≈0 / 0 |
| Repeated real rows | 12.73 | 12.18 | 44.35 / ≈0 / 1 | 45.78 / ≈0 / 0 | 52.82 / ≈0 / 0 |
| Composed real pairs | 76.29 | 75.89 | 103.66 / .344% / 6 | 107.81 / .144% / 6 | 88.35 / .796% / 1 |

The independent Gaussian case does show restricted sparse solver speedup at N256/512, but its objective error can grow and the dense fallback/selection overhead makes it slower for near-realistic and correlated actual frozen-node scenarios. The union retains only 2–3% of all pairs at K8/N512, yet construction, infeasibility and solver behavior dominate. Exact cost construction is still dense; this is not a subquadratic matcher. The same trend is observed on CPU (e.g. composed N512 dense 68.1 ms vs K8 94.3 ms). Device-batched full cost shaves little because exact assignment and gathering dominate at large ambiguous sets, and transferring `B*N²` costs can offset faster GPU arithmetic. The original synthetic device-cost runs preserved every measured reference assignment; max pair cost difference ≈1.43e−6. The CSVs contain the full node-size curves and objective gaps.

## Algebraic cost simplification: exact objective, ambiguous ties

For a complete matching π, the sum of squared distances is

`Σ_i ||p_i − x_{π(i)}||² = Σ_i ||p_i||² + Σ_j ||x_j||² − 2 Σ_i p_i·x_{π(i)}`.

The first two terms are constant across permutations; adding the same atom-label penalty preserves the optimal objective. Removing those row/column offsets makes cost arithmetic cheaper and, empirically, SciPy's search faster in ambiguous assignments. This is more promising than approximating the candidate graph: all measured dot-only assignments had **zero reference objective gap**. Real molecular nodes often have identical/symmetric embeddings, so there may be many truly tied optimal permutations; the chosen adjacency alignment can change even though the node objective is mathematically identical.

| N512 scenario, B8 | CPU current ms | CPU NumPy dot ms | MPS current ms | MPS NumPy dot ms | MPS device dot ms | Same complete permutations / rows (NumPy dot) |
|---|---:|---:|---:|---:|---:|---:|
| Independent Gaussian | 81.15 | 45.78 | 91.69 | 51.64 | 50.35 | 100% / 100% |
| Noisy real permuted | 10.83 | 10.10 | 13.85 | 13.75 | 14.00 | 0% / 95.73% |
| Repeated real rows | 11.00 | 10.14 | 15.89 | 15.24 | 14.69 | 50% / 96.19% |
| Composed real pairs | 68.64 | 43.28 | 79.04 | 48.50 | 47.84 | 0% / 75.95% |

The best N512 composed-case speedup is 1.65× on MPS and 1.59× CPU with zero matching-objective gap, while the difficult independent case improves ~1.8×. For the actual N38 B64, dot cost is only modestly faster (separate MPS run: 2.13→1.99 ms host dot / 1.76 device dot; CPU 1.10→.873), with **0/64 identical complete assignments** and 57.81% of individual rows the same. Those real N38 batches repeat the two available molecules, so do not regard the tie rate as a prevalence estimate. At N10–34 real, NumPy dot gives zero exact cost gap but only 57.8–82.8% identical full permutations, depending on size. The row/column norm trick is objective-exact, not a guaranteed identical realization-supervision transformation. It would need a matched training continuation and graph-quality evaluation before enabling it by default.

## Reproducibility and tests

[`matching_results/`](matching_results/) stores measured CSVs with stage times, same-configuration medians, complete/row equality, max cost error, cost gaps, candidate fractions and fallbacks. `src/conditional_node_field_graph_generator/experiments/benchmark_molecular_matching_scaling.py` is an isolated benchmark, not a production matching change. The tests verify current production alignment vs the reproduced dense reference, device cost tolerance, dot-cost algebraic cancellation and exact objective, sparse duplicate handling and infeasibility→dense fallback. Matching/generator/ranker tests: 17 passed.

```sh
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device mps --threads 2 --mode real
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device mps --threads 2 --mode synthetic --scenarios independent_gaussian noisy_real_permuted repeated_real_rows
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device mps --threads 2 --mode synthetic --scenarios composed_real_pairs --label _composed
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device cpu --threads 1 --mode real
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device cpu --threads 1 --mode synthetic
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device mps --threads 2 --mode synthetic --dot --label _dot
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_matching_scaling --device cpu --threads 1 --mode synthetic --dot --label _dot
```

**Conclusion:** keep current NumPy + exact Hungarian alignment by default. Sparse approximation is not a useful general efficiency improvement on realistic node errors. Row/column norm cancellation shows a potentially meaningful algebraic speedup for large, ambiguous sets without changing the vector matching optimum, but tied adjacency supervision remains an unresolved quality tradeoff. The main proven gains in this study are cropped slots and symmetric/optionally sampled typed pair computation, not replacing exact node alignment.
