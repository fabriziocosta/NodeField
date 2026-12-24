# Training-size scalability: parallel conditional node set and typed realization

## Scope and implementation

The current best learned molecular generator is a 4-layer, width-256, 8-head conditional set transformer, predicting 96 coordinates per node from a 2,048-component raw NSPPK condition. Its frozen realization decoder is a 3-layer, width-96 typed graph transformer with symmetric pair heads. We time the actual optimized learning path, not merely the generator's forward pass: set prediction, exact Hungarian alignment, node MSE, optional graph realization loss, backward and AdamW update. Existing 20-slot model checkpoints are unchanged. An expanded capacity-38 model is evaluated separately on real molecular data. Fresh larger slot tables in the synthetic tensor experiment below test computational cost only; they do not demonstrate molecular accuracy beyond the trained size range.

Three exact-compute changes:

1. A batch may contain fewer slots than the model capacity. The original capacity still normalizes the condition and the model uses the same prefix of its learned slot table. The graph training loader crops node rows, labels, slots and both adjacency axes before transfer. Equal-size buckets are chosen in proportion to population, so the marginal per-example sampling is uniform; small buckets sample with replacement. All unpadded node outputs and zero-padding semantics are preserved in deterministic/no-dropout comparisons, including the projected raw condition sum. The raw allocation model also supports cropped slots. **Caveat:** homogeneous buckets alter the stochastic minibatch composition, pair/node weighting of the within-batch realization loss, and dropout samples; they do not promise a bitwise-identical training trajectory to mixed random batches. `--no-size-bucketing` restores the original sampling/full-padding policy if desired.
2. The typed pair features are symmetric: `(h_i+h_j, |h_i-h_j|, h_i*h_j)`. The old decoder evaluated all `T²` ordered pairs, including self-pairs never trained as edges. The new `typed_loss` evaluates `T(T-1)/2` unordered pairs and accumulates their contribution to the degree of both endpoints. The same existence, bond-type, degree, atom and consistency objectives are retained. `typed_loss_dense` is the baseline reference. `predict()` also uses upper-triangle scores and only mirrors the final four probabilities back to its unchanged dense public output; `predict(..., use_upper=False)` retains the reference. Masked reductions avoid dynamic compaction.
3. Equal-size matching buckets up to 64 nodes calculate distance matrices in a batched NumPy operation before the same exact SciPy assignment. For large/mixed batches, retain per-graph matrices to avoid adding a large batch-sized quadratic allocation. No approximate assignment or hard atom-type partition has replaced exact Hungarian matching.

Optional memory-oriented pair operations preserve the same trained weights: `factor_sum=True` factors the symmetric sum term of the first linear layer, and `pair_chunk_size=2048` evaluates pairs in blocks with gradient checkpoint/recomputation. These are off by default; checkpointing is a memory/compute trade-off rather than a routine speed improvement.

## Direct measurements on real training examples

Apple Silicon Mac, py312, PyTorch MPS, batch size 64, 2 CPU threads. The saved fitted node representation, frozen typed decoder, trained joint checkpoint and real labels/edges are used. Each size uses an identical seeded same-size batch for each variant. Timings are medians of six measured steps after two warmups, excluding loading/preparing data and host-to-device batch transfer. Synchronization brackets complete optimizer steps; stage timings separately synchronize each stage and should not be added as wall-clock estimates. Hardware and concurrent background processes can affect absolute time. "Dense full" is the original fixed-capacity dense pair training; "upper full" isolates symmetric pair + matching savings; "dense crop" isolates padding reduction; "upper crop" combines them.

### Original 30k-trained model (capacity 20)

| Active nodes | Dense full (ms) | Upper full (ms) | Dense crop (ms) | Upper crop (ms) | Full→crop upper speedup |
|---:|---:|---:|---:|---:|---:|
| 10 | 26.85 | 20.19 | 20.79 | 16.33 | 1.64× |
| 12 | 26.89 | 19.91 | 21.74 | 16.38 | 1.64× |
| 16 | 28.64 | 20.68 | 25.52 | 18.30 | 1.57× |
| 20 | 27.33 | 21.11 | 27.53 | 20.20 | 1.35× |

On mixed random batches of 64, max length is nearly always 20 because the cohort is concentrated near the capacity (mean 17.83, mean squared 322.88). Buckets eliminate more padding on smaller graphs but less in this distribution. Upper-pair compute benefits even when all slots are active.

### Expanded 16,084-molecule model (capacity 38)

MPS benchmark with final realization-aware capacity-38 checkpoint and identical feature representation/decoder. The expanded dataset has mean node count 23.82 and mean squared count 601.76. The smallest tested size (10) has 13 distinct real training examples, and size 38 has just two; those batches repeat examples with replacement to retain fixed B64. The other measured sizes have at least 64 distinct examples. This is a computational benchmark, not an estimate of generative quality at each size.

| Active nodes | Dense full (ms) | Upper full (ms) | Dense crop (ms) | Upper crop (ms) | Full→crop upper speedup | MPS allocated after realization, dense→optimized (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 55.13 | 40.47 | 29.57 | 24.63 | 2.24× | 732→133 |
| 16 | 60.09 | 41.21 | 31.20 | 25.07 | 2.40× | 732→197 |
| 22 | 57.21 | 44.99 | 49.28 | 32.54 | 1.76× | 732→284 |
| 28 | 65.74 | 44.76 | 52.93 | 36.15 | 1.82× | 733→385 |
| 34 | 65.87 | 45.62 | 61.38 | 41.84 | 1.57× | 733→505 |
| 38 | 65.37 | 44.17 | 65.00 | 45.04 | 1.45× | 733→590 |

For the empirical expanded size distribution, the number of expensive pair evaluations changes from 38²=1,444 per graph to average `E[N(N−1)/2]=288.97`, approximately **5× fewer pair evaluations**. This does not imply a 5× end-to-end speedup because attention, matching, optimizer and synchronization also cost time. Linear interpolation of the measured per-size step medians weighted by this observed size distribution gives 61.3→33.1 ms (~1.85×); this is an illustrative workload estimate, not a separately timed full training run. An independent single-thread CPU benchmark at B32 shows a similar pattern: capacity-38 dense full→upper cropped is 135.69→26.87 ms at N10 and 143.90→108.65 ms at N38 (5.05× and 1.32×, respectively). CPU timings may include contention from separate MPS/chess jobs.

The actual expanded training run itself used size buckets and upper realization loss. It completed 1,600 shared matching-only steps and two 1,600-step continuations; the realization-aware arm took about 80.4 s including periodic development evaluation and checkpoint saves. This is measured learning throughput, separate from the controlled microbenchmarks (which exclude preprocessing and development work).

## Computational stress test beyond trained molecule sizes

Synthetic fixed-size tensors, same architecture/dimensions, fresh slot table at capacity 256, fixed B8, valid-prefix masks, connected path-like adjacency, 6 warm-measured steps per variant (2 warmups). No chemical-accuracy claim is made for these synthetic examples. `Node only` runs the same set predictor and exact matching, but omits the graph realization term. No padding penalty in any variant, to isolate true size scaling. The times and retained MPS memory below are measured, not asymptotic extrapolations.

| Active nodes | Dense (ms/step) | Upper (ms/step) | Node only (ms/step) | Dense→upper retained MPS allocation (MiB) | Dense→upper pair feature tensor (MiB) |
|---:|---:|---:|---:|---:|---:|
| 8 | 24.26 | 20.83 | 15.08 | 52→51 | 1.13→0.49 |
| 16 | 24.47 | 19.23 | 15.83 | 66→63 | 4.50→2.11 |
| 32 | 22.61 | 19.52 | 15.60 | 108→96 | 18.00→8.72 |
| 64 | 28.85 | 22.32 | 16.72 | 251→204 | 72.00→35.44 |
| 96 | 45.71 | 31.63 | 20.22 | 476→368 | 162.00→80.16 |
| 128 | 66.87 | 48.99 | 26.85 | 779→588 | 288.00→142.88 |
| 192 | 129.68 | 98.85 | 49.15 | 1,628→1,196 | 648.00→322.31 |
| 256 | 232.61 | 179.12 | 87.94 | 2,778→2,015 | 1,152.00→573.75 |

At N256 the optimization is 1.30× on MPS and cuts the expensive pair input tensor in half. The single-thread CPU result at the same shape is 973→623 ms/step (1.56×); the node-only CPU path is 210 ms. Doubling size 128→256 raises total MPS training time 3.66× even after optimization, so the long-size trend is not linear. At N256, separately synchronized matching is ~68 ms, realization forward ~39 ms, backward ~61 ms and generator forward ~9 ms. Exact matching is no longer negligible and graph realization remains the largest differentiable expense.

Memory columns are different measures. Pair-feature size is the exact FP32 concatenated input tensor `B × P × 576 × 4` bytes, not total GPU memory. `torch.mps.current_allocated_memory()` is live tensor/activation allocation after the realization forward, including the model/optimizer/attention, not allocator caching, transient peak or a separate GPU memory limit. CPU high-water RSS across a multi-variant process cannot be attributed to later rows; use the isolated process measurements below for memory comparison.

### Optional memory-bounded edge score chunks (CPU)

Same N256 B8 architecture, one CPU thread. Each row is a fresh process to avoid cross-variant cumulative RSS. Four timed steps after one warmup. CPU contention differed somewhat across runs, so treat latency differences smaller than run noise cautiously.

| Pair variant | Step (ms) | Total process high-water RSS (MiB) | Maximum pair concatenate temporary (MiB) |
|---|---:|---:|---:|
| Upper | 694 | 2,889 | 574 |
| Upper + factor sum | 745 | 2,884 | 383 |
| Upper + checkpoint 2,048 pairs | 1,073 | 1,124 | 36 |
| Upper + factor sum + checkpoint | 964 | 1,160 | 24 |

Checkpointed blocks reduce observed process high-water RSS about 2.6× at the cost of ~1.55× slower steps; recomputation is useful if larger batches/graphs would otherwise exceed memory. Factoring alone is not consistently faster across repeated runs; leave it optional. The final dense score arrays and transformer attentions are still quadratic, so this bounds the *expensive pair activations*, not all memory usage.

## Complexity and what actually scales

For fixed embedding widths, a parallel dense self-attention stack has O(N²) pair interactions plus O(N) per-node feed-forward work; fixed-dimensional condition encoding is graph-size independent. Exact assignment computes O(N²d) distances (`d=96`) and Hungarian/Jonker–Volgenant has cubic worst case, though actual times depend on assignment ambiguity. The typed decoder evaluates O(N²) candidate edges with a much larger pair MLP; symmetry reduces its constant by about 2× and size bucketing removes wasted fixed-capacity work. The graph size still affects optimizer steps, data storage and preprocessing. The existing dense adjacency storage in the training data is O(MN²) for M examples although real molecular graphs have O(N) bonds: a future sparse edge-list dataset and batch-local densification would save host memory for larger corpora. Likewise sparse candidate edges or locality-aware attention could change asymptotic cost, but they would need a new recall/realizability/accuracy study rather than being assumed equivalent.

An exploratory restricted sparse assignment with a dense dual optimality check was slower than the optimized compiled dense solver in controlled matrices (e.g. N1024 independent random root rows, 56.7 ms dense vs 112.4 ms restricted plus certification/fallback). It was not adopted. Exact batched cost construction helps modest small-size overhead without approximation or altered objective.

## Validation and reproducibility

The tests verify: exact additive sum, cropped vs full deterministic coordinates and gradients, raw allocator crop conservation, pair dense→upper loss and every parameter/input gradient, symmetric dense reconstruction probabilities, optional factored/chunked score/loss/gradient equivalence, and identical batched/individual Hungarian alignment on seeded inputs. Floating-point differences are within test tolerances (MPS quick loss-gradient comparison also gave max gradient difference ≈1.1e−7). Model checkpoints require no migration for these optimizations. Existing tests also exercise proposal decoder fitting and graph reconstruction.

The measured CSV snapshots are in [`training_results/`](training_results/); the local benchmark scripts write the same schema to `.artifacts/molecular_size_scaling/training/`. `peak_process_rss_mb` is per-process high water, `mps_after_realization_mb` is live memory after forward, and `step_ms` is independently timed median. Run on the Mac in py312 with the repository's dependencies:

```sh
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_training_scaling --device mps --sizes 8 16 32 64 96 128 192 256 --batch 8 --reps 6 --warm 2
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_training_scaling --device cpu --sizes 8 16 32 64 96 128 192 256 --batch 8 --threads 1 --reps 6 --warm 2
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_training_scaling --mode real --device mps --sizes 10 12 16 20 --batch 64 --reps 6 --warm 2
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_training_scaling --mode real --device mps --sizes 10 16 22 28 34 38 --batch 64 --reps 6 --warm 2 --dataset .artifacts/molecular_size_scaling/expanded_model/training.npz --model-dir .artifacts/molecular_size_scaling/expanded_model --model-name joint_set_realizable --label _expanded
# CPU high water: each invocation is intentionally a new process.
for variant in upper_crop upper_factored upper_checkpoint upper_factored_checkpoint; do
  python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_training_scaling --device cpu --sizes 256 --batch 8 --threads 1 --reps 4 --warm 1 --variants "$variant" --label "_memory_isolated_$variant"
done
```

**Takeaway:** the parallel learned model's training path is practical at current realistic size range; the exact symmetry and padding optimizations give clear constant-factor speed and memory gains. However, large-graph complexity is still dominated by all-pairs graph realization and increasingly by exact matching. Synthetic 256-slot execution is evidence of computational feasibility, not of useful molecules at that size. The capacity-38 generative quality test and end-to-end reconstruction/vectorization curves are separate from this learning-compute benchmark.
