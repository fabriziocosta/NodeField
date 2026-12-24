# Learned cheap pair screening: an opt-in large-graph candidate selector

## Idea and experimental controls

The exact typed head first contextualizes 96-D node vectors with a 96-wide graph transformer. Its symmetric edge MLP computes a 576-D feature vector for every unordered pair, then 96 hidden activations, existence and three bond-type logits. This is the expensive quadratic stage. Train a cheap ranker on the **frozen contextual node rows** `h` (192 dimensions). A shared layer-normalized width-96 projection emits two 32-D embeddings `a_i,b_i` and scalar bias `c_i`. The symmetric indefinite affinity is

`score(i,j) = (a_i·b_j + b_i·a_j)/(2√32) + c_i + c_j`.

This ranker has about 25k parameters. It still scores O(N²r) cheap dot-product interactions; only O(Nk) expensive pair MLP evaluations are retained by the union of top-k neighbors per node plus a cheap spanning tree. A packed implementation transfers only top-k indices and adds a maximum-score spanning tree only when the candidate union is disconnected. It gathers retained pairs directly, computes exact original typed probabilities on those pairs, and mirrors the four-channel dense result. Omitted entries are uncomputed, not genuinely predicted zero probabilities: an **explicit boolean candidate mask** forbids them in the solver. If restricted decoding fails, the caller explicitly recomputes full head probabilities and retries the solver. No default generation path changes.

Two rankers (70% true adjacency ranking + 30% teacher existence ranking, and teacher-only) use all 16,084 expanded training contexts frozen from the trained capacity-38 joint generator and expanded typed decoder. The same 1,000-instance generator development split is reserved; 300 used for this ranker pilot validation. The training inputs are a mixture of generated and clean aligned node contexts, with target adjacency reordered by exact Hungarian matching. Context preparation took 16.1 s (FP16 cached contexts, not inference output); both 2,400-step rankers trained and development-evaluated in 72.6 s total on MPS. The true-weighted ranker was favored for actual quality testing based on its development true-edge recall. The 96 scaffold-disjoint test conditions are not used in fitting or selecting. Held-out context/prediction comparisons use FP32.

## Held-out candidate inclusion (96 molecules, sizes 6–38)

Top-k union with connectivity bridges only as needed. Teacher top-E is the E strongest exact typed bond-vs-absence odds (E from the query), not necessarily the dense constrained solver's chosen edges. Generated true-edge recall uses Hungarian-aligned reference adjacency; it is diagnostic, not accessible to inference and not a molecule-quality metric by itself.

| Ranker and input | k | Mean true-edge recall | Teacher top-E recall | Mean candidate pairs |
|---|---:|---:|---:|---:|
| True+teacher, generated | 4 | 79.7% | 98.3% | 62.2 |
| True+teacher, generated | 6 | 88.3% | 99.86% | 93.8 |
| True+teacher, generated | 8 | 93.2% | 99.98% | 125.7 |
| True+teacher, clean | 4 | 98.7% | 99.0% | 61.4 |
| True+teacher, clean | 6 | 99.7% | 99.8% | 92.4 |
| True+teacher, clean | 8 | 99.97% | 100% | 122.5 |
| Teacher-only, generated | 6 | 87.8% | 99.97% | 94.2 |
| Teacher-only, generated | 8 | 92.5% | 100% | 125.2 |

The teacher-only variant mimics highest teacher scores slightly better, while true+teacher improves reference adjacency recall. More importantly, MILP connectivity, valence and inventories require some lower-ranked alternatives. Against the **actual dense-solver chosen edges** (95 valid dense starts), true+teacher K6 retains 97.89% of edges on average and the entire dense solution in only 55.8% of queries; K8 retains 99.22% of edges and the entire solution in 80.0%; dense-head teacher K6 retains 98.58% and the entire solution in 70.5%. This is why 99.9% top-E recall is not a guarantee of equal constrained output.

## Real vector-only generated molecules: matched head+solver quality

All 96 conditions use precisely the same learned node set, inferred atom/bond inventory, N/E, atom assignment and unchanged typed probability MLP on retained edges. `teacher K6` is a **separate comparator** ranking already-computed full-head typed odds, so it prunes the MILP but cannot reduce expensive head scoring. All solvers get 4 s each. A failed learned restriction gets a separate extra full solver attempt; its time (and measured dense head preparation estimate) are charged. No hidden target edges are used. Retained probabilities agree with complete head to within floating-point tolerance (<2e-5; practical mean maximum differences around 2e-8).

| Initial method | Valid, novel, exact N/E | Mean cosine (all requests) | Mean raw L2 (valid) | Mean candidate pairs | Median head+solver | Mean head+solver | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense upper | 95/96 | .86317 | .50303 | 321.1 | 88.36 ms | 363.10 ms | 0 |
| Learned K6 | 95/96 | .86185 | .50403 | 93.8 | 37.35 ms | 191.08 ms | 1 |
| Learned K8 | 95/96 | .86325 | .50261 | 125.7 | 46.35 ms | 230.05 ms | 1 |
| Full-head teacher K6 | 96/96 | .87123 | .50651 | 93.3 | 41.12 ms | 158.15 ms | 0 |

Dense and learned arms each have 95/96 successes, but **not the same failed molecule**: dense failed target 80 (34 nodes) while both cheap rankers failed target 89 (37 nodes) even after their extra dense retry; initial time limits can cause this variability. Intersection is 94 valid. Learned K6 initial cosine delta vs dense −.00132 (paired query bootstrap 95% interval −.02906 to .02603), K8 +.00008 (−.02765 to .02734). No established initial accuracy gain or degradation on the aggregate, but a concrete largest-bin validity cost. Teacher K6 succeeds on all 96, and its initial paired-valid L2 is +.00367 worse (95% interval .00014 to .00784), illustrating separate validity/fidelity measures.

At 37–38 nodes, median initialization time is **.782 s dense → .180 s learned K6 / .284 s K8 / .175 s teacher K6**. Mean time including failed retries is 1.368→.999/1.105/.494 s. Largest-bin valid count is 12/12 dense and teacher versus 11/12 each learned arm. This matters more than pooled speed alone. At current tested sizes the full-head teacher screen is a safer candidate for an opt-in solver acceleration; learned screening's primary advantage is avoiding pair-MLP computation at substantially larger sizes/batches.

### Paired 64-evaluation node+raw reconstruction (4 per size bin; 32 conditions)

The initial adjacency may differ; all variants then use identical node targets, raw NSPPK and feasibility objective, evaluation budget 64, and matched query seed. All 32/32 valid, training-novel, exact N/E. No restriction is applied to subsequent re-embedding graph moves.

| Method | Actual graph cosine | Raw L2 | Median init + 64-eval search | Identical final adjacency to dense |
|---|---:|---:|---:|---:|
| Dense | .87893 | .48825 | 1.316 s | 32/32 |
| Learned K6 | .88091 | .48268 | 1.215 s | 17/32 |
| Learned K8 | .88012 | .48561 | 1.359 s | 23/32 |

Paired K6 cosine +.00198 (bootstrap interval ≈.00000 to .00413), L2 −.00557 (−.01138 to −.00019). K8 cosine +.00119 (−.00044 to .00315), L2 −.00264 (−.00680 to .00101). These are small favorable changes on the fixed subset, not evidence of a generally better generator. The expensive reconstruction stage dilutes initializer savings. Independent validation recomputed 480 outputs: 477 valid, all valid exact N/E, all 286 valid restricted initial masks respected, chemistry/novelty and original NSPPK actual cosine/L2 checked (max cosine discrepancy 2.43e-8, L2 exactly equal).

## Pure head computation scaling (not generative quality above 38)

Synthetic tensors through N256 use the same frozen expanded head and learned ranker; only timings, candidate counts, and exact retained probability checks are meaningful outside trained sizes. The naive always-MST implementation was **slower on MPS** because transferring scores, sorting dense tree edges and dynamic GPU pair indexing outweighed pair-MLP savings. Packed top-k indices plus spanning only if disconnected largely eliminates that overhead. Medians are measured with warmups, interleaved implementation order and synchronized MPS. CPU timings use one CPU thread; other experiments may affect absolute latency.

| N | Batch | MPS exact upper ms | MPS learned K6 ms | CPU exact upper ms | CPU learned K6 ms |
|---:|---:|---:|---:|---:|---:|
| 38 | 1 | 2.60 | 5.35 | .839 | .827 |
| 38 | 8 | 2.47 | 3.90 | 4.71 | 3.39 |
| 64 | 1 | 3.78 | 4.05 | 1.70 | 1.09 |
| 64 | 8 | 3.70 | 4.48 | 12.28 | 5.84 |
| 128 | 1 | 2.45 | 3.67 | 5.65 | 2.21 |
| 128 | 8 | 9.95 | 6.01 | 47.57 | 15.54 |
| 256 | 1 | 4.27 | 3.70 | 23.62 | 6.79 |
| 256 | 8 | 35.69 | 10.99 | 197.99 | 48.27 |

At N256 B8 on MPS, candidate pair evaluations are 261,120→9,694 (27× fewer expensive pair MLPs), total head time 3.25× faster; CPU 4.10× faster. Current real ≤38 single-query CPU head latency is comparable at the largest bin (.814ms exact vs .797ms K6) and slower for small graphs (.336 vs .523ms at 6–12). Full-head teacher screening avoids ranker prediction overhead and already helps the MILP. For very large graphs the cheap all-pairs matrix, dense output mask and exact assignment still need attention; this is not a completely subquadratic graph generator. An approximate nearest-neighbor index over the learned bilinear features or sparse solver input could be studied separately.

## Reproducibility

Raw CSV/JSON snapshots: [`pair_screening_results/`](pair_screening_results/). Local trained rankers, FP16 train contexts, full-precision held-out contexts, graph rows and generated proposals are in `.artifacts/molecular_size_scaling/pair_screening/`. Model checkpoints record the generator/decoder file hashes and training signature. No production default is altered. `tests/test_molecular_pair_screening.py` verifies affinity symmetry/equivariance, mask connectivity, candidate exact probabilities, finite ranker gradients, and packed connectivity behavior; combined ranker/head/decoder scaling tests: 20 passed.

```sh
python -m conditional_node_field_graph_generator.experiments.train_molecular_pair_screening --device mps --steps 2400 --dev-limit 300 --true-weights .7 0
python -m conditional_node_field_graph_generator.experiments.train_molecular_pair_screening --mode heldout --device mps
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_pair_screening --device mps --threads 2 --mode synthetic --sizes 38 64 128 256 --batches 1 8 --ks 6 8 --connect-only --label _connect --reps 5 --warm 1
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_pair_screening --device cpu --threads 1 --mode synthetic --sizes 38 64 128 192 256 --batches 1 8 --ks 4 6 8 --connect-only --label _connect
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_pair_screening --device cpu --mode real --connect-only --label _connect --per-bin 3
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_pair_screening --workers 6 --ks 6 8 --teacher-k 6 --refine-per-bin 4 --budget 64
python -m conditional_node_field_graph_generator.experiments.validate_molecular_pair_screening
```

**Recommendation:** keep exact upper pair evaluation as the reference/default. For current 6–38-node molecules optional screen based on full teacher scores performs strongly; a learned cheap ranker enables genuine expensive-pair savings at larger N but is not yet proven to maintain real molecular quality at those sizes. Keep conservative dense retry and report failed retries; do not conceal the largest-bin validity difference or conflate synthetic throughput with generative quality.
