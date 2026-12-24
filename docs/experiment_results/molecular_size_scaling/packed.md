# Packed molecular storage and actual 100-graph generation throughput

## Storage and batch construction

The original NPZ path stores a padded node array and a dense Nmax×Nmax adjacency for every graph. A disk-backed packed dataset now stores raw graph conditions as mapped rows, each actual node's vector/label once, and each undirected typed edge once as a sparse triple. Offset arrays index individual graphs. Only one active minibatch is expanded to the dense tensors required by the existing exact realization loss. Preparation streams joblib blocks directly to disk and writes an atomic manifest only after all rows are present. The same `molecular_joint_set_generator` training entry point detects `packed-manifest.json`; dense NPZ remains supported unchanged.

Actual 16,084-graph dense dataset converted to packed format, with every raw vector, node vector, label, graph size and adjacency independently verified bitwise identical. On 25 matched batches of 64 real molecules, the prepared q/goal/counts/slots/x/labels/adj/N/E tensors are **all bitwise equal**. Initial Python row-by-row materialization was slower; vectorized indexed gathers and typed edge scatter remove most overhead.

| 16,084 actual graphs at capacity38 | Dense | Packed, vectorized |
|---|---:|---:|
| Stored bytes | 390,939,676 | 284,954,408 |
| Input preparation | 1.93 s | 1.90 s |
| Process RSS after input preparation | 2,223 MiB | 1,079 MiB |
| Process high-water RSS (isolated run) | 2,260 MiB | 1,217 MiB |
| Median active B64 batch creation | .190 ms | .396 ms |

This saves about 27% disk storage and half post-load resident memory in this size range. The additional ~0.2ms batch assembly is small relative to a 25–45ms training step. File-backed pages may be reclaimed by the OS; the measured process RSS includes mapped pages and the same imported libraries. At much larger maximum N, sparse edge storage avoids padded quadratic adjacency storage across all examples, although each active batch still uses a dense adjacency and the model retains quadratic interactions.

## 100,000 real ZINC graphs: completed preparation

The deterministic extended dataset contains **100,000 unique canonical valid molecules**. Its first 16,084 rows are exactly the existing training population; the subsequent 83,916 were selected from the full cached ZINC corpus, rejecting duplicate canonical molecules and excluded scaffolds. All 138 current test queries' scaffold groups are excluded from the entire training set. The inherited prefix contains 189 old-heldout scaffold overlaps (and six older-query exclusions): these are explicitly recorded, cannot be removed without changing the requested prefix, and do not overlap the current size-study queries. The appended population has zero forbidden-scaffold conflicts. Do not use this cohort to claim generalization on those older heldout scaffolds.

| Packed full corpus | Measured |
|---|---:|
| Unique real graphs | 100,000 |
| Total heavy atoms | 2,394,160 (~23.94/graph) |
| Total undirected edges | 2,583,718 |
| Fixed maximum population | 38 |
| Stored bytes | 1,776,350,904 (~1.78 GB) |
| Six-worker feature encoding and streaming write | **136.25 s (2m16s)** |
| Max projected sum absolute error | 3.90e-5 |

This is actual preprocessing, not a scaled estimate. Inventory-estimator fitting is a separate one-off cost. The 100k packed training timing run measures one dataset-size-equivalent of realization-aware optimizer steps (not a quality claim at 100k). The training timing run is now complete (below).

## Direct 100-molecule generation throughput

100 distinct real conditioning vectors (the 96 size-stratified test queries plus four independent confirmation queries) feed the expanded exact-realization continuation, the adaptive typed graph initializer, and only the chosen node+raw V2 reconstruction objective (64 candidate-graph evaluations). Six CPU workers on the Mac:

- Proposal/inventory neural packet generation: **0.1167 s** total.
- Parallel reconstruction wall time: **20.98 s**, including worker startup, valid graph construction, re-embedding and scoring.
- **100/100 chemically valid, novel, exact N/E** after independent old-kernel chemistry/descriptor validation; 100/100 also valid at initialization.
- All-request graph NSPPK cosine .88544; raw L2 .46378.

This is an actual roughly **21-second** generation run of 100 molecules with the chosen 64-evaluation refinement, rather than an extrapolation from the previous two-objective benchmark. Input descriptor construction is excluded, since the deployment request supplies the vector. The validation process runs separately and is not charged to generation throughput. Latency depends on molecule size, solver time limits and whether additional candidates/objectives are requested.

## Reproducibility

```bash
python -m conditional_node_field_graph_generator.experiments.molecular_packed_cohort
python -m conditional_node_field_graph_generator.experiments.molecular_packed_training_data prepare --source .artifacts/molecular_nsppk_additive_fresh_16k --cohort .artifacts/molecular_size_scaling/packed_100k_cohort.json.gz --out .artifacts/molecular_size_scaling/packed_100k_data --size 100000 --capacity 38 --workers 6
python -m conditional_node_field_graph_generator.experiments.molecular_packed_training_data convert --source .artifacts/molecular_size_scaling/expanded_model/training.npz --out .artifacts/molecular_size_scaling/packed_16k_data
python -m conditional_node_field_graph_generator.experiments.molecular_packed_training_data verify --packed .artifacts/molecular_size_scaling/packed_16k_data --dense .artifacts/molecular_size_scaling/expanded_model/training.npz
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_packed_training --mode dense
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_packed_training --mode packed
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_packed_training --mode compare
python -m conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline evaluate --model-dir .artifacts/molecular_size_scaling/expanded_model --checkpoint joint_set_realizable_exact_extra.pt --cohort .artifacts/molecular_size_scaling/throughput_100_cohort.json.gz --out .artifacts/molecular_size_scaling/throughput_100 --limit-per-bin 13 --workers 6 --budget 64 --decode-policy adaptive --method node_raw
```

26 focused packed/decoder/generator tests passed. Large mmap data, checkpoints and raw timing files remain local and are ignored by Git.

## Actual 100k-data realization training pass

Starting from the already learned 38-slot expanded checkpoint, fit the inventory estimator on the 100k corpus, prepare the small conditioning arrays and run 1,547 realization-aware B64 optimizer updates (one 99k-training-graph epoch-equivalent; uniform marginal bucket sampling, not a literal non-repeating pass).

| Stage | Actual time |
|---|---:|
| Packed 100k feature preparation | 136.25 s |
| Inventory head fit | 326.70 s (5m27s) |
| Small conditioning-array setup | 11.28 s |
| 1,547 exact realization steps, including dev checks | **77.94 s** |

The one-off inventory fit, rather than neural learning, dominates this initial run. Subsequent epochs on the same cached data/head do not repeat it. Extrapolated 20 epochs ~26 minutes and 100 epochs ~2h10m, given the observed step mix and current machine load. This run used the earlier row-wise packed minibatch reader; the current vectorized reader further reduces batch build median to .396ms.

Actual generated quality after this single warm-started pass was evaluated on the same 100 current test queries and same adaptive V2 single-objective 64-evaluation budget: **100/100 valid novel exact N/E**, cosine .88643, raw L2 .46518. Previous expanded checkpoint .88544/.46378, 100/100 valid. Query-paired differences +.0010 cosine (95% CI −.0063,+.0071), +.0014 raw L2 (−.0151,+.0214). No demonstrated fidelity improvement from one extra pass over the larger corpus; this is a computational scaling demonstration, not a converged data-volume ablation. Four CPU workers gave 29.4s wall, not directly comparable to the six-worker 21s earlier.

```bash
python -m conditional_node_field_graph_generator.experiments.molecular_joint_set_generator --source .artifacts/molecular_nsppk_additive_fresh_16k --scaler-path .artifacts/molecular_field_energy_16k/scalers.pkl --dataset .artifacts/molecular_size_scaling/packed_100k_data --output .artifacts/molecular_size_scaling/packed_100k_model --width 256 --layers 4 --heads 8 --batch-size 64 --base-steps 0 --extra-steps 1547 --arms realizable --device mps --warm-start .artifacts/molecular_size_scaling/expanded_model/joint_set_realizable_exact_extra.pt
```
