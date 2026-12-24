# Follow-up: one jointly learned projection

Same 2,048 training, 128 validation and 64 held-out ZINC molecules, 10–20 heavy atoms, seed 914, same 64-dimensional total node budget, 500 graph-head and 1,500 node-field updates, four draws. The two new methods use only one raw NSPPK kernel and one shared linear projection. Both apply the exact affine sum correction to all coordinates.

**Joint SVD:** fit a rank-64 SVD to stacked node rows and graph sums, separately normalized to unit Frobenius energy, with a 50:50 weight. This approximates the optimal common linear subspace for averaged relative squared descriptor reconstruction error. The weighting applies during fit only; inference uses the same map on every row.

**Task-aware projection:** start from joint SVD and refine the basis for 500 additional training steps with a temporary typed graph decoder. Optimize its actual atom/degree/bond/edge loss together with tied node- and graph-descriptor reconstruction and an orthogonality penalty. Then orthonormalize the learned subspace, discard the temporary decoder, refit the node scaler and train the ordinary NodeField. Only training examples enter representation fitting. Projection pretraining therefore has an extra computational budget, included in preparation time.

| Variant | Valid /64 | Cosine ↑ | Relative L2 ↓ | Head val loss ↓ | Prep s | Generate s |
|---|---:|---:|---:|---:|---:|---:|
| dual_32_32 | 64 | 0.8525 | 0.5286 | 0.2926 | 34.1 | 59.9 |
| shared_32_32 | 64 | 0.8508 | 0.5358 | 0.5437 | 35.0 | 55.1 |
| root_64 | 62 | 0.8454 | 0.5428 | 0.7416 | 29.3 | 95.1 |
| root_node_64 | 63 | 0.8465 | 0.5408 | 0.4923 | 29.9 | 90.2 |
| root_joint_64 | 63 | 0.8491 | 0.5397 | 0.5256 | 36.4 | 87.7 |
| root_task_64 | 62 | 0.8429 | 0.5504 | 0.3889 | 37.5 | 97.7 |

No arm exactly reconstructed a reference SMILES. Fidelity means use valid outputs only; validity counts include all requests. All raw graph-sum errors were zero and projected identities held within 5.4e-5 before scaling.

### Held-out raw feature reconstruction

Here the error is squared Frobenius residual divided by squared Frobenius energy, using the same unweighted raw rooted features and graph sums. These are representation diagnostics, not generated molecule scores.

| Single projection | Node error ↓ | Graph error ↓ | Balanced average ↓ |
|---|---:|---:|---:|
| root_64 | 0.6008 | 0.1072 | 0.3540 |
| root_node_64 | 0.5350 | 0.1176 | 0.3263 |
| root_joint_64 | 0.5383 | 0.1116 | 0.3250 |
| root_task_64 | 0.5444 | 0.1144 | 0.3294 |

### Paired differences from two-kernel baseline

95% bootstrap intervals over queries valid in both arms (10,000 resamples, seed 42). One training seed: intervals do not estimate training variability.

| Variant | Paired valid | Δ cosine | Δ relative L2 |
|---|---:|---:|---:|
| root_joint_64 | 63 | -0.0037 [-0.0091, +0.0022] | +0.0117 [+0.0015, +0.0214] |
| root_task_64 | 62 | -0.0099 [-0.0165, -0.0035] | +0.0223 [+0.0116, +0.0332] |

### Takeaway

Joint SVD gives the lowest balanced held-out raw-feature residual and the highest generated cosine of the single-projection methods, but the shared raw kernel with two projections remains stronger on validity and descriptor fidelity. The task-aware variant improves the graph-head validation loss by approximately 26% relative to joint SVD, at the cost of a slight raw-feature reconstruction loss. However, its generated graph fidelity and validity decline. A projection that makes real node vectors easier to decode need not make the correct node vector set easier to generate from a graph condition. The hard sum constraint on every latent coordinate may also make the node field less flexible than a two-block representation; this is a hypothesis, not a demonstrated mechanism. Do not switch the default based on this experiment.

Use `MolecularStudy(root_only=True, root_graph_weight=.5)` for joint SVD, with optional `root_projection_steps=500` for actual typed-decoder supervision. Reproduce with the same comparison entry point and `--arms root_joint_64 root_task_64`. [Per-query results](joint_queries.csv).

**Follow-up decision (24 Dec 2026):** shared raw kernel with two projections is now the default for new molecular training; the single-projection methods remain selectable research alternatives.
