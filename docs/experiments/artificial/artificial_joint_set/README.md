# Artificial structural conditioning: transfer of the joint-set generator

The four-dimensional condition is **not NSPPK**: `(cycle_length, path_length, num_rays, ray_length)`. Node coordinates use the original 32-dimensional local NodeNSPPK representation only. Exact total N/E are legitimately determined by these supplied parameters; in the motif-tagged control three motif populations are also known from q. We never supply actual reference node labels, edge types, adjacency, or a graph NSPPK vector. The generic whole-set control omits motif tags and component-count features entirely. No additive descriptor sum constraint is imposed.

See [Notebook 17](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/17_artificial_joint_set_conditioning.ipynb) for rendered actual graphs and parameter control plots; [DATA](DATA.md), [TRAINING](TRAINING.md), [reconstruction](reconstruction.md), and [CRITIC](CRITIC.md) for detailed reproducible methods.

## Matched generalization problem

The historical wide design has 48 training and 16 entirely unseen parameter classes, matched in N/E to the training set. The original-size comparison uses 576 graphs (12/class); expanded learning uses 3,072 (64/class). Labels and edge types are independently realized as in the old graph family. The representation and all fitted models use only training classes. Held-out accuracy is measured on 16 classes × 2 generated draws (32 requests per arm) and dedicated independent class checker/parameter measurements. All four parameters have at least four requested values. Conditional correlation is measured only on recognizable components; missing ones count as failures in unconditional exact recovery.

## Main observed result

The molecular architecture transfers mechanically, **but its high molecular descriptor fidelity does not translate to high exact-class artificial-graph fidelity** when the condition ceases to be the raw graph descriptor. Native matching with a proposal-adapted typed decoder and matching+learned-prior search reach 7/32 exact unseen composites. The strongest subsequent learned arm combines the on-policy condition critic, typed-head prior and screened generic move proposals: **11/32 exact (34.4%)**, mean error **15.094**, compared with historical native motif decoder 2/32 and 15.188. This does not establish fully generic no-motif generation (0/32), and the historical grammar-directed repair still has a lower mean error (12.125). Also the primary new model uses more training examples. The matched-size 576 new generator gives 2/32 for matching and 5/32 for realization-aware native, with higher mean error in the latter. Do not confuse 100% valid connected exact-size graphs with 100% correct structural grammar.

| Method | Exact class / 32 | Mean dedicated checker error ↓ | Notes |
|---|---:|---:|---|
| Historical whole native (576) | 0 | 36.22 | no known-motif slots |
| Historical motif native (576) | 2 | 15.19 | original learned decoder |
| New joint whole matching (3,072) | 0 | 39.78 | generic q, no motif tags |
| New joint whole realization (3,072) | 0 | 63.19 | lower decoder proxy not shape fidelity |
| New motif matching (576) | 2 | 20.56 | matched training-size control |
| New motif realization (576) | 5 | 34.00 | matched training-size control |
| New motif matching (3,072) native | 5 | 25.00 | all exact N/E |
| New motif matching + node-only search | 0 | 34.72 | local embedding error lower, semantic error higher |
| New motif realization native | 3 | 34.09 | proxy graph loss ~47% lower |
| New motif matching + learned head prior .005 | **7** | 23.72 | generic learned edge/degree regularization |
| Matching + proposal-adapted typed head native | **7** | 24.09 | learned on generated training proposals |
| Balanced joint generator+head native | 5 | 24.75 | better measurable arm correlations |
| Balanced joint + learned head prior | 5 | 23.31 | lower mean error, fewer exact classes |

All these new native/learned objectives preserve exact N/E and connectedness without a supplied grammar projection. The earlier explicit component-directed grammar repair reaches 9/32 (error12.125), a different nonlearned method. At 96 evaluations using the known checker as additional objective, the new adapted model reaches 8/32 (21.19); at 256 reaches 9/32 (18.50). This is **nonlearned condition-checker feedback**, not a learned generation result, and the bigger budget is not matched to the historical study.

## The missing mechanism for flexible conditioning

In molecular experiments we can independently re-embed a reconstructed graph and compare its raw NSPPK vector to the conditioning vector. With semantic four-parameter conditioning, local node-vector matching alone lacks that graph-level feedback. The generic joint generator learns a reasonable unordered set (held-out node RMSE .093), but the set is not sufficient to uniquely identify the structural class. Node-only discrete re-embedding frequently makes the parameter error worse. The learned head with realization feedback can lower its proxy graph loss while actually harming the exact grammar. Joint balanced training and proposal-adapted heads reduce this discrepancy, but do not solve it.

The learned inverse-condition critic is trained on 18,048 training-only generic graph corruptions and mismatch conditions, predicting `log1p(grammar_error)` from compact typed graph features plus q. At held-out corruptions: Spearman .973, validity AUROC .992; correct q ranks ahead of all 752 other same-N/E mismatches on true excluded-class graphs. It does not run the checker at inference. However, on actual generated graphs its ranking drops to roughly .722. In the node-search objective, it reduces matching mean error from 34.72 to ~28.28 but still yields 0/32 exact and does not exceed the initial 25.0-error proposal. Combining head prior and critic reaches 7/32 (24.25), not a clear improvement over head prior alone. The critic therefore needs to see **actual model-generated and search-neighborhood negatives** during training, not only perturbations of reference graphs. Even the exact checker upper-bound indicates the generic move neighborhood is another bottleneck.

For the observed matching-adapted variants, measurable cycle/path lengths correlate at 1.0, but recognizable component coverage is only 46.9% and 81.3%, respectively. The balanced joint model improves measurable arm-count and arm-length correlations to .813/.859, with arm coverage 56.3%; complete class success remains only 5/32. High conditional correlations are not high unconditional success rates. Use the notebook's independent parameter error/coverage panels.

## Next research step and validation status

The direction is to separate three trainable pieces: (1) an unordered conditional node generator, (2) a graph reconstruction model adapted to actually generated node sets, and (3) a condition/feasibility critic trained on actual generated graphs and difficult alternatives. The critic is domain-specific in supervision, not in the generative architecture; known checker feedback can be used when available but must be explicitly separated from a learned critic. Train and tune on seen parameter combinations; an independent set of new parameter classes is needed to confirm the best exploratory configuration selected on this one 16-class holdout. Repeatedly choosing among variants on the same holdout is not an unbiased final generalization estimate.

Original and new datasets, weights, raw comparisons, parameter coverage/correlation and actual generated graph galleries are in `.artifacts/artificial_joint_set/wide/`. The dedicated measured checker was recomputed on generated graphs in independent verification, and the rendered notebook stores its visualizations. The on-policy critic study below measures the feedback improvement directly.

### On-policy learned condition feedback

A second critic is trained using 192 actual native MILP-generated inputs from the 48 **seen** parameter classes (four draws/class) plus 3,072 generic local perturbations of them, all supervised by the independent checker only during training. The 3,264 on-policy examples receive 8× weight alongside the 18,048 original training-only examples. It is frozen before evaluation of any excluded-class outputs. On independently generated seen-class seeds and neighbors, Spearman improves .890→.989, log-error MAE .289→.117. On the 89 unique excluded-class generated graphs archived after training, Spearman .852→.965 and MAE .457→.307. This closes much of the distribution gap without using excluded classes in training.

In the actual matched 96-evaluation reconstruction experiment, combining learned typed-head prior .005 with on-policy critic .03 yields 8/32 exact classes and mean dedicated error 21.56, compared with 7/32 and 24.09 before search on the same matching-adapted generator. The critic by itself, despite better regression, yields 0/32 exact (mean error 27.06 at weight .1) versus node-only 36.0. Using the critic to screen a 4× larger generic candidate move pool lowers mean error to 17.375 but produces only 2/32 exact classes, with approximately 1,290 cheap critic scores/request and still 96 actual node re-embeddings. Its median .729 s includes this extra work. Lower approximate condition error is not synonymous with exact grammar recovery. Critic-only screening cannot guarantee exact membership.

### Best combined learned search (exploratory)

Rank a 4× larger pool of generic graph rewires by a combination of learned typed-head likelihood (weight .005) and the on-policy critic (weight .03), maintaining 25% uniform exploration. The selected moves consume **96 actual expensive node re-embedding evaluations** as before; the cheap critic calls are additional compute. Starting from the matching-adapted learned graphs, this yields **11/32 exact unseen composites, mean error 15.094**, with all 32 connected and exact N/E. Median refinement wall time .646s. It exceeds the exact-class count of the historical native and grammar-directed arms and of the known-checker generic searches, while the historical grammar-directed method still has lower mean error (12.125). It is a valid learned inference result: neither grammar checker nor target graph is invoked to generate/rank candidates.

| Structural parameter | Measurable coverage | Pearson r among measurable | Exact/all 32 |
|---|---:|---:|---:|
| Cycle length | 26/32 (81.3%) | 1.000 | 26/32 |
| Path length | 29/32 (90.6%) | 1.000 | 29/32 |
| Number of arms | 23/32 (71.9%) | .576 | 17/32 |
| Arm length | 23/32 (71.9%) | .715 | 13/32 |

The joint success rate is still much lower than the individual component rates; branching remains especially difficult. This is a much more useful general architecture than an objective that directly hard-codes the grammar: combine the learned node field, a proposal-aware reconstruction head and a condition critic trained on the generator's own errors, then screen feasible candidates before multiplying expensive re-embedding work. It is not an unbiased final performance estimate because this best arm was discovered among several experiments on the same 16 held-out parameter classes. Independent class combinations and a fixed selection policy are the next required confirmation.

For the best-screened arm, the reported cheap workload is mean 1,283.5 critic-scored candidates/request (1,873.8 generated) in addition to the fixed 96 actual node encodes. Final learned postselection of initial vs this screened-combined result chooses the initial graph for 3/32 requests, but leaves the same 11/32 exact and 15.094 mean error. Postselection is therefore not an additional gain. The two-search 192-encode portfolio achieves 3/32 exact and error 17.06; do not assume that simply evaluating more alternatives or minimizing the learned mean-error critic improves exact-class recovery.

### Final verification

Independently re-scored 4,032 generated graph records across 16 experimental result directories. All are connected, exact requested N/E; the dedicated grammar checks recomputed identically and the actual embedding budgets are respected. The full focused artificial/molecular/re-encoding regression suite: **191 passed, 2 skipped** (missing bundled PubChem fixtures). [Compact machine-readable summary](summary.json). Notebook 17 is executed in py312 with outputs and rendered graph visualizations saved.
