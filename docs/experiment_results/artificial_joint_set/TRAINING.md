# Parallel joint set training for the original artificial parameter families

## Conditional problem

The input is exactly the four given structural parameters: `(cycle_length, path_length, num_rays, ray_length)`. They are **not an NSPPK graph conditioning vector**. N/E and (for the motif-aware branch only) motif counts can legitimately be derived from these explicit parameters under the original fixed grammar. No hidden reference graph, true node inventory, true adjacency, graph NSPPK vector or graph-level additive sum constraint is provided at inference. Node rows are the original train-fitted NodeNSPPK (`radius=1`, `distance=2`, `connector=0`, `nbits=10`) reduced to 32 SVD coordinates and scaled as in the notebook. The three runs share the historical 48-seen/16-unseen parameter-class split; no unseen classes enter the representation or model fit. See [DATA](DATA.md) for data construction and exact class support.

## Learned architecture and controls

1. Parallel width-96, three-layer, four-head conditional set transformer generates all node coordinates simultaneously, with active size mask and learned slot embeddings. Match predicted and true training rows with Hungarian cost. The tag-aware branch repeats three motif tags from q-derived component counts and uses a soft `.08` motif mismatch penalty in matching. This is an explicit prior, not the actual random nine-label inventory. The generic whole-set branch neutralizes all motif tags and component-count features, removes the motif matching penalty, and retains only q and q-derived N/E as structural input. Neither branch projects a graph descriptor sum.
2. A generic typed graph head learns all nine node labels, node degree, pair existence and three generic edge categories from clean training node coordinates. Its width is 64, two transformer layers, four heads. Despite reuse of the symmetric typed-head implementation, there is no chemical valence or atom-specific constraint in this loss. Frozen head supplies a differentiable realization loss through predicted node rows (aligned true labels/adjacency only during training).
3. Each joint model learns a 1,000-step common matching-only base, then equal 800-step matching-only vs realization-aware continuations from the exact shared checkpoint, same sampling seeds/batch size 64. Realization-aware weight .035. Train/dev use only seen parameter classes. Separate historical 576 graph (12/class) and expanded 3,072 graph (64/class) train representations were fitted separately, so raw MinMax embedding RMSE across these two dataset sizes is not a calibrated apples-to-apples shape-error metric; graph class/error is.
4. Optional proposal-aware adapted head: freeze expanded motif realization generator and train the generic head another 600 steps on actual generated training node sets, with clean and interpolated rows mixed in. No grammar checker/error, parameter-specific projection or hidden target topology in decoder inference. This is an independent ablation, not a change to the primary frozen-head control.

## Training-development and held-out descriptor/decoder loss

Node and graph losses evaluate Hungarian-aligned rows against actual examples for diagnosis; these are not class-membership guarantees. The held-out rows comprise 16 entirely unseen parameter classes ×8 graphs.

| Model | Training graphs | Motif tags | Continuation | Seen node RMSE | Held-out node RMSE | Seen graph loss | Held-out graph loss |
|---|---:|---|---|---:|---:|---:|---:|
| Expanded motif | 3072 | yes | matching | .0940 | .0930 | 3.320 | 3.468 |
| Expanded motif | 3072 | yes | realization | .1137 | .1123 | 1.769 | 1.837 |
| Expanded whole | 3072 | no | matching | .0953 | .0941 | 4.558 | 4.821 |
| Expanded whole | 3072 | no | realization | .1646 | .1634 | 3.910 | 3.922 |
| Historical motif | 576 | yes | matching | .1002 | .0988 | 3.653 | 3.795 |
| Historical motif | 576 | yes | realization | .1221 | .1205 | 1.755 | 1.772 |

Realization loss produces much lower frozen-head proxy loss, especially with known motif tag prior, but worsens alignment of actual node coordinates. Clean-node generic head dev loss is .211 expanded / .157 historical. The proposal-aware head adapted to the expanded motif realizer reduces held-out generated proxy graph loss 1.837→1.652, clean dev .211→.184. All primary runs trained on Mac CPU (800 clean decoder steps ~12 s expanded; 1,000 + 800 + 800 generator steps ~48 s; adaptation 600 steps ~14 s, runtime varies with concurrent jobs).

**Important:** the primary 32 held-out conditional draws initial actual decode already shows that better proxy loss does NOT ensure better grammar structure. Matching-only was exact 5/32 (15.6%), realization-aware 3/32 (9.4%) in the generic native typed-head test; node-only re-embedding search reduced descriptor error but worsened structural membership. The separate reconstruction results contain full parameter correlations and actual graph renderings, including generic native vs legacy endpoint-type conventions. These observed structural outcomes, rather than this table of training losses, decide which learned graph approach is successful. Do not claim a successful realization improvement solely on the basis of the differentiable objective.

## Reproducibility

- [`training/`](training/) contains saved numerical JSON summaries; large checkpoints and arrays are `.artifacts/artificial_joint_set/wide/`.
- `src/conditional_node_field_graph_generator/experiments/artificial_joint_set_generator.py` exposes `load_models(...)` and `predict_conditions(net,head,raw_q,device,draw_seed)` for condition-only generation. `head_variant='generic_head_adapted'` explicitly selects the optional learned adaptation.
- `src/conditional_node_field_graph_generator/experiments/train_artificial_joint_decoder.py` runs the proposal-adapted head.
- `tests/test_artificial_joint_set_generator.py` tests q-only output and exact legitimate N/E, no hidden sum, whole mode invariance to motif tags, typed alignment, and gradients of generic head to generated node features. Combined generator/head tests: 19 passed.

```sh
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_generator --device cpu --threads 3 --head-steps 800 --base-steps 1000 --extra-steps 800 --width 96 --realization-weight .035
mkdir -p .artifacts/artificial_joint_set/wide/models_whole
cp .artifacts/artificial_joint_set/wide/models/generic_head.pt .artifacts/artificial_joint_set/wide/models_whole/generic_head.pt
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_generator --device cpu --threads 3 --head-steps 800 --base-steps 1000 --extra-steps 800 --width 96 --realization-weight .035 --whole-set --resume-head --output .artifacts/artificial_joint_set/wide/models_whole
python -m conditional_node_field_graph_generator.experiments.artificial_joint_set_generator --device cpu --threads 3 --head-steps 800 --base-steps 1000 --extra-steps 800 --width 96 --realization-weight .035 --data .artifacts/artificial_joint_set/wide/original_12_per_class --output .artifacts/artificial_joint_set/wide/original_12_per_class/models
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_decoder --steps 600 --threads 2
```

## Follow-up: balance node fidelity and learning from actual generated proposals

The .035 graph-loss weight is large relative to a MinMax node MSE of ~.009–.013. To avoid moving generated node vectors away from the train-fitted representation manifold merely to satisfy a frozen proxy, test two 800-step continuations from the same shared base with lower weights. Separately adapt the head to the matching-only generator, then jointly fine-tune that generator and adapted head for 1,200 steps (graph-loss weight .01, trainable both components). The joint objective gives equal weight to positive and negative pair-existence BCE; this is an explicit change to the objective/calibration, not assumed equivalent to the previous loss. Other head losses and Hungarian aligned MSE remain; no grammar checker or parameter projection involved.

| Variant (expanded motif only) | Held-out node RMSE | Held-out standard graph proxy loss |
|---|---:|---:|
| Matching-only, original head | .09300 | 3.468 |
| Matching-only, adapted head | .09300 | 1.408 |
| Frozen realization .005 | .09951 | 1.748 |
| Frozen realization .015 | .10679 | 1.842 |
| Frozen realization .035 | .11226 | 1.837 |
| Joint fine-tune + balanced existence | .09236 | 1.395 |

Both new frozen arms use the same base and equal continuation steps (a small different seed/scheduler setup in this pilot); .005 improves both metrics relative to .035. Adapting the head to actual matching-only generated proposals recovers a significantly lower graph proxy without sacrificing node-vector fidelity. The joint-balanced arm preserves this tradeoff. Its MPS 1,200-step fine-tune took 39.7 s; each frozen lower-weight arm took ~30.5 s CPU while running in parallel. All actual structural evaluations are kept separate, and outcome-based conclusions require the measured graph class/parameter correlations, not these losses. Matching-adapted native initial decode achieved 7/32 exact (vs 5/32 frozen matching); pure node reembedding still reduced exact count to 0/32, while adding the learned head prior during budget-96 search preserved 6/32. Thus node fidelity and learned graph likelihood are complementary, but neither alone guarantees structural class.

```sh
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_variants --name joint_realizable_w005 --weight .005 --steps 800 --threads 2
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_variants --name joint_realizable_w015 --weight .015 --steps 800 --threads 2
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_decoder --variant joint_matched --head-output generic_head_matched_adapted --summary-name matched_adapted_head_summary --steps 600 --threads 2
python -m conditional_node_field_graph_generator.experiments.train_artificial_joint_variants --mode joint --name joint_joint_balanced --weight .01 --steps 1200 --device mps --threads 2
```

### Actual follow-up outcomes (32 held-out draws each)

| Variant | Native initial exact /32 | Native mean grammar error | Learned-prior .005 search exact /32 | Prior-search mean grammar error | Pure node search exact /32 |
|---|---:|---:|---:|---:|---:|
| Matching + adapted head | 7 | 24.09 | 6 | 23.66 | 0 |
| Frozen realization .005 | 5 | 34.41 | 5 | 33.91 | 0 |
| Frozen realization .015 | 2 | 35.88 | 3 | 35.34 | 0 |
| Joint balanced head + generator | 5 | 24.75 | 5 | 23.31 | 0 |

All generated outputs in these arms are connected with exact N/E; all search variants have budget96. These are separate learned-probability initializers and learned-prior searches, **not grammar-checker optimization**. Matching+adapted has the strongest exact count in these follow-ups; joint-balanced slightly lowers mean grammar error under learned-prior search, but no clear structural fidelity win. Pure node search consistently improves the node objective while losing exact class, evidence that current node-vector reconstruction target alone is insufficient.

In the balanced initial arm, cycle/path length Pearson is 1.0 among measurable graphs (coverage 59.4%/75.0% respectively). Number-of-rays Pearson .813 (coverage 56.3%, all-draw exact 31.3%, measurable MAE .556) and arm-length Pearson .859 (coverage 56.3%, exact 31.3%, MAE .296). Matching+adapted initial cycle/path also has Pearson 1.0 among measurable (coverage 46.9%/81.3%); rays .514 (coverage 62.5%, exact 40.6%, MAE .8), arm length .716 (coverage 62.5%, exact 40.6%, MAE .417). Balanced joint training improves conditional branch correlation/range but not complete exact-class rate. Report coverage and exact rate alongside correlations, never treat the excluded unmeasurable structures as successful.

The balanced actual outputs are under `.artifacts/artificial_joint_set/wide/reconstruction_balanced/`; retained variants and their reconstruction summaries are included in the separate reconstruction study. The augmented focused generator/head/balanced-objective regression has 20 tests passing.
