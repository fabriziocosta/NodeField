# Context reconstruction modes

Choose one parameter, **context_reconstruction**:

| Mode | Reconstruction from the active node set | Latent correction |
|---|---|---|
| sum | Known additive identity on designated trailing node coordinates | Exact analytic projection |
| linear | Learned affine map of node-coordinate sums and graph population; pooled linear estimator trained on per-node contexts also supported | Learned minimum-change correction |
| nonlinear | Permutation-invariant learned map: attention + pooled statistics, DeepSets or nonlinear pooled random features | Learned minimum-change or bounded differentiable correction |

The linear map learns arbitrary mixing/scaling of node features and population-dependent offsets, rather than restricting reconstruction to an identity sum. The nonlinear map can express node interactions. The underlying conditional generator, graph head and graph-feasibility adapter are unchanged. The exact sum mode needs a compatible additive goal; for arbitrary q (e.g. the artificial four parameters), use a learned mode.

## Single settings object

    from conditional_node_field_graph_generator import (
        ContextReconstruction, ContextReconstructionSettings, predict_joint_packets
    )

    settings = ContextReconstructionSettings(
        context_reconstruction="nonlinear",
        estimator_path="path/to/fitted_reverse_estimator.pt",
        steps=6,
        max_rmse=0.025,
    )
    reverse = ContextReconstruction.from_settings(settings)

    # Training: alongside ordinary node matching and graph losses.
    context_loss = reverse.loss(generated_nodes, node_mask, requested_context)

    # Inference: correct the generated field before decoding.
    packets = predict_joint_packets(
        backbone, typed_head, q, node_counts, edge_counts,
        context_reconstruction=reverse,
        context_target=requested_context,
    )

    # Actual graph re-embedding: pass node arrays in batch.extras["node_embeddings"].
    feedback = reverse.feedback_term(requested_context[0], weight=.03)

For a reverse model trained on context per node (e.g. molecular NSPPK/N), set target_per_node=True so loss, correction and actual-graph feedback use the same normalization. Pass the fixed node_count to its feedback term. For known additive coordinates, choose context_reconstruction="sum" and supply additive_goal; no learned estimator is needed. Low-dimensional learned contexts use damped least-norm correction, while large contexts avoid the dense Jacobian with bounded first-order correction.

## Artificial data example

    D=.artifacts/artificial_joint_set/factorial_reverse
    python -m conditional_node_field_graph_generator.experiments.train_node_set_condition --data "$D" --context-reconstruction linear --validation-split classdev --test-splits fresh
    python -m conditional_node_field_graph_generator.experiments.train_node_set_condition --data "$D" --context-reconstruction nonlinear --validation-split classdev --test-splits fresh

    python -m conditional_node_field_graph_generator.experiments.train_node_condition_auxiliary --data "$D" --models "$D/models_whole" --output "$D/linear_auxiliary" --context-reconstruction linear
    python -m conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction --data "$D" --context-reconstruction linear --arms project_only node_reverse_03 --out "$D/context_mode_linear"

The linear and nonlinear estimator directories are distinct by default. Mode validation rejects incompatible fitted estimators. The redundant legacy runtime projection boolean and molecular fit toggles are removed. One read-time checkpoint metadata migration preserves existing saved experiments; archived unconstrained diagnostic ablations use a named none mode, not an extra production switch.

## Molecular experiment selection

    python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --context-reconstruction sum
    python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --context-reconstruction linear
    python -m conditional_node_field_graph_generator.experiments.molecular_reverse_condition --context-reconstruction nonlinear --nonlinear-estimator pooled

Use --fit-only to fit just the selected reverse map; exact sum needs no fit. The second nonlinear architecture is --nonlinear-estimator attention. Explicit research ablation arm suites remain available for comparing matched historical interventions including hybrid auxiliary losses. The context mode controls the primary reconstruction map; a separate auxiliary feedback loss is composable and does not require a different graph generator.

## Verification

The linear mode was fitted on 6,144 genuine training artificial node sets. Unregularized fresh parameter MAEs were .219/.209/.441/.360, matching the earlier linear comparison. The default fitted general-purpose linear map now uses ridge penalty 10 to improve stability on generated off-manifold fields (fresh MAEs .238/.205/.496/.364). Real classdev reconstruction smoke generated 48/48 valid connected, exact-size graphs under the linear mode (24 projected, 24 reverse-scored). A short matched auxiliary-training smoke also ran successfully with the regularized linear mode. This verifies the interface, not superiority over the nonlinear baseline. Six real generated molecular fields gave learned linear vs analytic correction RMSE 5.24e-8 and an improving nonlinear reconstruction residual; 252 regression tests passed (two optional-fixture skips).
