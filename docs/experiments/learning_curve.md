# Learning curves: data, capacity, and free-running geometry

The distance-anchor study established that real node embeddings encode
strong relational information: the typed head reads 87% of molecular
shortest-path classes correctly, but only 23% from generated embeddings
aligned to a specific reference. A conditioning vector need not identify
one unique graph, so reference alignment is diagnostic, not a feasibility
oracle. The question is whether a larger dataset, model or training
budget helps the conditional field to realize coherent configurations.

## Experimental controls

- All data-size arms use the same labeled distance 1–6 operator features,
  64-dimensional node representation, NSPPK condition, width 128,
  three layers, pair-distance loss weight .7, and the same 64 unseen
  molecular references with three raw draws each.
- The data sweep uses 512, 1,024, 2,048, 4,096 and 8,192 training graphs,
  identical update budgets (600 head, 1,000 point field, 800 flow,
  400 sampled-head adaptation), and the same 32 validation references.
  This is a fixed-compute learning curve, not an equal-epoch experiment.
- Compare width 128 and 256, longer training, and stronger structural
  loss separately on the 2,048-example corpus. Width affects both the
  field and typed head.
- A separate full-data study uses 11,179 graphs, 64 validation instances,
  36 different held-out queries and a common longer training schedule.
- Record independent NSPPK fidelity, raw chemical validity, learned
  Boolean feasibility, unsupported-fragment count, training time
  and actual node-role geometry. Fit only a descriptive log-log slope
  where enough matched data sizes are complete; report query-cluster
  uncertainty and avoid extrapolating beyond the observed range.

## Free-running trajectory supervision

Ordinary flow matching constructs a state along a path between a sampled
prior and a real target. The graph head supervises the predicted terminal
state, but that state is partly derived from the real graph. At inference
there is no such real target in the state trajectory.

The optional `TrainingSettings(rollout_weight=..., rollout_steps=2)`
adds a differentiable, free-running endpoint objective on the same
conditional prior used in inference. A small number of Euler steps
generates a node set, which is then aligned by Hungarian matching to the
real training set. Its node reconstruction, typed graph loss and context
loss are scored; the ordinary flow-matching objective remains in place.
The graph head and conditional anchor stay frozen during field learning.
Zero weight preserves the original computational path. This is
an additional imitation signal on the model's own free-running states,
not an external oracle or a new graph-family constraint.

Compare equal optimizer updates from the same checkpoint, retaining all
real data and measuring elapsed time independently. The additional
rollout can increase computation and may reduce diversity if weighted
too strongly. It is not enabled by default.

See [the executed learning-curve notebook](../../notebooks/experiments/14_learning_curve.ipynb).
