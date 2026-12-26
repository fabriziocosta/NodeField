# Retired generation code

The maintained graph-generation pipeline is the joint conditional node field,
typed decoder, modular feedback, optional reflection and oracle optimization.
Sequential initialization, stationary score fields, alternative historical
generators, their decoder wrappers and old training drivers are no longer
installed runtime options.

The last revision containing the full sequential and stationary experiments
is [`f1fb5d6`](https://github.com/fabriziocosta/NodeField/tree/f1fb5d6a32019cea9908078308c0c64e0637275c). Check out that tag-equivalent commit in a separate
worktree to reproduce the old experimental notebooks and load their
trusted checkpoints. Do not install the old source over the current
environment. For the previously retired recurrent-energy and autonomous
campaign experiments, see [revision ca8f246](https://github.com/fabriziocosta/NodeField/tree/ca8f246).

The archived measurements are retained in this documentation, including
[Notebook 10](../../notebooks/archive/10_component_ablation.ipynb) and
[Notebook 11](../../notebooks/archive/11_end_to_end_proposal.ipynb), which display
the recorded results without importing or training the retired models.
Current joint-field models continue to load; old model files are preserved
locally, but retired generator checkpoints require their archived code.

## Verification of the simplified pipeline

The retained joint-field implementation was tested through the existing
public `fit`/generating workflows and the re-executed shared-pipeline
notebook. On the Mac, a before/after comparison using the original
fitted current checkpoints, the same conditions and seed returned
identical node embeddings, edge probabilities and actual decoded graphs
for two artificial and eight molecular requests. The Boolean molecular
feasibility decisions and per-graph violation counts were also identical
on eight real reference molecules and eight generated candidates.

The molecular feasibility wrapper now lives in its domain package. A
narrow class relocation during trusted checkpoint loading preserves the
current fitted Boolean estimators without importing the retired demo
runtime. No saved model files or user's latest-run pointers were rewritten.
