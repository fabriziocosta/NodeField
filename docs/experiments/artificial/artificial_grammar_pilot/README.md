# Lower-budget matched proposal pilot: four-parameter grid

One independent paired model comparison, with the same training graphs for both pilot models and the same held-out parameter combinations as the larger grid protocol, but a reduced training set and fitting budget: seed 101, 348 training graphs (12 per training class), 10 field epochs, 400 mixture steps, 250 topology-head steps. Both models were separately fitted and decoded, with 64 requests each (two per class; six requests from held-out classes, whose sizes occur in training). The two models use independent proposal draws.

| Initialization | Whole proposal | Motif-conditioned proposal |
| --- | ---: | ---: |
| Native learned decoder | 0/64 | 16/64 |
| Count projection | 3/64 | 18/64 |
| Component scaffold | 4/64 | 6/64 |
| Native exact on unseen classes | 0/6 | 1/6 |

This is an encouraging improvement in the learned proposal, but not yet reliable parameter-class recovery on the harder grid: only 25% of native graphs are exact, with one of six held-out requests correct. No search or rule-only correction was applied. The smaller training budget differs from the main experiments; don't combine the success rates.

![Matched pilot comparison](comparison.png)

![Fixed sampled graph pairs](examples.png)

The per-seed archives include actual generated node labels, edges, condition and checker errors. The validation record recomputes the grammar error for all 384 outputs. The [notebook](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/07_artificial_grammar_generation.ipynb) includes this separate pilot.

Reproduce either model with:
```sh
python -m nodefield.experiments.artificial.artificial_grammar_experiment --protocol grid --output artifact/artificial_grammar_pilot/whole --seeds 101 --epochs 10 --proposal-steps 400 --head-steps 250 --train-per-class 12 --draws 2 --budget 64 --proposal-kind whole --methods initial projected_initial component_initial
python -m nodefield.experiments.artificial.artificial_grammar_experiment --protocol grid --output artifact/artificial_grammar_pilot/motif --seeds 101 --epochs 10 --proposal-steps 400 --head-steps 250 --train-per-class 12 --draws 2 --budget 64 --proposal-kind motif --methods initial projected_initial component_initial
```
