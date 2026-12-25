# Four-level cycle–path–star experiment

A pair-balanced 64-class fractional factorial over cycle length 3–6, path length 1–4, arms 2–5 and arm length 1–4. Each pair of parameter levels occurs four times. Sixteen held-out classes have a same-node/edge-count training class, and all four levels occur in both splits. This is not the complete 256-class Cartesian product.

## Complete runs only

| Proposal | Seed | Training graphs | Requests | Held-out requests | Field epochs | Proposal / head steps | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| motif | 211 | 576 | 128 | 32 | 12 | 600 / 350 | 96 |
| whole | 211 | 576 | 128 | 32 | 12 | 600 / 350 | 96 |

## Complete-graph exact recovery

| Proposal | Method | Exact / all | Held-out exact / all |
|---|---|---:|---:|
| motif | Learned decoder | 7/128 (5.5%) | 2/32 (6.2%) |
| motif | Count projection | 8/128 (6.2%) | 2/32 (6.2%) |
| motif | Component scaffold | 2/128 (1.6%) | 0/32 (0.0%) |
| motif | Scaffold + directed search | 28/128 (21.9%) | 9/32 (28.1%) |
| whole | Learned decoder | 1/128 (0.8%) | 0/32 (0.0%) |
| whole | Count projection | 1/128 (0.8%) | 0/32 (0.0%) |
| whole | Component scaffold | 2/128 (1.6%) | 0/32 (0.0%) |

## Per-parameter control

Pearson/Spearman correlation and MAE apply only where the component is structurally measurable. Exact counts and coverage use all generated graphs, including failed initializations. Arm-length exactness requires every arm to match.

| Proposal | Method | Parameter | Measurable | Pearson | Spearman | MAE | Exact / all |
|---|---|---|---:|---:|---:|---:|---:|
| motif | Learned decoder | cycle_length | 77/128 (60%) | 0.981 | 0.976 | 0.052 | 57.0% |
| motif | Learned decoder | path_length | 107/128 (84%) | 0.989 | 0.991 | 0.028 | 81.2% |
| motif | Learned decoder | num_rays | 87/128 (68%) | 0.700 | 0.764 | 0.736 | 31.2% |
| motif | Learned decoder | ray_length | 87/128 (68%) | 0.605 | 0.703 | 0.860 | 17.2% |
| motif | Count projection | cycle_length | 73/128 (57%) | 1.000 | 1.000 | 0.000 | 57.0% |
| motif | Count projection | path_length | 106/128 (83%) | 1.000 | 1.000 | 0.000 | 82.8% |
| motif | Count projection | num_rays | 86/128 (67%) | 0.694 | 0.760 | 0.733 | 31.2% |
| motif | Count projection | ray_length | 86/128 (67%) | 0.596 | 0.695 | 0.873 | 16.4% |
| motif | Component scaffold | cycle_length | 32/128 (25%) | n/a | n/a | 0.000 | 25.0% |
| motif | Component scaffold | path_length | 116/128 (91%) | 1.000 | 1.000 | 0.000 | 90.6% |
| motif | Component scaffold | num_rays | 56/128 (44%) | 0.486 | 0.490 | 0.929 | 18.8% |
| motif | Component scaffold | ray_length | 56/128 (44%) | 0.372 | 0.490 | 0.661 | 17.2% |
| motif | Scaffold + directed search | cycle_length | 82/128 (64%) | 1.000 | 1.000 | 0.000 | 64.1% |
| motif | Scaffold + directed search | path_length | 119/128 (93%) | 1.000 | 1.000 | 0.000 | 93.0% |
| motif | Scaffold + directed search | num_rays | 84/128 (66%) | 0.730 | 0.784 | 0.536 | 46.1% |
| motif | Scaffold + directed search | ray_length | 84/128 (66%) | 0.686 | 0.843 | 0.815 | 30.5% |
| whole | Learned decoder | cycle_length | 53/128 (41%) | 0.391 | 0.340 | 0.925 | 16.4% |
| whole | Learned decoder | path_length | 76/128 (59%) | 0.506 | 0.505 | 0.842 | 21.9% |
| whole | Learned decoder | num_rays | 84/128 (66%) | 0.390 | 0.433 | 1.488 | 16.4% |
| whole | Learned decoder | ray_length | 83/128 (65%) | 0.521 | 0.633 | 1.629 | 14.1% |
| whole | Count projection | cycle_length | 22/128 (17%) | 1.000 | 1.000 | 0.000 | 17.2% |
| whole | Count projection | path_length | 74/128 (58%) | 1.000 | 1.000 | 0.000 | 57.8% |
| whole | Count projection | num_rays | 36/128 (28%) | 0.490 | 0.642 | 1.500 | 10.9% |
| whole | Count projection | ray_length | 36/128 (28%) | 0.493 | 0.541 | 1.364 | 7.0% |
| whole | Component scaffold | cycle_length | 34/128 (27%) | 1.000 | 1.000 | 0.000 | 26.6% |
| whole | Component scaffold | path_length | 123/128 (96%) | 1.000 | 1.000 | 0.000 | 96.1% |
| whole | Component scaffold | num_rays | 63/128 (49%) | 0.291 | 0.320 | 1.444 | 14.8% |
| whole | Component scaffold | ray_length | 63/128 (49%) | 0.093 | 0.212 | 1.051 | 9.4% |

The [executed notebook section 12](https://github.com/fabriziocosta/NodeField/blob/f1fb5d6a32019cea9908078308c0c64e0637275c/notebooks/experiments/artificial/07_artificial_grammar_generation.ipynb) contains the plots and actual held-out graph renders.
The PNG is generated locally; compressed numerical tables and raw graph archives are committed.

- [Parameter summary including held-out splits](parameter_summary.csv.gz)
- [By requested value](by_requested_value.csv.gz)
- [Per-graph measurements and individual arm lengths](per_graph_parameters.csv.gz)
- [Independent validation](validation.json)

## Reproduce

`python -m nodefield.experiments.artificial.artificial_grammar_experiment --protocol wide --output .artifacts/artificial_grammar_wide/motif --seeds 211 --epochs 12 --proposal-steps 600 --head-steps 350 --train-per-class 12 --draws 2 --budget 96 --proposal-kind motif --methods initial projected_initial component_initial component_directed`

`python -m nodefield.experiments.artificial.artificial_grammar_experiment --protocol wide --output .artifacts/artificial_grammar_wide/whole --seeds 211 --epochs 12 --proposal-steps 600 --head-steps 350 --train-per-class 12 --draws 2 --budget 96 --proposal-kind whole --methods initial projected_initial component_initial`

After the runs complete, execute `python src/nodefield/experiments/artificial/archive_artificial_wide.py` and rerun section 12.
