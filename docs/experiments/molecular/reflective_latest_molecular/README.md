# Reflection on the larger fitted molecular checkpoint

A separate transfer test starts from the later molecular-memory run
`20261225T114040-e4ef30` (SHA-256
`a8033eedf396ca3085c72f2a3655615e02151af01bc423a159afcc4039db7922`),
trained on 44,653 ZINC molecules with 10–22 heavy atoms. Nothing is refitted
except the joint proposer; the graph head, raw NSPPK encoder, exact sum,
inventory estimator and Boolean feasibility filter are unchanged.

Use 2,048 real replay graphs, 256 training-only teacher requests,
32 validation requests, 60 scaffold-held-out test requests, and 120
matched optimizer updates of 64 graphs. The base reflection arm uses
three generator draws, 12 additional graph scores, 75% real replay and
learning rate 1e-4. The teacher accepted 132/256 decoded starts,
with 1,968 actual graph evaluations and 24,963 raw attempts. Development
variants use the same cached teacher set and compare lighter replay,
high-gain targets, paired preference, frozen-head latent alignment,
last-step training and an initial-graph control. Select the reflective arm
by validation four-draw all-request cosine; all original test graphs and
seeds remain untouched until selection. The selected reflective arm was
the original configuration. The overall validation winner was the
initial-graph control, not the refined teacher.

## Held-out outcome

Sixty distinct requests × two fixed seeds (7419 and 7420), four matched
draws per request. Failed/filtered requests contribute zero to all-request
cosine. The same portfolio also supplies the ungated diagnostic, with no
additional decoding; chemically valid but Boolean-filter-rejected candidates
are not considered returned molecules.

| Arm | Initial hard-valid | Initial accepted by gate | Initial all-request cosine | Final accepted | Final all-request cosine | Ungated final cosine |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 120/120 | 28/120 | .8681 | 56/120 | .4101 | .8797 |
| Real-only | 118/120 | 17/120 | .8536 | 44/120 | .3263 | .8796 |
| Reflective | 118/120 | 23/120 | .8514 | 52/120 | .3789 | .8748 |

At the final gated stage, reflective minus real-only all-request cosine was
+.0526 (95% paired-query bootstrap interval −.0460 to +.1489); versus the
unchanged model, −.0312 (−.1407 to +.0842). The ungated final difference
against unchanged was −.0050 (−.0074 to −.0024); against continued real-only,
−.0048 (−.0086 to −.0015). Ungated relative L2 likewise worsened by
+.0084 and +.0118 respectively. No exact match to the held-out reference
molecule occurred in these returned portfolios.

**Conclusion:** reflective training recovers some coverage lost to ordinary
continuation on this model, but does not outperform the frozen model.
In particular, the ungated quality diagnostic rules out interpreting the
small gated-coverage gain over continuation as a general descriptor
improvement. Keep the pretrained baseline as the default.

All validation and test rows, source provenance, configuration, student
selection and teacher diagnostics are retained in [report.json.gz](report.json.gz).
[Notebook 07](../../../../notebooks/archive/07_experimental_learning.ipynb) shows the
measured tables and paired comparisons.

## Reproduce

Use the shared API from `nodefield.experiments.shared.reflective_learning`.
The original corpus is recovered from the saved manifest; no dataset or
trained weights are committed here.

```python
from nodefield.experiments.shared.reflective_learning import (
    ReflectionStudySettings, run_study, tune_cached_teacher, finish_study,
)

settings = ReflectionStudySettings(
    seed=251227, replay_count=2048, teacher_count=256,
    validation_count=32, test_count=60,
    teacher_draws=3, search_budget=12, steps=120, batch_size=64,
    replay_fraction=.75, learning_rate=1e-4,
    validation_draws=4, evaluation_draws=4,
    validation_seed=7418, test_seeds=(7419, 7420),
    rounds=1, device="cpu", generation_device="cpu",
)
run_study(checkpoint, report_path, save_dir=save_dir,
          settings=settings, development_only=True)
tune_cached_teacher(checkpoint, report_path, save_dir=save_dir,
                    include_unfiltered=True, include_alignment=True)
finish_study(checkpoint, report_path, save_dir=save_dir,
             test_seeds=(7419, 7420), evaluation_workers=4)
```
