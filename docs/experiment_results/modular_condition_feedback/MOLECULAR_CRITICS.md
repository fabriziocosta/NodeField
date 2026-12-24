# Learned molecular condition feedback: structural and Morgan targets

The molecule generator receives a raw NSPPK query vector q. Direct search can independently re-embed any candidate graph and minimize exact descriptor discrepancy. A learned conditional critic should provide a complementary estimate rather than regress a duplicate of that distance. This experiment uses the same generic supervised `LearnedConditionCritic` adapter/backend interface with multiple label targets. The reference molecule is accessible only for supervised training labels and independent evaluation; it is not present at inference, in the critic's inputs or search state.

## Training sources and labels

Use 4,000 training and 800 separate dev source identities sampled from the **appended** part (indices ≥16,084) of the canonical 100,000 packed training manifest. This excludes inherited prefix conflicts with the old held-out scaffold pool. The 4,800 source molecules were independently checked against the scaffold groups of the 96+42+100 current held-out query sets (zero conflicts across 138 distinct query scaffold groups). Nearest same-N/E molecular mismatches are sampled within each source split; generic local edge relocations and bond changes must pass RDKit validity and preserve N/E. Result: 15,974 training and 3,178 dev examples; each contains a true pair, a hard matched-size mismatch when available, and up to two local valid perturbations.

**Structural critic target:** the mean total-variation discrepancy between reference and candidate generic molecular profiles: atom and bond inventory, degree and valence, typed edge and typed-degree distributions, all-pairs shortest-path distance histogram, short-closed-walk/rank/branching statistics. No raw NSPPK scalar L2 or cosine is a feature or supervised label. The paired condition adapter uses the condition and candidate 64D fixed training-fitted projection of log per-node NSPPK counts, their signed and absolute coordinate residuals, 32 grouped residual profiles, requested N/E, and the candidate's generic structural statistics (521 dimensions). This lets the critic learn which patterns predict a particular structure discrepancy, not simply compare descriptor magnitudes.

**Morgan critic alternate target:** 1 minus Morgan radius-2, 2,048-bit fingerprint Tanimoto similarity to the hidden training reference molecule. Identical input features, source examples and regressor backend; only supervised targets change. This is a semantic alternate indicator, not a learned duplicate of raw NSPPK distance. Both models are frozen after fit; dev calibration multiplies the learned error by the ratio of mean exact squared relative raw NSPPK discrepancy to mean predicted learned error. This allows the direct/hybrid objective to compare terms on their observed training-dev scale without any held-out adjustment.

| Critic target | Dev rank correlation to target | Direct raw rank correlation to target | Comparable exact-distance pair count | Critic ordering accuracy | Direct ordering accuracy | Train-dev scale |
|---|---:|---:|---:|---:|---:|---:|
| Structural profile | .938 | .894 | 226 | 88.1% | 65.9% | 2.894683 |
| Morgan mismatch | .921 | .886 | 378 | 78.6% | 74.6% | .269090 |

Comparable exact-score pairs: different candidates for same q, raw squared relative L2 difference ≤.03 and supervised target difference >.015. This is a paired diagnostic controlled for similar direct score. Fit+dev took 20.7 seconds for structural and 6.34 seconds for alternate Morgan labels+fit. Pre-encoded raw graphs can be passed in `actual_q`, avoiding double encoding; batch32 critic evaluation ~3.77 ms on a CPU thread, with exact equality between supplied and independently computed descriptor path. Three focused tests verify generic backend signature, permutation invariance of the structural label, and pre-encoded inference (encoder never called).

## Frozen independent generated-graph diagnostics

The two critics were evaluated only after fitting on actual previously generated held-out structures, including 3 generic valid local edits per graph. Distinguish the expanded exact-extra archive `throughput_100` from the actual packed 100k-model archive `throughput_100k_model`.

| Held-out archive | Actual generated graphs | Target | Direct rank | Structural critic rank | Morgan critic rank |
|---|---:|---|---:|---:|---:|
| Expanded exact-extra | 100 | Structural mismatch | .054 | .797 | .688 |
| Expanded exact-extra | 100 | Morgan mismatch | .185 | .699 | .704 |
| 100k-model | 100 | Structural mismatch | .018 | .791 | .623 |
| 100k-model | 100 | Morgan mismatch | .058 | .659 | .688 |

On actual 100k-model graphs plus 300 valid local edits, 112 within-query comparable direct-score pairs show structural critic accuracy 72.3% vs direct 61.6%. On 159 comparable Morgan pairs the Morgan critic is 54.7% vs direct 46.5%; effect smaller than global ranking. A strong predictor does not imply it provides a better local search objective: the matched reconstruction comparison is decisive.

## Exploratory Morgan exact matched-search arm

On all 100 saved 100k-model starting graphs, same learned embeddings, exact N/E and inventory, same candidate moves/seed/64 budget, compare direct, learned Morgan-only feedback and calibrated 50/50 direct+Morgan hybrid. All 100 outputs per arm are valid and training-novel, identical direct replay starting/final adjacency to stored direct baseline; four legacy exact trace/loss/adjacency checks pass. No held-out tuning.

| Method | Valid | Raw relative L2 ↓ | Morgan similarity ↑ | Structural mismatch ↓ | Feasibility violations ↓ |
|---|---:|---:|---:|---:|---:|
| Direct | 100/100 | .4652 | .1631 | .1158 | 29.43 |
| Morgan critic | 100/100 | .4778 | .1584 | .1167 | 26.81 |
| 50/50 hybrid | 100/100 | .4719 | .1609 | .1170 | 28.67 |

Compared to direct, the 50/50 hybrid raw L2 increase is +.00673 [+.00338,+.01054] paired bootstrap interval; Morgan similarity change −.00214 [−.00796,+.00298], no demonstrated Morgan improvement. Pure Morgan critic reduces feasibility violations −2.62 [−5.03,−.68], but raw L2 worsens +.01257. Therefore this alternate learned semantic target does not beat direct feedback under the fixed search budget. It is still useful as a calibrated independent signal and clarifies that global discrimination is not the same as local optimization.

Reproduction and artifacts:

```sh
python -m conditional_node_field_graph_generator.experiments.molecular_condition_critic --workers 6
python -m conditional_node_field_graph_generator.experiments.molecular_morgan_critic --workers 4
python -m conditional_node_field_graph_generator.experiments.evaluate_molecular_condition_critic --source .artifacts/molecular_size_scaling/throughput_100k_model/generation.json.gz --prefix heldout-100k
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_condition_feedback --workers 4 --primary-only --legacy-checks 4 --critic .artifacts/molecular_size_scaling/molecular_critic/critic_morgan.pkl --output .artifacts/molecular_hybrid_feedback_morgan
```

Models, source indices, calibration summaries and frozen diagnostics: `.artifacts/molecular_size_scaling/molecular_critic/`. Alternate matched benchmark: `.artifacts/molecular_hybrid_feedback_morgan/`.

## Exploratory on-policy structural adaptation (100k model, seen queries only)

A critic trained from authentic graphs and generic rewires may not reflect the actual learned generator's failure distribution. Use fixed 100k-model proposals on 192 source training identities sampled from the already validated baseline critic training split. Generate only from q using the existing packed-100k latent model, inventory predictor and generic adaptive typed decoder; all 192 initial proposals produce valid chemically constrained graphs. Obtain up to seven locally edited, chemically valid candidates per start, without consulting the hidden reference. Only after candidate construction, compute the reference-dependent structural mismatch target to supervise the critic. Add 1,535 such generated/neighbor rows with fixed weight 8× to the 15,974 original rows. Do not touch the original critic or fit any held-out query.

Independent dev uses 64 sampled source identities separate from fit and with scaffold groups explicitly disjoint from **all** baseline critic training groups. All 64 produce valid actual graph proposals; 512 candidate rows including local edits. These source rows are already included in the independent 4,800 source scaffold audit against held-out query sets. The new critic uses the same feature adapter and regressor, with train-dev-only calibration fixed at 2.42280. Fit and dev acquisition took 53.8 s.

| Independent generated-dev diagnostic | Raw squared NSPPK | Original structural critic | On-policy structural critic |
|---|---:|---:|---:|
| Rank correlation to actual target structural profile mismatch | .186 | .589 | .845 |
| MAE structural mismatch | — | .0301 | .0186 |
| Comparable exact-score pair ranking accuracy (380 pairs) | 58.4% | 67.9% | 69.7% |

The learned score's correlation with direct raw distance on actual generated-dev examples drops from .546 to .182, emphasizing that the adapted critic supplies independent conditional information. The actual matched reconstruction comparison is exploratory (alternate on-policy target distribution) and uses the frozen 50/50 blend, same 100 saved starts, 64 evaluation budget and no heldout tuning.

### On-policy matched-search outcome

| Method | Valid | Raw relative L2 ↓ | Morgan similarity ↑ | Structural mismatch ↓ | Feasibility violations ↓ |
|---|---:|---:|---:|---:|---:|
| Direct | 100/100 | .4652 | .1631 | .1158 | 29.43 |
| On-policy structural critic | 100/100 | .4746 | .1559 | .1128 | 29.46 |
| 50/50 on-policy hybrid | 100/100 | .4706 | .1569 | .1140 | 28.83 |

Paired bootstrap differences against direct: pure critic structural mismatch **−.00291 [−.00557,−.00047]** and raw L2 +.00941 [+.00525,+.01369], Morgan −.00715 [−.01518,+.00002], violations +.03 [−1.40,+1.53]. Hybrid structural mismatch **−.00174 [−.00375,−.00001]**, raw L2 +.00542 [+.00196,+.00921], Morgan −.00611 [−.01386,+.00095], violations −.60 [−1.78,+.45]. The on-policy estimate supplies a small but measured complementary structural improvement, at the expense of raw descriptor fidelity and numerically worse Morgan similarity. Neither arm establishes an overall win over direct feedback. All 100 results per arm valid/novel, exact N/E, 100 saved direct adjacencies unchanged, all four legacy checks trace/adjacency/loss/evaluated exactly equal. These are exploratory fixed-weight results, not tuned on heldout.

Artifacts: `.artifacts/molecular_hybrid_feedback_onpolicy/`; `critic_onpolicy.pkl`, `critic-onpolicy-summary.json`, and `onpolicy_source_indices.npz` in the molecular critic folder. Reproduce:

```sh
python -m conditional_node_field_graph_generator.experiments.molecular_onpolicy_critic --workers 6
python -m conditional_node_field_graph_generator.experiments.benchmark_molecular_condition_feedback --workers 6 --primary-only --legacy-checks 4 --critic .artifacts/molecular_size_scaling/molecular_critic/critic_onpolicy.pkl --output .artifacts/molecular_hybrid_feedback_onpolicy
```

The reusable critic backend now also exposes the domain-neutral `score_candidates(labels, adjacencies, condition, **adapter_kwargs)` and equivalent keyword `predict(labels=..., adjacencies=..., condition=..., **adapter_kwargs)`, preserving positional molecular calls and arbitrary callable/transform adapters. The current structural, Morgan and on-policy serialized artifacts produce exactly equal scores under all three interfaces, including the optional precomputed `actual_q`. Four focused generic-adapter tests pass.
