# Prioritize the representation, not self-distillation

The normal artificial training notebook now uses the unlabeled structural
AbstractGraph node transformer. The molecular notebooks expose the choice
between exact-sum NSPPK, learned-context NSPPK and learned-context labeled
AbstractGraph. Reflective learning remains an optional experiment, not part
of the default training pipeline.

## Artificial graphs: 10,000 training examples

We repeat the earlier representation comparison on the original wide corpus
with 154 training, 51 validation and 51 held-out parameter classes. Both
models use 32-dimensional node embeddings, width 128, three layers, the
same nominal update limits and patience; the original NSPPK checkpoint was
trained on CPU, while the new structural model used MPS. Two fixed inference
seeds, eight draws per condition; 102 requests across the 51 classes. This
is a follow-up on the existing test partition, not untouched confirmation.

| Node features | Initial grammar error ↓ | Final grammar error ↓ | Exact unlabeled topology | Exact labeled grammar |
|---|---:|---:|---:|---:|
| NSPPK | 59.85 | 54.70 | 0/102 | 0/102 |
| Structural AbstractGraph | 32.70 | 25.84 | 14/102 | 6/102 |

All requests decoded. The independent final grammar error fell by **52.8%**.
The paired bootstrap over parameter classes gives a difference of −28.85
(95% interval −33.19 to −24.59). The learned reverse mapper is not the
evaluation criterion. The prior only changes the node representation;
conditioning remains the four input numbers, and no motif-specific graph
construction is used. These results support the new default but do not mean
the task is solved: exact labeled grammar is still uncommon. The new
representation preparation took 24.7 s, and neural training 92.8 s on MPS;
selected head and node updates were 1200 and 1600. Device and early-stopping
differences prevent attributing training speed differences to representation.

## Molecules: matched ZINC comparison

4,096 training molecules, 128 validation and 100 scaffold-disjoint held-out
molecules, 10–18 heavy atoms. Two evaluation seeds and four draws per
request. All three arms use the same raw NSPPK conditioning target, neural
architecture, budget, validation selection and fitted Boolean feasibility
filter. NSPPK learned versus AbstractGraph learned isolates the feature
change within the learned-context approach. No reflective training.

| Node features / context | Ungated cosine ↑ | Ungated relative L2 ↓ | Accepted | All-request cosine ↑ | Preparation / training seconds |
|---|---:|---:|---:|---:|---:|
| NSPPK / exact sum | .8346 | .5526 | 73/200 | .3094 | 32 / 53 |
| NSPPK / learned | **.8488** | **.5439** | **86/200** | **.3641** | 37 / 55 |
| Labeled AbstractGraph / learned | .8375 | .5557 | 73/200 | .3047 | 127 / 58 |

All-request cosine assigns zero to a rejected request. Ungated scores are
computed before the shared feasibility filter (hard-valid counts: 198, 200,
200). None of the three variants exactly recovered its unseen reference.

Learned NSPPK improves ungated cosine over exact-sum NSPPK by .0142
(paired 95% interval .0027–.0327), but the acceptance advantage is uncertain
(.065, interval −.040–.165). The labeled AbstractGraph arm trails learned
NSPPK on ungated cosine by .0113 (interval −.0152 to −.0074). It is also
more expensive to prepare. Keep exact-sum NSPPK as the established molecular
default and expose the learned NSPPK alternative for a larger matched test.
Do not declare an advantage from the structural substitution for molecules.

## Reproduce and inspect

[Notebook 09](../../../../notebooks/archive/09_abstractgraph_priority.ipynb) contains
the executed tables and visual examples. The two compressed JSON files
contain the per-request results, configs, training histories and provenance.
The executable study modules are
`nodefield.experiments.artificial.abstract_structure_scale` and
`nodefield.experiments.molecular.abstract_node_comparison`, under `src/`.
No changes to existing model weights or latest-run pointers are required.
