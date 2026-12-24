# Molecular arc reconstruction evaluation

Independent check: actual graph re-embedding and original arc vectors, not hidden targets. Novel is relative to training.

| Generator | Path | Valid/all | Exact N/E | Cosine | Relative L2 | Progress MAE | Adjacent nondecreasing | Strict progress | Stalls | Nonconstant paths | Progress Spearman | Beats generated endpoints |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential_joint_5 | slerp | 72/72 | 100.0% | 0.844 | 0.540 | 0.214 | 64.1% | 62.5% | 1.6% | 100.0% | 0.822 | 46.4% |
| warm_graph_only | slerp | 72/72 | 100.0% | 0.866 | 0.499 | 0.261 | 78.1% | 54.7% | 23.4% | 100.0% | 0.626 | 42.9% |
| warm_joint_adaptive | slerp | 72/72 | 100.0% | 0.860 | 0.511 | 0.268 | 81.2% | 34.4% | 46.9% | 100.0% | 0.517 | 39.3% |
| warm_joint_field | slerp | 72/72 | 100.0% | 0.835 | 0.554 | 0.298 | 100.0% | 0.0% | 100.0% | 0.0% | nan | 0.0% |
