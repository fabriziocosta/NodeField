# Molecular arc reconstruction evaluation

Independent check: actual graph re-embedding and original arc vectors, not hidden targets. Novel is relative to training.

| Generator | Path | Valid/all | Exact N/E | Cosine | Relative L2 | Progress MAE | Adjacent nondecreasing | Strict progress | Stalls | Nonconstant paths | Progress Spearman | Beats generated endpoints |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential_joint_5 | slerp | 144/144 | 100.0% | 0.851 | 0.527 | 0.200 | 69.5% | 68.8% | 0.8% | 100.0% | 0.875 | 42.9% |
| sequential_projected | slerp | 141/144 | 97.9% | 0.827 | 0.540 | 0.224 | 66.4% | 61.7% | 4.7% | 100.0% | 0.743 | 39.4% |
