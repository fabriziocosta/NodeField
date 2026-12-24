# Molecular arc reconstruction evaluation

Independent check: actual graph re-embedding and original arc vectors, not hidden targets. Novel is relative to training.

| Generator | Path | Valid/all | Exact N/E | Cosine | Relative L2 | Progress MAE | Adjacent nondecreasing | Strict progress | Stalls | Nonconstant paths | Progress Spearman | Beats generated endpoints |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| root_dictionary | lerp | 144/144 | 100.0% | 0.890 | 0.441 | 0.138 | 72.7% | 71.9% | 0.8% | 100.0% | 0.935 | 36.6% |
| root_dictionary | slerp | 144/144 | 100.0% | 0.883 | 0.451 | 0.136 | 78.1% | 75.8% | 2.3% | 100.0% | 0.936 | 31.2% |
