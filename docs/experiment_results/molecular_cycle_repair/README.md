# Matched cycle repair

Variable-edge reencoding allows insertion/deletion under the same chemical validity and feasibility constraints. The rank-guided arm uses only a rank predicted from the NSPPK query. All results start from the identical graph, search budgets are matched, and invalid outputs count as failures.

| Proposal | Search | Valid | All cosine | Raw L2 | Rank MAE | Exact rank/all | Cyclic recall | Trees on cyclic |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| raw_baseline | fixed_edges | 62/64 | 0.815 | 0.561 | 0.661 | 43.8% | 80.8% | 15.4% |
| raw_baseline | initial | 62/64 | 0.782 | 0.638 | 0.661 | 43.8% | 80.8% | 15.4% |
| raw_baseline | variable_edges | 62/64 | 0.813 | 0.554 | 1.226 | 23.4% | 51.9% | 44.2% |
| raw_baseline | variable_edges_rank | 62/64 | 0.812 | 0.568 | 0.194 | 78.1% | 92.3% | 3.8% |
| retrieval_seed | fixed_edges | 64/64 | 0.867 | 0.494 | 0.469 | 54.7% | 94.2% | 5.8% |
| retrieval_seed | initial | 64/64 | 0.850 | 0.524 | 0.469 | 54.7% | 94.2% | 5.8% |
| retrieval_seed | variable_edges | 64/64 | 0.868 | 0.485 | 0.734 | 31.2% | 90.4% | 9.6% |
| retrieval_seed | variable_edges_rank | 64/64 | 0.864 | 0.498 | 0.172 | 82.8% | 98.1% | 1.9% |
