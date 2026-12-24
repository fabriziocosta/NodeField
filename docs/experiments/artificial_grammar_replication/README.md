# Additional grid experiments and independent seed

These are two separate complete experiments on all 32 parameter classes. They are not pooled with each other.

## Directed-search replication

Same protocol as the main grid-directed study, with training and generation seed 103 instead of 101, and 96 requests per seed. Compare only the original methods common to both seeds (no post-hoc ray balancing on seed 103).

| Method | Seed 101 | Seed 103 | Both seeds |
| --- | ---: | ---: | ---: |
| Native decoder | 4/96 | 8/96 | 12/192 |
| Component + ordinary grammar search | 18/96 | 20/96 | 38/192 |
| Component + grammar-directed search | 71/96 | 74/96 | 145/192 |
| Directed search, held-out classes | 5/9 | 7/9 | 12/18 |

![Seed 103 success rates](grid-directed_success.png)

![Seed 103 unseen-class graph examples](grid-directed_heldout.png)

## Larger earlier baseline grid

Seed 41, 192 requests (six per class, 18 held-out). In this run the native decoder gives 57/192 exact graphs, count projection 84/192, projection + embedding-only search 1/192, and projection + ordinary grammar search 123/192 (9/18 held-out). The training and inference budgets are different; this is not a matched comparison to the directed studies.

![Larger baseline grid success](grid_success.png)

![Larger baseline grid unseen-class examples](grid_heldout.png)

All 1,632 method outputs are independently rechecked, including failed initializations. The raw per-seed archives and summary record all training and inference settings and actual generated typed graphs.
