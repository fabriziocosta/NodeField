# Absolute NSPPK count learning curve

Nested training subsets of 1k, 4k, 16k and 30k molecules; identical 4,400 scaffold-heldout molecules, including the fixed 16 requests. A raw per-feature linear model predicts atom and bond type counts; fit only on training graphs and choose ridge strength on scaffold-disjoint development data. Round inventories coherently using predicted node and cycle counts. Subsequent inspection of NSPPK source revealed that coordinates 0 and 1 directly encode node count and degree sum in the unweighted structural kernel: future generation should read these exact invariants, not estimate them from other features.

| Training size | Heldout N | Alpha | Node count exact | Cycle rank exact | Atom type L1 | Bond type L1 | Full inventory exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 4,400 | 1.0 | 59.93% | 67.59% | 1.316 | 1.049 | 13.98% |
| 4,000 | 4,400 | 0.01 | 100.00% | 100.00% | 0.379 | 0.340 | 68.52% |
| 16,000 | 4,400 | 1.0 | 100.00% | 99.98% | 0.255 | 0.255 | 77.02% |
| 30,000 | 4,400 | 1.0 | 100.00% | 100.00% | 0.235 | 0.237 | 78.68% |
