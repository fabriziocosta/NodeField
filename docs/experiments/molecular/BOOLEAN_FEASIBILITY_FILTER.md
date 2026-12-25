# Boolean feasibility rejection sampling

The five active structural estimators are valence, cycle, aromatic, structure
(unlabelled neighbourhoods), and cycle composition. Fit their union of observed
feature buckets using training molecules only. Accept a candidate if every
estimator returns true. RDKit validity remains a separate preceding condition.

On 25 Dec 2026, the previously trained shared-kernel 2,048-molecule model
(10–20 heavy atoms, 64 held-out references) provided a preliminary strict
filter check. The fitted estimator accepted 63/64 real held-out molecules, but
zero of 60 generated proposals (30 each for held-out indices 0 and 8).
All proposals decoded successfully.

The subsequent locally trained model (19,457 training molecules, 10–19
heavy atoms, 100 held-out references) was tested using the identical Boolean
estimator. The filter was fit in 77 seconds with 18 workers, then cached
alongside the unchanged model. It accepted 99/100 real held-out molecules.

| Held-out query | Requested | Proposal cap | Tried | RDKit valid | Feasible | Returned | Feasible rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 30 | 30 | 30 | 3 | 3 | 10.0% |
| 8 | 3 | 30 | 24 | 24 | 21 | 3 | 87.5% |

Generation seeds were 914 and 922 respectively. Surplus feasible candidates
were ranked by the original raw NSPPK condition error. These two queries
are workflow checks rather than an unbiased aggregate acceptance estimate.
The contrast between models motivates measuring acceptance alongside
conditional descriptor fidelity as training size and quality increase.

The filter is enabled by default in molecular notebooks 02 and 04, optional
via a Boolean switch. The sampling budget counts individual initial proposals,
not accepted samples, and returns a shortfall without relaxing the filter.
