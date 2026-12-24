import numpy as np
from conditional_node_field_graph_generator.reencoding import _SparseMissingPairs,RewireMoves,MoveContext


def graph(n,seed=123):
    rng=np.random.default_rng(seed);a=np.zeros((n,n),np.int8)
    for i in range(n-1):a[i,i+1]=a[i+1,i]=1+(i%2)
    for i,j in rng.integers(n,size=(n//2,2)):
        if i!=j:a[i,j]=a[j,i]=1
    return a


def test_missing_rank_select_matches_explicit_upper_triangle():
    for n in (2,5,37,128,260):
        a=graph(n);i,j=np.triu_indices(n,1);present=a[i,j]!=0
        index=_SparseMissingPairs(n,i[present],j[present]);assert index.count==int((~present).sum())
        u,v=index.pairs(np.arange(index.count))
        assert np.array_equal(u,i[~present]) and np.array_equal(v,j[~present])


def test_uniform_moves_are_identical_on_sparse_route():
    a=graph(128);errors=np.linspace(0,1,len(a))
    def generate(optimized):return list(RewireMoves(targeting=False,include_additions=True,relabel_values=(1,2,3),sparse_missing_pairs=optimized)(a,MoveContext(errors,np.random.default_rng(914),128)))
    assert generate(True)==generate(False)


def test_weighted_nonedge_sampler_matches_explicit_distribution():
    a=graph(12);u,v=np.triu_indices(12,1);present=a[u,v]!=0
    index=_SparseMissingPairs(12,u[present],v[present]);errors=np.linspace(0,1,12)
    sample=index.weighted_indices(a,errors,np.random.default_rng(914),100_000)
    observed=np.bincount(sample,minlength=index.count)/len(sample)
    expected=.1+errors[u[~present]]+errors[v[~present]];expected/=expected.sum()
    assert np.max(np.abs(observed-expected))<.003
    ui,vi=index.pairs(sample);assert np.all(a[ui,vi]==0)


def test_targeted_moves_valid_and_seed_reproducible():
    a=graph(128);errors=np.linspace(0,1,len(a));r=RewireMoves(relabel_values=(1,2,3),sparse_missing_pairs=True)
    def generate():return list(r(a,MoveContext(errors,np.random.default_rng(914),128)))
    x=generate();assert x==generate();assert len(x)>0
    for move in x:
        b=move.apply(a);assert np.array_equal(b,b.T) and not np.diag(b).any()
        assert np.count_nonzero(a)==np.count_nonzero(b)


def test_auto_threshold_keeps_historical_medium_graph_sampling():
    a=graph(128);errors=np.linspace(0,1,len(a));ctx=lambda:MoveContext(errors,np.random.default_rng(914),96)
    assert list(RewireMoves()(a,ctx()))==list(RewireMoves(sparse_missing_pairs=False)(a,ctx()))
