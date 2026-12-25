import numpy as np
import pytest
from types import SimpleNamespace
from rdkit import Chem
from nodefield.domains.molecular.adapter import case_from_mol
from nodefield.domains.molecular.features import typed_graph
from nodefield.domains.molecular.mutation import MolecularNeighborhood,MolecularMutationSettings
from nodefield.reconstruction.neighborhood import exhaustive_edge_moves
from nodefield.reconstruction.reencoding import RewireMoves,MoveContext
from nodefield.experiments.molecular.needle_search import ScoredMolecule,DescriptorOracle,SearchSettings
from nodefield.experiments.molecular.pareto_needle_search import PersistentExplorer,ParetoSearchSettings,OracleRanker,pareto_search_needle


def make(smiles):
    c=case_from_mol(Chem.MolFromSmiles(smiles),min_size=1)
    return typed_graph(c.atoms,c.adjacency)


def descriptor(graphs):
    return np.array([[len(g),2*g.number_of_edges(),
        sum(d['label']=='C' for _,d in g.nodes(data=True)),
        sum(d['label']=='O' for _,d in g.nodes(data=True)),
        sum(d['label']=='N' for _,d in g.nodes(data=True))] for g in graphs],np.float32)


def test_exhaustive_lazy_moves_equal_full_original_move_family():
    a=np.array([[0,1,0,2,0],[1,0,1,0,0],[0,1,0,0,1],[2,0,0,0,1],[0,0,1,1,0]])
    for variable in (False,True):
        x={m.apply(a).tobytes() for m in exhaustive_edge_moves(a,np.random.default_rng(2),variable_edges=variable)}
        y={m.apply(a).tobytes() for m in RewireMoves(targeting=False,relabel_values=(1,2,3),
            include_additions=variable,include_deletions=variable)(a,MoveContext(np.zeros(len(a)),np.random.default_rng(2),10000))}
        assert x==y


def test_persistent_molecular_neighborhood_is_unique_in_each_family_and_validates():
    g=make('CCCCO')
    h=MolecularNeighborhood(g,MolecularMutationSettings(True,True,3,7),np.random.default_rng(3))
    valid=[]
    for _ in range(1000):
        state=h.next_state()
        if state is None:break
        value=h.validated(state)
        if value:valid.append(value)
    assert h.attempts>0 and valid
    assert any(len(g2)!=len(g) for _,g2 in valid)
    assert all(3<=len(g2)<=7 for _,g2 in valid)


def test_persistent_explorer_deduplicates_across_rounds_and_respects_budget():
    g=make('CCCCO')
    p=ScoredMolecule('CCCCO',descriptor([g])[0],.2,g)
    explorer=PersistentExplorer([p],ParetoSearchSettings(mutation=MolecularMutationSettings(True,True,3,7)),7)
    a,stats,_=explorer.sample([p],n_samples=5,max_attempts=100)
    b,stats2,_=explorer.sample([p],n_samples=5,max_attempts=100)
    assert len(a)<=5 and len(b)<=5 and stats['attempts']<=100 and stats2['attempts']<=100
    assert a and b
    assert len({s for s,_ in a+b})==len(a+b)
    assert p.smiles not in {s for s,_ in a+b}


def test_oracle_ranker_estimates_score_from_observations_only():
    gs=[make(s) for s in ['CCCC','CCCO','CCCN','CCCCO','CCNCO','CCCCC']]
    q=descriptor(gs);target=np.array([5.,8.,3.,1.,1.])
    oracle=DescriptorOracle(target)
    points=[ScoredMolecule(str(i),d,float(s),g) for i,(d,s,g) in enumerate(zip(q,oracle(q),gs))]
    ranker=OracleRanker(points[:3],ridge=1e-5,max_rows=20).fit(points)
    np.testing.assert_allclose(ranker.predict(q),oracle(q),atol=.003)


def test_pareto_search_only_scores_unique_actual_graphs_and_caps_rounds():
    gs=[make(s) for s in ['CCCC','CCCO','CCCN']]
    q=descriptor(gs);oracle=DescriptorOracle([5,8,4,1,0])
    from nodefield.domains.molecular.adapter import canonical_molecular_identity
    initial=[ScoredMolecule(canonical_molecular_identity(g),d,float(v),g) for g,d,v in zip(gs,q,oracle(q))]
    model=SimpleNamespace(domain_adapter=SimpleNamespace(descriptor=descriptor))
    settings=SearchSettings(k=4,m=1,samples=4,rounds=3,elite_size=2,attempts_per_sample=20,use_feasibility=False)
    cfg=ParetoSearchSettings(MolecularMutationSettings(True,True,3,7),exploration_weight=1.,screen_factor=2)
    r=pareto_search_needle(model,initial,oracle,settings,cfg,verbose=0)
    assert r.rounds[-1].oracle_calls<=12
    assert r.rounds[-1].proposals<=240
    ids=[p.smiles for x in r.rounds for p in x.generated]
    assert len(ids)==len(set(ids)) and not set(ids)&{p.smiles for p in initial}
    assert r.rounds[-1].oracle_calls==len(ids)
    assert all(a.best.distance>=b.best.distance-1e-9 for a,b in zip(r.rounds,r.rounds[1:]))


def test_budget_prefixes_censor_correctly_and_pareto_dominance():
    import pandas as pd
    from nodefield.experiments.molecular.pareto_reporting import budget_prefixes,summarize_prefixes,nondominated
    summary=pd.DataFrame([dict(trial=1,strategy='x',closest_removed=.3,closest_available=.6,target_smiles='needle')])
    rounds=pd.DataFrame([dict(trial=1,strategy='x',round=1,oracle_calls=2,proposals=5,seconds=1.,best_distance=.5),
                         dict(trial=1,strategy='x',round=2,oracle_calls=4,proposals=10,seconds=2.,best_distance=.2)])
    candidates=pd.DataFrame([dict(trial=1,strategy='x',oracle_query=i+1,smiles=s,distance=d)
                             for i,(s,d) in enumerate([('a',.5),('b',.6),('c',.2),('needle',.1)])])
    prefixes=budget_prefixes(summary,rounds,candidates,samples=2,requested=(2,4,8),query_budgets=(3,),time_budgets=(.1,1.,3.),patience=(4,))
    assert prefixes[prefixes.kind=='requested'].strict_win.tolist()==[False,True,True]
    assert prefixes[prefixes.kind=='oracle'].oracle_calls.tolist()==[3]
    assert prefixes[prefixes.kind=='oracle'].raw_proposals.tolist()==[10]
    assert prefixes[prefixes.kind=='time'].oracle_calls.tolist()==[0,2,4]
    assert prefixes[prefixes.kind=='time'].exact_recovery.tolist()==[False,False,True]
    table=summarize_prefixes(prefixes)
    front=nondominated(table[table.kind=='requested'],costs=('mean_calls',))
    assert set(front.budget)=={2,4,8}


def test_oracle_ranker_uncertainty_and_proposed_count_repair():
    gs=[make(s) for s in ['CCCC','CCCO','CCCN','CCCCO','CCNCO','CCCCC']]
    q=descriptor(gs);oracle=DescriptorOracle([5,8,3,1,1])
    points=[ScoredMolecule(str(i),d,float(s),g) for i,(d,s,g) in enumerate(zip(q,oracle(q),gs))]
    ranker=OracleRanker(points[:3]).fit(points[:3])
    u=ranker.uncertainty(q)
    assert np.all((u>=0)&(u<=1))
    proposal=ranker.proposed_condition(q[0],min_nodes=3,max_nodes=7)
    assert 3<=proposal[0]<=7 and proposal[0].is_integer()
    assert proposal[1]%2==0 and np.all(proposal>=0)


def test_zero_oracle_stopping_is_an_observed_score_rule():
    gs=[make(s) for s in ['CCCC','CCCO','CCCN']]
    q=descriptor(gs)
    from nodefield.domains.molecular.adapter import canonical_molecular_identity
    points=[ScoredMolecule(canonical_molecular_identity(g),d,.4,g) for g,d in zip(gs,q)]
    model=SimpleNamespace(domain_adapter=SimpleNamespace(descriptor=descriptor))
    settings=SearchSettings(k=4,m=1,samples=4,rounds=8,elite_size=2,attempts_per_sample=20,use_feasibility=False)
    cfg=ParetoSearchSettings(MolecularMutationSettings(True,True,3,7),stop_at_zero=True)
    r=pareto_search_needle(model,points,lambda x:np.zeros(len(x)),settings,cfg,verbose=0)
    assert len(r.rounds)==1 and r.best_generated.distance==0


def test_delayed_feasibility_never_queries_rejected_candidate():
    gs=[make(s) for s in ['CCCC','CCCO','CCCN']]
    q=descriptor(gs);oracle=DescriptorOracle([5,8,4,1,0])
    from nodefield.domains.molecular.adapter import canonical_molecular_identity
    points=[ScoredMolecule(canonical_molecular_identity(g),d,float(s),g) for g,d,s in zip(gs,q,oracle(q))]
    class Gate:
        def __init__(self):self.total=0
        def predict(self,graphs):
            self.total+=len(graphs)
            return np.array([len(g)%2==0 for g in graphs],bool)
    gate=Gate()
    model=SimpleNamespace(domain_adapter=SimpleNamespace(descriptor=descriptor),ensure_feasibility=lambda:gate)
    def verified(d):
        assert np.all(d[:,0]%2==0)
        return oracle(d)
    settings=SearchSettings(k=4,m=1,samples=4,rounds=4,elite_size=2,attempts_per_sample=30,use_feasibility=True)
    cfg=ParetoSearchSettings(MolecularMutationSettings(True,True,3,7),screen_factor=3,defer_feasibility=True)
    r=pareto_search_needle(model,points,verified,settings,cfg,verbose=0)
    assert 0<r.rounds[-1].oracle_calls<=16
    assert gate.total==sum(x.sampling.get('feasibility_checks',0) for x in r.rounds)
    assert all(len(p.graph)%2==0 for row in r.rounds for p in row.generated)


def test_fixed_split_portfolio_counts_both_query_costs_and_no_hindsight_routing():
    import pandas as pd
    from nodefield.experiments.molecular.pareto_reporting import fixed_split_portfolio
    rows=[]
    for s,win,exact in [('a',True,False),('b',False,False)]:
        rows.append(dict(trial=1,strategy=s,kind='requested',budget=96,oracle_calls=90,
           raw_proposals=120,seconds=1.,descriptor_encodings=100,strict_win=win,exact_recovery=exact,
           beats_available=True,best_generated=.2 if win else .4,closest_removed=.3))
    q=fixed_split_portfolio(pd.DataFrame(rows),['a','b'],budgets=(192,))
    assert q.oracle_calls.tolist()==[180]
    assert q.seconds.tolist()==[2.]
    assert q.strict_win.tolist()==[True]
    assert q.exact_recovery.tolist()==[False]
