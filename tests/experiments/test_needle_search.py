import numpy as np
import pytest
from types import SimpleNamespace
from rdkit import Chem

from nodefield.domains.molecular.adapter import case_from_mol, canonical_molecular_identity
from nodefield.domains.molecular.features import typed_graph
from nodefield.domains.molecular.feasibility import make_molecular_deduplicator
from nodefield.pipeline import SampleResult
from nodefield.experiments.molecular.needle_search import (
    SearchSettings, DescriptorOracle, ScoredMolecule, prepare_needle,
    mean_condition, search_needle, summarize_search, benchmark_needles,
)


def settings(**kwargs):
    defaults = dict(k=4,m=1,samples=1,rounds=2,elite_size=1,seed=7,
                    distance="relative_l2",use_feasibility=False)
    return SearchSettings(**(defaults|kwargs))


def fixture():
    smiles = ["CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC",
              "CCO","CCCO"]
    cases = [case_from_mol(Chem.MolFromSmiles(s),min_size=1) for s in smiles]
    graphs = [typed_graph(c.atoms,c.adjacency) for c in cases]
    assert all(c is not None for c in cases)
    # Keep valid NSPPK N/E prefixes, use a simple descriptor for test purposes.
    by_id = {c.smiles: np.array([len(c.atoms),np.count_nonzero(c.adjacency),v],np.float32)
             for c,v in zip(cases,[0,2,4,6,8,10,.2,.1])}
    domain = SimpleNamespace(
        conditions=lambda pool: np.stack([by_id[c.smiles] for c in pool]),
        descriptor=lambda gs: np.stack([by_id[canonical_molecular_identity(g)] for g in gs]),
        make_deduplicator=make_molecular_deduplicator)
    return cases,graphs,domain


def test_prepare_hides_nearest_m_and_excludes_needle_and_duplicate():
    cases,_,domain = fixture()
    pool=cases[:6]+[cases[0]]
    p=prepare_needle(domain,pool,settings(),target_index=0)
    assert p.pool_count == 6
    assert p.target_smiles == cases[0].smiles
    assert [x.smiles for x in p.removed] == [cases[1].smiles]
    assert [x.smiles for x in p.available] == [c.smiles for c in cases[2:5]]
    assert p.removed[0].distance < p.available[0].distance
    assert p.target_smiles not in {x.smiles for x in (*p.available,*p.removed)}


def test_centroid_rounds_only_counts():
    cases,graphs,domain=fixture()
    q=domain.conditions(cases[1:3])
    points=[ScoredMolecule(c.smiles,d,i,g) for i,(c,d,g) in enumerate(zip(cases[1:3],q,graphs[1:3]))]
    mean=mean_condition(points)
    assert mean[0] == 4 and mean[1] == 6  # round-to-even mean N=3.5, E=2.5 => clamp E>=N-1
    np.testing.assert_allclose(mean[2:],q.mean(0)[2:])


def test_adaptive_archive_changes_centroid_and_strict_hidden_success():
    cases,graphs,domain=fixture()
    problem=prepare_needle(domain,cases[:6],settings(),target_index=0)

    class FakeModel:
        domain_adapter=domain
        def __init__(self):
            self.conditions=[]
        def generate_samples(self,q,*,deduplicator,n_samples,max_attempts,**kwargs):
            self.conditions.append(q.copy())
            # Proposal round 1 is closer than the hidden nearest; round 2
            # includes a duplicate and then improves. The real deduper guards
            # against repeated queries across rounds and visible neighbors.
            g=graphs[6] if len(self.conditions)==1 else graphs[7]
            deduplicator.fit([])
            kept=deduplicator.filter([graphs[2],g,g])
            assert kept == [g]
            return SampleResult([SimpleNamespace(graph=x) for x in kept],
                                n_samples,max_attempts,3,3,3,2,True)

    model=FakeModel()
    adaptive=search_needle(model,problem.available,problem.oracle,settings(),verbose=0)
    np.testing.assert_allclose(model.conditions[0],mean_condition(problem.available))
    np.testing.assert_allclose(model.conditions[1],mean_condition(adaptive.rounds[0].generated))
    assert adaptive.rounds[-1].oracle_calls==2
    assert adaptive.rounds[-1].proposals==6
    report=summarize_search(problem,adaptive)
    assert report["beats_removed"] and report["beats_available"]
    assert report["crossing_round"]==1
    assert not report["exact_recovery"]
    fixed_model=FakeModel()
    fixed=search_needle(fixed_model,problem.available,problem.oracle,settings(),strategy="fixed",verbose=0)
    np.testing.assert_allclose(fixed_model.conditions[0],fixed_model.conditions[1])
    assert fixed.rounds[-1].oracle_calls==adaptive.rounds[-1].oracle_calls


def test_oracle_distance_and_invalid_budgets():
    assert DescriptorOracle([1.,0.])([[1.,0.],[0.,1.]]).tolist() == [0.,1.]
    assert DescriptorOracle([1.,0.],"relative_l2")([[2.,0.]])[0]==1.
    with pytest.raises(ValueError,match="0 < m < k"):
        settings(m=4)


def test_cosine_weighted_centroid_uses_only_scalar_scores():
    from nodefield.experiments.molecular.needle_search import cosine_centroid_weights
    # Orthogonal basis rows can exactly recover the direction of a target
    # inside the positive cone using only two cosine scores.
    x=np.array([[2.,0.],[0.,3.]])
    target=np.array([.8,.6])
    scores=DescriptorOracle(target)(x)
    points=[ScoredMolecule(str(i),row,float(score),None) for i,(row,score) in enumerate(zip(x,scores))]
    w=cosine_centroid_weights(points)
    assert np.all(w>=0)
    np.testing.assert_allclose(w.sum(),1.)
    assert DescriptorOracle(target)([w@x])[0]<1e-10


def test_matched_oracle_budget_uses_only_prefix_of_scored_graphs():
    from nodefield.experiments.molecular.needle_search import (
        SearchResult, SearchRound, matched_oracle_budget_table)
    cases,graphs,domain=fixture()
    problem=prepare_needle(domain,cases[:6],settings(),target_index=0)
    close=ScoredMolecule(cases[6].smiles,domain.conditions([cases[6]])[0],.01,graphs[6],1)
    far=ScoredMolecule(cases[7].smiles,domain.conditions([cases[7]])[0],2.,graphs[7],1)
    available=problem.available
    def make(name,points):
        best=min(points,key=lambda x:x.distance)
        row=SearchRound(1,mean_condition(available),tuple(p.smiles for p in available),
            tuple(points),best,best,len(points),len(points),0.,{})
        return SearchResult(name,available,(row,))
    table=matched_oracle_budget_table([(problem,(make("a",[far,close]),make("b",[close])))])
    assert table.oracle_budget.tolist()==[1,1]
    assert table.beats_removed.tolist()==[False,True]


def test_cosine_proxy_matches_actual_unrounded_centroid_distance():
    from nodefield.experiments.molecular.needle_search import cosine_centroid_proxy
    target=np.array([1.,2.,3.])
    x=np.array([[1.,1.,4.],[2.,1.,1.],[1.,3.,2.]])
    oracle=DescriptorOracle(target)
    points=[ScoredMolecule(str(i),row,float(d),None) for i,(row,d) in enumerate(zip(x,oracle(x)))]
    for w in (None,np.array([.2,.3,.5])):
        expected=oracle(np.average(x,axis=0,weights=w))[0]
        assert cosine_centroid_proxy(points,w)==pytest.approx(expected,abs=1e-12)


def test_local_neighbors_respect_unique_proposal_budget_and_chemistry():
    from nodefield.experiments.molecular.needle_search import sample_local_neighbors
    from nodefield.domains.molecular.adapter import molecule_from_graph
    cases,graphs,domain=fixture()
    p=ScoredMolecule(cases[4].smiles,domain.conditions([cases[4]])[0],.2,graphs[4])
    out,attempts=sample_local_neighbors([p],{p.smiles},n_samples=4,max_attempts=40,seed=123)
    assert 0 < len(out)<=4 and attempts<=40
    assert all(molecule_from_graph(g) is not None for g in out)
    identities={canonical_molecular_identity(g) for g in out}
    assert len(identities)==len(out) and p.smiles not in identities
    assert all(len(g)==len(p.graph) and g.number_of_edges()==p.graph.number_of_edges() for g in out)


def test_local_first_restarts_neural_sampling_after_stagnation(monkeypatch):
    from nodefield.experiments.molecular import needle_search as search
    cases,graphs,domain=fixture()
    cfg=settings(rounds=2,attempts_per_sample=1)
    problem=prepare_needle(domain,cases[:6],cfg,target_index=0)
    local_calls=[]
    def empty_local(parents,occupied,*,n_samples,max_attempts,seed,feasibility):
        local_calls.append((n_samples,max_attempts))
        return [],max_attempts
    monkeypatch.setattr(search,"sample_local_neighbors",empty_local)
    class FakeModel:
        domain_adapter=domain
        def __init__(self):self.calls=0
        def generate_samples(self,q,*,deduplicator,n_samples,max_attempts,**kwargs):
            self.calls+=1
            assert canonical_molecular_identity(graphs[6]) not in {p.smiles for p in problem.available}
            return SampleResult([SimpleNamespace(graph=graphs[6])],n_samples,max_attempts,1,1,1)
    model=FakeModel()
    result=search_needle(model,problem.available,problem.oracle,cfg,strategy="local_first",verbose=0)
    assert local_calls==[(1,1)]
    assert model.calls==1
    assert result.rounds[0].sampling["local_proposals"]==1
    assert result.rounds[1].sampling["neural_proposals"]==1
    assert result.rounds[-1].proposals==2 and result.rounds[-1].oracle_calls==1
