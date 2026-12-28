from types import SimpleNamespace
import networkx as nx
import numpy as np
import pytest

from nodefield.pipeline import NodeField, GraphCandidate, GenerationSettings, PipelineSettings


def toy_field(draws=2):
    field = NodeField.__new__(NodeField)
    field.settings = PipelineSettings(generation=GenerationSettings(draws=draws))
    field.refiner = None
    field.scorer = lambda q, candidates: np.array([c.graph.graph["id"] for c in candidates])
    observed = []
    def propose(q, *, seed):
        proposals = []
        for _ in q:
            i = len(observed)
            observed.append(i)
            proposals.append(SimpleNamespace(node_count=2, edge_count=1, id=i))
        return proposals
    def decode(proposal):
        graph = nx.path_graph(2)
        graph.graph["id"] = proposal.id
        return None if proposal.id % 5 == 0 else GraphCandidate(graph, proposal)
    field.propose, field.decoder = propose, decode
    return field, observed


def test_bounded_sampling_retries_rejections_and_keeps_feasible_only():
    field, observed = toy_field()
    accept = lambda graphs: np.array([g.graph["id"] % 2 == 0 for g in graphs], dtype=bool)
    result = field.generate_samples([1., 2.], n_samples=3, max_attempts=9,
                                    candidate_filter=accept, batch_size=3)
    assert [c.graph.graph["id"] for c in result.candidates] == [2, 4, 6]
    assert result.statistics["returned"] == 3
    assert result.attempts == len(observed) <= 9
    assert result.statistics["rejected_invalid"] == 2
    assert result.statistics["rejected_infeasible"] > 0
    assert not result.statistics["exhausted"]


def test_bounded_sampling_hard_cap_even_if_all_rejected():
    field, observed = toy_field()
    result = field.generate_samples([1., 2.], n_samples=4, max_attempts=5,
                                    candidate_filter=lambda gs: np.zeros(len(gs), bool))
    assert len(observed) == result.attempts == 5
    assert result.candidates == []
    assert result.statistics["exhausted"]
    assert result.statistics["acceptance_rate"] == 0


def test_generate_filter_applies_before_ranking_and_requires_boolean():
    field, _ = toy_field(draws=4)
    result = field.generate([[1., 2.]], seed=9,
                            candidate_filter=lambda gs: np.array([g.graph["id"]==3 for g in gs]))
    assert result[0].graph.graph["id"] == 3
    with pytest.raises(ValueError, match="Boolean"):
        field.generate_samples([1.,2.], n_samples=1, candidate_filter=lambda gs: np.ones(len(gs)))


def test_disabled_filter_keeps_decoded_candidates():
    field, _ = toy_field()
    result = field.generate_samples([1.,2.], n_samples=3, max_attempts=10)
    assert len(result.candidates)==3
    assert result.statistics["rejected_infeasible"] == 0


def test_sampling_deduplicates_within_and_across_batches_until_budget():
    hashing = pytest.importorskip("abstractgraph.hashing")
    field, observed = toy_field(draws=3)
    # Every graph belongs to one of only two possible identities.
    deduper = hashing.GraphHashDeduper(hash_func=lambda g: g.graph["id"] % 2, parallel=False)
    result = field.generate_samples([1.,2.], n_samples=3, max_attempts=12,
                                    deduplicator=deduper, batch_size=3)
    assert result.attempts == len(observed) == 12
    assert len(result.candidates) == 2
    assert len({c.graph.graph["id"]%2 for c in result.candidates}) == 2
    assert result.statistics["rejected_duplicates"] == result.feasible - 2
    assert result.statistics["unique_feasible"] == 2
    assert result.statistics["exhausted"]


def test_sampling_duplicates_do_not_consume_requested_unique_count():
    hashing = pytest.importorskip("abstractgraph.hashing")
    field, _ = toy_field(draws=2)
    # First two valid IDs are duplicates; later IDs can supply a second key.
    deduper = hashing.GraphHashDeduper(hash_func=lambda g: int(g.graph["id"] >= 5), parallel=False)
    result = field.generate_samples([1.,2.], n_samples=2,max_attempts=10,
                                    deduplicator=deduper,batch_size=3)
    assert len(result.candidates)==2
    assert result.attempts > 3
    assert result.statistics["rejected_duplicates"] >= 1
    assert not result.statistics["exhausted"]


def test_model_settings_enable_domain_screening_and_can_be_overridden():
    hashing = pytest.importorskip("abstractgraph.hashing")
    field, _ = toy_field(draws=2)
    field.settings = PipelineSettings(generation=GenerationSettings(
        draws=2, use_feasibility=True, deduplicate=True))
    calls = []
    def make_deduplicator():
        calls.append("new")
        return hashing.GraphHashDeduper(hash_func=lambda g: g.graph["id"] % 2, parallel=False)
    field.domain_adapter = SimpleNamespace(
        feasibility_estimator=SimpleNamespace(
            predict=lambda gs: np.array([g.graph["id"] % 2 == 0 for g in gs], bool)),
        make_deduplicator=make_deduplicator,
    )
    result = field.generate_samples([1.,2.], n_samples=2, max_attempts=8)
    assert len(result.candidates) == 1
    assert result.statistics["rejected_duplicates"] > 0
    assert result.statistics["exhausted"]
    assert calls == ["new"]
    off = field.generate_samples([1.,2.], n_samples=2, max_attempts=8,
                                 use_feasibility=False, deduplicate=False)
    assert len(off.candidates) == 2
    assert calls == ["new"]
    assert off.statistics["rejected_infeasible"] == 0
    assert off.statistics["rejected_duplicates"] == 0


def test_proposal_draw_override_can_avoid_surplus_ranking():
    field,observed=toy_field(draws=4)
    result=field.generate_samples([1.,2.],n_samples=3,max_attempts=10,proposal_draws=1)
    assert len(result.candidates)==3
    assert result.attempts==len(observed)==4
    assert field.settings.generation.draws==4
    with pytest.raises(ValueError,match="proposal_draws"):
        field.generate_samples([1.,2.],n_samples=3,proposal_draws=0)


def test_population_sampling_keeps_one_aligned_candidate_and_per_slot_caps():
    field, observed = toy_field(draws=2)
    result = field.generate_population_samples([[1.,2.],[3.,4.],[5.,6.]],
        max_attempts_per_condition=3,batch_size=3,
        candidate_filter=lambda gs: np.array([g.graph["id"] % 2 == 0 for g in gs],bool))
    assert len(result.candidates)==3
    assert len(observed)==int(result.attempts.sum())
    assert np.all(result.attempts<=3)
    assert all(c is None or c.graph.graph["id"]%2==0 for c in result.candidates)


def test_population_deduplicates_globally_and_reports_failed_slots():
    hashing=pytest.importorskip("abstractgraph.hashing")
    field,observed=toy_field(draws=2)
    deduper=hashing.GraphHashDeduper(hash_func=lambda g:g.graph["id"]%2,parallel=False)
    result=field.generate_population_samples([[1.,2.]]*3,
        max_attempts_per_condition=5,deduplicator=deduper)
    kept=[c.graph.graph["id"]%2 for c in result.candidates if c is not None]
    assert len(kept)==len(set(kept))==2
    assert any(c is None for c in result.candidates)
    assert all(a<=5 for a in result.attempts)
    assert int(result.attempts.sum())==len(observed)


def test_candidate_ranking_is_independently_switchable():
    from dataclasses import replace
    field, _ = toy_field(draws=4)
    field.scorer = lambda q, candidates: -np.array([c.graph.graph["id"] for c in candidates])
    assert field.generate([[1.,2.]], seed=3)[0].graph.graph["id"] == 3
    field, _ = toy_field(draws=4)
    field.scorer = lambda *args: (_ for _ in ()).throw(AssertionError("ranking was disabled"))
    field.settings = replace(field.settings, generation=replace(field.settings.generation, rank_candidates=False))
    assert field.generate([[1.,2.]], seed=3)[0].graph.graph["id"] == 1
    assert field.generate_samples([1.,2.],n_samples=1,max_attempts=4).candidates
