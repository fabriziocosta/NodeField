"""Inference repair must reuse exact feasibility and preserve strict budgets."""
from types import SimpleNamespace
import networkx as nx
import numpy as np
import pytest

from nodefield.pipeline import NodeField, GraphCandidate, GenerationSettings, PipelineSettings


class Support:
    def node_violations(self, graphs):
        # Only paths are in observed support; flag the over-branching node.
        return [np.array([max(0, g.degree(u)-2) for u in g]) for g in graphs]

    def predict(self, graphs):
        return np.array([not r.any() for r in self.node_violations(graphs)], dtype=bool)


def model_with_star():
    model = NodeField.__new__(NodeField)
    model.settings = PipelineSettings(generation=GenerationSettings())
    model.domain_adapter = SimpleNamespace(feasibility_estimator=Support())
    model.refiner = None
    model.backbone = SimpleNamespace(capacity=4)
    model.scorer = lambda q, candidates: np.zeros(len(candidates))
    def propose(q, *, seed=None):
        return [SimpleNamespace(node_count=4, edge_count=3, condition=c) for c in q]
    def decode(p):
        g = nx.star_graph(3)
        nx.set_node_attributes(g, 0, "label")
        nx.set_edge_attributes(g, 1, "label")
        return GraphCandidate(g, p)
    model.propose, model.decoder = propose, decode
    return model


def test_bounded_repair_recovers_rejected_graphs_and_reports_edit_budget():
    model = model_with_star()
    before = model.generate_samples([1.], n_samples=1, max_attempts=1, use_feasibility=True)
    assert not before.candidates
    result = model.generate_samples([1.], n_samples=1, max_attempts=1, use_feasibility=True,
                                    feasibility_repair_budget=16, seed=5)
    assert len(result.candidates) == result.repaired == result.repair_attempted == 1
    assert result.attempts == result.decoded == result.feasible == 1
    assert result.statistics["initially_feasible"] == 0
    assert 0 < result.repair_evaluations <= 16
    assert model.feasibility_estimator.predict([result.candidates[0].graph]).all()
    assert result.candidates[0].diagnostics["feasibility_repaired"]


def test_generate_and_population_reuse_same_repair():
    model = model_with_star()
    assert model.generate([[1.]], use_feasibility=True) == [None]
    output = model.generate([[1.]], use_feasibility=True, feasibility_repair_budget=16, seed=5)
    assert output[0].diagnostics["feasibility_repaired"]
    result = model.generate_population_samples([[1.], [2.]], use_feasibility=True,
        feasibility_repair_budget=16, max_attempts_per_condition=1, seed=5)
    assert result.repaired == 2
    assert result.repair_evaluations <= 32
    assert np.all(result.attempts == 1)
    assert all(c is not None for c in result.candidates)


def test_repair_never_trades_away_condition_fidelity_or_boolean_gate():
    model = model_with_star()
    model.scorer = lambda q, candidates: np.array([0. if max(dict(c.graph.degree()).values()) == 3 else 1. for c in candidates])
    result = model.generate_samples([1.], n_samples=1, max_attempts=1, use_feasibility=True,
                                    feasibility_repair_budget=16)
    assert not result.candidates
    assert result.repair_attempted == 1 and result.repaired == 0
    assert result.statistics["exhausted"]


def test_budget_requires_real_estimator_gate_and_nonnegative_integer():
    model = model_with_star()
    with pytest.raises(ValueError, match="use_feasibility=True"):
        model.generate_samples([1.], n_samples=1, feasibility_repair_budget=1, use_feasibility=False)
    with pytest.raises(ValueError, match="nonnegative integer"):
        model.generate_samples([1.], n_samples=1, feasibility_repair_budget=-1, use_feasibility=True)


def test_repair_preserves_hard_edge_inventory():
    model = model_with_star()
    original = model.decoder

    class Decoder:
        enforce_edge_inventory = True

        def __call__(self, proposal):
            proposal.edge_inventory = np.array([2, 1])
            candidate = original(proposal)
            candidate.graph.edges[0, 1]["label"] = 2
            return candidate

    model.decoder = Decoder()
    result = model.generate_samples([1.], n_samples=1, max_attempts=1,
        use_feasibility=True, feasibility_repair_budget=16, seed=5)
    assert result.repaired == 1
    assert sorted(d["label"] for _, _, d in result.candidates[0].graph.edges(data=True)) == [1, 1, 2]


def test_unrestricted_molecular_decoder_repairs_without_consulting_rdkit(monkeypatch):
    pytest.importorskip("rdkit")
    from nodefield.domains.molecular.adapter import valid_molecular_graph
    from nodefield.domains.molecular.features import ELEMENTS, BONDS
    from nodefield.pipeline import NodeProposal
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder

    model = model_with_star()
    model.decoder = GenericTypedDecoder(enforce_node_inventory=True, enforce_edge_inventory=False, node_labels=tuple(ELEMENTS),edge_labels=tuple(BONDS.values()))
    assert isinstance(model.decoder, GenericTypedDecoder)
    n = 4
    labels = np.zeros((n, len(ELEMENTS)))
    labels[0, ELEMENTS.index("O")] = 1.
    labels[1:, ELEMENTS.index("C")] = 1.
    probs = np.zeros((n, n, 4))
    probs[:, :, 0] = .99
    probs[:, :, 1] = .01
    for i in range(1, n):
        probs[0, i] = probs[i, 0] = [.01, .99, 0., 0.]
    proposal = NodeProposal(np.zeros((n, 2)), labels, np.array([3., 1., 1., 1.]),
        probs, n, 3, np.array([1.]), labels.sum(0).astype(int))
    model.propose = lambda q, seed=None: [proposal for _ in q]

    class OxygenSupport(Support):
        def node_violations(self, graphs):
            return [np.array([max(0, g.degree(u)-2) if g.nodes[u]["label"] == "O" else 0
                              for u in g]) for g in graphs]

    model.domain_adapter.feasibility_estimator = OxygenSupport()
    raw = model.decoder.decode_raw(proposal)
    assert raw.graph.degree(0) == 3
    assert not valid_molecular_graph(raw.graph)
    assert model.decoder(proposal) is not None
    from nodefield.domains.molecular import adapter
    def forbidden(*args, **kwargs):
        raise AssertionError("RDKit chemistry must not be consulted during decode, repair or dedup")
    from nodefield.optimization.spaces import IsomorphicGraphDeduplicator
    model.domain_adapter.make_deduplicator = IsomorphicGraphDeduplicator
    with monkeypatch.context() as m:
        m.setattr(adapter, "molecule", forbidden)
        # With learned feasibility disabled, an invalid graph must be returned.
        assert model.generate([[1.]], use_feasibility=False)[0] is not None
        result = model.generate_samples([1.], n_samples=1, max_attempts=1,
            use_feasibility=True, feasibility_repair_budget=32, seed=5, deduplicate=True)
        assert result.repaired == 1
        # If the learned estimator misses the invalidity, it is accepted, not hidden.
        class Permissive(Support):
            def node_violations(self, graphs):
                return [np.zeros(len(g)) for g in graphs]
        model.domain_adapter.feasibility_estimator = Permissive()
        accepted = model.generate_samples([1.], n_samples=1, max_attempts=1,
            use_feasibility=True, feasibility_repair_budget=32, seed=5, deduplicate=True)
        assert accepted.repaired == 0 and len(accepted.candidates) == 1
    assert not valid_molecular_graph(accepted.candidates[0].graph)
    graph = result.candidates[0].graph
    assert valid_molecular_graph(graph)
    assert model.feasibility_estimator.predict([graph])[0]
    assert sorted(nx.get_node_attributes(graph, "label").values()) == ["C", "C", "C", "O"]
    assert len(graph) == 4 and graph.number_of_edges() == 3


def test_parallel_repair_preserves_order_budgets_and_inventory():
    from nodefield.graph_adapter import GraphAdapter
    from nodefield.contracts import NodeProposal
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder

    class ObservedSize:
        observed = True
        def transform(self, graphs):
            return np.asarray([[len(g)] for g in graphs], dtype=np.float32)

    model = model_with_star()
    model.context = None
    adapter = GraphAdapter(condition_provider=ObservedSize(), node_labels=(0,), edge_labels=(1,),
                           feedback="direct", workers=2)
    adapter.kernel = None
    adapter.feasibility_estimator = Support()
    model.domain_adapter = adapter
    model.scorer = adapter.scorer(None)
    model.decoder = GenericTypedDecoder(node_labels=(0,), edge_labels=(1,))
    prob = np.zeros((4,4,2))
    prob[...,0] = .99
    prob[...,1] = .01
    for i in range(1,4):
        prob[0,i] = prob[i,0] = [.01,.99]
    proposal = NodeProposal(np.zeros((4,2)), np.ones((4,1)), np.array([3.,1.,1.,1.]),
                            prob,4,3,np.array([4.]),np.array([4]))
    model.propose = lambda q, seed=None: [proposal for _ in q]
    kwargs = dict(n_samples=4, max_attempts=4, use_feasibility=True,
                  feasibility_repair_budget=16, seed=5)
    serial = model.generate_samples([4.],repair_workers=1,**kwargs)
    parallel = model.generate_samples([4.],repair_workers=2,**kwargs)
    assert serial.statistics == parallel.statistics
    assert parallel.repaired == 4
    assert all(nx.utils.graphs_equal(a.graph,b.graph)
               for a,b in zip(serial.candidates,parallel.candidates))
    # The final wave may repair surplus candidates, but only one is accepted.
    one = model.generate_samples([4.], n_samples=1, max_attempts=4, proposal_draws=4,
                                 use_feasibility=True, feasibility_repair_budget=16,
                                 repair_workers=2, seed=5)
    assert one.repaired == one.feasible == len(one.candidates) == 1
    assert one.repair_attempted == 2
    assert one.repair_evaluations <= 2*16
    with pytest.raises(ValueError, match="repair_workers"):
        model.generate_samples([4.],repair_workers=0,**kwargs)


class UnrestrictedSupport(Support):
    def node_violations(self, graphs):
        return [np.zeros(len(g)) for g in graphs]


def test_conditioning_refinement_improves_already_feasible_graphs():
    model = model_with_star()
    model.domain_adapter.feasibility_estimator = UnrestrictedSupport()
    model.scorer = lambda q, candidates: np.array([
        max(dict(c.graph.degree()).values()) - 2. for c in candidates])
    kwargs = dict(n_samples=1, max_attempts=1, use_feasibility=True, seed=5)
    baseline = model.generate_samples([1.], **kwargs)
    refined = model.generate_samples([1.], conditioning_refinement_budget=16, **kwargs)
    assert baseline.candidates[0].graph.degree(0) == 3
    assert refined.repaired == 0 and refined.refined == refined.refinement_attempted == 1
    assert 0 < refined.refinement_evaluations <= 16
    assert refined.candidates[0].diagnostics["conditioning_before"] == 1.
    assert refined.candidates[0].diagnostics["conditioning_after"] == 0.
    assert max(dict(refined.candidates[0].graph.degree()).values()) == 2
    assert model.generate([[1.]], use_feasibility=True, conditioning_refinement_budget=16, seed=5)[0].diagnostics["conditioning_refined"]
    population = model.generate_population_samples([[1.], [2.]], use_feasibility=True,
        conditioning_refinement_budget=16, max_attempts_per_condition=1, seed=5)
    assert population.refined == 2 and population.refinement_evaluations <= 32


def test_conditioning_refinement_retains_feasible_original_and_counts_rejected_edits():
    model = model_with_star()
    class StarSupport(Support):
        def node_violations(self, graphs):
            return [np.array([int(max(dict(g.degree()).values()) < 3)] * len(g)) for g in graphs]
    model.domain_adapter.feasibility_estimator = StarSupport()
    model.scorer = lambda q, candidates: np.array([
        max(dict(c.graph.degree()).values()) - 2. for c in candidates])
    result = model.generate_samples([1.], n_samples=1, max_attempts=1,
        use_feasibility=True, conditioning_refinement_budget=2, seed=5)
    assert result.refined == 0 and result.refinement_attempted == 1
    assert 0 < result.refinement_evaluations <= 2
    assert result.candidates[0].graph.degree(0) == 3
    assert model.feasibility_estimator.predict([result.candidates[0].graph])[0]
    # Disabling the gate must not disable condition-only refinement.
    unconstrained = model.generate_samples([1.], n_samples=1, max_attempts=1,
        conditioning_refinement_budget=16, use_feasibility=False, seed=5)
    assert unconstrained.refined == 1
    assert not model.feasibility_estimator.predict([unconstrained.candidates[0].graph])[0]
    with pytest.raises(ValueError, match="conditioning_refinement_budget"):
        model.generate_samples([1.], n_samples=1, conditioning_refinement_budget=-1, use_feasibility=True)


def test_conditioning_refinement_runs_after_repair():
    model = model_with_star()
    model.scorer = lambda q, candidates: np.zeros(len(candidates))
    result = model.generate_samples([1.], n_samples=1, max_attempts=1,
        use_feasibility=True, feasibility_repair_budget=16, conditioning_refinement_budget=8, seed=5)
    assert result.repaired == 1 and result.refinement_attempted == 1 and result.refined == 0
    assert result.candidates[0].diagnostics["feasibility_repaired"]


def test_refinement_cannot_collapse_selected_unique_graphs(monkeypatch):
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    from nodefield.optimization.spaces import IsomorphicGraphDeduplicator
    model = model_with_star()
    model.domain_adapter.feasibility_estimator = UnrestrictedSupport()
    model.scorer = lambda q, candidates: np.array([
        max(dict(c.graph.degree()).values()) - 2. for c in candidates])
    star = model.decoder(model.propose([[1.]])[0])
    path = nx.path_graph(4)
    nx.set_node_attributes(path, 0, "label")
    nx.set_edge_attributes(path, 1, "label")
    better = GraphCandidate(path, star.proposal)
    repair = FeasibilityRepair(model, 0, model.feasibility_estimator.predict, 5, refinement_budget=8)
    monkeypatch.setattr(repair, "_refine", lambda *args: (better, 1, 1))
    retained = repair.refine_selected(np.array([1.]), [star, better],
                                     deduplicator=IsomorphicGraphDeduplicator())
    assert retained == [star, better]
    assert repair.refinement_attempted == 2 and repair.refined == 0


def test_repair_and_refinement_move_families_independent():
    from dataclasses import replace
    model = model_with_star()
    model.settings = replace(model.settings, generation=GenerationSettings(repair_moves=("relocate",),refinement_moves=()))
    model.scorer = lambda q, candidates: np.zeros(len(candidates))
    result = model.generate_samples([1.], n_samples=1, max_attempts=1, use_feasibility=True,
        feasibility_repair_budget=16, conditioning_refinement_budget=8,seed=5)
    assert result.repaired == 1 and result.refinement_evaluations == 0
    with pytest.raises(ValueError, match="edge move"):
        GenerationSettings(repair_moves=("add",))


def test_support_deficit_guidance_prioritizes_and_rechecks_boolean_gate():
    model = model_with_star()
    class GradedSupport(Support):
        def node_support_deficits(self, graphs, *, normalize=False):
            return [np.asarray(r,dtype=float)*.5 for r in self.node_violations(graphs)]
    model.domain_adapter.feasibility_estimator=GradedSupport()
    model.settings=PipelineSettings(generation=GenerationSettings(repair_guidance="support"))
    result=model.generate_samples([1.],n_samples=1,max_attempts=1,use_feasibility=True,
                                  feasibility_repair_budget=16,seed=5)
    assert result.repaired==1
    assert model.domain_adapter.feasibility_estimator.predict([result.candidates[0].graph])[0]
