"""The outer loop never uses stale proposal features or a hidden target graph."""

from dataclasses import replace
from types import SimpleNamespace
import copy

import networkx as nx
import numpy as np
import pytest
import torch

from nodefield import (
    EncodedBatch, GenerationSettings, GraphCandidate, NodeField, NodeProposal,
    PipelineSettings, ExperimentalLearningSettings, RequestPlan, TrainingSettings,
)
from nodefield.generation.joint_set import ConditionalJointSet
from nodefield.reconstruction.typed_graph_head import TypedGraphHead
from nodefield.training.experimental_learning import encode_teacher_batch


def graph(star):
    g = nx.star_graph(3) if star else nx.path_graph(4)
    nx.set_node_attributes(g, 0, "label")
    nx.set_edge_attributes(g, 0, "label")
    return g


def graph_features(g):
    degree = np.asarray([g.degree(u) for u in g], dtype=np.float32)
    return np.column_stack([degree, degree**2]).astype(np.float32)


class Adapter:
    def __init__(self):
        self.calls = []

    def encode_generated(self, graphs, conditions):
        self.calls.append((list(graphs), conditions.copy()))
        return [
            SimpleNamespace(condition=q, nodes=graph_features(g),
                            labels=np.zeros(len(g), dtype=int),
                            adjacency=nx.to_numpy_array(g, dtype=int))
            for g, q in zip(graphs, conditions)
        ]


def fixture(monkeypatch):
    torch.manual_seed(9)

    def planner(q):
        return RequestPlan(np.full(len(q), 4), np.full(len(q), 3), reverse_target=q)

    def decode(proposal):
        return GraphCandidate(graph(bool(proposal.nodes[0, 0])), proposal)

    def score(q, candidates):
        return np.asarray([abs(max(dict(c.graph.degree()).values()) - q[0]) for c in candidates])

    model = NodeField(
        ConditionalJointSet(1, 2, capacity=4, width=8, layers=1, heads=2, dropout=0),
        TypedGraphHead(2, 1, hidden_dim=8, layers=1, heads=2, n_labels=1, n_edge_types=1),
        planner=planner, decoder=decode, scorer=score,
        settings=PipelineSettings(
            training=TrainingSettings(head_steps=0, node_steps=1, graph_weight=.05),
            generation=GenerationSettings(draws=1),
        ),
        condition_scale=np.array([3.], dtype=np.float32), domain_adapter=Adapter(),
    )
    snapshots = []

    def propose(conditions, seed=None):
        # First draw path, second draw star. The latent "embedding" column is
        # deliberately fictitious so using a NodeProposal as a target fails.
        snapshots.append({k: v.detach().clone() for k, v in model.backbone.state_dict().items()})
        marker = (len(snapshots)-1) % 2
        return [
            NodeProposal(np.full((4, 2), marker, dtype=np.float32),
                         np.ones((4, 1)), np.ones(4), np.ones((4, 4, 2)),
                         4, 3, q.copy(), np.array([4]))
            for q in conditions
        ]
    monkeypatch.setattr(model, "propose", propose)
    real = EncodedBatch(
        q=torch.ones((2, 1)), nodes=torch.as_tensor(np.stack([graph_features(graph(False))]*2)),
        labels=torch.zeros((2, 4), dtype=torch.long),
        adjacency=torch.as_tensor(np.stack([nx.to_numpy_array(graph(False), dtype=int)]*2)),
        node_counts=torch.tensor([4, 4]), edge_counts=torch.tensor([3., 3.]),
        inventory=torch.tensor([[4.], [4.]]), slots=torch.zeros((2, 4), dtype=torch.long),
    )
    return model, lambda: iter([real]), snapshots


def states(module):
    return copy.deepcopy(module.state_dict())


def same(module, state):
    return all(torch.equal(v, module.state_dict()[k]) for k, v in state.items())


def settings(**kwargs):
    return replace(ExperimentalLearningSettings(rounds=1, teacher_draws=2, search_budget=0,
                                     steps_per_round=2, learning_rate=.01, batch_size=2), **kwargs)


def test_verified_actual_graph_reencoding_and_on_policy_refresh(monkeypatch):
    model, replay, snapshots = fixture(monkeypatch)
    head_before = states(model.head)
    before = states(model.backbone)
    original = np.array([[3.]], dtype=np.float32)
    result = model.learn_from_experiments(original, replay, settings=settings(rounds=2))
    assert len(result.rounds) == 2
    assert result.statistics["accepted"] == 2
    assert result.statistics["optimizer_steps"] == 4
    assert all(r.initial_error == 1 and r.final_error == 0 for r in result.examples)
    assert len(model.domain_adapter.calls) == 2
    for row in result.examples:
        assert row.initial_feasible and row.final_feasible and row.accepted
        assert np.array_equal(row.condition, original[0])
        encoded = encode_teacher_batch(model, [row])
        # Teacher latent/probability fields are stale and not used. Actual
        # star degree features and original q/scale are the supervision.
        np.testing.assert_array_equal(encoded.nodes[0].cpu(), graph_features(row.final.graph))
        np.testing.assert_array_equal(encoded.adjacency[0].cpu(), nx.to_numpy_array(row.final.graph))
        np.testing.assert_array_equal(encoded.q.cpu(), original / model.condition_scale)
    assert not same(model.backbone, before)
    assert same(model.head, head_before)
    assert not model.backbone.training
    assert all(r["real_examples"] == 1 and r["pseudo_examples"] == 1 for r in result.history)
    assert len(snapshots) == 4
    assert any(not torch.equal(snapshots[0][k], snapshots[2][k]) for k in snapshots[0])


def test_novel_hypothesis_interleaves_verified_outcome_with_imitation(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    # Observed examples have raw q=3. A new hypothesis need not have a
    # corresponding real graph: the evaluator can score actual alternatives.
    hypothesis = np.array([[2.9]], dtype=np.float32)
    assert not np.any(np.isclose(next(replay()).q.numpy() * 3, hypothesis[0]))

    def independent_error(q, candidates):
        return [abs(max(dict(c.graph.degree()).values()) - q[0]) for c in candidates]

    result = model.learn_from_experiments(
        hypothesis, replay, settings=settings(teacher_objective="verifier"),
        verifier=independent_error,
    )
    row, = result.examples
    assert row.accepted and row.final_error < row.initial_error
    np.testing.assert_array_equal(row.condition, hypothesis[0])
    assert all(r["real_examples"] == 1 and r["pseudo_examples"] == 1 for r in result.history)


def test_real_only_continuation_never_proposes_or_encodes(monkeypatch):
    model, replay, snapshots = fixture(monkeypatch)
    before = states(model.backbone)
    model.scorer = None
    model.domain_adapter = None
    result = model.learn_from_experiments([[3.]], replay, settings=settings(replay_fraction=1.))
    assert not snapshots and not result.examples
    assert result.statistics["optimizer_steps"] == 2
    assert all(r["real_examples"] == 2 and r["pseudo_examples"] == 0 for r in result.history)
    assert not same(model.backbone, before)


def test_verifier_rejects_a_proxy_improvement_and_leaves_proposer_alone(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    before = states(model.backbone)

    def independent_verifier(q, candidates):
        # Lower is better; it disagrees with model.scorer.
        return [max(dict(c.graph.degree()).values()) for c in candidates]

    result = model.learn_from_experiments([[3.]], replay, settings=settings(), verifier=independent_verifier)
    row, = result.examples
    assert row.initial_score == 1 and row.final_score == 0
    assert row.initial_error == 2 and row.final_error == 3
    assert not row.accepted
    assert not model.domain_adapter.calls
    assert result.statistics["optimizer_steps"] == 0
    assert same(model.backbone, before)


def test_feasibility_is_required_for_teacher_but_not_measured_baseline(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    result = model.learn_from_experiments(
        [[3.]], replay, settings=settings(),
        candidate_filter=lambda graphs: np.asarray([max(dict(g.degree()).values()) == 3 for g in graphs]),
    )
    row, = result.examples
    assert not row.initial_feasible and row.final_feasible and row.accepted
    model, replay, _ = fixture(monkeypatch)
    result = model.learn_from_experiments(
        [[3.]], replay, settings=settings(),
        candidate_filter=lambda graphs: np.zeros(len(graphs), dtype=bool),
    )
    row, = result.examples
    assert not row.initial_feasible and not row.final_feasible and not row.accepted
    assert result.statistics["optimizer_steps"] == 0


def test_local_teacher_respects_budget_counts_and_improves_actual_graph(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    result = model.learn_from_experiments([[3.]], replay, settings=settings(teacher_draws=1, search_budget=12))
    row, = result.examples
    assert row.accepted and row.gain == 1
    assert row.final.graph.number_of_edges() == row.initial.graph.number_of_edges() == 3
    assert len(row.final.graph) == len(row.initial.graph) == 4
    assert nx.is_connected(row.final.graph)
    assert 1 < row.teacher_graph_evaluations <= 13
    assert 1 < row.teacher_attempts <= 121


def test_validation_can_restore_initial_step_and_patience_requires_validation(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    before = states(model.backbone)
    real_joint_training_loss = __import__("nodefield.training.experimental_learning", fromlist=["joint_training_loss"])
    old = real_joint_training_loss.joint_training_loss
    seen = []

    def controlled(*args, **kwargs):
        result = old(*args, **kwargs)
        if not torch.is_grad_enabled():
            seen.append(True)
            # Validation monotonically worsens after stage zero.
            return replace(result, total=result.total.new_tensor(float(len(seen))))
        return result

    monkeypatch.setattr(real_joint_training_loss, "joint_training_loss", controlled)
    result = model.learn_from_experiments([[3.]], replay, settings=settings(validation_interval=1, patience=1),
                           validation_batches=replay)
    stage, = result.rounds
    assert stage.optimizer_steps == 1 and stage.best_step == 0 and stage.restored_best
    assert same(model.backbone, before)
    with pytest.raises(ValueError, match="validation_batches"):
        model.learn_from_experiments([[3.]], replay, settings=settings(patience=2))


def test_no_synthetic_examples_on_failed_first_decode_or_too_small_gain(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    before = states(model.backbone)
    model.decoder = lambda p: None
    result = model.learn_from_experiments([[3.]], replay, settings=settings())
    row, = result.examples
    assert row.initial is row.final is None and not row.accepted
    assert result.statistics["decoded"] == 0
    assert same(model.backbone, before)
    model, replay, _ = fixture(monkeypatch)
    result = model.learn_from_experiments([[3.]], replay, settings=settings(min_gain=1.))
    assert not result.examples[0].accepted


@pytest.mark.parametrize("kwargs", [
    {"rounds": 0}, {"teacher_draws": 0}, {"search_budget": -1}, {"steps_per_round": 0},
    {"replay_fraction": 0.}, {"replay_fraction": 1.1}, {"batch_size": 1},
    {"min_gain": float("nan")}, {"max_teacher_error": float("inf")},
])
def test_invalid_schedule_rejected(kwargs):
    with pytest.raises(ValueError):
        ExperimentalLearningSettings(**kwargs)


def test_cached_teacher_reuse_rechecks_scores_and_obeys_stricter_threshold(monkeypatch):
    baseline, replay, _ = fixture(monkeypatch)
    q = np.array([[3.]], dtype=np.float32)
    original = baseline.learn_from_experiments(q, replay, settings=settings())
    student, replay, snapshots = fixture(monkeypatch)
    result = student.learn_from_experiments(q, replay, settings=settings(), cached_examples=original.examples)
    assert not snapshots
    assert result.rounds[0].cached_teacher
    assert result.statistics["accepted"] == 1
    assert result.statistics["teacher_attempts"] == 0
    assert result.statistics["teacher_graph_evaluations"] == 2
    assert result.statistics["optimizer_steps"] == 2
    student, replay, snapshots = fixture(monkeypatch)
    result = student.learn_from_experiments(q, replay, settings=settings(min_gain=1.), cached_examples=original.examples)
    assert not snapshots and not result.examples[0].accepted
    assert result.statistics["optimizer_steps"] == 0
    with pytest.raises(ValueError, match="condition order"):
        student.learn_from_experiments([[2.]], replay, settings=settings(), cached_examples=original.examples)
    with pytest.raises(ValueError, match="single"):
        student.learn_from_experiments(q, replay, settings=settings(rounds=2), cached_examples=original.examples)


def test_paired_preference_matches_each_actual_graph_independently(monkeypatch):
    from nodefield.training.experimental_learning import matched_preference_loss
    baseline, replay, _ = fixture(monkeypatch)
    result = baseline.learn_from_experiments([[3.]], replay, settings=settings())
    teacher = encode_teacher_batch(baseline, result.examples)
    initial = encode_teacher_batch(baseline, result.examples, initial=True)
    # An exact teacher receives no penalty, while an exact inferior
    # predecessor incurs the requested ranking margin.
    good = matched_preference_loss(teacher.nodes, teacher.mask, teacher, initial, margin=.05)
    bad = matched_preference_loss(initial.nodes, initial.mask, teacher, initial, margin=.05)
    assert good == 0 and bad > .05
    order = torch.tensor([3, 0, 2, 1])
    shuffled = replace(initial, nodes=initial.nodes[:, order], labels=initial.labels[:, order],
                       adjacency=initial.adjacency[:, order][:, :, order])
    assert torch.equal(bad, matched_preference_loss(initial.nodes, initial.mask, teacher, shuffled, margin=.05))
    nodes = initial.nodes.clone().requires_grad_(True)
    rank = matched_preference_loss(nodes, initial.mask, teacher, initial, margin=.05)
    rank.backward()
    assert nodes.grad is not None and nodes.grad.norm() > 0

    student, replay, snapshots = fixture(monkeypatch)
    fitted = student.learn_from_experiments([[3.]], replay, settings=settings(preference_weight=.4),
                             cached_examples=result.examples)
    assert fitted.rounds[0].optimizer_steps == 2 and not snapshots
    assert all(r["preference_loss"] is not None for r in fitted.history)
    for row in fitted.history:
        assert row["pseudo_loss"] == pytest.approx(row["imitation_loss"] + .4 * row["preference_loss"])


def test_decoder_alignment_optimizes_latent_only_and_preserves_actual_graph(monkeypatch):
    from nodefield.training.experimental_learning import align_teacher_targets
    baseline, replay, _ = fixture(monkeypatch)
    result = baseline.learn_from_experiments([[3.]], replay, settings=settings())
    teacher = encode_teacher_batch(baseline, result.examples)
    before = states(baseline.head)
    backbone_before = states(baseline.backbone)
    cfg = settings(teacher_alignment_steps=8, teacher_alignment_lr=.03,
                   teacher_alignment_anchor=.2, teacher_alignment_radius=.1)
    aligned, report = align_teacher_targets(baseline, teacher, cfg)
    assert same(baseline.head, before) and same(baseline.backbone, backbone_before)
    assert torch.equal(teacher.q, aligned.q)
    assert torch.equal(teacher.labels, aligned.labels)
    assert torch.equal(teacher.adjacency, aligned.adjacency)
    assert report.final_graph_loss < report.initial_graph_loss
    assert 0 < report.rms_shift <= cfg.teacher_alignment_radius + 1e-6
    assert not torch.equal(teacher.nodes, aligned.nodes)

    student, replay, snapshots = fixture(monkeypatch)
    fitted = student.learn_from_experiments([[3.]], replay, settings=replace(cfg, preference_weight=.25),
                             cached_examples=result.examples)
    assert not snapshots
    stage, = fitted.rounds
    assert stage.alignment_final_graph_loss < stage.alignment_initial_graph_loss
    assert stage.optimizer_steps == 2


def test_alignment_keeps_exact_sum_and_active_mask(monkeypatch):
    from nodefield.context.context_reconstruction import ContextReconstruction, ContextReconstructionSettings
    from nodefield.training.experimental_learning import align_teacher_targets
    model, replay, _ = fixture(monkeypatch)
    model.context = ContextReconstruction(ContextReconstructionSettings("sum"), local_dim=1)
    model.backbone.local_dim = 1
    batch = next(replay())
    # One wide row with a padded fourth node, explicit root-sum target.
    batch = replace(batch, node_counts=torch.tensor([4, 3]), goal=torch.tensor([[2.], [3.]]))
    cfg = settings(teacher_alignment_steps=5, teacher_alignment_radius=.1)
    aligned, report = align_teacher_targets(model, batch, cfg)
    torch.testing.assert_close((aligned.nodes[..., 1:] * aligned.mask[..., None]).sum(1), batch.goal)
    assert torch.count_nonzero(aligned.nodes[~aligned.mask]) == 0
    assert report.final_graph_loss <= report.initial_graph_loss


def test_cached_source_digest_and_reverse_eval_modes(monkeypatch):
    from nodefield.context.context_reconstruction import (
        ContextReconstruction, ContextReconstructionSettings, LinearContextEstimator,
    )
    baseline, replay, _ = fixture(monkeypatch)
    result = baseline.learn_from_experiments([[3.]], replay, settings=settings())
    assert result.examples[0].source_digest
    student, replay, _ = fixture(monkeypatch)
    with torch.no_grad():
        next(student.backbone.parameters()).add_(.1)
    with pytest.raises(ValueError, match="Cached teacher source"):
        student.learn_from_experiments([[3.]], replay, settings=settings(), cached_examples=result.examples)
    student.context = ContextReconstruction(
        ContextReconstructionSettings("linear"), LinearContextEstimator(2, 1))
    student.context.training = True
    student.context.estimators.eval()
    modes = [m.training for m in student.context.modules()]
    student.learn_from_experiments([[3.]], replay, settings=settings(replay_fraction=1.))
    assert [m.training for m in student.context.modules()] == modes


def test_parallel_teacher_uses_same_ordered_seeds_and_acceptance(monkeypatch):
    q = np.full((4, 1), 3., dtype=np.float32)
    model, replay, _ = fixture(monkeypatch)
    cfg = settings(teacher_draws=1, search_budget=12, batch_size=4)
    serial = model.learn_from_experiments(q, replay, settings=cfg)
    model, replay, _ = fixture(monkeypatch)
    parallel = model.learn_from_experiments(q, replay, settings=replace(cfg, teacher_workers=2))
    assert [e.query for e in parallel.examples] == list(range(len(q)))
    assert [e.accepted for e in serial.examples] == [e.accepted for e in parallel.examples]
    assert [e.initial_error for e in serial.examples] == [e.initial_error for e in parallel.examples]
    assert [e.final_error for e in serial.examples] == [e.final_error for e in parallel.examples]
    assert [e.teacher_attempts for e in serial.examples] == [e.teacher_attempts for e in parallel.examples]
    assert serial.statistics["optimizer_steps"] == parallel.statistics["optimizer_steps"]
    for a, b in zip(serial.examples, parallel.examples):
        assert nx.is_isomorphic(a.final.graph, b.final.graph)


def test_verifier_objective_can_improve_independent_error_when_readout_disagrees(monkeypatch):
    model, replay, _ = fixture(monkeypatch)
    # Readout likes a path; a training-side verifier wants the star.
    # Initial path scores 0 under readout; the independent error is 1.
    model.scorer = lambda q, cs: [max(dict(c.graph.degree()).values()) - 2 for c in cs]
    verifier = lambda q, cs: [3 - max(dict(c.graph.degree()).values()) for c in cs]
    cfg = settings(teacher_draws=1, search_budget=12, teacher_objective="verifier")
    result = model.learn_from_experiments([[3.]], replay, settings=cfg, verifier=verifier)
    row, = result.examples
    assert row.accepted and row.teacher_objective == "verifier"
    assert row.initial_error == 1 and row.final_error == 0
    assert row.initial_score == 0 and row.final_score == 1
    assert row.verifier_evaluations == row.teacher_graph_evaluations
    assert row.readout_evaluations == 2
    assert result.statistics["optimizer_steps"] == 2

    student, replay, _ = fixture(monkeypatch)
    student.scorer = model.scorer
    cached = student.learn_from_experiments([[3.]], replay, settings=cfg, verifier=verifier, cached_examples=result.examples)
    assert cached.examples[0].accepted and cached.examples[0].teacher_attempts == 0
    with pytest.raises(ValueError, match="requires an external verifier"):
        student.learn_from_experiments([[3.]], replay, settings=cfg)


def test_optional_untyped_teacher_relabels_without_changing_graph_counts(monkeypatch):
    from nodefield.optimization.spaces import LabelledGraphSpace
    model, replay, _ = fixture(monkeypatch)
    model.head = TypedGraphHead(2, 1, hidden_dim=8, layers=1, heads=2, n_labels=2, n_edge_types=1)
    model.domain_adapter.optimization_space = lambda m, seeds, cfg: LabelledGraphSpace(
        m, seeds, cfg, node_labels=(0, 1), edge_labels=(0,))
    model.scorer = lambda q, cs: [sum(d["label"]==0 for _, d in c.graph.nodes(data=True)) for c in cs]
    before = states(model.backbone)
    cfg = settings(teacher_draws=1, search_budget=24)
    fixed = model.learn_from_experiments([[3.]], replay, settings=cfg)
    assert not fixed.examples[0].accepted and same(model.backbone, before)
    flexible = model.learn_from_experiments([[3.]], replay, settings=replace(cfg, teacher_relabel_nodes=True))
    row, = flexible.examples
    assert row.accepted and row.gain > 0
    assert len(row.initial.graph) == len(row.final.graph) == 4
    assert row.final.graph.number_of_edges() == row.initial.graph.number_of_edges() == 3
    assert nx.is_connected(row.final.graph)
    model.backbone.n_types = 2
    with pytest.raises(ValueError, match="untyped"):
       model.learn_from_experiments([[3.]], replay, settings=replace(cfg, teacher_relabel_nodes=True))


def test_feasibility_guidance_rechecks_localized_experiments_and_cache(monkeypatch):
    from nodefield import FeasibilityGuidance
    from nodefield.optimization.spaces import LabelledGraphSpace

    class Estimator:
        def node_violations(self, graphs):
            return [np.array([[float(degree == 2)] for _, degree in g.degree()]) for g in graphs]
        def predict(self, graphs):
            return np.array([not x.any() for x in self.node_violations(graphs)])

    model, replay, _ = fixture(monkeypatch)
    model.domain_adapter.feasibility_estimator = Estimator()
    model.domain_adapter.optimization_space = lambda m, seeds, cfg: LabelledGraphSpace(m,seeds,cfg)
    cfg = settings(teacher_draws=1, search_budget=16, feasibility_guidance=FeasibilityGuidance(mode="local"))
    result = model.learn_from_experiments([[3.]], replay, settings=cfg, use_feasibility=True)
    row, = result.examples
    assert row.initial_violations == 2
    assert row.final_violations == 0
    assert row.accepted and row.final_feasible and not row.initial_feasible
    assert row.final_fidelity < row.initial_fidelity
    assert row.teacher_graph_evaluations <= 17
    assert model.feasibility_estimator.predict([row.final.graph])[0]
    assert nx.is_isomorphic(row.final.graph, graph(True))
    assert result.statistics["optimizer_steps"] == 2

    student, replay, _ = fixture(monkeypatch)
    student.domain_adapter.feasibility_estimator = Estimator()
    student.domain_adapter.optimization_space = lambda m, seeds, cfg: LabelledGraphSpace(m,seeds,cfg)
    replayed = student.learn_from_experiments([[3.]], replay, settings=cfg, use_feasibility=True,
                                             cached_examples=result.examples)
    assert replayed.examples[0].accepted and replayed.examples[0].teacher_attempts == 0
    assert replayed.examples[0].final_violations == 0
    from dataclasses import asdict
    assert ExperimentalLearningSettings(**asdict(cfg)) == cfg


def test_local_preference_measured_risk_follows_permutation(monkeypatch):
    from nodefield.training.experimental_learning_student import matched_local_preference_loss
    model, replay, _ = fixture(monkeypatch)
    real = next(replay())
    initial = replace(real, nodes=real.nodes.clone())
    improved = replace(real, nodes=real.nodes + .2)
    nodes = real.nodes.clone().requires_grad_()
    weights = torch.tensor([[0.,1.,2.,0.], [0.,0.,0.,0.]])
    mask = real.mask
    loss = matched_local_preference_loss(nodes, mask, improved, initial, weights)
    assert loss > 0
    loss.backward()
    assert torch.isfinite(nodes.grad).all()
    assert torch.count_nonzero(nodes.grad[1]) == 0
    order = torch.tensor([2,0,3,1])
    permuted = replace(initial, nodes=initial.nodes[:,order], labels=initial.labels[:,order],
                       adjacency=initial.adjacency[:,order][:,:,order])
    same_loss = matched_local_preference_loss(nodes.detach(), mask, improved, permuted, weights[:,order])
    torch.testing.assert_close(loss.detach(), same_loss)
    assert matched_local_preference_loss(nodes.detach(), mask, improved, initial, torch.zeros_like(weights)) == 0


def test_experimental_discovery_can_be_learned_under_its_observed_condition(monkeypatch):
    model,replay,_=fixture(monkeypatch)
    q=np.array([[2.9]],dtype=np.float32)
    cfg=settings(achieved_fraction=1.)
    with pytest.raises(ValueError,match="external condition_observer"):
        model.learn_from_experiments(q,replay,settings=cfg)
    observed=lambda gs:np.array([[max(dict(g.degree()).values())] for g in gs],dtype=np.float32)
    result=model.learn_from_experiments(q,replay,settings=cfg,condition_observer=observed)
    row,=result.examples
    assert row.accepted
    np.testing.assert_array_equal(row.condition,q[0])
    np.testing.assert_array_equal(row.training_condition,np.array([3.],np.float32))
    np.testing.assert_array_equal(model.domain_adapter.calls[-1][1],np.array([[3.]],np.float32))
    assert result.statistics['achieved_examples']==1
    with pytest.raises(ValueError,match="same-request preference"):
        settings(achieved_fraction=.5,preference_weight=.2)


def test_feasibility_guidance_accepts_independent_condition_fidelity(monkeypatch):
    from nodefield import FeasibilityGuidance
    from nodefield.optimization.spaces import LabelledGraphSpace
    class Estimator:
        def node_violations(self, graphs):
            return [np.array([[float(degree == 2)] for _,degree in g.degree()]) for g in graphs]
        def predict(self, graphs):
            return np.array([not x.any() for x in self.node_violations(graphs)])
    model,replay,_=fixture(monkeypatch)
    model.domain_adapter.feasibility_estimator=Estimator()
    model.domain_adapter.optimization_space=lambda m,seeds,cfg:LabelledGraphSpace(m,seeds,cfg)
    # The external fidelity evaluator prefers the star; the learned scorer doesn't.
    model.scorer=lambda q,cs:[max(dict(c.graph.degree()).values())-2 for c in cs]
    verifier=lambda q,cs:[3-max(dict(c.graph.degree()).values()) for c in cs]
    cfg=settings(teacher_draws=1,search_budget=16,teacher_objective="verifier",
                 feasibility_guidance=FeasibilityGuidance(mode="local"))
    row,=model.learn_from_experiments([[3.]],replay,settings=cfg,verifier=verifier).examples
    assert row.accepted and row.final_fidelity==0 and row.initial_fidelity==1
    assert row.final_score>row.initial_score
    assert row.final_violations==0
