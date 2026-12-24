"""Replay actual stored models through the single public NodeField API."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from nodefield.utils.artifact_io import load_trusted_artifact
from nodefield.context.context_reconstruction import (
    ContextReconstruction,
    ContextReconstructionSettings,
)
from nodefield.context.condition_feedback import ConditionFeedback
from nodefield.domains.artificial.adapter import ArtificialRequestPlanner, GenericTypedDecoder
from nodefield.domains.molecular.adapter import MolecularRequestPlanner, MolecularDecoder
from nodefield.pipeline import NodeField, PipelineSettings, GenerationSettings
from nodefield.reconstruction.pipeline_feedback import ReembeddingScorer, DenoisingRefiner
from nodefield.reconstruction.graph_denoiser import ConditionalGraphDenoiser
from nodefield.experiments.artificial.artificial_joint_set_generator import load_models
from nodefield.experiments.artificial.artificial_joint_data import encode_graphs
from nodefield.experiments.artificial.evaluate_node_set_guidance import load_est
from nodefield.experiments.artificial.artificial_joint_metrics import score_graph
from nodefield.experiments.molecular.molecular_size_scaling_pipeline import (
    load_pipeline,
    make_inputs,
    ROOT,
    SOURCE,
    SCALERS,
)


def _graph_arrays(g):
    labels = np.array([g.nodes[i]["label"] for i in range(len(g))])
    a = np.zeros((len(g), len(g)), dtype=int)
    for i, j, d in g.edges(data=True):
        a[i, j] = a[j, i] = d["label"] + 1
    return labels, a


def replay_pretrained(root: Path):
    """Four fixed held-out conditions per domain; no reference passed to generation."""
    root = Path(root)
    torch.set_num_threads(1)
    r = root / ".artifacts/artificial_joint_set/factorial_reverse"
    net, head = load_models(
        r / "node_condition_auxiliary", "aux_0.005", head_variant="generic_head_aux_adapted"
    )
    models = [load_est(p) for p in sorted((r / "node_set_condition").glob("estimator*.pt"))]
    ctx = ContextReconstruction(ContextReconstructionSettings("nonlinear"), models)
    with (r / "representation.pkl").open("rb") as f:
        rep = load_trusted_artifact(f)
    enc = lambda gs: np.asarray(encode_graphs(rep, gs))
    scorer = ReembeddingScorer(
        lambda q, n: ConditionFeedback([ctx.feedback_term(q)]), embeddings=enc
    )
    decoder = GenericTypedDecoder()
    ck = torch.load(
        r / "graph_denoising/distilled_step800.pt", map_location="cpu", weights_only=True
    )
    den = ConditionalGraphDenoiser(**ck["config"])
    den.load_state_dict(ck["state"])
    artificial = NodeField(
        net.set_model,
        head,
        planner=ArtificialRequestPlanner(),
        decoder=decoder,
        settings=PipelineSettings(generation=GenerationSettings(draws=4, refine_rounds=2)),
        context=ctx,
        scorer=scorer,
        refiner=DenoisingRefiner(den, enc, _graph_arrays, decoder, scorer),
        condition_scale=net.q_scale,
    )
    with np.load(r / "fresh.npz") as d:
        aq = np.unique(d["q"], axis=0)[:4]
    ac = artificial.generate(aq)
    a_scores = [score_graph(q, c.graph) for q, c in zip(aq, ac)]
    ev, inv, net, head, scale, bias, qscale, dev = load_pipeline(
        root / ROOT / "packed_100k_model",
        "joint_set_realizable.pt",
        source=root / SOURCE,
        scalers=root / SCALERS,
    )
    with (root / ROOT / "throughput_100k_model/proposal-packets.pkl").open("rb") as f:
        requests = load_trusted_artifact(f)
    mq = np.stack([p["q"] for p, _, _ in requests["tasks"][:4]])
    planner = MolecularRequestPlanner(lambda q: make_inputs(ev, inv, net, q))
    molecular = NodeField(
        net,
        head,
        planner=planner,
        decoder=MolecularDecoder(),
        condition_scale=qscale,
        head_transform=lambda z: z * scale + bias,
    )
    mc = molecular.generate(mq)
    return dict(
        artificial=ac,
        artificial_conditions=aq,
        artificial_scores=a_scores,
        molecular=mc,
        molecular_conditions=mq,
    )
