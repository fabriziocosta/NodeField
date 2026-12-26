"""One repeatable experiment protocol for any graph domain.

Train/held-out factories are separate. Representation fitting, inventory and
reverse-map calibration receive training data only. The generation pipeline
receives only the requested condition vectors.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Protocol
import hashlib
import json
import time
import uuid

import networkx as nx
import numpy as np
import torch

from nodefield.context.context_reconstruction import ContextReconstruction, ContextReconstructionSettings, LinearContextEstimator
from nodefield.context.node_set_condition import NodeSetConditionEstimator
from nodefield.generation.joint_set import ConditionalJointSet, slot_labels
from nodefield.pipeline import NodeField
from nodefield.settings import PipelineSettings, TrainingSettings, GenerationSettings
from nodefield.contracts import EncodedBatch, GraphCandidate
from nodefield.reconstruction.typed_graph_head import TypedGraphHead
from nodefield.utils.artifact_io import load_trusted_artifact


@dataclass(frozen=True)
class ExperimentConfig:
    """Model and resource settings; not a domain-specific program."""
    name: str
    capacity: int = 40
    embedding_dim: int = 32
    width: int = 96
    layers: int = 3
    heads: int = 4
    batch_size: int = 64
    representation_examples: int = 2048
    reverse_steps: int = 400
    context_mode: str = "nonlinear"
    seed: int = 914
    device: str = "cpu"
    cache_encoded: bool = False
    training: TrainingSettings = field(default_factory=TrainingSettings)
    generation: GenerationSettings = field(default_factory=GenerationSettings)

    def __post_init__(self):
        if min(self.capacity,self.embedding_dim,self.batch_size,self.representation_examples)<1:
            raise ValueError("Invalid experiment capacity or batch size")
        if self.context_mode not in ("sum","linear","nonlinear"):
            raise ValueError("Choose sum, linear, or nonlinear context reconstruction")


@dataclass(frozen=True)
class Corpus:
    """Repeatable train and held-out factories, with provenance."""
    train: Callable[[], Iterable[Any]]
    heldout: Callable[[], Iterable[Any]]
    provenance: dict
    validation: Callable[[], Iterable[Any]] | None = None


@dataclass(frozen=True)
class EncodedGraph:
    condition: np.ndarray
    nodes: np.ndarray
    labels: np.ndarray
    adjacency: np.ndarray


class Domain(Protocol):
    """Only the domain sees graph semantics and fitted representations."""
    node_dim: int
    condition_dim: int
    local_dim: int
    n_labels: int
    n_edge_types: int
    q_scale: np.ndarray
    def fit(self, examples: Sequence[Any], config: ExperimentConfig) -> Any: ...
    def encode(self, examples: Sequence[Any]) -> list[EncodedGraph]: ...
    def conditions(self, examples: Sequence[Any]) -> np.ndarray: ...
    def plan(self, q: np.ndarray): ...
    def decoder(self, proposal): ...
    def evaluate(self, q: np.ndarray, candidate: GraphCandidate | None) -> dict: ...
    def embeddings(self, graphs: Sequence[nx.Graph]) -> np.ndarray: ...
    def scorer(self, context: ContextReconstruction): ...


def _chunks(values, size):
    iterator=iter(values)
    while batch:=list(islice(iterator,size)):
        yield batch


def _batch(domain: Domain, examples, config: ExperimentConfig, *, raw=None):
    records=domain.encode(examples) if raw is None else raw
    q=np.stack([r.condition for r in records]).astype(np.float32)
    training_plan=getattr(domain.plan,"training_plan",None)
    plan=(training_plan(q,[len(r.nodes) for r in records],
                       [np.count_nonzero(np.triu(r.adjacency,1)) for r in records])
          if callable(training_plan) else domain.plan(q))
    n=np.asarray(plan.node_counts,int);e=np.asarray(plan.edge_counts,int)
    if n.max()>config.capacity:
        raise ValueError("Training graph exceeds configured capacity")
    counts=np.asarray(plan.inventory if plan.inventory is not None else n[:,None],int)
    width=int(n.max())
    x=np.zeros((len(q),width,domain.node_dim),np.float32)
    labels=np.zeros((len(q),width),np.int64)
    adj=np.zeros((len(q),width,width),np.int64)
    for i,(r,k) in enumerate(zip(records,n)):
        if not np.isfinite(r.nodes).all() or not np.isfinite(r.condition).all():
            raise ValueError("Encoded graph contains non-finite coordinates")
        if len(r.nodes)!=k or np.count_nonzero(np.triu(r.adjacency,1))!=e[i]:
            raise ValueError("Condition inventory disagrees with the encoded training graph")
        x[i,:k]=r.nodes;labels[i,:k]=r.labels;adj[i,:k,:k]=r.adjacency
    def tensor(v,dtype=None):
        return torch.as_tensor(v,device=config.device,dtype=dtype)
    return EncodedBatch(tensor(q/domain.q_scale),tensor(x),tensor(labels),tensor(adj),
        tensor(n,torch.long),tensor(e,torch.float32),tensor(counts,torch.float32),
        tensor(slot_labels(counts,width),torch.long),
        goal=None if plan.additive_goal is None else tensor(plan.additive_goal,torch.float32),
        reverse_target=tensor(plan.additive_goal if config.context_mode=="sum" else q),
        raw_condition=tensor(q))


def _fit_context(domain, warmup_batch, config, *, verbose=0):
    settings=ContextReconstructionSettings(config.context_mode)
    if config.context_mode=="sum":
        if warmup_batch.goal is None:
            raise ValueError("The sum map needs explicit additive coordinates")
        return ContextReconstruction(settings,local_dim=domain.local_dim)
    q=warmup_batch.reverse_target;x=warmup_batch.nodes;mask=warmup_batch.mask
    if config.context_mode=="linear":
        model=LinearContextEstimator(domain.node_dim,domain.condition_dim).to(config.device)
        model.fit(x,mask,q,alpha=1.)
    else:
        model=NodeSetConditionEstimator(domain.node_dim,domain.condition_dim,
            width=config.width,layers=1,heads=config.heads).to(config.device)
        model.fit_normalizers(x,mask,q)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        generator=np.random.default_rng(config.seed)
        from tqdm.auto import tqdm
        for _ in tqdm(range(config.reverse_steps), desc="Train set-to-context network",
                      unit="step", disable=not verbose):
            idx=generator.choice(len(q),min(config.batch_size,len(q)),replace=False)
            ix=torch.as_tensor(idx,device=config.device)
            loss=((model(x[ix],mask[ix])-q[ix])/model.q_std).square().mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    return ContextReconstruction(settings,model)


@dataclass
class FittedExperiment:
    config: ExperimentConfig
    domain: Domain
    field: NodeField
    training_history: list[dict] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    training_seconds: float = 0.

    @classmethod
    def fit(cls, domain, corpus: Corpus, config: ExperimentConfig):
        """Fit the representation and shared conditional graph model."""
        model, _, _ = train_experiment(domain, corpus, config)
        return model

    def save(self, root, *, metrics=None):
        """Persist the trained model and its split metadata, independently of generation."""
        if metrics is None:
            metrics = {"rows": [], "requests": 0, "decoded": 0, "generation_seconds": 0.}
        return save_run(root, self, self.training_history, metrics,
                        self.provenance, self.training_seconds)

    @classmethod
    def load(cls, path):
        """Reload a trusted model and its saved training metadata."""
        return load_run(path)

    def generate(self,conditions, *, seed=None):
        return self.field.generate(conditions, seed=seed)

    def evaluate(self, examples, *, seed=None):
        return self.evaluate_conditions(self.domain.conditions(examples), seed=seed)

    def evaluate_conditions(self, conditions, *, seed=None):
        """Generate and score using only numeric conditioning requests."""
        q=np.atleast_2d(np.asarray(conditions, dtype=np.float32))
        start=time.perf_counter()
        candidates=self.generate(q, seed=seed)
        elapsed=time.perf_counter()-start
        return evaluate_candidates(self.domain, q, candidates, elapsed),candidates


def evaluate_candidates(domain, q, candidates, elapsed):
    """Report on already generated candidates without generating again."""
    q=np.atleast_2d(np.asarray(q,dtype=np.float32))
    if len(q)!=len(candidates):
        raise ValueError("Conditions and candidates must align")
    rows=[]
    for i,(condition,candidate) in enumerate(zip(q,candidates)):
        row=dict(query=i,condition=condition.tolist(),decoded=candidate is not None,
                 **domain.evaluate(condition,candidate))
        if candidate is not None:
            row["nodes"]=[[int(u),dict(d)] for u,d in candidate.graph.nodes(data=True)]
            row["edges"]=[[int(u),int(v),dict(d)] for u,v,d in candidate.graph.edges(data=True)]
        rows.append(row)
    return {"rows":rows,"requests":len(rows),"decoded":sum(r["decoded"] for r in rows),
            "generation_seconds":elapsed}


def prepare_experiment(domain,corpus: Corpus,config: ExperimentConfig, *, verbose=0):
    """Build the actual NodeField and a repeatable encoded batch factory."""
    from tqdm.auto import tqdm
    torch.manual_seed(config.seed)
    train_stream = iter(corpus.train())
    known_count = corpus.provenance.get("train_count")
    warmup_total = (config.representation_examples if known_count is None
                    else min(config.representation_examples, known_count))
    warmup=list(tqdm(islice(train_stream,config.representation_examples),
                     total=warmup_total, desc="Sample representation-fit graphs",
                     unit="graph", disable=not verbose))
    if len(warmup)<2:raise ValueError("Need at least two training graphs")
    transform = getattr(domain, "node_transformer", None)
    show_progress = getattr(domain, "preparation_progress", None)
    if not callable(show_progress):
        show_progress = getattr(transform, "preparation_progress", None)
    scope = show_progress(verbose) if callable(show_progress) else nullcontext()
    if verbose:
        tqdm.write(f"Fit node representation on {len(warmup):,} training graphs")
    with scope:
        domain.fit(warmup,config)
        fit_planner = getattr(domain, "fit_request_planner", None)
        if getattr(domain, "learned_planner", False) and callable(fit_planner):
            fit_planner(corpus.train(), config, verbose=verbose)
        if verbose:
            tqdm.write("Encode representation-fitting examples for context reconstruction")
        warm_records = domain.encode(warmup)
        warm_batch=_batch(domain,warmup,config,raw=warm_records)
    context=_fit_context(domain,warm_batch,config,verbose=verbose)
    n_types=warm_batch.inventory.shape[-1]
    backbone=ConditionalJointSet(domain.condition_dim,domain.node_dim,
        local_dim=domain.local_dim,capacity=config.capacity,width=config.width,
        layers=config.layers,heads=config.heads,n_types=n_types,
        context_reconstruction=config.context_mode)
    head=TypedGraphHead(domain.node_dim,domain.condition_dim,hidden_dim=config.width,
        layers=max(1,config.layers-1),heads=config.heads,n_labels=domain.n_labels,
        n_edge_types=domain.n_edge_types,max_degree=min(config.capacity-1,12))
    scorer=domain.scorer(context)
    field=NodeField(backbone,head,planner=domain.plan,decoder=domain.decoder,
        settings=PipelineSettings(training=config.training,generation=config.generation),
        context=context,scorer=scorer,condition_scale=domain.q_scale,device=config.device,
        domain_adapter=domain)
    # Only training-side constraints, not held-out requests or instances.
    field._optimization_provenance = {k: corpus.provenance[k] for k in
        ("min_size", "max_size", "min_nodes", "max_nodes", "train_classes")
        if k in corpus.provenance}
    encoded = None
    if config.cache_encoded:
        encoded = []
        # The stream is the same one that supplied the representation-fit
        # examples. Reuse these already encoded rows instead of vectorizing
        # them a third time, preserving original order and batch boundaries.
        def encoded_records():
            yield from warm_records
            for examples in _chunks(train_stream, config.batch_size):
                yield from domain.encode(examples)

        with tqdm(total=corpus.provenance.get("train_count"), desc="Encode training graphs",
                  unit="graph", disable=not verbose) as progress:
            for records in _chunks(encoded_records(), config.batch_size):
                encoded.append(records)
                progress.update(len(records))
    def batches():
        if encoded is not None:
            for records in encoded:
                yield _batch(domain, None, config, raw=records)
        else:
            for examples in _chunks(corpus.train(),config.batch_size):
                yield _batch(domain,examples,config)
    return field,batches


def prepare_validation_batches(domain, corpus: Corpus, config: ExperimentConfig, *, verbose=0):
    """Encode an independent validation partition using the already-fitted domain."""
    if corpus.validation is None:
        return None
    from tqdm.auto import tqdm
    batches = []
    with tqdm(total=corpus.provenance.get("validation_count"), desc="Encode validation graphs",
              unit="graph", disable=not verbose) as progress:
        for examples in _chunks(corpus.validation(), config.batch_size):
            batches.append(_batch(domain, examples, config))
            progress.update(len(examples))
    if not batches:
        raise ValueError("No eligible validation graphs")
    corpus.provenance["validation_count"] = sum(len(batch.q) for batch in batches)
    return lambda: iter(batches)


def train_experiment(domain,corpus: Corpus,config: ExperimentConfig, *, verbose=0):
    field,batches=prepare_experiment(domain,corpus,config,verbose=verbose)
    validation_batches=prepare_validation_batches(domain,corpus,config,verbose=verbose)
    start=time.perf_counter()
    history=field.fit(batches,validation_batches=validation_batches,
                      feasibility_examples=corpus.train() if (config.generation.use_feasibility or
                          getattr(config.training, "feasibility_learning", None) is not None) else None,
                      verbose=verbose)
    seconds=time.perf_counter()-start
    return FittedExperiment(config,domain,field,history,json.loads(json.dumps(corpus.provenance)),seconds),history,seconds


def save_run(root,fit: FittedExperiment,history,metrics,provenance,training_seconds):
    run=create_run_directory(root,fit.config.name)
    fit.field.domain_adapter=fit.domain
    fit.field.save(run/"model.pkl")
    write_run_metadata(run,fit.config,history,provenance,training_seconds,metrics=metrics)
    return run


def create_run_directory(root, name):
    run=Path(root)/name/(time.strftime("%Y%m%dT%H%M%S")+"-"+uuid.uuid4().hex[:6])
    run.mkdir(parents=True,exist_ok=False)
    return run


def write_run_metadata(run,config,history,provenance,training_seconds,*,metrics=None):
    """Register an already-saved NodeField with its experiment metadata."""
    run=Path(run)
    model=run/"model.pkl"
    if metrics is None:
        metrics={"rows":[],"requests":0,"decoded":0,"generation_seconds":0.}
    manifest={"schema":1,"config":asdict(config),"dataset":provenance,
        "model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
        "training_seconds":training_seconds,"requests":metrics["requests"],
        "decoded":metrics["decoded"],"generation_seconds":metrics["generation_seconds"]}
    for name,value in (("manifest.json",manifest),("training.json",history),("evaluation.json",metrics)):
        (run/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    latest=run.parent/"latest.json"
    pending=latest.with_name(f".{run.name}.json")
    pending.write_text(json.dumps({"run":run.name})+"\n")
    pending.replace(latest)
    return run


def load_run(path):
    p=Path(path)
    if (p/"latest.json").exists():p=p/json.loads((p/"latest.json").read_text())["run"]
    manifest=json.loads((p/"manifest.json").read_text())
    model=p/"model.pkl"
    if hashlib.sha256(model.read_bytes()).hexdigest()!=manifest["model_sha256"]:
        raise ValueError("Saved experiment checksum does not match")
    with model.open("rb") as stream:fit=load_trusted_artifact(stream)
    if isinstance(fit, NodeField):
        cfg=dict(manifest["config"])
        cfg["training"]=TrainingSettings(**cfg["training"])
        cfg["generation"]=GenerationSettings(**cfg["generation"])
        fit=FittedExperiment(ExperimentConfig(**cfg),fit.domain_adapter,fit)
    if not getattr(fit, "training_history", None):
        fit.training_history=json.loads((p/"training.json").read_text())
    if not getattr(fit, "provenance", None):
        fit.provenance=manifest["dataset"]
    fit.training_seconds=manifest["training_seconds"]
    return fit


def run_experiment(domain,corpus,config,root, *, verbose=0):
    fit, _, _ = train_experiment(domain,corpus,config,verbose=verbose)
    queries=list(corpus.heldout())
    if not queries:raise ValueError("No held-out queries")
    metrics,candidates=fit.evaluate(queries)
    path=fit.save(root,metrics=metrics)
    return fit,metrics,candidates,path
