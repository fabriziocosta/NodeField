"""Matched experiments with distance-indexed AbstractGraph node-pair anchors."""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch

from nodefield import DistancePairNodeTransformer, NodeField, NodeSumCondition
from .embedding_dimension import run_arm
from .error_sources import heldout_references
from .reconstruction_supervision import saved_split
from .reporting import read_manifest


@dataclass(frozen=True)
class AnchorVariant:
    name: str
    endpoint_context: str = "label"
    max_distance: int = 6
    intervals: tuple[tuple[int,int],...] | None = None
    pair_weight: float = 1.
    pair_nbits: int = 8
    condition_sum: bool = False
    dimension: int | None = None
    node_scaling: str | None = None
    graph_weight: float | None = None
    reverse_weight: float | None = None
    temperature: float | None = None
    pair_distance_weight: float = 0.
    projection: str = "joint"
    pair_enabled: bool = True
    use_labels: bool | None = None
    use_edge_labels: bool = True
    type_weight: float | None = None
    model_width: int | None = None
    model_layers: int | None = None
    model_field_width: int | None = None
    model_field_layers: int | None = None
    field_condition_dim: int | None = None
    endpoint_rematch: bool = False
    longer_training: bool = False
    restore_best: bool = False
    stage_steps: tuple[int,int,int,int] | None = None
    usp_intervals: tuple[tuple[int,int],...] | None = None
    usp_nbits: int = 8
    usp_weight: float = 1.


MOLECULAR = (
    AnchorVariant("pairs_label", "label"),
    AnchorVariant("pairs_neighborhood", "neighborhood"),
    AnchorVariant("sum_pairs_label", "label", condition_sum=True),
)
ARTIFICIAL = (
    AnchorVariant("pairs_distance", "label"),
    AnchorVariant("pairs_neighborhood", "neighborhood"),
)


def configure_anchors(adapter, variant, *, domain):
    """Decorate existing node features without changing the feasibility policy."""
    original = adapter.node_transformer
    wrapper = original
    block_sizes=[1<<original.nbits]
    if variant.pair_enabled:
        wrapper = DistancePairNodeTransformer(original, max_distance=variant.max_distance,
            intervals=variant.intervals,pair_nbits=variant.pair_nbits, endpoint_context=variant.endpoint_context,
            use_labels=(domain=="molecular" if variant.use_labels is None else variant.use_labels),
            use_edge_labels=variant.use_edge_labels,pair_weight=variant.pair_weight)
        block_sizes.append(wrapper.pair_feature_width)
    if variant.usp_intervals is not None:
        from nodefield import OperatorBlockNodeTransformer,unlabeled_shortest_path_operators
        ops=unlabeled_shortest_path_operators(variant.usp_intervals)
        workers=getattr(original,"workers",getattr(original,"n_jobs",1))
        wrapper=OperatorBlockNodeTransformer(wrapper,ops,nbits=variant.usp_nbits,
                            weights=[variant.usp_weight]*len(ops),workers=workers)
        block_sizes.append(wrapper.operator_feature_width)
    adapter.node_transformer = wrapper
    if variant.projection=="block":
        from functools import partial
        from nodefield import BlockTruncatedSVD
        adapter.projection_factory=partial(BlockTruncatedSVD,block_sizes=tuple(block_sizes))
    elif variant.projection!="joint":
        raise ValueError("Unknown projection policy")
    if variant.condition_sum:
        adapter.condition_provider=NodeSumCondition(wrapper)
    return adapter


def run_variants(run, output, *, variants=None, seed=None, workers=3, device="mps",
                 train_limit=None, test_offset=None, test_limit=None, long_budget=None,
                 validation_limit=None):
    """Use the previous reference splits and schedules as exact comparison controls."""
    run=Path(run)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read_manifest(run)
    domain=manifest["dataset"]["domain"]
    if variants is None:variants=MOLECULAR if domain=="molecular" else ARTIFICIAL
    disjoint=domain=="artificial" and manifest["dataset"]["split"]=="condition-disjoint"
    seed=(731 if disjoint else 291) if seed is None else seed
    train_limit=(3696 if disjoint else 2048) if train_limit is None else train_limit
    test_offset=(64 if disjoint else 0) if test_offset is None else test_offset
    test_limit=(38 if disjoint else 64) if test_limit is None else test_limit
    long_budget=disjoint if long_budget is None else long_budget
    steps=dict(head_steps=800,node_steps=1600,flow_steps=1200,adapt_steps=600) if long_budget else {}
    train=saved_split(manifest,split="train",limit=train_limit)
    validation_limit=(64 if disjoint else 32) if validation_limit is None else validation_limit
    val=saved_split(manifest,split="validation",limit=validation_limit)
    test=heldout_references(manifest,limit=test_offset+test_limit,seed=291)[test_offset:]
    base=NodeField.load(run,device="cpu")
    (output/"protocol.json").write_text(json.dumps(dict(
        source=str(run.resolve()),source_sha256=manifest.get("model_sha256"),
        domain=domain,seed=seed,reference_seed=291,test_offset=test_offset,
        train_count=len(train),validation_count=len(val),test_count=len(test),
        variants=[asdict(v) for v in variants],**steps),indent=2))
    for v in variants:
        path=output/v.name
        if (path/"metrics.json").exists():continue
        if domain=="molecular":
            mode="feasibility_abstract_sum" if v.condition_sum else "feasibility_abstract"
            context="sum" if v.condition_sum else "nonlinear"
            dim=v.dimension if v.dimension is not None else (32 if v.condition_sum else 64)
        else:
            if v.condition_sum: raise ValueError("Opaque artificial conditions are held fixed")
            mode="source";context="nonlinear";dim=v.dimension or 32
        schedule=(dict(zip(("head_steps","node_steps","flow_steps","adapt_steps"),v.stage_steps))
                  if v.stage_steps is not None else dict(head_steps=800,node_steps=1600,flow_steps=1600,adapt_steps=600)
                  if v.longer_training else steps)
        print("Starting",domain,v,flush=True)
        run_arm(base,manifest,train,val,test,dimension=dim,output=path,seed=seed,
                device=device,workers=workers,representation_mode=mode,context_mode=context,
                adapter_configurator=lambda a:configure_anchors(a,v,domain=domain),
                temperature=v.temperature,graph_weight=v.graph_weight,node_scaling=v.node_scaling,
                pair_distance_weight=v.pair_distance_weight,type_weight=v.type_weight,
                model_width=v.model_width,model_layers=v.model_layers,reverse_weight=v.reverse_weight,restore_best=v.restore_best,
                model_field_width=v.model_field_width,model_field_layers=v.model_field_layers,field_condition_dim=v.field_condition_dim,endpoint_rematch=v.endpoint_rematch,
                **schedule)
        if device=="mps":torch.mps.empty_cache()


def summary(output, *, baselines=None):
    """Equal-query metrics, including comparisons to prior matched completed arms."""
    output=Path(output)
    protocol=json.loads((output/"protocol.json").read_text())
    domain=protocol["domain"]
    arms={p.parent.name:p.parent for p in output.glob("*/metrics.json")}
    arms.update({k:Path(v) for k,v in (baselines or {}).items() if (Path(v)/"metrics.json").exists()})
    rows=[]
    error="relative_l2" if domain=="molecular" else "structural_error"
    valid="valid" if domain=="molecular" else "exact"
    for variant,path in arms.items():
        row=dict(variant=variant,**json.loads((path/"metrics.json").read_text()))
        for stage,f in (("generated","test_draws.csv"),("true","test_true_nodes.csv"),("validation","validation_draws.csv")):
            table=pd.read_csv(path/f)
            means=table.groupby("query")
            for k in (error,valid,"feasible","violations","head_edge_ap","head_label_accuracy",
                      "exact_topology","decoded","relative_context_error","embedding_rmse"):
                if k in table:row[f"{stage}_{k}"]=float(means[k].mean().mean())
            row[f"{stage}_best_error"]=float(means[error].min().mean())
            row[f"{stage}_any_valid"]=float(means[valid].max().mean())
        diversity=pd.read_csv(path/"test_diversity.csv")
        row["unique_typed"]=float(diversity.unique_typed.mean())
        row["embedding_spread"]=float(diversity.embedding_spread.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def paired(output, baseline, *, metrics, variants=None, replicates=4000, seed=199):
    """Match references, not stochastic draws, in the bootstrap."""
    rng=np.random.default_rng(seed)
    control=pd.read_csv(Path(baseline)/"test_draws.csv").groupby("query")[list(metrics)].mean()
    table=[]
    for path in sorted(Path(output).glob("*/metrics.json")):
        label=path.parent.name
        if variants is not None and label not in variants:continue
        case=pd.read_csv(path.parent/"test_draws.csv").groupby("query")[list(metrics)].mean()
        for metric in metrics:
            delta=(case[metric]-control[metric]).dropna().to_numpy()
            if not len(delta):continue
            sampled=rng.choice(delta,(replicates,len(delta)),replace=True).mean(1)
            a,b=np.quantile(sampled,[.025,.975])
            table.append(dict(variant=label,metric=metric,queries=len(delta),
                              difference=delta.mean(),lower=a,upper=b))
    return pd.DataFrame(table)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--variants",nargs="+",default=None)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args();torch.set_num_threads(2)
    m=read_manifest(args.run);vs=MOLECULAR if m["dataset"]["domain"]=="molecular" else ARTIFICIAL
    if args.variants is not None:vs=tuple(v for v in vs if v.name in args.variants)
    run_variants(args.run,args.output,variants=vs,workers=args.workers)


def write_research_manifest(arm):
    """Make a completed experimental arm loadable in the standard generate NB.

    Do not alter the production run pointer or imply the selected experiment
    is a default model. Retain the source's held-out pool and explicitly record
    the actual fitted training/validation counts and separate test slice.
    """
    import hashlib
    from dataclasses import asdict
    arm=Path(arm)
    protocol=json.loads((arm.parent/"protocol.json").read_text())
    metrics=json.loads((arm/"metrics.json").read_text())
    model=NodeField.load(arm/"model.pkl",device="cpu")
    source=read_manifest(protocol["source"])
    config=json.loads((arm/"config.json").read_text())
    backbone=model.backbone.config
    anchored=getattr(model.backbone,"anchor_prior",None) is not None
    field="anchored_flow" if anchored else "flow"
    config.update(name=protocol["domain"],field_model=field,
                  flow_steps=backbone["flow_steps"],flow_solver=backbone["flow_solver"],
                  flow_temperature=backbone["flow_temperature"],
                  flow_prior="anchored" if anchored else backbone["prior_mode"],
                  generation=asdict(model.settings.generation))
    variant=next((v for v in protocol["variants"] if v["name"]==arm.name),None)
    data=dict(source["dataset"],train_count=metrics["train_count"],
        validation_count=metrics["validation_count"],evaluation_test_count=metrics["test_count"],
        node_representation=metrics["node_representation"],context_reconstruction=metrics["context_mode"],
        condition_provider=type(model.domain_adapter.condition_provider).__name__,
        feedback_mode="direct" if model.domain_adapter.condition_provider.observed else "learned",
        field_model=field,flow_prior=config["flow_prior"],flow_steps=config["flow_steps"],
        flow_solver=config["flow_solver"],flow_temperature=config["flow_temperature"],
        feasibility_filter=model.settings.generation.use_feasibility,
        feasibility_learning=False,feasibility_training_count=model.ensure_feasibility().training_count,
        head_adaptation=True,head_adaptation_steps=metrics["adaptation_updates"],
        experiment_checkpoint=True,anchor_variant=variant)
    digest=hashlib.sha256((arm/"model.pkl").read_bytes()).hexdigest()
    seconds=sum(metrics[x] for x in ("prepare_seconds","anchor_seconds","flow_seconds","adapt_seconds"))
    manifest=dict(schema=source["schema"],config=config,dataset=data,model_sha256=digest,
        training_seconds=seconds,requests=metrics["test_draws"],
        decoded=int(pd.read_csv(arm/"test_draws.csv").decoded.sum()),
        generation_seconds=metrics["test_proposal_seconds"]+metrics["test_decode_seconds"],
        research_study=dict(source=protocol["source"],source_sha256=protocol["source_sha256"],
                            test_offset=protocol["test_offset"],reference_seed=protocol["reference_seed"],
                            metrics=metrics))
    (arm/"manifest.json").write_text(json.dumps(manifest,indent=2))
    return manifest
