"""Matched embedding-dimension experiments on the full anchored-flow workflow."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import argparse
import json

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, vstack

from nodefield import NodeField
from nodefield.training.prepare import Corpus, ExperimentConfig, prepare_experiment, prepare_validation_batches
from nodefield.generation.feasibility_repair import FeasibilityRepair

from .error_sources import graph_row, heldout_references, proposal_from_truth
from .flow_study import evaluate_draws
from .reconstruction_supervision import saved_split
from .reporting import read_manifest


def _energy(svd, rows):
    """Fraction of raw squared feature norm preserved by the orthogonal projection."""
    rows = csr_matrix(rows)
    numerator = float(np.square(svd.transform(rows)).sum(dtype=np.float64))
    denominator = float(rows.multiply(rows).sum())
    return numerator / max(denominator, 1e-12)


def _pair_projection_metrics(projection, rows, transformer):
    from nodefield import DistancePairNodeTransformer,OperatorBlockNodeTransformer
    blocks=[]
    stop=rows.shape[1]
    if isinstance(transformer,OperatorBlockNodeTransformer):
        blocks.append(("operator",stop-transformer.operator_feature_width,stop))
        stop-=transformer.operator_feature_width
        transformer=transformer.node_transformer
    if isinstance(transformer,DistancePairNodeTransformer):
        blocks.append(("pairs",stop-transformer.pair_feature_width,stop))
        stop-=transformer.pair_feature_width
    if not blocks:return {}
    blocks.append(("base",0,stop))
    components=projection.components_
    embedded=projection.transform(rows)
    result={}
    for name,lo,hi in blocks:
        actual=rows[:,lo:hi].tocoo()
        reconstruction=embedded@components[:,lo:hi]
        raw_energy=float(actual.multiply(actual).sum())
        error=raw_energy+float(np.square(reconstruction).sum(dtype=np.float64))
        error-=2*float(np.sum(actual.data*reconstruction[actual.row,actual.col],dtype=np.float64))
        result[f"{name}_energy_retained"]=1-error/max(raw_energy,1e-12)
        result[f"{'pair' if name=='pairs' else name}_basis_share"]=float(np.square(components[:,lo:hi]).sum()/len(components))
    return result


def representation_metrics(adapter, examples):
    graphs = adapter.graphs(examples)
    if hasattr(adapter.kernel,"root_svd"):
        _, roots = adapter.kernel.raw_local_and_root_rows(graphs)
        nodes = vstack(roots)
        sums = vstack([csr_matrix(r.sum(axis=0)) for r in roots])
        return dict(node_energy=_energy(adapter.kernel.local_svd, nodes),
                    graph_energy=_energy(adapter.kernel.root_svd, sums),
                    node_explained_variance=float(adapter.kernel.local_svd.explained_variance_ratio_.sum()),
                    graph_explained_variance=float(adapter.kernel.root_svd.explained_variance_ratio_.sum()),
                    **_pair_projection_metrics(adapter.kernel.local_svd,nodes,adapter.kernel.local_kernel))
    nodes = vstack([csr_matrix(r) for r in adapter.kernel.transform(graphs)])
    return dict(node_energy=_energy(adapter.svd, nodes),
                node_explained_variance=float(adapter.svd.explained_variance_ratio_.sum()),
                **_pair_projection_metrics(adapter.svd,nodes,adapter.kernel))


def true_embedding_rows(model, references, *, seed):
    """Bypass field, not graph head: actual embeddings and observed totals."""
    adapter = model.domain_adapter
    records = adapter.encode(references)
    refs = [nx.convert_node_labels_to_integers(g) for g in adapter.graphs(references)]
    q = np.stack([r.condition for r in records])
    n = [len(r.nodes) for r in records]
    e = [np.count_nonzero(np.triu(r.adjacency, 1)) for r in records]
    plan = model.planner.training_plan(q, n, e)
    proposals = [proposal_from_truth(model, r, plan, i) for i, r in enumerate(records)]
    decoder = FeasibilityRepair.resolve(model, 0, None, seed, workers=1)
    candidates = decoder.decode_many(proposals)
    result = []
    for i, (r, g, p, c) in enumerate(zip(records, refs, proposals, candidates)):
        target = (plan.additive_goal if model.context.mode=="sum" else plan.reverse_target)[i]
        result.append(dict(query=i, **graph_row(model, g, r, p, c, np.arange(len(r.nodes)), target)))
    return pd.DataFrame(result)


def run_arm(base, manifest, train, validation, test, *, dimension, output,
            seed=291, device="mps", workers=3, batch_size=128, head_steps=600,
            node_steps=1000, flow_steps=800, adapt_steps=400,
            representation_mode="source", context_mode=None, adapter_configurator=None,
            temperature=None, graph_weight=None, node_scaling=None,
            feasibility_learning=None, fit_support=False, pair_distance_weight=0.,
            max_pair_distance=6, type_weight=None, model_width=None, model_layers=None, reverse_weight=None, restore_best=False, model_field_width=None, model_field_layers=None, field_condition_dim=None, endpoint_rematch=False):
    """Re-fit all trainable components; vary only the requested SVD width."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def progress(stage, **extra):
        row = dict(stage=stage, dimension=dimension, **extra)
        (output/"progress.json").write_text(json.dumps(row, indent=2))
        print(row, flush=True)

    source = manifest["config"]
    provenance = dict(manifest["dataset"], train_count=len(train),
                      validation_count=len(validation), heldout_count=len(test))
    # Keep the same source domain policy and feature operators, but fit a fresh
    # representation, scaler, planner, context, head and field within each arm.
    adapter = deepcopy(base.domain_adapter)
    adapter.workers = workers
    if representation_mode in ("feasibility_abstract","feasibility_abstract_sum"):
        from abstractgraph.operators import add
        from nodefield.representation.abstract_structure_nodes import labeled_abstract_node_transformer
        decomposition=add(*(spec.operator for spec in adapter.feasibility_decompositions),dedup=False)
        adapter.node_representation="abstract"
        adapter.node_transformer=labeled_abstract_node_transformer(
            nbits=11 if representation_mode=="feasibility_abstract_sum" else 12,
            workers=workers,decomposition_function=decomposition)
        if representation_mode=="feasibility_abstract_sum":
            from nodefield import NodeSumCondition
            adapter.condition_provider=NodeSumCondition(adapter.node_transformer)
            adapter.condition_repair=None
            # AbstractGraph node vectors have bias 1 and degree in columns
            # 0 and 1 respectively; verify the schema before reusing this
            # explicitly supplied count callback.
            from nodefield.domains.molecular.representation import exact_graph_counts
            check=adapter.graphs(train[:8])
            adapter.condition_provider.fit(check)
            q=adapter.condition_provider.transform(check)
            n,e,_=exact_graph_counts(q)
            if not np.array_equal(n,[len(g) for g in check]) or not np.array_equal(e,[g.number_of_edges() for g in check]):
                raise ValueError("AbstractGraph sum count coordinates are not compatible")
            adapter.supplied_counts=exact_graph_counts
    elif representation_mode!="source":
        raise ValueError("Unknown representation comparison mode")
    if adapter_configurator is not None:
        adapter_configurator(adapter)
    if node_scaling is not None:
        adapter.node_scaling=node_scaling
    if hasattr(adapter.node_transformer, "workers"):
        adapter.node_transformer.workers = workers
    support = adapter.feasibility_estimator
    adapter.feasibility_estimator = None
    temp = (1. if provenance["domain"] == "molecular" else .25) if temperature is None else temperature
    context_mode=source["context_mode"] if context_mode is None else context_mode
    settings = replace(base.settings.training, head_steps=head_steps,
        node_steps=node_steps, seed=seed, patience=None, restore_best=restore_best,
        validation_interval=200, feasibility_learning=feasibility_learning,endpoint_rematch=endpoint_rematch,
        graph_weight=base.settings.training.graph_weight if graph_weight is None else graph_weight,
        type_weight=base.settings.training.type_weight if type_weight is None else type_weight,
        reverse_weight=(.005 if context_mode!="sum" else 0.) if reverse_weight is None else reverse_weight)
    config = ExperimentConfig(
        "embedding-dimension", capacity=source["capacity"], embedding_dim=dimension,
        width=source["width"] if model_width is None else model_width,
        layers=source["layers"] if model_layers is None else model_layers, heads=source.get("heads",4),
        batch_size=batch_size, representation_examples=min(2048,len(train)),
        reverse_steps=source["reverse_steps"], context_mode=context_mode,
        pair_distance_weight=pair_distance_weight,max_pair_distance=max_pair_distance,
        field_width=model_field_width,field_layers=model_field_layers,field_condition_dim=field_condition_dim,
        seed=seed, device=device, cache_encoded=True, training=settings,
        generation=replace(base.settings.generation,use_feasibility=False,latent_noise=0.))
    corpus = Corpus(lambda:iter(train), lambda:iter(test), provenance, lambda:iter(validation))
    start = perf_counter()
    progress("prepare")
    model, batches = prepare_experiment(adapter, corpus, config, verbose=1)
    vb = prepare_validation_batches(adapter, corpus, config, verbose=1)
    prepare_s = perf_counter()-start
    progress("anchor", node_dim=adapter.node_dim, prepare_seconds=prepare_s)
    start = perf_counter()
    if feasibility_learning is not None and not fit_support:
        adapter.feasibility_estimator=support
    imitation = model.fit(batches, validation_batches=vb, verbose=1,
                          feasibility_examples=corpus.train() if fit_support else None)
    anchor_s = perf_counter()-start
    pd.DataFrame(imitation).to_csv(output/"anchor_training.csv",index=False)
    progress("flow", anchor_seconds=anchor_s)
    start = perf_counter()
    flow = model.fit_flow(batches,node_steps=flow_steps,flow_steps=4,
        anchor_noise=.5,temperature=temp,validation_batches=vb,verbose=1)
    flow_s = perf_counter()-start
    pd.DataFrame(flow).to_csv(output/"flow_training.csv",index=False)
    progress("adapt", flow_seconds=flow_s)
    start = perf_counter()
    adapted = model.fit_head_on_samples(batches,steps=adapt_steps,
        generated_fraction=.5,max_examples=min(2048,len(train)),
        validation_batches=vb,verbose=1)
    adapt_s = perf_counter()-start
    pd.DataFrame(adapted).to_csv(output/"head_training.csv",index=False)

    # Evaluate a common independent support policy fitted in the original
    # training split. No feasibility filtering or search is used in this sweep.
    adapter.feasibility_estimator = support
    progress("evaluate", adapt_seconds=adapt_s)
    timings = dict(dimension=dimension, node_dim=adapter.node_dim,
                   node_representation=adapter.node_representation, context_mode=context_mode,
                   node_scaling=adapter.node_scaling, temperature=temp,
                   graph_weight=settings.graph_weight,type_weight=settings.type_weight,reverse_weight=settings.reverse_weight,
                   pair_distance_weight=pair_distance_weight,max_pair_distance=max_pair_distance,
                   condition_dim=adapter.condition_dim, model_width=config.width, model_layers=config.layers,
                   field_width=config.field_width or config.width,field_layers=config.field_layers or config.layers,restore_best=restore_best, train_count=len(train),
                   validation_count=len(validation), test_count=len(test),
                   prepare_seconds=prepare_s, anchor_seconds=anchor_s,
                   flow_seconds=flow_s, adapt_seconds=adapt_s,
                   head_updates=head_steps, anchor_updates=node_steps,
                   flow_updates=flow_steps, adaptation_updates=adapt_steps,
                   backbone_params=sum(p.numel() for p in model.backbone.parameters()),
                   head_params=sum(p.numel() for p in model.head.parameters()))
    timings.update(representation_metrics(adapter,test))
    for split, data, draws in (("validation",validation,2),("test",test,3)):
        result, diversity, elapsed = evaluate_draws(model,data,draws=draws,seed=seed+10)
        result.to_csv(output/f"{split}_draws.csv",index=False)
        diversity.to_csv(output/f"{split}_diversity.csv",index=False)
        timings.update({f"{split}_{k}":v for k,v in elapsed.items()})
        timings[f"{split}_draws"] = len(result)
    truth=true_embedding_rows(model,test,seed=seed+10)
    truth.to_csv(output/"test_true_nodes.csv",index=False)
    model.save(output/"model.pkl")
    timings["file_bytes"]=(output/"model.pkl").stat().st_size
    (output/"metrics.json").write_text(json.dumps(timings,indent=2))
    (output/"config.json").write_text(json.dumps(asdict(config),indent=2))
    progress("complete", **{k:v for k,v in timings.items() if k!="dimension"})
    return timings


def run_sweep(run, output, *, dimensions=(32,8,64,16,128), seed=291,
              device="mps", workers=3, train_limit=2048, validation_limit=32,
              test_limit=64, reference_seed=291, test_offset=0, **kwargs):
    manifest=read_manifest(run)
    base=NodeField.load(run,device="cpu")
    train=saved_split(manifest,split="train",limit=train_limit)
    validation=saved_split(manifest,split="validation",limit=validation_limit)
    test=heldout_references(manifest,limit=test_limit+test_offset,seed=reference_seed)[test_offset:]
    if not test:
        raise ValueError("The selected test slice is empty")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/"protocol.json").write_text(json.dumps(dict(
        source=str(Path(run).resolve()), source_sha256=manifest.get("model_sha256"),
        dimensions=list(dimensions),seed=seed,reference_seed=reference_seed,test_offset=test_offset,
        device=device,workers=workers,
        train_count=len(train),validation_count=len(validation),test_count=len(test),
        **kwargs),indent=2))
    for dimension in dimensions:
        path=output/f"d{dimension}"
        if (path/"metrics.json").is_file():
            print("Already complete:",path,flush=True)
            continue
        run_arm(base,manifest,train,validation,test,dimension=dimension,
                output=path,seed=seed,device=device,workers=workers,**kwargs)
        if device=="mps":
            torch.mps.empty_cache()


def summarize(output):
    """Return every completed arm and equal-weight query-level measurements."""
    rows=[]
    for path in sorted(Path(output).glob("*/*/metrics.json")):
        directory=path.parent
        r=json.loads(path.read_text())
        domain=directory.parent.name
        draws=pd.read_csv(directory/"test_draws.csv")
        validation=pd.read_csv(directory/"validation_draws.csv")
        true=pd.read_csv(directory/"test_true_nodes.csv")
        diversity=pd.read_csv(directory/"test_diversity.csv")
        error="relative_l2" if domain=="molecular" else "structural_error"
        valid="valid" if domain=="molecular" else "exact"
        for label,table in (("generated",draws),("true",true),("validation",validation)):
            query=table.groupby("query")
            for key in (error,valid,"head_edge_ap","head_label_accuracy","aligned_edge_f1","exact_topology","feasible","decoded"):
                if key in table:
                    r[f"{label}_{key}"]=float(query[key].mean().mean())
            r[f"{label}_best_error"]=float(query[error].min().mean())
            r[f"{label}_any_valid"]=float(query[valid].max().mean())
        for key in ("unique_typed","unique_topology","embedding_spread","unique_valid_topology"):
            if key in diversity:
                r[key]=float(diversity[key].mean())
        r["domain"]=domain
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["domain","dimension"]) if rows else pd.DataFrame()


def paired_bootstrap(output, *, baseline=32, replicates=4000, seed=123):
    """Compare matched query means, preserving the correlated draws per query."""
    rng=np.random.default_rng(seed)
    result=[]
    for domain in ("molecular","artificial"):
        paths={int(p.name[1:]):p for p in (Path(output)/domain).glob("d*")
               if (p/"metrics.json").exists()}
        if baseline not in paths:
            continue
        metrics=("relative_l2","valid") if domain=="molecular" else ("structural_error","exact")
        reference=pd.read_csv(paths[baseline]/"test_draws.csv").groupby("query")[list(metrics)].mean()
        for dimension,path in sorted(paths.items()):
            if dimension==baseline:
                continue
            candidate=pd.read_csv(path/"test_draws.csv").groupby("query")[list(metrics)].mean()
            for metric in metrics:
                difference=(candidate[metric]-reference[metric]).dropna().to_numpy()
                if not len(difference):
                    continue
                sampled=rng.choice(difference,size=(replicates,len(difference)),replace=True).mean(axis=1)
                lo,hi=np.quantile(sampled,[.025,.975])
                result.append(dict(domain=domain,dimension=dimension,metric=metric,
                                   queries=len(difference),difference=float(difference.mean()),
                                   lower=float(lo),upper=float(hi)))
    return pd.DataFrame(result)


def sample_panel(run_dir, *, requests=3, seed=291, device="cpu"):
    """Return fixed-request, single-draw candidate graphs for visualization."""
    run_dir=Path(run_dir)
    meta=json.loads((run_dir.parent/"protocol.json").read_text())
    from .paths import resolve_repo_root
    source=Path(meta["source"])
    manifest=read_manifest(source if source.is_absolute() else resolve_repo_root(run_dir)/source)
    offset=meta.get("test_offset",0)
    refs=heldout_references(manifest,limit=requests+offset,seed=meta.get("reference_seed",seed))[offset:]
    model=NodeField.load(run_dir/"model.pkl",device=device)
    q=model.domain_adapter.conditions(refs)
    proposals=model.propose(q,seed=seed+10)
    decoder=FeasibilityRepair.resolve(model,0,None,seed,workers=1)
    candidates=decoder.decode_many(proposals)
    return [(r,c.graph if c is not None else None,
             model.domain_adapter.evaluate(condition,c))
            for r,c,condition in zip(refs,candidates,q)]


def oxygen_ring_summary(output):
    """Assess a structural property not explicitly included in the NSPPK condition.

    The saved raw molecular draws include canonical SMILES for RDKit-valid
    candidates only. Report results conditioned on validity, then restrict
    to those that independently pass learned feasibility. Neither subgroup
    is a repaired or resampled population.
    """
    from rdkit import Chem

    def properties(smiles):
        m=Chem.MolFromSmiles(smiles)
        if m is None:
            raise ValueError("Expected a valid SMILES")
        oxygens=[a for a in m.GetAtoms() if a.GetAtomicNum()==8]
        return dict(oxygen_count=len(oxygens),ring_oxygen_count=sum(a.IsInRing() for a in oxygens),
                    cycle_rank=m.GetNumBonds()-m.GetNumAtoms()+len(Chem.GetMolFrags(m)))

    directory=Path(output)/"molecular"
    protocol=json.loads((directory/"protocol.json").read_text())
    from .paths import resolve_repo_root
    source=Path(protocol["source"])
    manifest=read_manifest(source if source.is_absolute() else resolve_repo_root(directory)/source)
    offset=protocol.get("test_offset",0)
    refs=heldout_references(manifest,limit=protocol["test_count"]+offset,
                           seed=protocol.get("reference_seed",protocol["seed"]))[offset:]
    reference=pd.DataFrame([properties(r.smiles) for r in refs])
    result=[]
    for path in sorted(directory.glob("d*/test_draws.csv")):
        if not (path.parent/"metrics.json").exists():
            continue
        draws=pd.read_csv(path)
        table=draws[draws.valid & draws.smiles.notna()].copy()
        if table.empty:
            continue
        actual=pd.DataFrame([properties(v) for v in table.smiles],index=table.index)
        expected=reference.iloc[table["query"].to_numpy()].set_axis(table.index)
        table["target_o_ring"]=expected.ring_oxygen_count>0
        table["generated_o_ring"]=actual.ring_oxygen_count>0
        table["rank_match"]=actual.cycle_rank==expected.cycle_rank
        table["oxygen_count_match"]=actual.oxygen_count==expected.oxygen_count
        table["ring_oxygen_count_match"]=actual.ring_oxygen_count==expected.ring_oxygen_count
        for subset,t in (("valid_raw",table),("valid_and_feasible",table[table.feasible])):
            true=t[t.target_o_ring]
            negative=t[~t.target_o_ring]
            result.append(dict(dimension=int(path.parent.name[1:]),subset=subset,
                draws=len(t),positive_draws=len(true),negative_draws=len(negative),
                cycle_rank_match=float(t.rank_match.mean()),
                oxygen_count_match=float(t.oxygen_count_match.mean()),
                ring_oxygen_count_match=float(t.ring_oxygen_count_match.mean()),
                ring_oxygen_recall=float(true.generated_o_ring.mean()),
                ring_oxygen_specificity=float(1-negative.generated_o_ring.mean())))
    return pd.DataFrame(result).sort_values(["dimension","subset"]) if result else pd.DataFrame()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--dims",nargs="+",type=int,default=[32,8,64,16,128])
    p.add_argument("--device",default="mps");p.add_argument("--workers",type=int,default=3)
    p.add_argument("--train-limit",type=int,default=2048)
    p.add_argument("--validation-limit",type=int,default=32)
    p.add_argument("--test-limit",type=int,default=64)
    p.add_argument("--seed",type=int,default=291)
    p.add_argument("--reference-seed",type=int,default=291)
    p.add_argument("--test-offset",type=int,default=0)
    p.add_argument("--head-steps",type=int,default=600)
    p.add_argument("--node-steps",type=int,default=1000)
    p.add_argument("--flow-updates",type=int,default=800)
    p.add_argument("--adapt-steps",type=int,default=400)
    args=p.parse_args()
    torch.set_num_threads(2)
    run_sweep(args.run,args.output,dimensions=args.dims,device=args.device,
              workers=args.workers,train_limit=args.train_limit,
              validation_limit=args.validation_limit,test_limit=args.test_limit,
              seed=args.seed,reference_seed=args.reference_seed,test_offset=args.test_offset,
              head_steps=args.head_steps,node_steps=args.node_steps,flow_steps=args.flow_updates,
              adapt_steps=args.adapt_steps)
