"""Graded counterexamples: train actual graph-to-condition regression on realized states."""
from pathlib import Path
from time import perf_counter
import json
import cloudpickle

import numpy as np
import pandas as pd
from joblib import Parallel,delayed,parallel_config
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestRegressor

from nodefield import NodeField
from nodefield.domains.artificial.component_quality import observe_artificial_components, ideal_artificial_condition
from .reconstruction_supervision import saved_split
from .graph_condition_study import node_moment_features,_score_table,_augment_features


def _measure(graphs,workers):
    with parallel_config(backend="loky",inner_max_num_threads=1):
        return np.stack(Parallel(n_jobs=workers)(delayed(_observed)(g) for g in graphs))


def _observed(graph):
    return observe_artificial_components(graph).vector(5)


def _load(folder,split):
    with (Path(folder)/f"{split}_pool.pkl").open("rb") as f:return cloudpickle.load(f)


def study(model_path,manifest_path,shared_pool,output,*,workers=6,seed=5421):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(model_path,device="cpu")
    a=model.domain_adapter;a.workers=workers;a.node_transformer.workers=workers
    manifest=json.loads(Path(manifest_path).read_text())
    train=saved_split(manifest,split="train",limit=4096)
    real=a.graphs(train);q=a.conditions(train)
    real_target=np.stack([ideal_artificial_condition(c) for c in q])
    # Train-only generated experiments, never target request labels.
    tr=_load(shared_pool,"train")
    measured=_measure(tr["graphs"],workers)
    print("DEGRADED_TARGETS",len(measured),"mean quality",measured[:,-3:].mean(0),
          "imperfect fraction",float((measured[:,-3:]<.999).any(1).mean()),flush=True)
    # Keep the decomposition unchanged; use the same distribution pooling
    # in all arms. Real-only and mixed use the same forest configuration.
    x=node_moment_features(a.node_transformer,real)
    generated=node_moment_features(a.node_transformer,tr["graphs"])
    joint=vstack([x,generated])
    mixed_target=np.concatenate([real_target,measured])
    def forest():
        return RandomForestRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=workers,random_state=seed)
    clean=forest().fit(x,real_target)
    mixed=forest().fit(joint,mixed_target)
    mixed_base=forest().fit(joint,mixed_target[:,:5])
    scale=np.maximum(real_target[:,:5].std(0),1e-6)
    summary={"real":len(real_target),"generated_train":len(measured),
        "mean_measured_quality":measured[:,-3:].mean(0).tolist(),
        "fraction_imperfect":float((measured[:,-3:]<.999).any(1).mean())}
    for split in ("validation","test"):
        pool=_load(shared_pool,split)
        t=perf_counter()
        target=np.stack([ideal_artificial_condition(c) for c in pool["targets"]])
        observed=_measure(pool["graphs"],workers)
        features=node_moment_features(a.node_transformer,pool["graphs"])
        clean_pred=clean.predict(features);mixed_pred=mixed.predict(features)
        distinct_base=mixed_base.predict(features)
        def errors(pred):
            return dict(parameter_mae=float(np.abs(pred[:,:5]-observed[:,:5]).mean()),
                        quality_mae=float(np.abs(pred[:,5:]-observed[:,5:]).mean()),
                        by_quality=np.abs(pred[:,5:]-observed[:,5:]).mean(0).tolist())
        prediction=dict(clean=errors(clean_pred),augmented=errors(mixed_pred))
        table=pd.DataFrame({k:pool[k] for k in ("query","draw","grammar","violations","node")})
        table["oracle"]=table.grammar;table["first"]=table.draw
        def scores(pred,weight):
            return np.mean(((pred[:,:5]-target[:,:5])/scale)**2,axis=1)+weight*np.mean((pred[:,5:]-target[:,5:])**2,axis=1)
        table["clean"]=scores(clean_pred,1.)
        table["augmented_base"]=np.mean(((distinct_base-target[:,:5])/scale)**2,axis=1)
        for w in (0.,.25,1.,4.,16.):
            table[f"augmented_{w:g}"]=scores(mixed_pred,w)
            table[f"actual_{w:g}"]=scores(observed,w)
        # Do not rely on the requested condition as a target for degraded data.
        # Select quality weight only on validation actual grammar outcomes.
        methods=[k for k in table if k not in ("query","draw","grammar","violations")]
        rows=_score_table(table,methods)
        if split=="validation":
            eligible=rows[rows.method.str.startswith("augmented_") & (rows.method!="augmented_base")]
            summary["chosen"]=str(eligible.sort_values(["grammar","violations"]).iloc[0].method)
        else:
            summary["paired"]={}
            for baseline in ("node","clean","augmented_base"):
                chosen=summary["chosen"]
                a0=table.loc[table.groupby("query")[baseline].idxmin()].sort_values("query").grammar.to_numpy()
                a1=table.loc[table.groupby("query")[chosen].idxmin()].sort_values("query").grammar.to_numpy()
                d=a1-a0;rng=np.random.default_rng(seed)
                summary["paired"][baseline]=dict(delta=float(d.mean()),
                    ci95=np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975]).tolist())
        summary[split]=dict(prediction=prediction,ranking=rows.to_dict(orient="records"),
                            measurement_seconds=perf_counter()-t)
        rows.to_csv(out/f"{split}_summary.csv",index=False)
        table.to_csv(out/f"{split}_scores.csv",index=False)
        np.savez_compressed(out/f"{split}_predictions.npz",observed=observed,clean=clean_pred,augmented=mixed_pred,
                           requested=target,grammar=pool["grammar"],query=pool["query"])
        (out/"results.json").write_text(json.dumps(summary,indent=2))
        print(split,"QUALITY_PREDICTION",json.dumps(prediction),flush=True)
        print(split,"QUALITY_RANK",rows.sort_values("grammar").to_string(index=False),flush=True)
    return summary


def generator_study(model_path,manifest_path,output,*,workers=6,device="mps",seed=291,
                    train_count=1024,query_count=36,draws=4, degraded_to_pristine=1/3,
                    matched_total=False, extend_train=False, representation_examples=1024,
                    head_steps=400, node_steps=800, flow_updates=800, adapt_steps=400,
                    adapt_examples=1024,
                    perturbations=("edge_relocate","node_label_swap","edge_label_change"),
                    max_swap_distance=4, methods=("baseline","quality_clean","quality_mixed"),
                    exclude_heldout_base=False, match_pristine_exposure=False, checkpoint_stages=False):
    """Matched generation experiment: clean vs grade-aware vs graded counterexamples.

    With matched_total=False, retain the full pristine corpus, then add graded
    perturbations. Optionally scale updates and representation fitting with the
    larger corpus to approximately match the number of passes over pristine data.
    """
    from dataclasses import replace
    from nodefield import GraphAdapter,MetadataCondition,TrainingSettings,GenerationSettings
    from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder
    from nodefield.training.prepare import Corpus,ExperimentConfig,prepare_experiment,prepare_validation_batches
    from nodefield.domains.artificial.study import artificial_condition,artificial_measurements,artificial_condition_error
    from nodefield.domains.artificial.component_quality import (
        ArtificialParameterQualityCondition,artificial_parameter_support,ideal_parameter_quality)
    from nodefield_notebooks.artificial_quality import augmented_artificial_corpus
    from nodefield_notebooks.graph_condition_study import _unique_conditions
    from .error_sources import heldout_references
    from joblib import Parallel,delayed,parallel_config
    import torch

    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text())
    base=NodeField.load(model_path,device="cpu")
    orig=base.domain_adapter
    if extend_train:
        # Extend the original balanced stream, not the held-out class set.
        manifest["dataset"]["train_count"]=train_count
    train=saved_split(manifest,split="train",limit=train_count)
    val=saved_split(manifest,split="validation",limit=query_count)
    test=heldout_references(manifest,limit=query_count,seed=seed)
    source=Corpus(lambda:iter(train),lambda:iter(test),
        dict(manifest["dataset"],train_count=len(train),validation_count=len(val),heldout_count=len(test)),
        lambda:iter(val))
    if matched_total and match_pristine_exposure:
        raise ValueError("Pristine exposure matching requires retaining all pristine examples")
    pristine_count = int(len(train)/(1+degraded_to_pristine)) if matched_total else len(train)
    positive=train[:pristine_count]
    mixed_source=Corpus(lambda:iter(positive),source.heldout,
        dict(source.provenance,train_count=len(positive)),source.validation)
    mixed=augmented_artificial_corpus(mixed_source,degraded_to_pristine=degraded_to_pristine,seed=seed,
        perturbations=perturbations,max_swap_distance=max_swap_distance,exclude_heldout_base=exclude_heldout_base)
    support=artificial_parameter_support(5,workers=workers)
    start=perf_counter();support.fit(positive,verbose=1,total=len(positive))
    (out/"protocol.json").write_text(json.dumps(dict(train_count=len(train),
        mixed_total=mixed.provenance["train_count"],mixed_pristine=len(positive),
        degraded_to_pristine=degraded_to_pristine,perturbations=list(perturbations),
        max_swap_distance=max_swap_distance,exclude_heldout_base=exclude_heldout_base,
        matched_total=matched_total,match_pristine_exposure=match_pristine_exposure,
        head_steps=head_steps,node_steps=node_steps,
        flow_updates=flow_updates,adapt_steps=adapt_steps,adapt_examples=adapt_examples,
        representation_examples=representation_examples,seed=seed,draws=draws,
        queries=query_count,split=manifest["dataset"]),indent=2))
    print("PARAM_SUPPORT_FIT",perf_counter()-start,flush=True)
    results=[]
    for name, corpus, graded in (("baseline",source,False),("quality_clean",source,True),("quality_mixed",mixed,True)):
        if name not in methods:
            continue
        arm=out/name;arm.mkdir(exist_ok=True)
        if (arm/"results.json").exists():
            results.append(json.loads((arm/"results.json").read_text()));continue
        provider=(ArtificialParameterQualityCondition(5,support=support) if graded else MetadataCondition(artificial_condition))
        adapter=GraphAdapter(condition_provider=provider,node_labels=orig.node_labels,edge_labels=orig.edge_labels,
            node_representation="abstract",node_transformer=AbstractStructureNodeEncoder(
                nbits=orig.node_transformer.nbits,
                decomposition_function=orig.node_transformer.transformer.decomposition_function,
                workers=workers,cache_size=512),
            node_scaling="minmax",feedback="direct" if graded else "learned",
            node_inventory="auto",edge_inventory="auto",
            feasibility_decompositions=orig.feasibility_decompositions,
            feasibility_unlabeled=True,feasibility_cache_unlabeled=True,
            evaluator=artificial_measurements,workers=workers)
        # Match approximate pristine exposures, rather than the total number
        # of updates, when the augmented dataset retains all pristine graphs.
        exposure_scale = corpus.provenance["train_count"]/len(positive) if match_pristine_exposure else 1.
        scaled = lambda value: max(1, round(value*exposure_scale)) if value else 0
        cfg=ExperimentConfig(name,capacity=base.backbone.capacity,embedding_dim=32,width=96,layers=3,heads=4,
            batch_size=128,representation_examples=scaled(representation_examples),reverse_steps=scaled(300),context_mode="nonlinear",
            seed=seed,device=device,cache_encoded=True,pair_distance_weight=.7,
            training=TrainingSettings(head_steps=scaled(head_steps),node_steps=scaled(node_steps),graph_weight=.14,reverse_weight=.005,
                                      learning_rate=2e-4,seed=seed),
            generation=GenerationSettings(draws=draws,latent_noise=.0,seed=seed))
        t=perf_counter()
        checkpoint=arm/"stages"
        stage_file=checkpoint/"stage.json"
        stage=0
        prior_seconds=0.
        if checkpoint_stages and stage_file.exists():
            state=json.loads(stage_file.read_text())
            stage=state["stage"]
            prior_seconds=state["training_seconds"]
            model=NodeField.load(checkpoint/f"stage_{stage}.pkl",device=device)
            train_cache,val_cache=torch.load(checkpoint/"batches.pt",map_location="cpu",weights_only=False)
            batches=lambda: (batch.to(device) for batch in train_cache)
            vb=lambda: (batch.to(device) for batch in val_cache)
            print("RESUME_STAGE",stage,flush=True)
        else:
            model,batches=prepare_experiment(adapter,corpus,cfg,verbose=1)
            vb=prepare_validation_batches(adapter,corpus,cfg,verbose=0)

        def save_stage(number):
            if checkpoint_stages:
                checkpoint.mkdir(exist_ok=True)
                model.save(checkpoint/f"stage_{number}.pkl")
                pending=stage_file.with_suffix(".tmp")
                pending.write_text(json.dumps(dict(stage=number,training_seconds=prior_seconds+perf_counter()-t)))
                pending.replace(stage_file)
                print("SAVED_STAGE",number,flush=True)

        if stage==0 and checkpoint_stages:
            checkpoint.mkdir(exist_ok=True)
            if not stage_file.exists():
                train_cache=[batch.to("cpu") for batch in batches()]
                val_cache=[batch.to("cpu") for batch in vb()]
                pending=checkpoint/"batches.tmp"
                torch.save((train_cache,val_cache),pending)
                pending.replace(checkpoint/"batches.pt")
                batches=lambda: (batch.to(device) for batch in train_cache)
                vb=lambda: (batch.to(device) for batch in val_cache)
                save_stage(0)
        if stage<1:
            model.fit(batches,validation_batches=vb,feasibility_examples=iter(positive),verbose=1)
            save_stage(1)
        if stage<2:
            model.fit_flow(batches,node_steps=scaled(flow_updates),flow_steps=4,temperature=.25,anchor_noise=.5,
                           graph_weight=.14,validation_batches=vb,verbose=1)
            save_stage(2)
        if stage<3:
            model.fit_head_on_samples(batches,steps=scaled(adapt_steps),generated_fraction=.5,max_examples=adapt_examples,
                                      sample_refresh_interval=100,verbose=1)
            save_stage(3)
        training_seconds=prior_seconds+perf_counter()-t
        model.save(arm/"model.pkl")
        result=dict(method=name,training_count=corpus.provenance["train_count"],
                    training_seconds=training_seconds,exposure_scale=exposure_scale,
                    head_steps=scaled(head_steps),node_steps=scaled(node_steps),flow_updates=scaled(flow_updates),
                    adapt_steps=scaled(adapt_steps),representation_examples=scaled(representation_examples),
                    pristine_count=corpus.provenance.get("real_train_count",corpus.provenance["train_count"]),
                    degraded_count=corpus.provenance.get("degraded_train_count",0))
        for split,examples in (("validation",val),("test",test)):
            # All methods receive base grammar parameters from the same query
            # set; grade-aware methods request ideal unit qualities.
            raw=np.stack([artificial_condition(g) for g in examples])
            _,idx=np.unique(raw,axis=0,return_index=True);q=raw[sorted(idx)]
            wanted=np.stack([ideal_parameter_quality(row) for row in q]) if graded else q
            packets=[];targets=[];qid=[];did=[]
            for d in range(draws):
                packets.extend(model.propose(wanted,seed=seed+(10000 if split=="test" else 0)+d))
                targets.extend(q);qid.extend(range(len(q)));did.extend([d]*len(q))
            with parallel_config(backend="loky",inner_max_num_threads=1):
                candidates=Parallel(n_jobs=workers)(delayed(model.decoder)(p) for p in packets)
            valid=[i for i,c in enumerate(candidates) if c is not None]
            graphs=[candidates[i].graph for i in valid]
            actual=artificial_condition_error(np.asarray(targets)[valid],graphs)
            violations=model.ensure_feasibility().number_of_violations(graphs)
            tab=pd.DataFrame(dict(query=np.asarray(qid)[valid],draw=np.asarray(did)[valid],
                                  grammar=actual,violations=violations))
            tab.to_csv(arm/f"{split}.csv",index=False)
            with (arm/f"{split}_graphs.pkl").open("wb") as f:
                cloudpickle.dump(dict(graphs=graphs,requested=np.asarray(targets)[valid],
                    query=np.asarray(qid)[valid],draw=np.asarray(did)[valid]),f)
            first=tab.groupby("query").first();best=tab.loc[tab.groupby("query").grammar.idxmin()]
            result[split]=dict(raw_error=float(tab.grammar.mean()),first_error=float(first.grammar.mean()),
                best_error=float(best.grammar.mean()),exact=float((tab.grammar==0).mean()),
                best_exact=float((best.grammar==0).mean()),violations=float(tab.violations.mean()),
                feasible=float((tab.violations==0).mean()),requests=len(q),decoded=len(tab))
        (arm/"results.json").write_text(json.dumps(result,indent=2));results.append(result)
        print("QUALITY_GENERATOR_RESULT",json.dumps(result),flush=True)
        if device=="mps":torch.mps.empty_cache()
    (out/"results.json").write_text(json.dumps(results,indent=2))
    return results


def parameter_support_study(model_path,manifest_path,shared_pool,output,*,workers=8,seed=5421):
    """Measured per-parameter support targets and graded experimental pairs."""
    from nodefield.domains.artificial.component_quality import (
        ArtificialParameterQualityCondition,artificial_parameter_support,ideal_parameter_quality)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(model_path,device="cpu");a=model.domain_adapter
    a.workers=workers;a.node_transformer.workers=workers
    manifest=json.loads(Path(manifest_path).read_text())
    train=saved_split(manifest,split="train",limit=4096)
    real=a.graphs(train)
    support=artificial_parameter_support(5,workers=workers).fit(real,verbose=1)
    provider=ArtificialParameterQualityCondition(5,support=support)
    # Real examples fit support. Experimental examples only measure it.
    t=perf_counter()
    real_q=provider.transform(real)
    tr=_load(shared_pool,"train")
    measured=provider.transform(tr["graphs"])
    print("PARAMETER_QUALITY_TARGETS",len(real_q),len(measured),real_q[:,5:].mean(0),measured[:,5:].mean(0),perf_counter()-t,flush=True)
    x=node_moment_features(a.node_transformer,real)
    gen=node_moment_features(a.node_transformer,tr["graphs"])
    def rf():return RandomForestRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=workers,random_state=seed)
    clean=rf().fit(x,real_q)
    mixed=rf().fit(vstack([x,gen]),np.concatenate([real_q,measured]))
    scale=np.maximum(1e-6,real_q[:,:5].std(0))
    summary=dict(real_count=len(real),negative_count=len(measured),
         real_quality=real_q[:,5:].mean(0).tolist(),experimental_quality=measured[:,5:].mean(0).tolist())
    for split in ("validation","test"):
        pool=_load(shared_pool,split)
        observed=provider.transform(pool["graphs"])
        requested=np.stack([ideal_parameter_quality(q) for q in pool["targets"]])
        features=node_moment_features(a.node_transformer,pool["graphs"])
        preds={"clean":clean.predict(features),"augmented":mixed.predict(features),"actual":observed}
        prediction={k:{"parameter_mae":float(np.abs(p[:,:5]-observed[:,:5]).mean()),
                       "quality_mae":float(np.abs(p[:,5:]-observed[:,5:]).mean()),
                       "parameter_quality_mae":np.abs(p[:,5:]-observed[:,5:]).mean(0).tolist()}
                    for k,p in preds.items()}
        table=pd.DataFrame({k:pool[k] for k in ("query","draw","grammar","violations","node")})
        table["oracle"]=table.grammar;table["first"]=table.draw
        for k,p in preds.items():
            for w in (0.,1.,4.):
                table[f"{k}_{w:g}"]=(np.mean(((p[:,:5]-requested[:,:5])/scale)**2,axis=1)
                                      +w*np.mean((p[:,5:]-requested[:,5:])**2,axis=1))
        result=_score_table(table,[k for k in table if k not in ("query","draw","grammar","violations")])
        if split=="validation":
            summary["selected"]=str(result[result.method.str.startswith("augmented")].sort_values(["grammar","violations"]).iloc[0].method)
        else:
            summary["comparison"]={}
            for comparator in ("node","clean_1"):
                old=table.loc[table.groupby("query")[comparator].idxmin()].sort_values("query").grammar.to_numpy()
                new=table.loc[table.groupby("query")[summary["selected"]].idxmin()].sort_values("query").grammar.to_numpy()
                d=new-old;rng=np.random.default_rng(seed)
                summary["comparison"][comparator]=dict(delta=float(d.mean()),ci95=np.quantile(
                     d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975]).tolist())
        summary[split]=dict(prediction=prediction,ranking=result.to_dict(orient="records"))
        result.to_csv(out/f"{split}_summary.csv",index=False)
        table.to_csv(out/f"{split}_scores.csv",index=False)
        (out/"results.json").write_text(json.dumps(summary,indent=2))
        print(split,"PARAMETER_QUALITY_PREDICTION",json.dumps(prediction),flush=True)
        print(split,"PARAMETER_QUALITY_RANK",result.sort_values("grammar").to_string(index=False),flush=True)
    return summary


def neural_observer_study(model_path, manifest_path, shared_pool, output, *,
                          workers=4, seed=5421, device="cpu", epochs=200):
    """Compare native residual MLP and RF on identical graph features and targets."""
    import torch
    from nodefield import ResidualMLPRegressor
    from nodefield.domains.artificial.component_quality import (
        ArtificialParameterQualityCondition, artificial_parameter_support, ideal_parameter_quality)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, workers))
    model = NodeField.load(model_path, device="cpu")
    adapter = model.domain_adapter
    adapter.workers = workers
    adapter.node_transformer.workers = workers
    manifest = json.loads(Path(manifest_path).read_text())
    train = saved_split(manifest, split="train", limit=4096)
    real = adapter.graphs(train)
    support = artificial_parameter_support(5, workers=workers).fit(real, verbose=1)
    provider = ArtificialParameterQualityCondition(5, support=support)
    tr = _load(shared_pool, "train")
    graphs = real + list(tr["graphs"])
    q = provider.transform(graphs)
    print("MEASURED CONDITIONS", len(real), len(tr["graphs"]), flush=True)
    X = node_moment_features(adapter.node_transformer, graphs)
    models = {
        "forest": RandomForestRegressor(n_estimators=128, min_samples_leaf=2,
                                        n_jobs=workers, random_state=seed),
        "residual_mlp": ResidualMLPRegressor(seed=seed, device=device, epochs=epochs, verbose=1),
    }
    summary = dict(pristine=len(real), degraded=len(tr["graphs"]), features=X.shape[1], fit_seconds={})
    for name, estimator in models.items():
        started = perf_counter()
        estimator.fit(X, q)
        summary["fit_seconds"][name] = perf_counter()-started
        print("FITTED", name, summary["fit_seconds"][name], flush=True)
    summary["mlp_best_epoch"] = models["residual_mlp"].best_epoch_
    summary["mlp_epochs"] = models["residual_mlp"].n_epochs_
    scale = np.maximum(q.std(0), 1e-6)
    for split in ("validation", "test"):
        pool = _load(shared_pool, split)
        observed = provider.transform(pool["graphs"])
        requested = np.stack([ideal_parameter_quality(q0) for q0 in pool["targets"]])
        features = node_moment_features(adapter.node_transformer, pool["graphs"])
        table = pd.DataFrame({k:pool[k] for k in ("query","draw","grammar","violations","node")})
        table["oracle"] = table.grammar
        table["first"] = table.draw
        summary[split] = {}
        pred = {}
        for name, estimator in models.items():
            t = perf_counter()
            p = estimator.predict(features)
            pred[name] = p
            summary[split][name] = dict(parameter_mae=float(np.abs(p[:,:5]-observed[:,:5]).mean()),
                grade_mae=float(np.abs(p[:,5:]-observed[:,5:]).mean()),
                prediction_seconds=perf_counter()-t)
            table[name] = np.mean(((p-requested)/scale)**2, axis=1)
        results = _score_table(table, ["first", "node", "forest", "residual_mlp", "oracle"])
        summary[split]["ranking"] = results.to_dict(orient="records")
        old = table.loc[table.groupby("query").forest.idxmin()].sort_values("query").grammar.to_numpy()
        new = table.loc[table.groupby("query").residual_mlp.idxmin()].sort_values("query").grammar.to_numpy()
        delta = new-old
        rng = np.random.default_rng(seed)
        summary[split]["paired_delta"] = dict(mean=float(delta.mean()),
            ci95=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975]).tolist())
        table.to_csv(out/f"{split}_scores.csv",index=False)
        np.savez_compressed(out/f"{split}_predictions.npz", observed=observed, requested=requested, **pred)
        (out/"results.json").write_text(json.dumps(summary,indent=2))
        print(split, json.dumps(summary[split]), flush=True)
    return summary


def audit_neural_observer_split(manifest_path, shared_pool, output, *, seed=5421):
    """Audit requested test classes against realized training base conditions."""
    manifest = json.loads(Path(manifest_path).read_text())
    seen = {tuple(np.asarray(q, dtype=np.float32)) for q in manifest["dataset"]["train_classes"]}
    for graph in _load(shared_pool, "train")["graphs"]:
        seen.add(tuple(np.asarray(observe_artificial_components(graph).vector(5)[:5], dtype=np.float32)))
    out = Path(output)
    summary = {}
    for split in ("validation", "test"):
        predictions = np.load(out/f"{split}_predictions.npz")
        table = pd.read_csv(out/f"{split}_scores.csv")
        if len(table) != len(predictions["requested"]):
            raise ValueError("Predictions and candidate scores must align")
        keep = np.array([tuple(q[:5]) not in seen for q in predictions["requested"]])
        strict = table[keep]
        # All draws for a given query must agree on whether its request was seen.
        if table.assign(keep=keep).groupby("query").keep.nunique().max() != 1:
            raise ValueError("Requested conditions disagree within a query")
        result = dict(requests=int(strict["query"].nunique()),
                      total_requests=int(table["query"].nunique()), prediction={})
        for method in ("forest", "residual_mlp"):
            d = np.abs(predictions[method][keep] - predictions["observed"][keep])
            result["prediction"][method] = dict(parameter_mae=float(d[:,:5].mean()),
                                                grade_mae=float(d[:,5:].mean()))
        result["ranking"] = _score_table(strict, ["forest","residual_mlp","node","oracle"]).to_dict(orient="records")
        old = strict.loc[strict.groupby("query").forest.idxmin()].sort_values("query").grammar.to_numpy()
        new = strict.loc[strict.groupby("query").residual_mlp.idxmin()].sort_values("query").grammar.to_numpy()
        delta = new-old
        rng = np.random.default_rng(seed)
        result["paired_delta"] = dict(mean=float(delta.mean()),
            ci95=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975]).tolist())
        summary[split] = result
    (out/"strict_split_audit.json").write_text(json.dumps(summary,indent=2))
    return summary
