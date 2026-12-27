"""Matched actual-graph observer benchmark; all candidate pools are shared."""
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from tqdm.auto import tqdm

from nodefield import NodeField, GraphConditionRegressor
from sklearn.ensemble import RandomForestRegressor
from nodefield.domains.artificial.study import artificial_condition_error
from nodefield.generation.feasibility_repair import FeasibilityRepair
from .error_sources import heldout_references
from .reconstruction_supervision import saved_split


def _node_predict(model, graphs, batch_size=64):
    """The old re-embedding + set observer, padded across graph sizes."""
    rows = []
    for start in range(0,len(graphs),batch_size):
        x = model.domain_adapter.embeddings(graphs[start:start+batch_size])
        width = max(map(len,x))
        nodes = torch.zeros((len(x),width,model.backbone.node_dim),device=model.device)
        mask = torch.zeros(nodes.shape[:2],dtype=torch.bool,device=model.device)
        for i,values in enumerate(x):
            nodes[i,:len(values)] = torch.as_tensor(values,device=model.device)
            mask[i,:len(values)] = True
        with torch.no_grad():
            rows.append(model.context.predict(nodes,mask,target_dim=model.domain_adapter.condition_dim).cpu().numpy())
    return np.concatenate(rows)


def _unique_conditions(examples,adapter,limit):
    q = adapter.conditions(examples)
    _,idx = np.unique(q,axis=0,return_index=True)
    idx = sorted(idx)[:limit]
    return [examples[i] for i in idx],q[idx]


def _paired_metrics(table, methods=("node","forest","hybrid","oracle")):
    raw = table.groupby("query").first()
    result=[]
    picks={}
    for method in methods:
        idx = table.groupby("query")[method].idxmin()
        chosen = table.loc[idx].sort_values("query")
        picks[method]=chosen
        values=chosen["grammar"].to_numpy()
        result.append(dict(method=method,queries=len(values),grammar=float(values.mean()),
            exact=float((values==0).mean()),feasible=float((chosen["violations"]==0).mean()),
            violations=float(chosen["violations"].mean()),
            beats_first=float((values<raw["grammar"].to_numpy()).mean()),
            rank_correlation=float(np.nanmean([spearmanr(g[method],g["grammar"]).statistic
                if g[method].nunique()>1 and g["grammar"].nunique()>1 else np.nan
                for _,g in table.groupby("query")]))))
    result.insert(0,dict(method="first",queries=len(raw),grammar=float(raw["grammar"].mean()),
        exact=float((raw["grammar"]==0).mean()),feasible=float((raw["violations"]==0).mean()),
        violations=float(raw["violations"].mean())))
    d = picks["forest"]["grammar"].to_numpy()-picks["node"]["grammar"].to_numpy()
    rng=np.random.default_rng(281)
    sample=rng.integers(0,len(d),(10000,len(d)))
    interval=np.quantile(d[sample].mean(1),[.025,.975])
    return result, dict(delta=float(d.mean()),ci95=interval.tolist(),
                        wins=int((d<0).sum()),losses=int((d>0).sum()),ties=int((d==0).sum()))


def benchmark(model_path, manifest_path, output, *, train_limit=4096, query_limit=51,
              draws=8, workers=4, device="mps", seed=7813, forest_size=128):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(manifest_path).read_text())
    model=NodeField.load(model_path,device=device)
    adapter=model.domain_adapter
    adapter.workers=workers
    if hasattr(adapter.node_transformer,"workers"):
        adapter.node_transformer.workers=workers
    train=saved_split(manifest,split="train",limit=train_limit)
    val=saved_split(manifest,split="validation",limit=10000)
    test=heldout_references(manifest,limit=10000,seed=seed)
    forest=GraphConditionRegressor.from_node_transformer(adapter.node_transformer,
        workers=workers,seed=seed, estimator=RandomForestRegressor(n_estimators=forest_size,min_samples_leaf=2,n_jobs=workers,random_state=seed))
    started=perf_counter()
    forest.fit(adapter.graphs(train),adapter.conditions(train))
    fit_seconds=perf_counter()-started
    print("FOREST_FIT",len(train),fit_seconds,flush=True)
    model.domain_adapter.graph_condition_regressor=forest
    # Compare clean independent parameter prediction and the intended ranking
    # task on raw decoded graphs. Neither validation nor test labels enter fit.
    result={"train_count":len(train),"forest_fit_seconds":fit_seconds,
            "draws":draws,"source":str(model_path),"seed":seed}
    all_tables=[]
    for split, examples in (("validation",val),("test",test)):
        if not examples:continue
        examples,q=_unique_conditions(examples,adapter,query_limit)
        clean_graphs=adapter.graphs(examples)
        old=_node_predict(model,clean_graphs)
        new=forest.predict(clean_graphs)
        result[f"{split}_clean"]={
            "count":len(q),"node_mae":float(np.abs(old-q).mean()),"forest_mae":float(np.abs(new-q).mean()),
            "node_rounded_exact":float(np.all(np.rint(old)==q,axis=1).mean()),
            "forest_rounded_exact":float(np.all(np.rint(new)==q,axis=1).mean()),
            "node_parameter_mae":np.abs(old-q).mean(0).tolist(),
            "forest_parameter_mae":np.abs(new-q).mean(0).tolist(),
        }
        print(split,"CLEAN",result[f"{split}_clean"],flush=True)
        rows=[];graphs=[];targets=[];queries=[];draw_ids=[]
        t=perf_counter()
        # Decode each fixed draw for all conditions. All scoring strategies
        # subsequently select from exactly the same candidates.
        with FeasibilityRepair.resolve(model,0,None,seed,workers=workers) as decoder:
            for draw in tqdm(range(draws),desc=f"{split}: common graph candidates"):
                proposals=model.propose(q,seed=seed+(100000 if split=="test" else 0)+draw)
                candidates=decoder.decode_many(proposals)
                for i,candidate in enumerate(candidates):
                    if candidate is not None:
                        graphs.append(candidate.graph);targets.append(q[i]);queries.append(i);draw_ids.append(draw)
        decode_seconds=perf_counter()-t
        targets=np.asarray(targets)
        actual=artificial_condition_error(targets,graphs)
        violations=model.ensure_feasibility().number_of_violations(graphs)
        t=perf_counter()
        old_pred=_node_predict(model,graphs)
        old_seconds=perf_counter()-t
        t=perf_counter()
        new_pred=forest.predict(graphs)
        forest_seconds=perf_counter()-t
        # Existing scoring scales are the frozen set-to-context scales.
        old_scale=model.context.scale.detach().cpu().numpy()
        old_score=np.mean(((old_pred-targets)/old_scale)**2,axis=1)
        new_score=np.mean(((new_pred-targets)/forest.scale)**2,axis=1)
        table=pd.DataFrame(dict(split=split,query=queries,draw=draw_ids,grammar=actual,
            oracle=actual,node=old_score,forest=new_score,violations=violations))
        # Combine within-query ranks, so incompatible score scales do not matter.
        table["hybrid"]=table.groupby("query")["node"].rank(pct=True)+table.groupby("query")["forest"].rank(pct=True)
        table.to_csv(out/f"{split}_candidates.csv",index=False)
        metrics,paired=_paired_metrics(table)
        result[f"{split}_generated"]=dict(metrics=metrics,paired_forest_vs_node=paired,
            decode_seconds=decode_seconds,node_score_seconds=old_seconds,forest_score_seconds=forest_seconds,
            generated=len(graphs),requests=len(q))
        print(split,"GENERATED",json.dumps(result[f"{split}_generated"]),flush=True)
        all_tables.append(table)
        (out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    pd.concat(all_tables).to_csv(out/"candidates.csv",index=False)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("manifest")
    parser.add_argument("output")
    parser.add_argument("--train-limit",type=int,default=4096)
    parser.add_argument("--query-limit",type=int,default=51)
    parser.add_argument("--draws",type=int,default=8)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--device",default="mps")
    parser.add_argument("--seed",type=int,default=7813)
    parser.add_argument("--forest-size",type=int,default=128)
    args=parser.parse_args()
    benchmark(args.model,args.manifest,args.output,train_limit=args.train_limit,
              query_limit=args.query_limit,draws=args.draws,workers=args.workers,device=args.device,
              seed=args.seed,forest_size=args.forest_size)

# The following functions support a more detailed held-out selection study.
# They use the same original AbstractGraph decomposition, not a motif oracle
# inside the feature construction.
def _feature_matrix(adapter, observer, graphs):
    """Exact full-dimensional graph counts, bypassing the field's SVD."""
    from scipy.sparse import csr_matrix,vstack
    from nodefield.representation.abstract_structure_nodes import AbstractStructureNodeEncoder
    transformer=adapter.node_transformer
    if isinstance(transformer,AbstractStructureNodeEncoder):
        # Its optimized sparse rows sum to the original AbstractGraphTransformer.
        return vstack([csr_matrix(x.sum(0)) for x in transformer.transform(graphs)]).tocsr()
    return observer.model.transformer_.transform(observer._graphs(graphs)).tocsr()


def _pool(model, examples, out, split, *, queries, draws, seed, workers):
    import cloudpickle
    from joblib import Parallel, delayed, parallel_config
    from nodefield.domains.artificial.study import artificial_condition_error
    path=out/f"{split}_pool.pkl"
    if path.exists():
        with path.open("rb") as f:return cloudpickle.load(f)
    adapter=model.domain_adapter
    refs,q=_unique_conditions(examples,adapter,queries)
    packets=[];targets=[];qid=[];did=[]
    for draw in tqdm(range(draws),desc=f"Propose {split} pool"):
        proposed=model.propose(q,seed=seed+draw)
        packets.extend(proposed);targets.extend(q);qid.extend(range(len(q)));did.extend([draw]*len(q))
    with parallel_config(backend="loky",inner_max_num_threads=1):
        decoded=Parallel(n_jobs=workers,return_as="generator")(delayed(model.decoder)(p) for p in packets)
        found=[model._validate_candidate(c,p) for c,p in zip(
            tqdm(decoded,total=len(packets),desc=f"Decode {split} pool"),packets)]
    keep=np.array([c is not None for c in found]);graphs=[c.graph for c in found if c is not None]
    targets=np.asarray(targets)[keep]
    errors=artificial_condition_error(targets,graphs)
    violations=model.ensure_feasibility().number_of_violations(graphs)
    old=_node_predict(model,graphs)
    scale=model.context.scale.detach().cpu().numpy()
    score=np.mean(((old-targets)/scale)**2,axis=1)
    data=dict(refs=adapter.graphs(refs),q=q,graphs=graphs,targets=targets,
              query=np.asarray(qid)[keep],draw=np.asarray(did)[keep],grammar=errors,violations=violations,
              node=score,node_prediction=old)
    with path.open("wb") as f:cloudpickle.dump(data,f)
    return data


def _augment_features(x):
    """Raw counts, normalized participation frequencies and basic size ratios."""
    from scipy.sparse import hstack,csr_matrix
    n=np.maximum(1.,np.asarray(x[:,0].toarray()).ravel())
    degree=np.asarray(x[:,1].toarray()).ravel()
    return hstack([x,x.multiply(1/n[:,None]),csr_matrix(np.c_[degree/2-n+1,degree/n])]).tocsr()


def _score_table(table, methods):
    rows=[]
    for method in methods:
        chosen=table.loc[table.groupby("query")[method].idxmin()].sort_values("query")
        rows.append(dict(method=method,grammar=float(chosen.grammar.mean()),exact=float((chosen.grammar==0).mean()),
                         feasible=float((chosen.violations==0).mean()),violations=float(chosen.violations.mean())))
    return pd.DataFrame(rows)


def refinement_study(model_path,manifest_path,output,*,workers=6,device="mps",seed=7813,
                     train_queries=154,train_draws=8,test_queries=51,test_draws=8):
    """Separate model selection on validation from a once-only test comparison.

    Compare several regressors on identical AbstractGraph features. Then test
    a condition-conditioned scalar error model trained on independently scored
    generated training graphs; this is a different object from a vector
    observer and never labels an invalid graph with its requested condition.
    """
    import cloudpickle
    from scipy.sparse import hstack,csr_matrix
    from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor

    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(model_path,device=device);a=model.domain_adapter
    a.workers=workers
    a.node_transformer.workers=workers
    manifest=json.loads(Path(manifest_path).read_text())
    train=saved_split(manifest,split="train",limit=4096)
    validation=saved_split(manifest,split="validation",limit=10000)
    test=heldout_references(manifest,limit=10000,seed=seed)
    raw=GraphConditionRegressor.from_node_transformer(a.node_transformer,workers=workers,seed=seed,
        estimator=RandomForestRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=workers,random_state=seed))
    raw.fit(a.graphs(train),a.conditions(train))
    # Reuse full unprojected graph features across all candidate regressors.
    start=perf_counter()
    x=_feature_matrix(a,raw,a.graphs(train))
    q=a.conditions(train);scale=raw.scale
    augmented=_augment_features(x)
    # Exact same decomposition, two feature parameterizations. Separate target
    # forests may avoid mixed split preferences across output coordinates.
    def rf(leaf=1):
        return RandomForestRegressor(n_estimators=128,min_samples_leaf=leaf,n_jobs=workers,random_state=seed)
    models={"rf_raw":(rf(2),x),"rf_normalized":(rf(1),augmented),
            "rf_separate":(MultiOutputRegressor(rf(1),n_jobs=1),augmented),
            "extra_trees":(ExtraTreesRegressor(n_estimators=128,n_jobs=workers,random_state=seed),augmented),
            "ridge":(Ridge(alpha=.1,solver="lsqr"),augmented)}
    for name,(reg,features) in models.items():
        t=perf_counter();reg.fit(features,q);print("REGRESSOR_FIT",name,perf_counter()-t,flush=True)
    base=Ridge(alpha=.1,solver="lsqr").fit(augmented,q)
    residual=rf(2).fit(augmented,q-base.predict(augmented))
    def predictions(x):
        xx=_augment_features(x)
        res={name:reg.predict(x if name=="rf_raw" else xx) for name,(reg,_) in models.items()}
        res["ridge_rf_residual"]=base.predict(xx)+residual.predict(xx)
        return res
    print("FEATURE_AND_MODEL_FIT_SECONDS",perf_counter()-start,flush=True)

    # Generate actual independent experimental outcomes only on training
    # contexts. Model selection never observes test scores.
    training_pool=_pool(model,train,out,"train",queries=train_queries,draws=train_draws,
                        seed=seed+300000,workers=workers)
    train_x=_feature_matrix(a,raw,training_pool["graphs"])
    def error_features(features, pool,pred):
        # Keep raw full graph counts, condition and each predicted discrepancy
        # as separate channels. Scalar target is the measured actual error.
        return hstack([_augment_features(features),csr_matrix(np.c_[pool["targets"],
           pred["rf_raw"], pred["ridge_rf_residual"],pool["node_prediction"],
           np.abs(pred["rf_raw"]-pool["targets"]),
           np.abs(pred["ridge_rf_residual"]-pool["targets"]),
           np.abs(pool["node_prediction"]-pool["targets"])])]).tocsr()
    pred_train=predictions(train_x)
    supervised=error_features(train_x,training_pool,pred_train)
    critic=rf(3).fit(supervised,training_pool["grammar"])
    print("MEASURED_TRAINING_GRAPHS",train_x.shape[0],flush=True)
    # Compare learned error alone and combined rank. Use validation for flags.
    stages={};summary={}
    for split, examples,offset in (("validation",validation,0),("test",test,100000)):
        pool=_pool(model,examples,out,split,queries=test_queries,draws=test_draws,seed=seed+offset,workers=workers)
        clean_x=_feature_matrix(a,raw,pool["refs"]);clean_pred=predictions(clean_x)
        clean={name:dict(mae=float(np.abs(pred-pool["q"]).mean()),exact=float(np.all(np.rint(pred)==pool["q"],axis=1).mean()))
               for name,pred in clean_pred.items()}
        gen_x=_feature_matrix(a,raw,pool["graphs"]);pred=predictions(gen_x)
        table=pd.DataFrame({k:pool[k] for k in ("query","draw","grammar","violations","node")})
        table["first"]=table.draw
        table["oracle"]=table.grammar
        for name,y in pred.items():
            table[name]=np.mean(((y-pool["targets"])/scale)**2,axis=1)
        table["critic"]=critic.predict(error_features(gen_x,pool,pred))
        for name in ("rf_raw","rf_normalized","rf_separate","extra_trees","ridge","ridge_rf_residual","critic"):
            table["node+"+name]=table.groupby("query")["node"].rank(pct=True)+table.groupby("query")[name].rank(pct=True)
        methods=[k for k in table if k not in ("query","draw","grammar","violations")]
        result=_score_table(table,methods)
        print(split,"CLEAN",json.dumps(clean),flush=True)
        print(split,"RANK",result.sort_values("grammar").to_string(index=False),flush=True)
        table.to_csv(out/f"{split}_ranking.csv",index=False)
        result.to_csv(out/f"{split}_ranking_summary.csv",index=False)
        stages[split]=table
        summary[split]={"clean":clean,"ranking":result.to_dict(orient="records")}
        if split=="validation":
            eligible=result[~result.method.isin(["oracle","first"])]
            selected=str(eligible.sort_values(["grammar","violations"]).iloc[0].method)
            vector=eligible[eligible.method.isin(pred)]
            selected_vector=str(vector.sort_values(["grammar","violations"]).iloc[0].method)
            summary["selected"]=selected;summary["selected_vector"]=selected_vector
        else:
            pairs=table.loc[table.groupby("query")[selected].idxmin()].sort_values("query").grammar.to_numpy()-table.loc[table.groupby("query")["node"].idxmin()].sort_values("query").grammar.to_numpy()
            rng=np.random.default_rng(seed)
            summary["test_selected_vs_node"]={"method":selected,"delta":float(pairs.mean()),
                "ci95":np.quantile(pairs[rng.integers(0,len(pairs),(10000,len(pairs)))].mean(1),[.025,.975]).tolist(),
                "wins":int((pairs<0).sum()),"losses":int((pairs>0).sum())}
        (out/"refinement_results.json").write_text(json.dumps(summary,indent=2))
    return summary


def node_moment_features(transformer, graphs):
    """Permutation-invariant raw counts plus distribution statistics from same decomposition."""
    from scipy.sparse import csr_matrix,hstack,vstack
    values=[]
    for rows in tqdm(transformer.transform(graphs),desc="Aggregate raw node-feature distributions"):
        x=csr_matrix(rows)
        n=max(1,x.shape[0])
        sums=csr_matrix(x.sum(0));mean=sums/n
        std=csr_matrix(np.sqrt(np.maximum(np.asarray(x.power(2).sum(0))/n-mean.toarray()**2,0)))
        maximum=csr_matrix(x.max(axis=0))
        active=csr_matrix((x!=0).sum(0))
        values.append(hstack([sums,mean,std,maximum,active/n]).tocsr())
    return vstack(values).tocsr()


def moment_study(model_path,manifest_path,shared_pool,output,*,workers=6,device="cpu",seed=7813):
    """Compare graph-count RF against richer pooling of the same decomposition."""
    import cloudpickle
    from scipy.sparse import hstack,csr_matrix
    from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(model_path,device=device);a=model.domain_adapter
    a.workers=workers;a.node_transformer.workers=workers
    manifest=json.loads(Path(manifest_path).read_text())
    train=saved_split(manifest,split="train",limit=4096);q=a.conditions(train)
    scale=np.maximum(q.std(0),1e-6);x=node_moment_features(a.node_transformer,a.graphs(train))
    def rf(leaf=1):return RandomForestRegressor(n_estimators=128,min_samples_leaf=leaf,n_jobs=workers,random_state=seed)
    regs={"moment_rf":rf(2),"moment_separate":MultiOutputRegressor(rf(1),n_jobs=1),
          "moment_extra":ExtraTreesRegressor(n_estimators=128,n_jobs=workers,random_state=seed),
          "moment_ridge":Ridge(alpha=.1,solver="lsqr")}
    for name,reg in regs.items():
        t=perf_counter();reg.fit(x,q);print(name,"FIT",perf_counter()-t,flush=True)
    baseline=regs["moment_ridge"]
    residual=rf(2).fit(x,q-baseline.predict(x))
    def predict(x):
        pred={name:r.predict(x) for name,r in regs.items()}
        pred["moment_residual"]=baseline.predict(x)+residual.predict(x)
        return pred
    def load(split):
        path=Path(shared_pool)/f"{split}_pool.pkl"
        # Wait only while the sibling pooled benchmark is constructing data.
        from time import sleep
        for _ in range(90):
            if path.exists():
                try:
                    with path.open("rb") as f:return cloudpickle.load(f)
                except EOFError:pass
            sleep(2)
        raise FileNotFoundError(path)
    tr=load("train");tx=node_moment_features(a.node_transformer,tr["graphs"])
    def critic_features(x,pool,preds):
        return hstack([x,csr_matrix(np.c_[pool["targets"],preds["moment_rf"],preds["moment_residual"],
            pool["node_prediction"],np.abs(preds["moment_rf"]-pool["targets"]),
            np.abs(preds["moment_residual"]-pool["targets"]),np.abs(pool["node_prediction"]-pool["targets"])])]).tocsr()
    critic=rf(3).fit(critic_features(tx,tr,predict(tx)),tr["grammar"])
    summary={}
    for split in ("validation","test"):
        pool=load(split)
        clean_x=node_moment_features(a.node_transformer,pool["refs"]);clean_pred=predict(clean_x)
        clean={n:dict(mae=float(np.abs(p-pool["q"]).mean()),exact=float(np.all(np.rint(p)==pool["q"],axis=1).mean())) for n,p in clean_pred.items()}
        gen_x=node_moment_features(a.node_transformer,pool["graphs"]);pred=predict(gen_x)
        table=pd.DataFrame({k:pool[k] for k in ("query","draw","grammar","violations","node")})
        table["oracle"]=table.grammar
        for n,p in pred.items():table[n]=np.mean(((p-pool["targets"])/scale)**2,axis=1)
        table["moment_critic"]=critic.predict(critic_features(gen_x,pool,pred))
        for name in tuple(pred)+("moment_critic",):
            table["node+"+name]=table.groupby("query")["node"].rank(pct=True)+table.groupby("query")[name].rank(pct=True)
        methods=[k for k in table if k not in ("query","draw","grammar","violations")]
        scores=_score_table(table,methods)
        print(split,"MOMENT_CLEAN",json.dumps(clean),flush=True)
        print(split,"MOMENT_RANK",scores.sort_values("grammar").to_string(index=False),flush=True)
        if split=="validation":
            selected=str(scores[~scores.method.isin(["oracle"])].sort_values(["grammar","violations"]).iloc[0].method)
            selected_vec=str(scores[scores.method.isin(pred)].sort_values(["grammar","violations"]).iloc[0].method)
            summary["selected"]=selected;summary["selected_vector"]=selected_vec
        if split=="test":
            rng=np.random.default_rng(seed)
            old=table.loc[table.groupby("query")["node"].idxmin()].sort_values("query").grammar.to_numpy()
            summary["test_comparison"]={}
            for name in (selected,selected_vec):
                delta=table.loc[table.groupby("query")[name].idxmin()].sort_values("query").grammar.to_numpy()-old
                summary["test_comparison"][name]={"delta":float(delta.mean()),
                    "ci95":np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975]).tolist()}
        summary[split]=dict(clean=clean,ranking=scores.to_dict(orient="records"))
        table.to_csv(out/f"{split}_ranking.csv",index=False)
        scores.to_csv(out/f"{split}_ranking_summary.csv",index=False)
        (out/"moments_results.json").write_text(json.dumps(summary,indent=2))
    return summary


def molecular_study(model_path,manifest_path,output,*,workers=6,device="mps",seed=8811,
                    train_limit=1024,query_limit=36,draws=6):
    """Check the same graph observer on NSPPK; direct re-embedding is the oracle."""
    from joblib import Parallel, delayed, parallel_config
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(model_path,device=device);a=model.domain_adapter
    a.workers=workers
    if hasattr(a.node_transformer,"n_jobs"):a.node_transformer.n_jobs=workers
    manifest=json.loads(Path(manifest_path).read_text())
    train=saved_split(manifest,split="train",limit=train_limit)
    test=heldout_references(manifest,limit=query_limit,seed=seed)
    observer=GraphConditionRegressor.from_node_transformer(a.node_transformer,workers=workers,
                  seed=seed,estimator=RandomForestRegressor(n_estimators=64,min_samples_leaf=4,n_jobs=workers,random_state=seed))
    t=perf_counter();observer.fit(a.graphs(train),a.conditions(train))
    fitted=perf_counter()-t
    print("MOL_FOREST_FIT",len(train),fitted,flush=True)
    q=a.conditions(test)
    def l2(actual,requested):return np.linalg.norm(actual-requested,axis=1)/np.maximum(np.linalg.norm(requested,axis=1),1e-8)
    actual_graphs=a.graphs(test)
    old=_node_predict(model,actual_graphs)
    new=observer.predict(actual_graphs)
    clean=dict(node=float(l2(old,q).mean()),forest=float(l2(new,q).mean()))
    print("MOL_CLEAN",clean,flush=True)
    packets=[];targets=[];queries=[];draw_ids=[]
    for draw in range(draws):
        packets.extend(model.propose(q,seed=seed+draw))
        targets.extend(q);queries.extend(range(len(q)));draw_ids.extend([draw]*len(q))
    t=perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        decoded=Parallel(n_jobs=workers,return_as="generator")(delayed(model.decoder)(p) for p in packets)
        candidates=[model._validate_candidate(c,p) for c,p in zip(
            tqdm(decoded,total=len(packets),desc="Decode molecular pool"),packets)]
    decode_seconds=perf_counter()-t
    keep=np.asarray([c is not None for c in candidates])
    graphs=[c.graph for c in candidates if c is not None]
    q=np.asarray(targets)[keep]
    t=perf_counter();prediction=a.descriptor(graphs);actual_time=perf_counter()-t
    t=perf_counter();old=_node_predict(model,graphs);node_time=perf_counter()-t
    t=perf_counter();new=observer.predict(graphs);forest_time=perf_counter()-t
    actual=l2(prediction,q)
    table=pd.DataFrame(dict(query=np.asarray(queries)[keep],draw=np.asarray(draw_ids)[keep],grammar=actual,
        oracle=actual,node=l2(old,q),forest=l2(new,q),violations=model.ensure_feasibility().number_of_violations(graphs)))
    table["hybrid"]=table.groupby("query").node.rank(pct=True)+table.groupby("query").forest.rank(pct=True)
    table.to_csv(out/"candidates.csv",index=False)
    metrics,paired=_paired_metrics(table)
    result=dict(clean=clean,metrics=metrics,paired_forest_vs_node=paired,train_count=len(train),
                test_count=len(test),draws=draws,fit_seconds=fitted,decode_seconds=decode_seconds,
                actual_seconds=actual_time,node_seconds=node_time,forest_seconds=forest_time,
                actual_prediction_errors=dict(node=float(l2(old,prediction).mean()),
                    forest=float(l2(new,prediction).mean())))
    (out/"results.json").write_text(json.dumps(result,indent=2))
    print("MOL_GENERATED",json.dumps(result),flush=True)
    return result


def repair_study(model_path,manifest_path,shared_pool,output,*,workers=6,seed=9131,queries=24,budget=24):
    """Paired actual graph edits with equal budgets; measure actual grammar after search."""
    from nodefield.training.feasibility_exploration import FeasibilityGuidance, guided_graph_search
    from joblib import Parallel, delayed, parallel_config
    import cloudpickle
    from dataclasses import replace
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    model=NodeField.load(model_path,device="cpu");a=model.domain_adapter
    a.workers=workers;a.node_transformer.workers=workers
    manifest=json.loads(Path(manifest_path).read_text())
    train=saved_split(manifest,split="train",limit=4096)
    test=heldout_references(manifest,limit=10000,seed=seed)
    # Different deterministic subset of test classes; same starting graph per method.
    examples,q=_unique_conditions(test,a,queries)
    observer=GraphConditionRegressor.from_node_transformer(a.node_transformer,workers=workers,seed=seed,
        estimator=RandomForestRegressor(n_estimators=128,min_samples_leaf=2,n_jobs=workers,random_state=seed))
    observer.fit(a.graphs(train),a.conditions(train))
    old_scorer=model.scorer
    valpath=Path(shared_pool)/"validation_candidates.csv"
    if valpath.exists():
        val=pd.read_csv(valpath)
        normalizers={k:max(float(val[k].median()),1e-6) for k in ("node","forest")}
    else:
        normalizers={"node":1.,"forest":1.}
    model.domain_adapter.graph_condition_regressor=observer
    a.feedback="graph";graph_scorer=a.scorer(model.context)
    a.feedback="learned"
    # Both methods use exactly the same fixed graph and learned feasibility.
    proposals=model.propose(q,seed=seed)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        starts=Parallel(n_jobs=workers)(delayed(model.decoder)(p) for p in proposals)
    observer.set_workers(1);a.workers=1;a.node_transformer.workers=1
    def trial(i,start,condition):
        if start is None:return []
        torch.set_num_threads(1)
        rows=[]
        initial=artificial_condition_error(condition[None],[start.graph])[0]
        for name,scorer in (("node",old_scorer),("forest",graph_scorer)):
            def fidelity(candidates):
                return scorer(condition,candidates)/normalizers[name]
            begin=perf_counter()
            orig,final,accepted,_,scored,attempts=guided_graph_search(model,condition,[start],
                 guidance=FeasibilityGuidance(),budget=budget,seed=seed+i,
                 fidelity=fidelity,stop_on_feasible=False)
            actual=artificial_condition_error(condition[None],[final.candidate.graph])[0]
            rows.append(dict(query=i,method=name,initial_grammar=float(initial),grammar=float(actual),
                 initial_violations=orig.violations,violations=final.violations,accepted=bool(accepted),
                 scored=scored,attempts=attempts,seconds=perf_counter()-begin))
        return rows
    with parallel_config(backend="loky",inner_max_num_threads=1):
        batches=Parallel(n_jobs=workers,return_as="generator")(delayed(trial)(i,c,condition)
                                      for i,(c,condition) in enumerate(zip(starts,q)))
        rows=[]
        for group in tqdm(batches,total=len(starts),desc="Paired local graph repair"):
            rows.extend(group)
            pd.DataFrame(rows).to_csv(out/"repairs.csv",index=False)
    frame=pd.DataFrame(rows);summary=frame.groupby("method").mean(numeric_only=True)
    print("REPAIR_SUMMARY",summary.to_string(),flush=True)
    return summary
