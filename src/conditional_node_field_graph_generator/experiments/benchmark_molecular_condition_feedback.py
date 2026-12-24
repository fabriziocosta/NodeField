"""Matched direct, learned structural critic and hybrid molecular feedback.

Replay the *same* saved learned node proposals, atom inventory and initial
graphs. Only condition feedback changes; node-vector reconstruction,
feasibility, generic moves, seed, exact N/E and candidate budget are identical.
The target molecule is used only for post-generation independent evaluation.
"""
from __future__ import annotations
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

import argparse,ast,hashlib,json,time,subprocess,os
from pathlib import Path
import numpy as np

SOURCE=Path(".artifacts/molecular_size_scaling/throughput_100k_model")
CRITIC=Path(".artifacts/molecular_size_scaling/molecular_critic/critic.pkl")
OUT=Path(".artifacts/molecular_hybrid_feedback")
LEGACY="00e943d"
_ARMS=(("direct","direct",1.),("critic","critic",0.),
       ("hybrid_direct25","hybrid",.25),("hybrid_direct50","hybrid",.5),("hybrid_direct75","hybrid",.75))
_EV=_CRITIC=_LEGACY=None


def init(source,critic_path):
    global _EV,_CRITIC,_LEGACY
    if _EV is not None:return
    from joblib.externals import cloudpickle
    from threadpoolctl import threadpool_limits
    from conditional_node_field_graph_generator.experiments.molecular_condition_critic import load_critic
    from conditional_node_field_graph_generator.experiments import molecular_nsppk_raw_condition as module
    threadpool_limits(limits=1)
    with (Path(source)/"evaluation-model.pkl").open("rb") as f:_EV=load_trusted_artifact(f)
    _CRITIC=load_critic(critic_path)
    # Compile the prior revision's actual direct function, not a reimplementation.
    code=subprocess.check_output(["git","show",f"{LEGACY}:scripts/molecular_nsppk_raw_condition.py"],text=True)
    tree=ast.parse(code);fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="raw_search_result")
    scope=dict(vars(module));exec(compile(ast.Module(body=[fn],type_ignores=[]),"<legacy direct feedback>","exec"),scope)
    _LEGACY=scope["raw_search_result"]


def score(p,target,r,a,method,elapsed,evaluated):
    from conditional_node_field_graph_generator.experiments.molecular_condition_critic import profile, structure_error
    from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
    from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
    atoms,z,q=p["atoms"],p["z"],p["q"]
    rec=_EV.score(atoms,a,z,q,target,method,elapsed,evaluated,r)
    rec.update(critic_score=None,structural_profile_error=None,exact_ne=False)
    if rec["valid"]:
        raw=fast_graph_transform([typed_graph(atoms,a)],_EV.raw.graph_kernel).toarray()
        rec["critic_score"]=float(_CRITIC.predict(atoms,np.asarray([a]),q,actual_q=raw)[0])
        # Access reference target only here, after the candidate is fixed.
        rec["structural_profile_error"]=structure_error(profile(target.atoms,target.adjacency),profile(atoms,a))
        rec["exact_ne"]=bool(len(a)==len(atoms) and np.count_nonzero(np.triu(a,1))==p["required_edges"])
    rec["valid_novel"]=bool(rec["valid"] and rec.get("novel"))
    return rec


def run_case(spec,source,critic_path,scale,budget,seed,legacy_ids,arms_spec):
    first_task=_EV is None;loaded=time.perf_counter()
    init(source,critic_path)
    worker_initialization_s=time.perf_counter()-loaded if first_task else 0.
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result
    p,target,r,initial,prior_direct=spec
    idx=int(r["target_id"]);s=seed+idx
    a=np.asarray(initial["adjacency"],np.int8) if initial["valid"] else None
    if a is not None and not np.array_equal(p["atoms"],initial["atoms"]):
        raise ValueError("Saved initial atom order mismatch")
    start_hash=hashlib.sha256(np.asarray(p["atoms"],int).tobytes()+(a.tobytes() if a is not None else b"invalid")).hexdigest()
    ref=score(p,target,r,a,"initial",float(initial["seconds"]),0)
    ref.update(start_hash=start_hash,feedback_mode="initial",direct_fraction=None,search_seconds=0.,
               scoring_seconds=0.,initial_seconds=float(initial["seconds"]),total_seconds=float(initial["seconds"]))
    rows=[ref];validation=None
    # Rotate order across queries, without changing per-query seed.
    arms=arms_spec[idx%len(arms_spec):]+arms_spec[:idx%len(arms_spec)]
    for order,(name,mode,alpha) in enumerate(arms):
        if a is None:
            final=None;dt=0.;evaluated=0;trace=None;objective=None
        else:
            now=time.perf_counter()
            rep=raw_search_result(_EV,p["atoms"],a,p["z"],p["q"],"graph_raw_plus_feasibility",
                                  budget,s,target_loss=None,feedback_mode=mode,critic=_CRITIC if mode!="direct" else None,
                                  critic_scale=scale,direct_fraction=alpha)
            dt=time.perf_counter()-now;final=rep.adjacency;evaluated=rep.evaluated;trace=rep.trace
            objective=dict(final_loss=rep.final_loss,**rep.final_components)
            if name=="direct" and idx in legacy_ids:
                old=_LEGACY(_EV,p["atoms"],a,p["z"],p["q"],"graph_raw_plus_feasibility",budget,s,target_loss=None)
                validation=dict(target_id=idx,trace_equal=bool(old.trace==rep.trace),
                                adjacency_equal=bool(np.array_equal(old.adjacency,rep.adjacency)),
                                loss_equal=bool(old.final_loss==rep.final_loss),evaluated_equal=bool(old.evaluated==rep.evaluated))
        t=time.perf_counter();rec=score(p,target,r,final,name,dt,evaluated);score_seconds=time.perf_counter()-t
        rec.update(start_hash=start_hash,feedback_mode=mode,direct_fraction=alpha,search_seconds=dt,
                   scoring_seconds=score_seconds,initial_seconds=float(initial["seconds"]),
                   total_seconds=dt+float(initial["seconds"]),objective=objective,worker_first_task=first_task,
                   worker_initialization_s=worker_initialization_s,worker_pid=os.getpid(),mode_order_position=order)
        if name=="direct":
            rec["saved_direct_adjacency_equal"]=bool(final is not None and prior_direct["valid"] and np.array_equal(final,prior_direct["adjacency"]))
            rec["saved_direct_identity_equal"]=bool(rec.get("smiles")==prior_direct.get("smiles"))
        rows.append(rec)
    return rows,validation


def summarize(frame,out):
    import pandas as pd
    df=frame.copy();df["cosine_all"]=df.graph_cosine.fillna(0)
    df["identity_all"]=df.exact_identity.eq(True) if "exact_identity" in df else df.smiles.eq(df.target_smiles)
    # All-request exact identity, novelty and duplicate counts: every invalid
    # request stays in the denominator. Each target is sampled once, so
    # uniqueness is cross-request, not conditional diversity.
    ss=[]
    for size,g in [("all",df),*df.groupby("target_bin",sort=False)]:
        for method,d in g.groupby("method",sort=False):
            v=d[d.valid]
            ss.append(dict(method=method,size_bin=size,requests=len(d),valid=int(d.valid.sum()),
                           valid_novel=int(d.valid_novel.sum()),exact_ne=int(d.exact_ne.sum()),
                           unique_smiles=int(v.smiles.nunique()),duplicates=int(len(v)-v.smiles.nunique()),
                           exact_identity=int(d.identity_all.sum()),cosine_all=d.cosine_all.mean(),
                           raw_l2_valid=v.raw_relative_l2.mean(),morgan_valid=v.morgan_similarity.mean(),
                           structure_error_valid=v.structural_profile_error.mean(),critic_score_valid=v.critic_score.mean(),
                           violations_valid=v.violations.mean(),node_rmse_valid=v.node_rmse.mean(),
                           mean_evaluated=d.evaluated.mean(),median_search_s=d.search_seconds.median(),
                           mean_search_s=d.search_seconds.mean(),median_total_s=d.total_seconds.median(),
                           median_scoring_s=d.scoring_seconds.median()))
    summary=pd.DataFrame(ss);summary.to_csv(out/"summary.csv",index=False)
    prior=df[df.method=="direct"];paired=[]
    rng=np.random.default_rng(914)
    for method in df.method.unique():
        if method in ("initial","direct"):continue
        alt=df[df.method==method];g=prior.merge(alt,on="target_id",suffixes=("_direct","_alt"),validate="one_to_one")
        assert (g.start_hash_direct==g.start_hash_alt).all()
        for size,d in [("all",g),*g.groupby("target_bin_direct",sort=False)]:
            valid=d.valid_direct&d.valid_alt
            metrics={"cosine_all":d.cosine_all_alt-d.cosine_all_direct,
                     "valid_rate":d.valid_alt.astype(float)-d.valid_direct.astype(float),
                     "valid_novel_rate":d.valid_novel_alt.astype(float)-d.valid_novel_direct.astype(float),
                     "search_seconds":d.search_seconds_alt-d.search_seconds_direct}
            for k in ["raw_relative_l2","morgan_similarity","structural_profile_error","critic_score","violations","node_rmse"]:
                metrics[k]=d.loc[valid,k+"_alt"]-d.loc[valid,k+"_direct"]
            for k,delta in metrics.items():
                x=np.asarray(delta.dropna(),float)
                if len(x):
                    boot=x[rng.integers(len(x),size=(5000,len(x)))].mean(1);lo,hi=np.quantile(boot,[.025,.975])
                else:lo=hi=np.nan
                paired.append(dict(method=method,size_bin=size,metric=k,requests=len(d),paired_valid=int(valid.sum()),
                                   observations=len(x),mean_change=x.mean() if len(x) else np.nan,lo95=lo,hi95=hi))
    pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    print(summary[summary.size_bin=="all"].round(4).to_string(index=False),flush=True)


def main():
    import pandas as pd
    from joblib import Parallel,delayed,parallel_config
    from joblib.externals import cloudpickle
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=SOURCE);p.add_argument("--critic",type=Path,default=CRITIC)
    p.add_argument("--output",type=Path,default=OUT);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--limit",type=int);p.add_argument("--legacy-checks",type=int,default=8);p.add_argument("--primary-only",action="store_true");p.add_argument("--sensitivity-only",action="store_true")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    with (a.source/"proposal-packets.pkl").open("rb") as f:d=load_trusted_artifact(f)
    archive=read_json_gz(a.source/"generation.json.gz")
    initial={r["target_id"]:r for r in archive["rows"] if r["method"]=="initial"}
    direct={r["target_id"]:r for r in archive["rows"] if r["method"]=="graph_raw_plus_feasibility"}
    specs=[(p,t,r,initial[r["target_id"]],direct[r["target_id"]]) for p,t,r in d["tasks"]]
    if a.limit:specs=specs[:a.limit]
    critic_meta=json.loads(a.critic.with_name(a.critic.stem.replace("_","-")+"-summary.json").read_text())
    scale=float(critic_meta.get("score_to_squared_l2_scale",critic_meta.get("nll_to_squared_l2_scale")));budget=int(d["budget"]);seed=int(d["seed"])
    arms_spec=tuple(x for x in _ARMS if not a.primary_only or x[0] in ("direct","critic","hybrid_direct50"))
    if a.sensitivity_only:arms_spec=tuple(x for x in _ARMS if x[0] in ("direct","hybrid_direct25","hybrid_direct75"))
    legacy_ids=set(map(int,np.linspace(0,len(specs)-1,min(a.legacy_checks,len(specs)),dtype=int)))
    meta=dict(source=str(a.source),source_metadata=archive["metadata"],critic=str(a.critic),calibration_scale=scale,
              critic_target=critic_meta["target"],arms=[dict(name=k,mode=m,direct_fraction=f) for k,m,f in arms_spec],
              calibration="train-dev mean relative raw L2 squared / mean predicted structural error",
              requested_budget=budget,workers=a.workers,queries=len(specs),seed=seed,legacy_revision=LEGACY,
              legacy_checks=sorted(legacy_ids),same_saved_initial_and_node_proposal=True,fixed_budget=True,
              target_only_for_evaluation=True,search_timing_excludes_independent_final_scoring=True)
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    # Import the worker by its canonical module name even when this
    # script is launched as __main__. Loky then retains the fitted objects
    # in each worker process across all assigned requests (rather than
    # serializing __main__ globals afresh for every job).
    from conditional_node_field_graph_generator.experiments.benchmark_molecular_condition_feedback import run_case as worker_case
    rows=[];checks=[];start=time.perf_counter()
    with (a.output/"partial.jsonl").open("w") as f,parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(worker_case)(s,str(a.source),str(a.critic),scale,budget,seed,legacy_ids,arms_spec) for s in specs)
        for i,(records,v) in enumerate(stream,1):
            for x in records:f.write(json.dumps(x,allow_nan=False)+"\n")
            f.flush();rows.extend(records)
            if v is not None:checks.append(v)
            if i%4==0 or i==len(specs):print(f"Feedback matched {i}/{len(specs)} in {time.perf_counter()-start:.1f}s",flush=True)
    meta["elapsed_seconds"]=time.perf_counter()-start;meta["legacy_equivalence"]=checks
    assert all(all(v[k] for k in ("trace_equal","adjacency_equal","loss_equal","evaluated_equal")) for v in checks),checks
    rows.sort(key=lambda x:(x["target_id"],x["method"]));write_json_gz(a.output/"generation.json.gz",dict(metadata=meta,rows=rows))
    df=pd.DataFrame(rows);df.drop(columns=["adjacency","atoms","objective"],errors="ignore").to_csv(a.output/"measurements.csv",index=False)
    summarize(df,a.output)
    meta["saved_direct_adjacency_equal"]=int(df[df.method=="direct"].saved_direct_adjacency_equal.eq(True).sum())
    meta["saved_direct_identity_equal"]=int(df[df.method=="direct"].saved_direct_identity_equal.eq(True).sum())
    meta["legacy_equivalence_all"]=bool(len(checks)==len(legacy_ids) and all(v["trace_equal"] for v in checks))
    (a.output/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("COMPLETE",meta,flush=True)
if __name__=="__main__":main()
