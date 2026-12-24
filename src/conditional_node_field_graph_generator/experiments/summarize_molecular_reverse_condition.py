"""Independent validation, actual graph re-embedding metrics, paired uncertainty."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from joblib import Parallel,delayed,parallel_config
from conditional_node_field_graph_generator.experiments.molecular_reverse_condition import OUT
from conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition import QUERY
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import profile,structure_error
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,molecule,fingerprint_similarity

_EV=_TARGETS=None


def init(query):
    global _EV,_TARGETS
    if _EV is None:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
        _EV=load_trusted_artifact(open(Path(query)/"evaluation-model.pkl","rb"))
        d=load_trusted_artifact(open(Path(query)/"proposal-packets.pkl","rb"))
        _TARGETS={r["target_id"]:(p["q"],t,profile(t.atoms,t.adjacency)) for p,t,r in d["tasks"]}


def verify_row(row,query):
    init(query)
    from rdkit import Chem
    q,t,tp=_TARGETS[row["target_id"]]
    if not row["valid"]:
        return dict(verified_valid=False,structural_profile_error=None,max_l2_delta=None,max_cos_delta=None)
    atoms=np.asarray(row["atoms"],int);a=np.asarray(row["adjacency"],np.int8)
    mol=molecule(atoms,a,allow_aromatic=True);assert mol is not None
    smiles=Chem.MolToSmiles(mol,isomericSmiles=False)
    assert smiles==row["smiles"] and bool(smiles not in _EV.train_smiles)==bool(row["novel"])
    assert len(a)==int(q[0]) and np.count_nonzero(np.triu(a,1))==int(q[1]/2)
    graph=typed_graph(atoms,a)
    raw=fast_graph_transform([graph],_EV.raw.graph_kernel).toarray()[0]
    reference_delta=None
    if int(row["target_id"])%10==0:
        reference=_EV.raw.graph_kernel.transform([graph]).toarray()[0]
        reference_delta=float(np.max(np.abs(raw-reference)))
        assert reference_delta<1e-6
    l2=float(np.linalg.norm(raw-q)/np.linalg.norm(q))
    cosine=float(np.dot(raw,q)/(np.linalg.norm(raw)*np.linalg.norm(q)))
    delta_l2=abs(l2-row["raw_relative_l2"]);delta_cos=abs(cosine-row["graph_cosine"])
    assert max(delta_l2,delta_cos)<2e-6,(delta_l2,delta_cos)
    mg=float(fingerprint_similarity(mol,Chem.MolFromSmiles(t.smiles)))
    assert abs(mg-row["morgan_similarity"])<1e-7
    # Independent structural-profile diagnostic only after actual graph realization.
    actual_struct=structure_error(tp,profile(atoms,a))
    return dict(verified_valid=True,structural_profile_error=actual_struct,max_l2_delta=delta_l2,max_cos_delta=delta_cos,reference_delta=reference_delta)


def paired(a,b,reference,alternative,out,group):
    g=a.merge(b,on="target_id",suffixes=("_ref","_alt"),validate="one_to_one")
    valid=g.valid_ref&g.valid_alt
    metrics={"cosine_all":g.cosine_all_alt-g.cosine_all_ref,
             "valid_rate":g.valid_alt.astype(float)-g.valid_ref.astype(float),
             "novel_rate":g.valid_novel_alt.astype(float)-g.valid_novel_ref.astype(float),
             "seconds":g.seconds_alt-g.seconds_ref}
    for k in ("raw_relative_l2","morgan_similarity","structural_profile_error","violations","node_rmse"):
        metrics[k]=g.loc[valid,k+"_alt"]-g.loc[valid,k+"_ref"]
    if "learned_reverse_raw_l2_ref" in g and "learned_reverse_raw_l2_alt" in g:
        metrics["predicted_reverse_error"]=g.loc[valid,"learned_reverse_raw_l2_alt"]-g.loc[valid,"learned_reverse_raw_l2_ref"]
    rng=np.random.default_rng(914)
    for k,v in metrics.items():
        x=np.asarray(v.dropna(),float)
        if not len(x):continue
        b=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
        lo,hi=np.quantile(b,[.025,.975])
        out.append(dict(group=group,reference=reference,alternative=alternative,metric=k,requests=len(g),paired_valid=int(valid.sum()),
                        mean_change=float(x.mean()),lo95=float(lo),hi95=float(hi)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--query",type=Path,default=QUERY);p.add_argument("--workers",type=int,default=5);a=p.parse_args()
    root=a.root;out=root/"final_summary";out.mkdir(exist_ok=True)
    dirs=[d for d in sorted(root.glob("evaluation*")) if (d/"generation.json.gz").exists() and "smoke" not in d.name]
    graph_dir=root/"graph_feedback"
    if (graph_dir/"generation.json.gz").exists():dirs.append(graph_dir)
    frames=[];validation={}
    from conditional_node_field_graph_generator.experiments.summarize_molecular_reverse_condition import verify_row as worker
    for d in dirs:
        file=read_json_gz(d/"generation.json.gz");rows=file["rows"];meta=file["metadata"]
        f=pd.DataFrame(rows);assert not f.duplicated(["target_id","variant","method"]).any()
        assert (f.evaluated<=meta["budget"]).all()
        assert (f.loc[f.method=="initial","evaluated"]==0).all()
        replay=None
        if d.name=="graph_feedback":
            assert f.groupby("target_id").start_hash.nunique().eq(1).all()
            old=pd.DataFrame(read_json_gz(Path(a.query)/"generation.json.gz")["rows"])
            old=old[old.method=="graph_raw_plus_feasibility"]
            now=f[f.method=="direct"]
            common=old.merge(now,on="target_id",suffixes=("_saved","_replay"),validate="one_to_one")
            replay=dict(requests=len(common),same_adjacency=int(sum(np.array_equal(x,y) for x,y in zip(common.adjacency_saved,common.adjacency_replay))),
                        same_smiles=int((common.smiles_saved==common.smiles_replay).sum()))
        start=time.perf_counter()
        with parallel_config(backend="loky",inner_max_num_threads=1):
            checks=Parallel(n_jobs=a.workers,batch_size=8)(delayed(worker)(r,str(a.query)) for r in rows)
        check=pd.DataFrame(checks);f["structural_profile_error"]=check.structural_profile_error
        f["cosine_all"]=f.graph_cosine.fillna(0);f["valid_novel"]=f.valid & f.novel.eq(True)
        f["exact_ne"]=f.valid & (f.realized_n==f.target_n)&(f.realized_edges==f.target_n-1+f.predicted_cycle_rank)
        f["experiment"]=d.name
        frame=f.drop(columns=["atoms","adjacency"],errors="ignore")
        frame.to_csv(d/"verified_measurements.csv",index=False)
        validation[d.name]=dict(rows=len(f),actual_valid=int(check.verified_valid.sum()),max_l2_delta=float(check.max_l2_delta.max()),max_cos_delta=float(check.max_cos_delta.max()),all_caps=True,same_start=(True if d.name=="graph_feedback" else None),direct_replay=replay,reference_checks=int(check.reference_delta.notna().sum()),max_reference_delta=float(check.reference_delta.max()),seconds=time.perf_counter()-start)
        frames.append(f)
        print("Verified",d.name,validation[d.name],flush=True)
    all=pd.concat(frames,ignore_index=True)
    # Unique experiment+variant name, since high-weight runs may share base labels.
    all["experiment_variant"]=np.select([all.experiment.eq("evaluation_projected_high"),all.experiment.eq("evaluation_raw_high")],["high_"+all.variant,"high_raw_"+all.variant],default=all.variant)
    latent=all[all.experiment!="graph_feedback"].copy()
    summary=latent.groupby(["experiment","experiment_variant","method"]).agg(
        requests=("valid","size"),valid=("valid","sum"),valid_novel=("valid_novel","sum"),exact_ne=("exact_ne","sum"),
        exact_identity=("exact_identity","sum"),distinct_smiles=("smiles","nunique"),
        cosine=("cosine_all","mean"),raw_l2=("raw_relative_l2","mean"),morgan=("morgan_similarity","mean"),
        structural_error=("structural_profile_error","mean"),violations=("violations","mean"),realized_node_rmse=("node_rmse","mean"),
        target_node_rmse=("target_node_rmse","mean"),predicted_reverse_l2=("learned_reverse_raw_l2","mean"),
        exact_sum_error=("exact_sum_relative_error","mean"),learned_projected_error=("learned_reverse_projected_l2","mean"),
        median_latent_s=("latent_seconds","median"),median_decode_search_s=("seconds","median"),evals=("evaluated","mean")).reset_index()
    summary.to_csv(out/"latent_summary.csv",index=False)
    latent.groupby(["experiment_variant","method","target_bin"]).agg(
        requests=("valid","size"),valid=("valid","sum"),cosine=("cosine_all","mean"),
        raw_l2=("raw_relative_l2","mean"),morgan=("morgan_similarity","mean"),
        structural_error=("structural_profile_error","mean"),median_seconds=("seconds","median"),
        median_latent_s=("latent_seconds","median"),predicted_reverse_l2=("learned_reverse_raw_l2","mean"),
        exact_sum_error=("exact_sum_relative_error","mean")).reset_index().to_csv(out/"latent_size_summary.csv",index=False)
    comparison=[];pairs=[]
    for method in ["initial","graph_raw_plus_feasibility"]:
        sub=latent[latent.method==method]
        exact=sub[sub.experiment_variant=="exact"]
        if len(exact):
            for variant,g in sub.groupby("experiment_variant"):
                if variant=="exact" or len(g)!=len(exact):continue
                paired(exact,g,"exact",variant,comparison,method)
        no_projection=sub[sub.experiment_variant=="unprojected"]
        for variant in ("learned","learned_projected","learned_projected_raw","high_raw_learned","high_learned_projected"):
            alt=sub[sub.experiment_variant==variant]
            if len(no_projection) and len(alt)==len(no_projection):
                paired(no_projection,alt,"unprojected",variant,comparison,method)
        for variant,g in sub.groupby("experiment_variant"):
            for suffix in ("_analytic_projection","_learned_projection64","_learned_refine_raw","_learned_sum_projection"):
                if variant.endswith(suffix):
                    base=variant.removesuffix(suffix)
                    original=sub[sub.experiment_variant==base]
                    if len(original)==len(g):
                        paired(original,g,base,variant,comparison,method)
                    break
            if not variant.endswith("_learned_sum_projection"):continue
            base=variant.removesuffix("_learned_sum_projection")
            known=sub[sub.experiment_variant==base+"_analytic_projection"]
            if len(known)!=len(g):continue
            m=known.merge(g,on="target_id",suffixes=("_ref","_alt"),validate="one_to_one")
            equal=[x is not None and y is not None and np.array_equal(x,y) for x,y in zip(m.adjacency_ref,m.adjacency_alt)]
            pairs.append(dict(base=base,method=method,requests=len(m),same_adjacency=int(sum(equal)),
                              same_smiles=int((m.smiles_ref==m.smiles_alt).sum())))
            paired(known,g,base+"_analytic_projection",variant,comparison,method)
    pd.DataFrame(comparison).to_csv(out/"latent_paired.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"learned_vs_analytic_graph_parity.csv",index=False)
    gf=all[all.experiment=="graph_feedback"].copy()
    if len(gf):
        s=gf.groupby("method").agg(requests=("valid","size"),valid=("valid","sum"),valid_novel=("valid_novel","sum"),exact_ne=("exact_ne","sum"),
        exact_identity=("exact_identity","sum"),distinct_smiles=("smiles","nunique"),
              cosine=("cosine_all","mean"),raw_l2=("raw_relative_l2","mean"),morgan=("morgan_similarity","mean"),
              structural_error=("structural_profile_error","mean"),violations=("violations","mean"),predicted_reverse_l2=("learned_reverse_raw_l2","mean"),
              known_projected_error=("known_projected_relative_l2","mean"),median_seconds=("seconds","median"),evals=("evaluated","mean")).reset_index()
        s.to_csv(out/"graph_feedback_summary.csv",index=False);comp=[]
        for method,g in gf.groupby("method"):
            if method in ("initial","direct"):continue
            paired(gf[gf.method=="direct"],g,"direct",method,comp,"graph_feedback")
        pd.DataFrame(comp).to_csv(out/"graph_feedback_paired.csv",index=False)
    (out/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(summary[summary.method=="graph_raw_plus_feasibility"].round(4).to_string(index=False),flush=True)
    print("PARITY",pairs,flush=True)

if __name__=="__main__":main()
