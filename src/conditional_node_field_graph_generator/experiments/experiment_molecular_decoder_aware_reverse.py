"""Exploratory train-only decoder-aware node-set reverse calibration.

Freeze generator/head. Build paired generated node sets and actual re-embedded
decoded graphs from packed TRAIN conditions and a separate train-dev subset;
fit a residual correction to the existing clean-node reverse estimator. Never
use a held-out generation query for model selection or fitting.
"""
from pathlib import Path
import argparse,copy,json,time
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from sklearn.linear_model import Ridge
from conditional_node_field_graph_generator.joint_set import project_root_sum
from conditional_node_field_graph_generator.experiments.molecular_reverse_condition import TrainingContext,OUT,load_reverse,WARM
from conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition import packet_from_latent,QUERY
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS,typed_graph
from conditional_node_field_graph_generator.experiments.molecular_constructive_decoder import solve_adaptive_typed_graph
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule

OUT2=OUT/"decoder_aware"
_MODEL=None


def worker(item,model_path):
    global _MODEL
    if _MODEL is None:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1);_MODEL=load_trusted_artifact(open(model_path,"rb"))
    p,index,split,variant=item;t=time.perf_counter()
    atoms,adj=solve_adaptive_typed_graph(p["atoms"],p["prob"],p["degree"],p["edge_target"],
        bond_count_prior=p["bonds"],required_edge_count=p["required_edges"],time_limit=4.,seed=711+index)
    valid=adj is not None and molecule(atoms,adj,allow_aromatic=True) is not None
    q=None
    if valid:
        q=fast_graph_transform([typed_graph(atoms,adj)],_MODEL.raw.graph_kernel).toarray()[0].astype(np.float32)/len(adj)
    return dict(index=index,split=split,variant=variant,z=p["z"],q=q,requested=p["q"]/len(p["z"]),seconds=time.perf_counter()-t)


def generate(a):
    torch.set_num_threads(2);ctx=TrainingContext();rng=np.random.default_rng(741)
    warm=torch.load(WARM/"joint_set_realizable.pt",map_location="cpu",weights_only=True)
    net=ConditionalJointSet(**warm["config"]).eval();net.load_state_dict(warm["state"])
    specs=[];t=time.perf_counter()
    for split,indices,number in (("train",ctx.train,a.train),("dev",ctx.dev,a.dev)):
        idx=rng.choice(indices,min(number,len(indices)),replace=False)
        for n in np.unique(ctx.data.n[idx]):
            pool=idx[ctx.data.n[idx]==n]
            for i in range(0,len(pool),96):
                ii=pool[i:i+96];b=ctx.batch(ii);mask=b["mask"];counts=b["counts"].numpy().astype(int)
                q=b["raw_q"].numpy();e=b["e"].numpy().astype(int)
                inventory=ctx.inventory.predict(q)
                bonds=np.stack([project_integer_counts(v[1+len(ELEMENTS):-1],int(k)) for v,k in zip(inventory,e)])
                with torch.no_grad():
                    z,_=net(b["q"],b["goal"],b["n"],b["e"],b["counts"],b["slots"],context_reconstruction="sum")
                    noise=torch.as_tensor(rng.normal(0,.08,size=z.shape),dtype=z.dtype)
                    pert=project_root_sum(z+noise,mask,b["goal"],32)
                    for variant,u in (("native",z),("perturbed",pert)):
                        packets=packet_from_latent(u,mask,q,counts,bonds,e,ctx.decoder,ctx.scale,ctx.bias,ctx.data.qscale)
                        specs.extend((p,int(k),split,variant) for p,k in zip(packets,ii))
        print("Prepared",split,len(idx),"unique conditions",len(specs),"packets",round(time.perf_counter()-t,1),flush=True)
    rows=[];start=time.perf_counter()
    from conditional_node_field_graph_generator.experiments.experiment_molecular_decoder_aware_reverse import worker as w
    with parallel_config(backend="loky",inner_max_num_threads=1):
        jobs=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(w)(item,str(QUERY/"evaluation-model.pkl")) for item in specs)
        for i,r in enumerate(jobs,1):
            rows.append(r)
            if i%100==0 or i==len(specs):print("Decode",i,"/",len(specs),"valid",sum(v["q"] is not None for v in rows),"s",round(time.perf_counter()-start,1),flush=True)
    rows.sort(key=lambda x:(x["split"],x["index"],x["variant"]))
    a.output.mkdir(parents=True,exist_ok=True)
    cloudpickle.dump(rows,open(a.output/"training_pairs.pkl","wb"))
    report=dict(pair_count=len(rows),valid=sum(r["q"] is not None for r in rows),generation_seconds=time.perf_counter()-start,train_conditions=a.train,dev_conditions=a.dev)
    (a.output/"pairs_summary.json").write_text(json.dumps(report,indent=2)+"\n")


def fit(a):
    torch.set_num_threads(2);t=time.perf_counter()
    rows=[r for r in load_trusted_artifact(open(a.output/"training_pairs.pkl","rb")) if r["q"] is not None]
    clean=load_reverse(OUT/"reverse_ridge.pt")
    f=[];truth=[];requested=[]
    for split in ("train","dev"):
        subset=[r for r in rows if r["split"]==split];nmax=max(len(r["z"]) for r in subset)
        x=np.zeros((len(subset),nmax,96),np.float32);mask=np.zeros((len(subset),nmax),bool)
        for i,r in enumerate(subset):x[i,:len(r["z"])]=r["z"];mask[i,:len(r["z"])]=True
        with torch.no_grad():f.append(clean.features(torch.as_tensor(x),torch.as_tensor(mask)).numpy())
        truth.append(np.stack([r["q"] for r in subset]));requested.append(np.stack([r["requested"] for r in subset]))
    old=clean.output.weight.detach().numpy();bias=clean.output.bias.detach().numpy()
    base=[x@old.T+bias for x in f]
    rel=lambda a,b:float(np.mean(np.linalg.norm(a-b,axis=-1)/np.maximum(np.linalg.norm(b,axis=-1),1e-8)))
    w=1./np.maximum(np.sum(truth[0]*truth[0],axis=1),1e-8);w/=w.mean()
    trials=[dict(alpha=None,dev_realized_error=rel(base[1],truth[1]),dev_requested_error=rel(base[1],requested[1]))]
    best=None
    for alpha in (1.,10.,100.,1000.,10000.):
        reg=Ridge(alpha=alpha,fit_intercept=True).fit(f[0],truth[0]-base[0],sample_weight=w)
        pred=base[1]+reg.predict(f[1]);metric=rel(pred,truth[1])
        trials.append(dict(alpha=alpha,dev_realized_error=metric,dev_requested_error=rel(pred,requested[1])))
        print("Decoder-aware ridge",trials[-1],flush=True)
        if best is None or metric<best[0]:best=(metric,reg)
    metric,reg=best
    with torch.no_grad():
        clean.output.weight.add_(torch.as_tensor(reg.coef_,dtype=torch.float32))
        clean.output.bias.add_(torch.as_tensor(reg.intercept_,dtype=torch.float32))
    torch.save(dict(config=clean.config,state=clean.state_dict(),target="raw decoded NSPPK/N",seed=741),a.output/"reverse_decoder_aware.pt")
    report=dict(train_pairs=len(f[0]),dev_pairs=len(f[1]),trials=trials,selected=dict(alpha=float(reg.alpha),dev_realized_error=metric),fit_seconds=time.perf_counter()-t,
                dev_actual_decoder_vs_requested=rel(truth[1],requested[1]),selection="minimum train-dev actual decoded raw relative L2")
    (a.output/"fit_summary.json").write_text(json.dumps(report,indent=2)+"\n");print("FIT COMPLETE",report,flush=True)


def summarize(a):
    """Independent actual-graph verification; compare same warm latent/queries."""
    import pandas as pd
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz
    from conditional_node_field_graph_generator.experiments.summarize_molecular_reverse_condition import verify_row, paired
    old_frame=pd.read_csv(OUT/"evaluation_primary"/"verified_measurements.csv")
    old_frame=old_frame[old_frame.variant.isin(["warm_exact","warm_exact_learned_refine_raw"])].copy()
    old_frame["arm"]=old_frame.variant.map({"warm_exact":"native_reference","warm_exact_learned_refine_raw":"clean_reverse_refinement"})
    generated=read_json_gz(a.output/"evaluation"/"generation.json.gz")
    rows=generated["rows"];f=pd.DataFrame(rows)
    with parallel_config(backend="loky",inner_max_num_threads=1):
        checks=Parallel(n_jobs=a.workers,batch_size=8)(delayed(verify_row)(r,str(QUERY)) for r in rows)
    audit=pd.DataFrame(checks);f["structural_profile_error"]=audit.structural_profile_error
    f["valid_novel"]=f.valid & f.novel.eq(True);f["cosine_all"]=f.graph_cosine.fillna(0)
    f["exact_ne"]=f.valid&(f.realized_n==f.target_n)&(f.realized_edges==f.target_n-1+f.predicted_cycle_rank)
    f["arm"]=f.variant.map({"warm_exact":"native_replay","warm_exact_analytic_projection":"known_projection_replay",
                             "warm_exact_learned_refine_raw":"decoder_aware_refinement"})
    assert (f.evaluated<=64).all()
    stored=read_json_gz(OUT/"evaluation_primary"/"generation.json.gz")["rows"]
    before=pd.DataFrame([r for r in stored if r["variant"]=="warm_exact"])
    both=before.merge(f[f.variant=="warm_exact"],on=["target_id","method"],suffixes=("_old","_new"),validate="one_to_one")
    parity=int(sum(np.array_equal(x,y) for x,y in zip(both.adjacency_old,both.adjacency_new)))
    all=pd.concat([old_frame,f],ignore_index=True)
    g=all.groupby(["arm","method"]).agg(requests=("valid","size"),valid=("valid","sum"),
        novel=("valid_novel","sum"),exact_ne=("exact_ne","sum"),cosine=("cosine_all","mean"),
        raw_l2=("raw_relative_l2","mean"),morgan=("morgan_similarity","mean"),
        structure_error=("structural_profile_error","mean"),exact_identity=("exact_identity","sum"),
        latent_s=("latent_seconds","median"),generation_s=("seconds","median"),evals=("evaluated","mean")).reset_index()
    g.to_csv(a.output/"summary.csv",index=False)
    # Predicted errors are from different estimators; compare actual outcomes.
    all=all.drop(columns=["learned_reverse_raw_l2"],errors="ignore")
    comp=[]
    for method,subset in all.groupby("method"):
        alternative=subset[subset.arm=="decoder_aware_refinement"]
        for ref in ["native_reference","native_replay","clean_reverse_refinement"]:
            paired(subset[subset.arm==ref],alternative,ref,"decoder_aware_refinement",comp,method)
    pd.DataFrame(comp).to_csv(a.output/"paired.csv",index=False)
    report=dict(rows=len(f),valid=int(audit.verified_valid.sum()),novel=int(f.valid_novel.sum()),exact_ne=int(f.exact_ne.sum()),
        max_l2_error=float(audit.max_l2_delta.max()),max_cosine_error=float(audit.max_cos_delta.max()),
        reference_checks=int(audit.reference_delta.notna().sum()),max_reference_error=float(audit.reference_delta.max()),
        native_replay_adjacent_equal=parity,native_replay_rows=len(both),same_query_seed=True)
    (a.output/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    # Direct predictive diagnostic on the actually decoded held-out initial
    # graph (never used in model fitting, selection, or latent correction).
    clean=load_reverse(OUT/"reverse_ridge.pt");calibrated=load_reverse(a.output/"reverse_decoder_aware.pt")
    ev=load_trusted_artifact(open(QUERY/"evaluation-model.pkl","rb"))
    packets=load_trusted_artifact(open(a.output/"evaluation"/"proposal_packets.pkl","rb"))
    packet_by_key={(r["target_id"],r["variant"]):p for p,t,r in packets}
    diag=[];torch.set_num_threads(2)
    for row in rows:
        if row["method"]!="initial" or not row["valid"]:continue
        p=packet_by_key[row["target_id"],row["variant"]];n=len(p["z"])
        raw=fast_graph_transform([typed_graph(np.asarray(row["atoms"],int),np.asarray(row["adjacency"],np.int8))],ev.raw.graph_kernel).toarray()[0]/n
        z=torch.as_tensor(p["z"][None]);m=torch.ones(1,n,dtype=torch.bool)
        with torch.no_grad():
            c=clean(z,m).numpy()[0];r=calibrated(z,m).numpy()[0]
        denom=np.linalg.norm(raw);diag.append(dict(target_id=row["target_id"],variant=row["variant"],
             clean_error=float(np.linalg.norm(c-raw)/denom),decoder_aware_error=float(np.linalg.norm(r-raw)/denom)))
    pd.DataFrame(diag).to_csv(a.output/"decoder_prediction_diagnostic.csv",index=False)
    print(pd.DataFrame(diag).groupby("variant")[["clean_error","decoder_aware_error"]].mean().to_string())
    print(g.round(5).to_string(index=False));print("VALIDATED",report)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=OUT2)
    p.add_argument("--train",type=int,default=1200);p.add_argument("--dev",type=int,default=256);p.add_argument("--workers",type=int,default=5)
    p.add_argument("--fit-only",action="store_true");p.add_argument("--summarize-only",action="store_true");a=p.parse_args()
    if a.summarize_only:summarize(a);return
    if not a.fit_only:generate(a)
    fit(a)


if __name__=="__main__":main()
