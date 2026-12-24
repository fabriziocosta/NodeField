"""Actual graph re-encoding guided by learned differentiable node->q mapping.

The exact raw graph NSPPK, exact known projected root sum, learned full raw
condition prediction, and half-direct/half-learned hybrid are separate feedback
terms. All search arms receive the same frozen generated node vectors, saved
initial adjacency, chemistry/feasibility and exact N/E. The original target
molecule is used only after generation.
"""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from joblib import Parallel,delayed,parallel_config
from scipy.sparse import vstack
from conditional_node_field_graph_generator.experiments.molecular_reverse_condition import OUT,DATA,ROOT,load_reverse
from conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_condition import QUERY,scales
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset
from conditional_node_field_graph_generator.experiments.molecular_condition_critic import local_edit,packed_case,profile,structure_error
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform
from conditional_node_field_graph_generator.experiments.molecular_fast_feasibility import molecular_violations
from conditional_node_field_graph_generator.experiments.molecular_nsppk_raw_condition import raw_search_result,encode_raw_search_batch
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,molecule,GRAPH_WEIGHT,FEASIBILITY_WEIGHT
from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,ConditionFeedback,DirectDescriptorFeedback,PredictedConditionFeedback,ScalarErrorFeedback
from conditional_node_field_graph_generator.reencoding import reencode_adjacency

_EV=_REVERSE=None


def init(query,path):
    global _EV,_REVERSE
    if _EV is None:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1);torch.set_num_threads(1)
        _EV=load_trusted_artifact(open(Path(query)/"evaluation-model.pkl","rb"))
        _REVERSE=load_reverse(path)


def node_only_encode(ev,atoms,batch):
    graphs=[typed_graph(atoms,a) for a in batch]
    x=vstack(ev.raw.node_kernel.transform(graphs))
    if ev.node_svd is not None:x=ev.node_svd.transform(x)
    elif hasattr(x,'toarray'):x=x.toarray()
    node=ev.node_scaler.transform(x).astype(np.float32).reshape(len(batch),len(atoms),-1)
    v=molecular_violations(ev.feasibility,graphs)
    return node,graphs,v


@torch.no_grad()
def learned_prediction(model,nodes):
    x=torch.as_tensor(np.asarray(nodes),dtype=torch.float32)
    m=torch.ones(x.shape[:2],dtype=torch.bool)
    return model(x,m).cpu().numpy()


def projected_root_prediction(ev,nodes):
    """Exact average raw-root projection from the actual fitted node rows."""
    x=np.asarray(nodes,np.float32);return (x[:,:,32:]*ev.node_scaler.scale_[32:]+ev.node_scaler.mean_[32:]).mean(1)


def calibrate(query,reverse,data,out,seed=914,requests=256):
    init(query,reverse);ds=PackedMolecularDataset(data)
    scalar,_=scales(data,_EV);rng=np.random.default_rng(seed)
    order=np.random.default_rng(seed).permutation(len(ds));dev=order[:1000]
    ix=rng.choice(dev,min(requests,len(dev)),replace=False)
    # Train-only dev local edits, not evaluated generation queries.
    roots=np.asarray(ds.q[order[1000:]],np.float32)/np.asarray(ds.n[order[1000:]])[:,None]
    qp=_EV.raw.node_kernel.graph_projection(roots)
    pscalar=float(np.sqrt(np.mean(np.sum(qp*qp,axis=1))/qp.shape[1]))
    trials=[]
    for k in ix:
        atoms,a=packed_case(ds,int(k));b=local_edit(atoms,a,rng)
        if b is None:continue
        q=np.asarray(ds.q[k],np.float32);n=len(atoms)
        node,graphs,_=node_only_encode(_EV,atoms,[b])
        actual=fast_graph_transform(graphs,_EV.raw.graph_kernel).toarray()[0]
        predicted=learned_prediction(_REVERSE,node)[0]
        projected=projected_root_prediction(_EV,node)[0]
        target_proj=_EV.raw.node_kernel.graph_projection(q[None]/n)[0]
        raw=float(np.sum((actual-q)**2)/np.sum(q*q))
        learned=float(np.mean(((predicted-q/n)/scalar)**2))
        projected_error=float(np.mean(((projected-target_proj)/pscalar)**2))
        trials.append((raw,learned,projected_error))
    a=np.asarray(trials);means=a.mean(0)
    from scipy.stats import spearmanr
    result=dict(training_dev_requests=len(ix),valid_edits=len(a),raw_relative_l2_sq_mean=float(means[0]),
                learned_normalized_error_mean=float(means[1]),known_projected_normalized_error_mean=float(means[2]),
                learned_weight=float(.5*GRAPH_WEIGHT*means[0]/means[1]),
                projected_weight=float(.5*GRAPH_WEIGHT*means[0]/means[2]),
                learned_scale=scalar,projected_scale=pscalar,
                learned_vs_actual_rank=float(spearmanr(a[:,0],a[:,1]).statistic),
                projected_vs_actual_rank=float(spearmanr(a[:,0],a[:,2]).statistic),
                train_only=True)
    Path(out).write_text(json.dumps(result,indent=2)+"\n");print("CALIBRATION",result,flush=True);return result


def feedback_search(ev,reverse,p,a,mode,budget,seed,cal):
    q=p["q"];atoms,z=p["atoms"],p["z"];n=len(atoms)
    if mode=="direct":
        return raw_search_result(ev,atoms,a,z,q,"graph_raw_plus_feasibility",budget,seed,target_loss=None)
    direct_fraction=.5 if mode=="hybrid" else 0.
    terms=[]
    if direct_fraction:
        terms.append(DirectDescriptorFeedback(q,weight=.5*GRAPH_WEIGHT*direct_fraction,name="direct_nsppk"))
    if mode=="projected_exact":
        target=ev.raw.node_kernel.graph_projection(q[None]/n)[0]
        terms.append(PredictedConditionFeedback(target,lambda b:projected_root_prediction(ev,b.extras["nodes"]),
                                               np.full(len(target),cal["projected_scale"]),
                                               weight=cal["projected_weight"],name="known_projected_root"))
    else:
        target=q/n
        terms.append(PredictedConditionFeedback(target,lambda b:learned_prediction(reverse,b.extras["nodes"]),
                                               np.full(len(q),cal["learned_scale"]),
                                               weight=cal["learned_weight"]*(1-direct_fraction),name="learned_reverse_q"))
    terms.append(ScalarErrorFeedback(lambda b:np.asarray(b.extras["violations"],float)/n,
                                     weight=FEASIBILITY_WEIGHT,name="learned_feasibility"))
    feedback=ConditionFeedback(terms)
    def encode(batch):
        if direct_fraction:
            nodes,graphs,actual,viol=encode_raw_search_batch(ev,atoms,batch,z.shape[-1],float(np.linalg.norm(q)),
                                                             graph_only=False,with_feasibility=True,return_components=True)
        else:
            nodes,graphs,viol=node_only_encode(ev,atoms,batch);actual=None
        ctx=CandidateFeedbackBatch(q,graphs,batch,atoms,actual,{"nodes":nodes,"violations":viol})
        return nodes,feedback.encode(ctx)
    return reencode_adjacency(a,z,encode,validity=lambda x:molecule(atoms,x,allow_aromatic=True) is not None,
        **feedback.search_kwargs(),allow_node_reassignment=True,reassignment_groups=atoms,preserve_edge_labels=False,
        edge_label_values=[1,2,3],max_evaluations=budget,max_iterations=20,beam_width=2,batch_size=32,
        neighbors_per_state=32,seed=seed,target_loss=None)


def score(ev,reverse,p,t,r,a,method,elapsed,evaluated):
    row=ev.score(p["atoms"],a,p["z"],p["q"],t,method,elapsed,evaluated,r)
    row.update(learned_reverse_raw_l2=None,known_projected_relative_l2=None,structural_profile_error=None)
    if row["valid"]:
        z=ev.encode_batch(p["atoms"],[a],graph=False)[0]
        target=p["q"]/len(a);pred=learned_prediction(reverse,z)[0]
        row["learned_reverse_raw_l2"]=float(np.linalg.norm(pred-target)/np.linalg.norm(target))
        pr=projected_root_prediction(ev,z)[0];prq=ev.raw.node_kernel.graph_projection(target[None])[0]
        row["known_projected_relative_l2"]=float(np.linalg.norm(pr-prq)/np.linalg.norm(prq))
        row["structural_profile_error"]=structure_error(profile(t.atoms,t.adjacency),profile(p["atoms"],a))
    return row


def worker(spec,query,reverse,cal,budget,seed):
    init(query,reverse)
    p,t,r,initial=spec;a=np.asarray(initial["adjacency"],np.int8)
    assert initial["valid"] and np.array_equal(initial["atoms"],p["atoms"])
    rows=[score(_EV,_REVERSE,p,t,r,a,"initial",0.,0)]
    modes=["direct","projected_exact","learned_reverse","hybrid"]
    offset=r["target_id"]%len(modes);modes=modes[offset:]+modes[:offset]
    for mode in modes:
        t0=time.perf_counter();rep=feedback_search(_EV,_REVERSE,p,a,mode,budget,seed+r["target_id"],cal)
        dt=time.perf_counter()-t0;rows.append(score(_EV,_REVERSE,p,t,r,rep.adjacency,mode,dt,rep.evaluated))
    key=hashlib.sha256(a.tobytes()+np.asarray(p["atoms"],int).tobytes()).hexdigest()
    for row in rows:row["start_hash"]=key
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--query",type=Path,default=QUERY)
    p.add_argument("--data",type=Path,default=DATA);p.add_argument("--reverse",type=Path,default=OUT/"reverse_ridge.pt")
    p.add_argument("--output",type=Path,default=OUT/"graph_feedback");p.add_argument("--workers",type=int,default=5)
    p.add_argument("--budget",type=int,default=64);p.add_argument("--limit",type=int);p.add_argument("--calibration-only",action="store_true")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    calpath=a.output/"calibration.json"
    cal=json.loads(calpath.read_text()) if calpath.exists() else calibrate(a.query,a.reverse,a.data,calpath)
    if a.calibration_only:return
    d=load_trusted_artifact(open(a.query/"proposal-packets.pkl","rb"));old=read_json_gz(a.query/"generation.json.gz")
    initial={r["target_id"]:r for r in old["rows"] if r["method"]=="initial"}
    specs=[(p,t,r,initial[r["target_id"]]) for p,t,r in d["tasks"] if initial[r["target_id"]]["valid"]]
    if a.limit:specs=specs[:a.limit]
    rows=[];start=time.perf_counter()
    from conditional_node_field_graph_generator.experiments.evaluate_molecular_reverse_feedback import worker as w
    with parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=a.workers,batch_size=1,return_as="generator_unordered")(
            delayed(w)(x,str(a.query),str(a.reverse),cal,a.budget,d["seed"]) for x in specs)
        with (a.output/"partial.jsonl").open("w") as f:
            for i,res in enumerate(stream,1):
                rows.extend(res)
                for x in res:f.write(json.dumps(x,allow_nan=False)+"\n")
                f.flush()
                if i%8==0 or i==len(specs):print("Graph feedback",i,"/",len(specs),"s",round(time.perf_counter()-start,1),flush=True)
    meta=dict(source=str(a.query),reverse=str(a.reverse),queries=len(specs),budget=a.budget,calibration=cal,
              wall_seconds=time.perf_counter()-start,same_start=True,target_only_for_evaluation=True)
    write_json_gz(a.output/"generation.json.gz",dict(metadata=meta,rows=rows))
    df=pd.DataFrame(rows);df["cosine_all"]=df.graph_cosine.fillna(0);df["valid_novel"]=df.valid & df.novel.eq(True)
    summary=df.groupby("method").agg(requests=("valid","size"),valid=("valid","sum"),novel=("valid_novel","sum"),
          cosine=("cosine_all","mean"),raw_l2=("raw_relative_l2","mean"),morgan=("morgan_similarity","mean"),
          true_structure_error=("structural_profile_error","mean"),predicted_raw_error=("learned_reverse_raw_l2","mean"),
          known_projected_error=("known_projected_relative_l2","mean"),violations=("violations","mean"),
          evals=("evaluated","mean"),median_seconds=("seconds","median")).reset_index()
    summary.to_csv(a.output/"summary.csv",index=False);df.drop(columns=["atoms","adjacency"]).to_csv(a.output/"measurements.csv",index=False)
    print(summary.round(4).to_string(index=False),flush=True);print("COMPLETE",meta,flush=True)

if __name__=="__main__":main()
