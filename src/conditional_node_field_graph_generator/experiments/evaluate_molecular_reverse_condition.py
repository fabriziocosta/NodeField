"""Held-out molecular graphs: learned condition map, latent projection, feedback.

The condition is the original raw NSPPK vector; the reverse estimator predicts
q/N from a set of node rows. The reference molecule is used only after generation
to independently evaluate actual graphs or in explicitly labeled oracle-node
diagnostics.
"""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from joblib import Parallel,delayed,parallel_config
from conditional_node_field_graph_generator.experiments.molecular_reverse_condition import OUT,DATA,WARM,ROOT,load_reverse,rel_sq,TrainingContext
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import SOURCE,SCALERS
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,slot_labels
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset
from conditional_node_field_graph_generator.joint_set import project_root_sum
from conditional_node_field_graph_generator.context_reconstruction import checkpoint_context_mode
from conditional_node_field_graph_generator.node_set_condition import refine_node_conditions
from conditional_node_field_graph_generator.condition_projection import project_set_condition
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS,typed_graph
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model,evaluate_full_field

QUERY=ROOT/"throughput_100k_model"


def scales(data,ev,seed=914):
    ds=PackedMolecularDataset(data)
    order=np.random.default_rng(seed).permutation(len(ds));tr=order[1000:]
    qp=np.asarray(ds.q[tr],np.float32)/np.asarray(ds.n[tr])[:,None]
    pr=ev.raw.node_kernel.graph_projection(qp)
    scalar=float(np.sqrt(np.mean(np.sum(qp*qp,axis=1))/qp.shape[1]))
    return scalar,np.maximum(pr.std(0),1e-5)


class FixedScaleMap(nn.Module):
    """Use a train-only isotropic descriptor scale for bounded inference."""
    def __init__(self,model,scalar,goal=None):
        super().__init__();self.model=model
        self.register_buffer("x_std",model.x_std.detach().clone())
        self.register_buffer("q_std",torch.full_like(model.q_std,scalar))
        if goal is not None:self.register_buffer("goal",goal)
        else:self.goal=None
    def forward(self,x,mask):
        if self.goal is not None:x=project_root_sum(x,mask,self.goal,32)
        return self.model(x,mask)


@torch.no_grad()
def packet_from_latent(z,mask,q,counts,bonds,e,decoder,scale,bias,qscale):
    b=len(z);qs=torch.as_tensor(q/qscale,device=z.device,dtype=z.dtype)
    atom,degree,prob=decoder.predict(z*scale+bias,qs,mask)
    z=z.cpu().numpy();atom=atom.cpu().numpy();degree=degree.cpu().numpy();prob=prob.cpu().numpy();n=int(mask.shape[1])
    out=[]
    for i in range(b):
        ap=atom[i,:n];desired=np.repeat(np.arange(len(ELEMENTS)),counts[i]);u,v=np.triu_indices(n,1)
        ri,ci=linear_sum_assignment(-np.log(np.maximum(ap[:,desired],1e-9)))
        aa=np.empty(n,int);aa[ri]=desired[ci]
        out.append(dict(atoms=aa,z=z[i,:n].astype(np.float32),q=q[i],prob=prob[i,u,v],degree=degree[i,:n],
                        edge_target=int(e[i]),required_edges=int(e[i]),bonds=bonds[i],active_n=n,
                        atom_prob=ap,atom_inventory=counts[i],decode_policy="adaptive",
                        reconstruction_methods=("graph_raw_plus_feasibility",)))
    return out


@torch.no_grad()
def latent_diagnostic(z,m,q,goal,reverse,components,mean,root_scale):
    n=m.sum(1)[:,None];target=q/n
    pred=reverse(z,m);root=(z[:,:,32:]*m[...,None]).sum(1)
    lin=((root*root_scale+n*mean)/n)@components
    return dict(learned_reverse_raw_l2=rel_sq(pred,target).sqrt().cpu().numpy(),
                learned_reverse_projected_l2=rel_sq(pred@components.T,target@components.T).sqrt().cpu().numpy(),
                analytic_inverse_raw_l2=rel_sq(lin,target).sqrt().cpu().numpy(),
                exact_sum_relative_error=rel_sq(root,goal).sqrt().cpu().numpy())


def run_latent(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads);dev=torch.device(args.device)
    with (args.query/"proposal-packets.pkl").open("rb") as f:queries=load_trusted_artifact(f)
    specs=queries["tasks"][:args.limit] if args.limit else queries["tasks"]
    with (args.query/"evaluation-model.pkl").open("rb") as f:ev=load_trusted_artifact(f)
    decoder,xs,ys,scale,bias=load_frozen(SOURCE,SCALERS,ev,dev)
    qscale=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));qscale=np.where(qscale>0,qscale,1.)
    reverse=load_reverse(args.reverse,dev)
    projected_reverse=load_reverse(args.projected_map,dev) if args.learned_sum_interventions else None
    scalar,pscale=scales(args.data,ev)
    components=torch.as_tensor(ev.raw.node_kernel.root_svd.components_,dtype=torch.float32,device=dev)
    rmean=torch.as_tensor(ev.node_scaler.mean_[32:],dtype=torch.float32,device=dev)
    rscale=torch.as_tensor(ev.node_scaler.scale_[32:],dtype=torch.float32,device=dev)
    pscale=torch.as_tensor(pscale,dtype=torch.float32,device=dev)
    qs=np.stack([p["q"] for p,_,_ in specs]);sizes=np.asarray([len(p["atoms"]) for p,_,_ in specs])
    es=np.asarray([p["required_edges"] for p,_,_ in specs])
    inventory=np.stack([p["atom_inventory"] for p,_,_ in specs]);bonds=np.stack([p["bonds"] for p,_,_ in specs])
    goals=(ev.raw.node_kernel.graph_projection(qs)-sizes[:,None]*ev.node_scaler.mean_[32:])/ev.node_scaler.scale_[32:]
    warm=torch.load(args.warm/"joint_set_realizable.pt",map_location="cpu",weights_only=True)
    models={}
    for name in args.arms:
        ck=warm if name=="warm_exact" else torch.load(args.models/f"{name}.pt",map_location="cpu",weights_only=True)
        net=ConditionalJointSet(**ck["config"]).to(dev).eval();net.load_state_dict(ck["state"])
        models[name]=(net,checkpoint_context_mode(ck,net.node_dim-net.local_dim))
    # Reference-only oracle diagnostic. It is evaluated after model loading;
    # true nodes are never used in generation, projection or packet inference.
    true_nodes=[ev.encode_batch(t.atoms,[t.adjacency],graph=False)[0][0] for _,t,_ in specs]
    oracle=[];tasks=[];diagnostics=[];projection_records=[];start=time.perf_counter()
    for n in np.unique(sizes):
        ix=np.flatnonzero(sizes==n);bq=qs[ix];counts=inventory[ix];be=es[ix];bb=bonds[ix]
        q=torch.as_tensor(bq,dtype=torch.float32,device=dev);goal=torch.as_tensor(goals[ix],dtype=torch.float32,device=dev)
        nt=torch.as_tensor(sizes[ix],device=dev,dtype=torch.long);et=torch.as_tensor(be,device=dev,dtype=torch.float32)
        ct=torch.as_tensor(counts,device=dev,dtype=torch.float32);slots=torch.as_tensor(slot_labels(counts,int(n)),device=dev)
        mask=torch.ones((len(ix),int(n)),device=dev,dtype=torch.bool)
        tx=torch.as_tensor(np.stack([true_nodes[k] for k in ix]),device=dev,dtype=torch.float32)
        m=latent_diagnostic(tx,mask,q,goal,reverse,components,rmean,rscale)
        for j,k in enumerate(ix):oracle.append(dict(target_id=int(specs[k][2]["target_id"]),n=int(n),**{key:float(v[j]) for key,v in m.items()}))
        target=q/nt[:,None]
        qscl=torch.as_tensor(bq/qscale,dtype=torch.float32,device=dev)
        out_z={};time_z={}
        for name,(net,projection) in models.items():
            t=time.perf_counter()
            with torch.no_grad():z,_=net(qscl,goal,nt,et,ct,slots,context_reconstruction=projection)
            if dev.type=="mps":torch.mps.synchronize()
            out_z[name]=z;time_z[name]=(time.perf_counter()-t)/len(ix)
        for base_name in args.interventions:
            if base_name not in out_z:continue
            z=out_z[base_name]
            t=time.perf_counter();out_z[base_name+"_analytic_projection"]=project_root_sum(z,mask,goal,32)
            time_z[base_name+"_analytic_projection"]=(time.perf_counter()-t)/len(ix)+time_z[base_name]
            # Learned map projected into the same 64 raw SVD coordinates as
            # the known sum. Local damped least-norm correction; bounded.
            if args.gauss_steps:
                t=time.perf_counter()
                projected=project_set_condition(lambda u,m:reverse(u,m)@components.T,z,mask,target@components.T,
                    scale=pscale,steps=args.gauss_steps,damping=1e-3,max_rmse=.05)
                key=base_name+"_learned_projection64";out_z[key]=projected.nodes;time_z[key]=(time.perf_counter()-t)/len(ix)+time_z[base_name]
                for j,k in enumerate(ix):projection_records.append(dict(target_id=int(specs[k][2]["target_id"]),variant=key,before=float(projected.before[j]),after=float(projected.after[j]),displacement=float(projected.displacement_rmse[j])))
            if args.refine_steps:
                t=time.perf_counter()
                preserve=models[base_name][1]=="sum"
                wrapper=FixedScaleMap(reverse,scalar,goal if preserve else None)
                key=base_name+"_learned_refine_raw"
                rz=refine_node_conditions(wrapper,z,mask,target,steps=args.refine_steps,lr=.02,anchor=2.,radius=.25,agreement=0.)
                if preserve:rz=project_root_sum(rz,mask,goal,32)
                out_z[key]=rz;time_z[key]=(time.perf_counter()-t)/len(ix)+time_z[base_name]
        for base_name in args.learned_sum_interventions:
            if base_name not in out_z:continue
            z=out_z[base_name]
            if base_name+"_analytic_projection" not in out_z:
                t=time.perf_counter();out_z[base_name+"_analytic_projection"]=project_root_sum(z,mask,goal,32)
                time_z[base_name+"_analytic_projection"]=time_z[base_name]+(time.perf_counter()-t)/len(ix)
            # Same 64 standardized condition coordinates, but learned map
            # has no supplied additive indices. For an independently learned
            # linear law the full-trust, undamped Gauss-Newton step is exact.
            t=time.perf_counter()
            result=project_set_condition(projected_reverse,z,mask,goal/nt[:,None],steps=1,damping=0.,
                                          max_rmse=None,backtracking_steps=0,tolerance=1e-7)
            name=base_name+"_learned_sum_projection"
            out_z[name]=result.nodes;time_z[name]=time_z[base_name]+(time.perf_counter()-t)/len(ix)
            known=out_z[base_name+"_analytic_projection"]
            residual=(result.nodes-known).detach()
            for j,k in enumerate(ix):
                projection_records.append(dict(target_id=int(specs[k][2]["target_id"]),variant=name,before=float(result.before[j]),
                    after=float(result.after[j]),displacement=float(result.displacement_rmse[j]),
                    analytic_projection_max_abs_error=float(residual[j].abs().max()),analytic_projection_rmse=float(residual[j].square().mean().sqrt())))
        for name,z in out_z.items():
            packets=packet_from_latent(z,mask,bq,counts,bb,be,decoder,scale,bias,qscale)
            metrics=latent_diagnostic(z,mask,q,goal,reverse,components,rmean,rscale)
            displacement=np.zeros(len(z))
            base=name
            for suffix in ("_analytic_projection","_learned_projection64","_learned_refine_raw","_learned_sum_projection"):
                if name.endswith(suffix):base=name[:-len(suffix)];break
            if base!=name:displacement=(z-out_z[base]).square().mean((1,2)).sqrt().detach().cpu().numpy()
            for j,k in enumerate(ix):
                p,case,base_row=specs[k];generated=packets[j]
                # Independent matched-node error, not an inference target.
                cost=((generated["z"][:,None]-true_nodes[k][None])**2).mean(-1)
                ri,ci=linear_sum_assignment(cost+.1*(generated["atoms"][:,None]!=case.atoms[None,:]))
                row=dict(base_row,variant=name,latent_seconds=float(time_z[name]),latent_displacement_rmse=float(displacement[j]),
                         target_node_rmse=float(np.sqrt(cost[ri,ci].mean())),**{key:float(v[j]) for key,v in metrics.items()})
                tasks.append((generated,case,row));diagnostics.append(row)
        print("Latent prepared size",int(n),"queries",len(ix),"arms",len(out_z),"elapsed",round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(oracle).to_csv(out/"oracle_reverse.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(out/"latent_metrics.csv",index=False)
    pd.DataFrame(projection_records).to_csv(out/"learned_projection_metrics.csv",index=False)
    metadata=dict(source=str(args.query),reverse=str(args.reverse),arms=args.arms,interventions=args.interventions,budget=args.budget,
                  seed=queries["seed"],queries=len(specs),gauss_steps=args.gauss_steps,refine_steps=args.refine_steps,projected_map=str(args.projected_map),learned_sum_interventions=args.learned_sum_interventions,
                  condition="raw NSPPK/N (reverse map); original raw NSPPK (graph search)",target_only_for_evaluation=True,
                  training_scale=scalar,latent_seconds=time.perf_counter()-start)
    with (out/"proposal_packets.pkl").open("wb") as f:cloudpickle.dump(tasks,f)
    rows=[];t0=time.perf_counter()
    with parallel_config(backend="loky",inner_max_num_threads=1):
        stream=Parallel(n_jobs=args.workers,batch_size=1,return_as="generator_unordered",initializer=initialize_model,
            initargs=(str((args.query/"evaluation-model.pkl").resolve()),))(
            delayed(evaluate_full_field)(p,t,r,args.budget,int(queries["seed"]+r["target_id"])) for p,t,r in tasks)
        with (out/"partial.jsonl").open("w") as f:
            for i,res in enumerate(stream,1):
                rows.extend(res)
                for row in res:f.write(json.dumps(row,allow_nan=False)+"\n")
                f.flush()
                if i%16==0 or i==len(tasks):print("Graph reconstructed",i,"/",len(tasks),"s",round(time.perf_counter()-t0,1),flush=True)
    metadata["graph_wall_seconds"]=time.perf_counter()-t0
    write_json_gz(out/"generation.json.gz",dict(metadata=metadata,rows=rows))
    summarize_graphs(rows,out)
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("COMPLETE",metadata,flush=True)


def summarize_graphs(rows,out):
    from conditional_node_field_graph_generator.experiments.molecular_condition_critic import profile,structure_error
    frame=pd.DataFrame(rows)
    frame["cosine_all"]=frame.graph_cosine.fillna(0);frame["valid_novel"]=frame.valid & frame.novel.eq(True)
    frame["exact_ne"]=frame.valid & (frame.realized_n==frame.target_n) & (frame.realized_edges==frame.target_n-1+frame.predicted_cycle_rank)
    summary=frame.groupby(["variant","method"]).agg(requests=("valid","size"),valid=("valid","sum"),
        valid_novel=("valid_novel","sum"),exact_ne=("exact_ne","sum"),cosine=("cosine_all","mean"),
        raw_l2=("raw_relative_l2","mean"),morgan=("morgan_similarity","mean"),violations=("violations","mean"),
        target_node_rmse=("target_node_rmse","mean"),predicted_reverse_l2=("learned_reverse_raw_l2","mean"),
        exact_sum_error=("exact_sum_relative_error","mean"),learned_projected_error=("learned_reverse_projected_l2","mean"),
        median_latent_s=("latent_seconds","median"),median_search_s=("seconds","median"),evals=("evaluated","mean")).reset_index()
    summary.to_csv(out/"summary.csv",index=False);frame.drop(columns=["adjacency","atoms"],errors="ignore").to_csv(out/"measurements.csv",index=False)
    print(summary.round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=DATA);p.add_argument("--warm",type=Path,default=WARM)
    p.add_argument("--query",type=Path,default=QUERY);p.add_argument("--models",type=Path,default=OUT)
    p.add_argument("--reverse",type=Path,default=OUT/"reverse_ridge.pt");p.add_argument("--output",type=Path,default=OUT/"evaluation")
    p.add_argument("--arms",nargs="+",default=["warm_exact","exact","unprojected","learned","exact_learned"])
    p.add_argument("--interventions",nargs="*",default=["learned","exact_learned","warm_exact"]);p.add_argument("--projected-map",type=Path,default=OUT/"reverse_projected.pt");p.add_argument("--learned-sum-interventions",nargs="*",default=[])
    p.add_argument("--gauss-steps",type=int,default=2);p.add_argument("--refine-steps",type=int,default=30)
    p.add_argument("--budget",type=int,default=64);p.add_argument("--workers",type=int,default=5)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--device",default="cpu");p.add_argument("--limit",type=int)
    a=p.parse_args();run_latent(a)
