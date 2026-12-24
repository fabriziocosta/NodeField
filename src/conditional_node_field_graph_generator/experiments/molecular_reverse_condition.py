"""Learn differentiable node-set -> full raw molecular NSPPK condition.

The learned target is q/N (all 2048 raw descriptor coordinates per active
node), not the 64-dimensional exact projected sum. No target condition,
labels, adjacency or graph identity enters the reverse estimator. The known
root-sum inverse is a separate analytic baseline. Generator continuation
arms share the same warm state, training indices, decoder, inventory and
condition encoder; only output projection/reverse loss differs.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.node_set_condition import NodeSetConditionEstimator,PooledReverseEstimator
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import SOURCE,SCALERS
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet,load_frozen,assignment,graph_balanced_mse
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import typed_loss
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedMolecularDataset

ROOT=Path(".artifacts/molecular_size_scaling")
DATA=ROOT/"packed_16k_data"
WARM=ROOT/"packed_100k_model"
OUT=Path(".artifacts/molecular_reverse_condition")


class TrainingContext:
    def __init__(self,data=DATA,warm=WARM,device="cpu",seed=914):
        self.data=PackedMolecularDataset(data);self.warm=Path(warm);self.device=torch.device(device)
        with (SOURCE/"evaluation-model.pkl").open("rb") as f:self.ev=load_trusted_artifact(f)
        self.decoder,self.xs,self.ys,self.scale,self.bias=load_frozen(SOURCE,SCALERS,self.ev,self.device)
        with (self.warm/"inventory-head.pkl").open("rb") as f:self.inventory,self.inventory_signature=load_trusted_artifact(f)
        self.data.prepare_conditions(self.ev,self.ys,self.inventory)
        sizes=np.asarray(self.data.n);order=np.random.default_rng(seed).permutation(len(sizes))
        self.dev=order[:1000];self.train=order[1000:]
        self.buckets=[self.train[sizes[self.train]==k] for k in np.unique(sizes[self.train])]
        self.bucket_weights=np.array([len(x) for x in self.buckets])/len(self.train)
        self.root_components=torch.as_tensor(self.ev.raw.node_kernel.root_svd.components_,dtype=torch.float32,device=self.device)
        self.root_mean=torch.as_tensor(self.ev.node_scaler.mean_[32:],dtype=torch.float32,device=self.device)
        self.root_scale=torch.as_tensor(self.ev.node_scaler.scale_[32:],dtype=torch.float32,device=self.device)
    def batch(self,ix):
        b=self.data.batch(ix,self.device,crop=True)
        b["raw_q"]=torch.as_tensor(np.asarray(self.data.q[ix]),dtype=torch.float32,device=self.device)
        b["mask"]=torch.arange(b["x"].shape[1],device=self.device)[None]<b["n"][:,None]
        b["q_per_node"]=b["raw_q"]/b["n"][:,None]
        return b
    def sample(self,rng,batch_size):
        pool=self.buckets[rng.choice(len(self.buckets),p=self.bucket_weights)]
        return rng.choice(pool,batch_size,replace=len(pool)<batch_size)
    def linear_inverse(self,x,mask):
        # Undo standardization of the additive root coordinates, average
        # across actual rows and invert the *fixed* graph root SVD.
        roots=(x[:,:,32:]*self.root_scale+self.root_mean)*mask[...,None]
        mean=roots.sum(1)/mask.sum(1)[:,None]
        return mean@self.root_components


def rel_sq(pred,target):
    return (pred-target).square().sum(-1)/target.square().sum(-1).clamp_min(1e-8)


def fit_reverse_normalizers(net,ctx):
    # Train/development split applies to the reverse model and all new arm
    # continuations. Existing warm generator is explicitly a pre-trained prior.
    keep=np.zeros(len(ctx.data),bool);keep[ctx.train]=True
    active=np.asarray(ctx.data.x[np.repeat(keep,np.asarray(ctx.data.n))],np.float32)
    q=np.asarray(ctx.data.q[ctx.train],np.float32)/np.asarray(ctx.data.n[ctx.train])[:,None]
    with torch.no_grad():
        net.x_mean.copy_(torch.as_tensor(active.mean(0),device=ctx.device))
        net.x_std.copy_(torch.as_tensor(np.maximum(active.std(0),.02),device=ctx.device))
        net.q_mean.copy_(torch.as_tensor(q.mean(0),device=ctx.device))
        net.q_std.copy_(torch.as_tensor(np.maximum(q.std(0),1e-5),device=ctx.device))
    del active,q


@torch.no_grad()
def measure_reverse(net,ctx,indices,batch_size=128):
    net.eval();rows=[]
    for i in range(0,len(indices),batch_size):
        b=ctx.batch(indices[i:i+batch_size]);x,m,target=b["x"],b["mask"],b["q_per_node"]
        pred=net(x,m);linear=ctx.linear_inverse(x,m)
        true_project=target@ctx.root_components.T
        actual_root=((x[:,:,32:]*ctx.root_scale+ctx.root_mean)*m[...,None]).sum(1)/m.sum(1)[:,None]
        for name,value in (("learned",pred),("linear_inverse",linear),("linear_inverse_nonnegative",linear.clamp_min(0))):
            projected=value@ctx.root_components.T
            raw=rel_sq(value,target).sqrt().cpu().numpy();projected_err=rel_sq(projected,true_project).sqrt().cpu().numpy()
            rows.extend(dict(method=name,raw_relative_l2=float(a),projected_relative_l2=float(c)) for a,c in zip(raw,projected_err))
        raw=rel_sq(actual_root,true_project).sqrt().cpu().numpy()
        rows.extend(dict(method="analytic_root_sum",raw_relative_l2=None,projected_relative_l2=float(a)) for a in raw)
    import pandas as pd
    d=pd.DataFrame(rows)
    return d.groupby("method").agg(raw_relative_l2=("raw_relative_l2","mean"),projected_relative_l2=("projected_relative_l2","mean")).to_dict("index")


def train_reverse(ctx,out,steps=3000,batch_size=64,width=128,layers=2,seed=914,noise=0.):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=NodeSetConditionEstimator(96,2048,width=width,layers=layers,heads=4).to(ctx.device)
    fit_reverse_normalizers(net,ctx)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0002)
    history=[];start=time.perf_counter()
    for step in range(1,steps+1):
        b=ctx.batch(ctx.sample(rng,batch_size));x,mask=b["x"],b["mask"]
        if noise:x=x+noise*net.x_std*torch.randn_like(x)*mask[...,None]
        net.train();pred=net(x,mask);loss=rel_sq(pred,b["q_per_node"]).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step();sched.step()
        history.append(float(loss.detach().cpu()))
        if step%200==0 or step==steps:
            stats=measure_reverse(net,ctx,ctx.dev[:256]);print("Reverse",seed,step,round(np.mean(history[-100:]),5),stats,"seconds",round(time.perf_counter()-start,1),flush=True)
            torch.save(dict(config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},seed=seed,steps=step,noise=noise,target="raw NSPPK / N"),out/f"reverse_{seed}.pt")
    stats=measure_reverse(net,ctx,ctx.dev)
    (out/f"reverse_{seed}_summary.json").write_text(json.dumps(dict(metrics=stats,seed=seed,steps=steps,train=len(ctx.train),dev=len(ctx.dev),elapsed_seconds=time.perf_counter()-start,noise=noise),indent=2)+"\n")
    np.save(out/f"reverse_{seed}_history.npy",np.asarray(history));return net



def train_ridge_reverse(ctx,out,seed=914):
    from sklearn.linear_model import Ridge
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed);reports=[]
    target=np.asarray(ctx.data.q[ctx.train],np.float32)/np.asarray(ctx.data.n[ctx.train])[:,None]
    dev_target=np.asarray(ctx.data.q[ctx.dev],np.float32)/np.asarray(ctx.data.n[ctx.dev])[:,None]
    w=1./np.maximum(np.sum(target*target,axis=1),1e-8);w/=w.mean()
    for moments,k in ((True,0),(True,512),(True,1024)):
        net=PooledReverseEstimator(moments=moments,random_features=k).to(ctx.device)
        fit_reverse_normalizers(net,ctx)
        def collect(indices,which):
            rows=[]
            with torch.no_grad():
                for i in range(0,len(indices),256):
                    b=ctx.batch(indices[i:i+256]);rows.append(which(b["x"],b["mask"]).cpu().numpy())
            return np.concatenate(rows)
        f=collect(ctx.train,net.pool);v=collect(ctx.dev,net.pool)
        mu=f.mean(0);std=np.maximum(f.std(0),1e-4)
        with torch.no_grad():
            net.feature_mean.copy_(torch.as_tensor(mu,device=ctx.device));net.feature_std.copy_(torch.as_tensor(std,device=ctx.device))
            if k:
                net.omega.copy_(torch.as_tensor(rng.normal(0,1/np.sqrt(f.shape[1]),size=(f.shape[1],k)),dtype=torch.float32,device=ctx.device))
                net.phase.copy_(torch.as_tensor(rng.uniform(0,2*np.pi,size=k),dtype=torch.float32,device=ctx.device))
        f=collect(ctx.train,net.features);v=collect(ctx.dev,net.features)
        for alpha in (.1,1.,10.,100.):
            ridge=Ridge(alpha=alpha,solver="cholesky").fit(f,target,sample_weight=w)
            pred=ridge.predict(v);error=float(np.mean(np.linalg.norm(pred-dev_target,axis=1)/np.linalg.norm(dev_target,axis=1)))
            print("Pooled ridge",moments,k,alpha,error,flush=True)
            reports.append(dict(moments=moments,random_features=k,alpha=alpha,dev_raw_relative_l2=error))
            if error==min(x["dev_raw_relative_l2"] for x in reports):
                with torch.no_grad():
                    net.output.weight.copy_(torch.as_tensor(ridge.coef_,device=ctx.device,dtype=torch.float32))
                    net.output.bias.copy_(torch.as_tensor(ridge.intercept_,device=ctx.device,dtype=torch.float32))
                torch.save(dict(config=net.config,state={z:v.detach().cpu() for z,v in net.state_dict().items()},
                                seed=seed,alpha=alpha,target="raw NSPPK / N"),out/"reverse_ridge.pt")
    best=load_reverse(out/"reverse_ridge.pt",ctx.device);metrics=measure_reverse(best,ctx,ctx.dev)
    (out/"reverse_ridge_summary.json").write_text(json.dumps(dict(trials=reports,selected_by_dev=min(reports,key=lambda x:x["dev_raw_relative_l2"]),metrics=metrics),indent=2)+"\n")
    print("RIDGE COMPLETE",metrics,flush=True)
    return best


def train_projected_reverse(ctx,out,seed=914):
    """Learn the 64-D standardized projected condition from examples.

    Target=goal/N in exactly the historical trailing-root sum coordinates.
    The estimator is ordinary pooled regression over *all* 96 node dimensions;
    training never supplies which dimensions are additive or a sum formula.
    The known map is inspected only after fit to measure recovered coefficients.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    net=PooledReverseEstimator(condition_dim=64,moments=False,random_features=0).to(ctx.device)
    mask=np.zeros(len(ctx.data),bool);mask[ctx.train]=True
    active=np.asarray(ctx.data.x[np.repeat(mask,np.asarray(ctx.data.n))],np.float32)
    train_target=ctx.data.goal[ctx.train]/np.asarray(ctx.data.n[ctx.train])[:,None]
    with torch.no_grad():
        net.x_mean.copy_(torch.as_tensor(active.mean(0),device=ctx.device))
        net.x_std.copy_(torch.as_tensor(np.maximum(active.std(0),.02),device=ctx.device))
        net.q_mean.copy_(torch.as_tensor(train_target.mean(0),device=ctx.device))
        net.q_std.copy_(torch.as_tensor(np.maximum(train_target.std(0),1e-5),device=ctx.device))
    def collect(indices,which):
        with torch.no_grad():
            rows=[]
            for i in range(0,len(indices),256):
                b=ctx.batch(indices[i:i+256]);rows.append(which(b["x"],b["mask"]).cpu().numpy())
            return np.concatenate(rows)
    f=collect(ctx.train,net.pool);mu=f.mean(0);std=np.maximum(f.std(0),1e-5)
    with torch.no_grad():
        net.feature_mean.copy_(torch.as_tensor(mu,device=ctx.device));net.feature_std.copy_(torch.as_tensor(std,device=ctx.device))
    x=collect(ctx.train,net.features).astype(np.float64)
    solution=np.linalg.lstsq(np.c_[x,np.ones(len(x))],train_target.astype(np.float64),rcond=None)[0]
    with torch.no_grad():
        net.output.weight.copy_(torch.as_tensor(solution[:-1].T,dtype=torch.float32,device=ctx.device))
        net.output.bias.copy_(torch.as_tensor(solution[-1],dtype=torch.float32,device=ctx.device))
        fdev=collect(ctx.dev,net.features)
        pred=net.output(torch.as_tensor(fdev,device=ctx.device)).cpu().numpy()
    target=ctx.data.goal[ctx.dev]/np.asarray(ctx.data.n[ctx.dev])[:,None]
    rel=float(np.mean(np.linalg.norm(pred-target,axis=1)/np.maximum(np.linalg.norm(target,axis=1),1e-8)))
    matrix=solution[:-1].T[:,:96]/std[:96][None]/net.x_std.cpu().numpy()[None]
    known=np.c_[np.zeros((64,32)),np.eye(64)]
    report=dict(train=len(ctx.train),dev=len(ctx.dev),target="standardized projected root goal/N",
        dev_relative_l2=rel,dev_rmse=float(np.sqrt(np.mean((pred-target)**2))),
        max_coefficient_error_vs_known=float(np.max(np.abs(matrix-known))),mean_coefficient_error_vs_known=float(np.mean(np.abs(matrix-known))),
        log_size_coefficient_max=float(np.max(np.abs(solution[:-1].T[:,-1]/std[-1]))))
    torch.save(dict(config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},target=report["target"],seed=seed),out/"reverse_projected.pt")
    (out/"reverse_projected_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("LEARNED PROJECTED COMPLETE",report,flush=True)


from conditional_node_field_graph_generator.context_reconstruction import load_context_estimator as load_reverse


ARMS=("exact","unprojected","learned","exact_learned")
PROJECTED_ARMS=("learned_projected","learned_projected_raw")


def train_generators(ctx,reverse,out,steps=1200,batch_size=64,seed=914,reverse_weight=.5,arms=ARMS,projected_reverse=None,projected_weight=5.):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    reverse.eval().requires_grad_(False)
    if projected_reverse is not None:projected_reverse.eval().requires_grad_(False)
    checkpoint=torch.load(ctx.warm/"joint_set_realizable.pt",map_location="cpu",weights_only=True)
    model=ConditionalJointSet(**checkpoint["config"]).to(ctx.device)
    base=checkpoint["state"]
    summary_path=out/"generator_continuation_summary.json"
    summaries=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    def loss(b,reconstruction,learned_weight,pw):
        from conditional_node_field_graph_generator.pipeline import EncodedBatch, TrainingSettings, joint_training_loss
        batch=EncodedBatch(b["q"],b["x"],b["labels"],b["adj"],b["n"],b["e"],b["counts"],b["slots"],b["goal"])
        base=joint_training_loss(model,ctx.decoder,batch,settings=TrainingSettings(graph_weight=.20,type_weight=.10),
            context_mode_override=reconstruction,head_transform=lambda z:z*ctx.scale+ctx.bias)
        z,m,node,gl=base.nodes,base.mask,base.node,base.graph
        rev=rel_sq(reverse(z,m),b["q_per_node"]).mean() if learned_weight else node.new_zeros(())
        projected_loss=(projected_reverse(z,m)-b["goal"]/b["n"][:,None]).square().mean() if pw else node.new_zeros(())
        return base.total+learned_weight*rev+pw*projected_loss,(z,m,node,gl)
    @torch.no_grad()
    def measure(reconstruction,indices):
        model.eval();rows=[]
        for i in range(0,len(indices),batch_size):
            b=ctx.batch(indices[i:i+batch_size]);z,m=model(b["q"],b["goal"],b["n"],b["e"],b["counts"],b["slots"],context_reconstruction=reconstruction)
            x,l,a=assignment(z,b["x"],b["labels"],b["adj"],b["slots"],b["n"])
            node=((z-x).square().mean(-1)*m).sum(1)/m.sum(1)
            gl=typed_loss(ctx.decoder,z*ctx.scale+ctx.bias,b["q"],m,l,a)
            rev=rel_sq(reverse(z,m),b["q_per_node"]).sqrt()
            root=(z[:,:,32:]*m[...,None]).sum(1);sumerr=rel_sq(root,b["goal"]).sqrt()
            rows.append((float(node.mean().sqrt().cpu()),float(gl.cpu()),float(rev.mean().cpu()),float(sumerr.mean().cpu())))
        x=np.mean(rows,axis=0)
        return dict(node_rmse=float(x[0]),typed_decoder_loss=float(x[1]),learned_reverse_raw_relative_l2=float(x[2]),exact_projected_sum_relative_l2=float(x[3]))
    for arm in arms:
        if arm not in ARMS+PROJECTED_ARMS:raise ValueError(arm)
        reconstruction=("sum" if arm in ("exact","exact_learned") else "linear" if arm in PROJECTED_ARMS else "nonlinear" if arm=="learned" else "none")
        rw=reverse_weight if arm in ("learned","exact_learned","learned_projected_raw") else 0.
        pw=projected_weight if arm in PROJECTED_ARMS else 0.
        if pw and projected_reverse is None:raise ValueError("Need trained projected reverse map")
        model.load_state_dict(base,strict=True)
        rng=np.random.default_rng(seed+7);torch.manual_seed(seed+7)
        opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00006)
        before=measure(reconstruction,ctx.dev[:256]);start=time.perf_counter();history=[]
        print("Continuation",arm,"initial",before,flush=True)
        for step in range(1,steps+1):
            b=ctx.batch(ctx.sample(rng,batch_size));model.train()
            value,_=loss(b,reconstruction,rw,pw)
            opt.zero_grad(set_to_none=True);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sched.step()
            history.append(float(value.detach().cpu()))
            if step%200==0 or step==steps:
                stats=measure(reconstruction,ctx.dev[:256]);print(arm,step,round(np.mean(history[-100:]),5),stats,"seconds",round(time.perf_counter()-start,1),flush=True)
                torch.save(dict(config=dict(model.config,context_reconstruction=reconstruction),state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                arm=arm,context_reconstruction=reconstruction,reverse_weight=rw,projected_reverse_weight=pw,steps=step,
                                warm=str(ctx.warm/"joint_set_realizable.pt"),training_signature=ctx.data.signature),
                           out/f"{arm}.pt")
        after=measure(reconstruction,ctx.dev)
        summaries[arm]=dict(initial=before,final=after,steps=steps,context_reconstruction=reconstruction,reverse_weight=rw,projected_reverse_weight=pw,elapsed_seconds=time.perf_counter()-start)
        (out/"generator_continuation_summary.json").write_text(json.dumps(summaries,indent=2)+"\n")
        np.save(out/f"{arm}_history.npy",np.asarray(history))
    return summaries


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DATA);ap.add_argument("--warm",type=Path,default=WARM);ap.add_argument("--output",type=Path,default=OUT)
    ap.add_argument("--device",default="cpu");ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--reverse-steps",type=int,default=3000);ap.add_argument("--continuation-steps",type=int,default=1200)
    ap.add_argument("--seed",type=int,default=914);ap.add_argument("--batch-size",type=int,default=64)
    ap.add_argument("--reverse-weight",type=float,default=.5);ap.add_argument("--noise",type=float,default=0.)
    ap.add_argument("--context-reconstruction",choices=("sum","linear","nonlinear"),default="sum");ap.add_argument("--nonlinear-estimator",choices=("pooled","attention"),default="pooled");ap.add_argument("--fit-only",action="store_true");ap.add_argument("--reverse",type=Path);ap.add_argument("--projected-reverse",type=Path);ap.add_argument("--projected-weight",type=float,default=5.);ap.add_argument("--arms",nargs="+",help="Explicit research ablation suite; normal execution uses context_reconstruction")
    a=ap.parse_args();torch.set_num_threads(a.threads)
    if a.fit_only and a.context_reconstruction=="sum":
        print("Exact sum has no learned estimator");return
    ctx=TrainingContext(a.data,a.warm,a.device)
    if a.fit_only:
        if a.context_reconstruction=="linear":train_projected_reverse(ctx,a.output,a.seed);return
        if a.nonlinear_estimator=="pooled":train_ridge_reverse(ctx,a.output,a.seed)
        else:train_reverse(ctx,a.output,a.reverse_steps,a.batch_size,seed=a.seed,noise=a.noise)
        return
    if a.reverse is not None:reverse=load_reverse(a.reverse,a.device)
    elif a.nonlinear_estimator=="pooled" and (a.output/"reverse_ridge.pt").exists():reverse=load_reverse(a.output/"reverse_ridge.pt",a.device)
    elif a.nonlinear_estimator=="attention" and (a.output/f"reverse_{a.seed}.pt").exists():reverse=load_reverse(a.output/f"reverse_{a.seed}.pt",a.device)
    elif a.nonlinear_estimator=="pooled":reverse=train_ridge_reverse(ctx,a.output,a.seed)
    else:reverse=train_reverse(ctx,a.output,a.reverse_steps,a.batch_size,seed=a.seed,noise=a.noise)
    arms=a.arms or {"sum":["exact"],"linear":["learned_projected"],"nonlinear":["learned"]}[a.context_reconstruction]
    projected=None
    if a.projected_reverse:projected=load_reverse(a.projected_reverse,a.device)
    elif any(arm in PROJECTED_ARMS for arm in arms):
        path=a.output/"reverse_projected.pt"
        if not path.exists():train_projected_reverse(ctx,a.output,a.seed)
        projected=load_reverse(path,a.device)
    train_generators(ctx,reverse,a.output,a.continuation_steps,a.batch_size,seed=a.seed,reverse_weight=a.reverse_weight,arms=arms,projected_reverse=projected,projected_weight=a.projected_weight)
if __name__=="__main__":main()
