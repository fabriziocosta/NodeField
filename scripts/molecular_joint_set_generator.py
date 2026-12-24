"""Conditional, permutation-matched joint node-set generator.

Learn an unordered set of rooted NSPPK node vectors directly, instead of
requiring an arbitrary sequential generation order. A shared additive root
projection enforces the conditional sum exactly. Optional realization
training differentiates a frozen typed graph decoder's topology/semantic
loss through the generated embeddings, while the Hungarian alignment and
actual target graph are used *only during training*. Inference uses raw
NSPPK, exact N/E, and train-predicted inventory.
"""
from __future__ import annotations
import argparse,copy,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from joblib.externals import cloudpickle
from scripts.molecular_typed_graph_head import TypedGraphHead,typed_loss
from scripts.molecular_absolute_count_curve import CountHead,project_integer_counts
from scripts.molecular_nsppk_features import ELEMENTS
from scripts.run_molecular_nsppk_conditioning import read_json_gz

def slot_labels(counts,capacity):
    out=np.zeros((len(counts),capacity),np.int64)
    for i,c in enumerate(counts):
        t=np.repeat(np.arange(len(c)),np.asarray(c,dtype=int))
        if len(t)>capacity:raise ValueError("Inventory outside capacity")
        out[i,:len(t)]=t
    return out

def project_root_sum(z,mask,goal,local_dim):
    """Projection in the fitted standardized additive coordinates."""
    m=mask[...,None].to(z.dtype);n=m.sum(1).clamp_min(1.)
    local=z[...,:local_dim]*m
    root=z[...,local_dim:]*m
    root=(root+(goal-root.sum(1))[:,None,:]/n[:,None,:])*m
    return torch.cat((local,root),dim=-1)

class ConditionalJointSet(nn.Module):
    """Learn global correlated slots, with a conditional population mask."""
    def __init__(self,q_dim=2048,node_dim=96,local_dim=32,capacity=20,width=128,
                 layers=3,heads=4,dropout=.08,n_types=len(ELEMENTS)):
        super().__init__()
        self.config=dict(q_dim=q_dim,node_dim=node_dim,local_dim=local_dim,capacity=capacity,width=width,
            layers=layers,heads=heads,dropout=dropout,n_types=n_types)
        self.local_dim=local_dim;self.capacity=capacity;self.n_types=n_types
        self.condition=nn.Sequential(nn.Linear(q_dim+node_dim-local_dim+n_types+2,width*2),
                                     nn.LayerNorm(width*2),nn.GELU(),nn.Linear(width*2,width))
        self.slot=nn.Parameter(torch.randn(capacity,width)*.08)
        self.atom=nn.Embedding(n_types,width)
        self.context_norm=nn.LayerNorm(width)
        layer=nn.TransformerEncoderLayer(width,heads,2*width,dropout=dropout,
            activation='gelu',batch_first=True,norm_first=True)
        self.self_attention=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,node_dim))
        nn.init.normal_(self.output[-1].weight,std=.02);nn.init.zeros_(self.output[-1].bias)

    def forward(self,q,goal,n,e,counts,slots):
        # Callers may supply only the active batch width. The learned slot
        # coordinates and condition normalization remain those of the model's
        # capacity, so cropping masks is exact in deterministic inference.
        active_width=slots.shape[1]
        if active_width>self.capacity:raise ValueError("Slots exceed model capacity.")
        n_float=n.to(q.dtype);mask=torch.arange(active_width,device=q.device)[None]<n[:,None]
        c=torch.cat((q,goal/n_float[:,None],counts/n_float[:,None],
                     n_float[:,None]/self.capacity,e[:,None]/(2*self.capacity)),dim=-1)
        h=self.context_norm(self.slot[None,:active_width]+self.atom(slots)+self.condition(c)[:,None])
        h=self.self_attention(h,src_key_padding_mask=~mask)
        z=self.output(h)
        # Exact sum projection removes the global affine ambiguity.
        return project_root_sum(z,mask,goal,self.local_dim),mask

def assignment(pred,x,labels,adj,slots,n,type_cost=.10,*,batched_cost=True):
    """Align unordered true rows to predicted slots (no adjacency signal in matching)."""
    p=pred.detach().cpu().numpy();truth=x.detach().cpu().numpy()
    labs=labels.detach().cpu().numpy();s=slots.detach().cpu().numpy();sizes=n.detach().cpu().numpy()
    orders=np.tile(np.arange(p.shape[1]),(len(p),1))
    # Equal-sized buckets use one batched distance calculation before the
    # same exact SciPy assignment; for large/mixed batches keep per-graph
    # matrices, avoiding materializing B*N^2 just to optimize Python overhead.
    if batched_cost and len(p)>=4 and sizes[0]<=64 and np.all(sizes==sizes[0]):
        k=int(sizes[0]);a,b=p[:,:k],truth[:,:k]
        distance=(np.sum(a*a,2)[:,:,None]+np.sum(b*b,2)[:,None,:]-2*a@b.transpose(0,2,1))/a.shape[2]
        distance=np.maximum(distance,0.)+type_cost*(s[:,:k,None]!=labs[:,None,:k])
        for i,d in enumerate(distance):
            row,col=linear_sum_assignment(d);orders[i,row]=col
    else:
        for i,k in enumerate(sizes):
            a,b=p[i,:k],truth[i,:k]
            distance=(np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T)/a.shape[1]
            distance=np.maximum(distance,0.)+type_cost*(s[i,:k,None]!=labs[i,None,:k])
            row,col=linear_sum_assignment(distance)
            orders[i,row]=col
    order=torch.as_tensor(orders,device=x.device,dtype=torch.long)
    xx=x.gather(1,order[...,None].expand(-1,-1,x.shape[-1]))
    yy=labels.gather(1,order)
    aa=adj.gather(1,order[...,None].expand(-1,-1,adj.shape[-1]))
    aa=aa.gather(2,order[:,None,:].expand(-1,adj.shape[1],-1))
    return xx,yy,aa

def graph_balanced_mse(x,y,mask):
    return (((x-y).square().mean(-1)*mask).sum(1)/mask.sum(1)).mean()

def fitted_inputs(data,ev,xs,ys,head):
    q=np.asarray(data['q'],np.float32);n=np.asarray(data['n'],np.int64);e=np.rint(q[:,1]/2).astype(int)
    nl=ev.raw.node_kernel.local_svd.components_.shape[0]
    goal=(ev.raw.node_kernel.graph_projection(q)-n[:,None]*ev.node_scaler.mean_[nl:])/ev.node_scaler.scale_[nl:]
    pred=head.predict(q);counts=np.stack([project_integer_counts(r[1:1+len(ELEMENTS)],int(k)) for r,k in zip(pred,n)])
    scale=np.maximum(np.abs(ys.data_min_[:-2]),np.abs(ys.data_max_[:-2]));scale=np.where(scale>0,scale,1.)
    ts=slot_labels(counts,data['x'].shape[1])
    return dict(q=(q/scale).astype(np.float32),goal=goal.astype(np.float32),n=n,e=e.astype(np.float32),
                counts=counts.astype(np.float32),slots=ts,x=np.asarray(data['x'],np.float32),
                labels=np.asarray(data['labels'],np.int64),adj=np.asarray(data['adj'],np.int64))

def load_frozen(source,scaler_path,ev,device):
    with Path(scaler_path).open('rb') as f:xs,ys,signature=cloudpickle.load(f)
    st=torch.load(Path(source)/'proposal_aware.pt',map_location='cpu',weights_only=True)
    if bytes(st['proposal_scaler_signature'])!=bytes(signature):raise ValueError('Frozen decoder scaler mismatch')
    sd=torch.load(Path(source)/'typed_proposal.pt',map_location='cpu',weights_only=True)
    decoder=TypedGraphHead(sd['node.weight'].shape[1],sd['condition.0.weight'].shape[1])
    decoder.load_state_dict(sd,strict=True);decoder=decoder.to(device).eval()
    for p in decoder.parameters():p.requires_grad_(False)
    # Convert standardized coordinates into original MinMax decoder coordinates.
    std=torch.as_tensor(ev.node_scaler.scale_*xs.scale_,dtype=torch.float32,device=device)
    bias=torch.as_tensor(ev.node_scaler.mean_*xs.scale_+xs.min_,dtype=torch.float32,device=device)
    return decoder,xs,ys,std,bias

def crop_training_batch(data,indices,device):
    """Build the minimal batch width on CPU, then transfer only active rows.

    Keep graph conditions/counts unchanged; only per-node and pair arrays are
    sliced. The existing valid-prefix mask convention is preserved.
    """
    width=int(data['n'][indices].max())
    result={}
    for k,v in data.items():
        if k=='adj':value=v[indices,:width,:width]
        elif k in ('x','labels','slots'):value=v[indices,:width]
        else:value=v[indices]
        result[k]=value.to(device)
    return result

def train(source,scaler_path,dataset,output,base_steps,extra_steps,batch_size,seed,device_name,realization_weight,width=128,layers=3,heads=4,warm_start=None,bucketed=True,arms=("matched","realizable")):
    source,dataset,output=Path(source),Path(dataset),Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(seed)
    device=torch.device(device_name);print('Training device:',device,flush=True)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=cloudpickle.load(f)
    # Packed storage is optional; the historical NPZ path remains unchanged.
    packed=None
    if (dataset/'packed-manifest.json').is_file():
        from scripts.molecular_packed_training_data import PackedMolecularDataset
        packed=PackedMolecularDataset(dataset);q=packed.q;dataset_signature=packed.signature
        sizes=np.asarray(packed.n);count=len(packed);q_dim=packed.q_dim;node_dim=packed.node_dim;capacity=packed.capacity
        print(f'Packed disk-backed training: {count:,} graphs, capacity {capacity}',flush=True)
    else:
        d=np.load(dataset/'training.npz');q,n,labels,adj=d['q'],d['n'],d['labels'],d['adj'];dataset_signature=str(d['signature'])
    decoder,xs,ys,scale,bias=load_frozen(source,scaler_path,ev,device)
    inv_path=output/'inventory-head.pkl';inventory_seconds=0.
    if inv_path.exists():
        with inv_path.open('rb') as f:head,sig=cloudpickle.load(f)
        if sig!=dataset_signature:raise ValueError("Wrong training inventory")
    else:
        now=time.perf_counter()
        if packed is not None:target=packed.inventory_targets()
        else:
            counts=np.stack([np.bincount(a[:k],minlength=len(ELEMENTS)) for a,k in zip(labels,n)])
            bc=np.stack([np.bincount(a[np.triu_indices(len(a),1)],minlength=4)[1:] for a in adj])
            e=np.rint(q[:,1]/2).astype(int);target=np.c_[n,counts,bc,e-n+1]
        head=CountHead(1.).fit(q,target);del target
        with inv_path.open('wb') as f:cloudpickle.dump((head,dataset_signature),f)
        inventory_seconds=time.perf_counter()-now;print(f'Inventory fit {inventory_seconds:.1f}s',flush=True)
    now=time.perf_counter()
    if packed is not None:
        packed.prepare_conditions(ev,ys,head);data=None;del q
    else:
        raw=fitted_inputs(d,ev,xs,ys,head);d.close();del d,q,n,labels,adj
        data={k:torch.as_tensor(v) for k,v in raw.items()};del raw
        count=len(data['q']);sizes=data['n'].numpy();q_dim=data['q'].shape[-1];node_dim=data['x'].shape[-1];capacity=data['x'].shape[1]
    input_seconds=time.perf_counter()-now;print(f'Condition input preparation {input_seconds:.1f}s',flush=True)
    rr=np.random.default_rng(seed);order=rr.permutation(count)
    dev=order[:min(1000,count//10)];train=order[len(dev):]
    net=ConditionalJointSet(q_dim=q_dim,node_dim=node_dim,local_dim=ev.raw.node_kernel.local_svd.components_.shape[0],capacity=capacity,width=width,layers=layers,heads=heads).to(device)
    if warm_start is not None:
        ck=torch.load(warm_start,map_location='cpu',weights_only=True)
        if ck['config']!=net.config:raise ValueError('Warm-start architecture mismatch.')
        # The source fixed encoder and frozen decoder retain identical fitted
        # coordinates. Only the training cohort is enlarged.
        net.load_state_dict(ck['state'],strict=True)
        print(f'Warm-started set generator from {Path(warm_start).name}',flush=True)
    # Size conditioning is already explicit. Group equal-length examples at
    # train time, selecting the bucket in proportion to its population so the
    # marginal per-example sampling remains uniform. Crop padded rows/edges
    # before transfer; evaluations keep the original order and loss aggregation.
    if bucketed:
        buckets=[train[sizes[train]==n] for n in np.unique(sizes[train])]
        bucket_weights=np.asarray([len(b) for b in buckets],float)/len(train)
    def batch(indices):
        if packed is not None:return packed.batch(indices,device,crop=bucketed)
        return crop_training_batch(data,indices,device) if bucketed else {k:v[indices].to(device) for k,v in data.items()}
    def sample_indices(gen):
        if not bucketed:return gen.choice(train,batch_size,replace=False)
        pool=buckets[gen.choice(len(buckets),p=bucket_weights)]
        return gen.choice(pool,batch_size,replace=len(pool)<batch_size)
    def forward(b,net):return net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots'])
    def losses(net,b,graph_weight):
        z,mask=forward(b,net)
        x,labels,adj=assignment(z,b['x'],b['labels'],b['adj'],b['slots'],b['n'])
        node=graph_balanced_mse(z,x,mask)
        gl=typed_loss(decoder,z*scale+bias,b['q'],mask,labels,adj) if graph_weight else node.new_zeros(())
        return node+graph_weight*gl,node,gl
    @torch.no_grad()
    def measure(net,indices):
        net.eval();ls=[];gs=[]
        for i in range(0,len(indices),batch_size):
            b=batch(indices[i:i+batch_size]);_,a,g=losses(net,b,1.);ls.append(float(a.cpu()));gs.append(float(g.cpu()))
        return dict(node_mse=float(np.mean(ls)),node_rmse=float(np.sqrt(np.mean(ls))),decoder_loss=float(np.mean(gs)))
    def fit(net,name,steps,weight,rngseed,lr):
        gen=np.random.default_rng(rngseed);torch.manual_seed(rngseed)
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.2)
        history=[];now=time.perf_counter();net.train()
        for i in range(steps):
            ix=sample_indices(gen);b=batch(ix)
            opt.zero_grad(set_to_none=True)
            loss,node,graph=losses(net,b,weight)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();sched.step();history.append((float(node.detach().cpu()),float(graph.detach().cpu())))
            if (i+1)%200==0 or i+1==steps:
                result=measure(net,dev[:256]);result.update(step=i+1,train_node=float(np.mean([j[0] for j in history[-100:]])),
                                                           train_decoder=float(np.mean([j[1] for j in history[-100:]])))
                print(name, result, f'{time.perf_counter()-now:.1f}s',flush=True);net.train()
                # Preserve progress in case the timed research window is interrupted.
                torch.save(dict(config=net.config,state={k:v.detach().cpu() for k,v in net.state_dict().items()},
                    dev=result,step=i+1,weight=weight,training_signature=dataset_signature),
                    output/f'{name}.pt')
        final=measure(net,dev);final["wall_seconds"]=time.perf_counter()-now;print(name,'full train-development',final,flush=True)
        np.save(output/f'{name}-history.npy',np.array(history))
        return final
    before=measure(net,dev[:256]);print('Initial',before,flush=True)
    base=fit(net,'joint_set_base',base_steps,0.,seed+1,.001) if base_steps else before
    starting={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    final={}
    for arm in arms:
        if arm not in ('matched','realizable'):raise ValueError(f'Unknown arm {arm}')
        name='joint_set_'+arm;w=realization_weight if arm=='realizable' else 0.
        net.load_state_dict(starting);final[name]=fit(net,name,extra_steps,w,seed+2,.0005)
    summary=dict(train_size=count,train_development_size=len(dev),width=width,layers=layers,heads=heads,warm_start=str(warm_start) if warm_start else None,shared_base_steps=base_steps,
                 extra_steps=extra_steps,realization_weight=realization_weight,size_bucketed=bucketed,dataset_layout="packed_v1" if packed is not None else "dense_npz",inventory_fit_seconds=inventory_seconds,condition_input_seconds=input_seconds,initial=before,base=base,final=final)
    (output/'training-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('COMPLETE',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','scaler-path','dataset','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--base-steps',type=int,default=2400);p.add_argument('--extra-steps',type=int,default=2000)
    p.add_argument('--batch-size',type=int,default=64);p.add_argument('--seed',type=int,default=914)
    p.add_argument('--device',default='mps');p.add_argument('--realization-weight',type=float,default=.20)
    p.add_argument('--width',type=int,default=128);p.add_argument('--layers',type=int,default=3);p.add_argument('--heads',type=int,default=4);p.add_argument('--warm-start',type=Path);p.add_argument('--no-size-bucketing',action='store_true');p.add_argument('--arms',nargs='+',choices=['matched','realizable'],default=['matched','realizable'])
    a=p.parse_args();train(a.source,a.scaler_path,a.dataset,a.output,a.base_steps,a.extra_steps,a.batch_size,a.seed,a.device,a.realization_weight,a.width,a.layers,a.heads,a.warm_start,not a.no_size_bucketing,a.arms)
