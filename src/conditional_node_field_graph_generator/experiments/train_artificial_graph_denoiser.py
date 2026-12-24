"""Generic connected corruption / on-policy supervised graph denoising data."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from conditional_node_field_graph_generator.experiments.artificial_joint_data import encode_graphs
from conditional_node_field_graph_generator.typed_reconstruction import graph_from_typed, solve_generic
from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models,predict_conditions
from conditional_node_field_graph_generator.graph_denoiser import ConditionalGraphDenoiser,denoising_loss

def corrupt(labels,a,rng,rate):
    l=labels.copy();b=a.copy();n=len(l);u,v=np.triu_indices(n,1)
    # Arbitrary connected rewires preserving the supplied edge count; no
    # domain-specific components, grammar, or checker in training corruption.
    for _ in range(int(np.ceil(rate*np.count_nonzero(np.triu(b,1))))):
        for retry in range(16):
            old=np.flatnonzero(b[u,v]>0);new=np.flatnonzero(b[u,v]==0);i=int(rng.choice(old));j=int(rng.choice(new));candidate=b.copy();t=candidate[u[i],v[i]];candidate[u[i],v[i]]=candidate[v[i],u[i]]=0;candidate[u[j],v[j]]=candidate[v[j],u[j]]=t
            if connected_components(candidate>0,directed=False)[0]==1:b=candidate;break
    change=rng.random(n)<rate*.5;l[change]=rng.integers(0,9,change.sum())
    edges=np.flatnonzero(b[u,v]>0);change=edges[rng.random(len(edges))<rate*.6];t=rng.integers(1,4,len(change));b[u[change],v[change]]=b[v[change],u[change]]=t
    return l,b

def corruption_chunk(rows,rep_path,seed):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);rep=load_trusted_artifact(open(rep_path,'rb'));rng=np.random.default_rng(seed);out=[];graphs=[]
    for q,l,a,n in rows:
        rate=float(rng.choice([0.,.08,.18,.35,.6,.85],p=[.1,.15,.2,.2,.2,.15]));c,b=corrupt(l[:n],a[:n,:n],rng,rate);graphs.append(graph_from_typed(b,c));out.append((q,c,b,l[:n],a[:n,:n],rate))
    xs=encode_graphs(rep,graphs);return [(x,*t) for x,t in zip(xs,out)]

def pack(rows,cap):
    N=len(rows);x=np.zeros((N,cap,32),np.float32);q=np.zeros((N,4),np.float32);labels=np.zeros((N,cap),np.int64);adj=np.zeros((N,cap,cap),np.int8);tl=labels.copy();ta=adj.copy();mask=np.zeros((N,cap),bool);rate=np.zeros(N,float)
    for i,(z,qq,l,a,L,A,r) in enumerate(rows):n=len(l);x[i,:n]=z;q[i]=qq;labels[i,:n]=l;adj[i,:n,:n]=a;tl[i,:n]=L;ta[i,:n,:n]=A;mask[i,:n]=1;rate[i]=r
    return dict(x=x,q=q,labels=labels,adj=adj,target_labels=tl,target_adj=ta,mask=mask,rate=rate)

def prepare(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    for split in ('training','dev'):
        d=np.load(args.data/f'{split}.npz');N=len(d['q']);count=args.copies if split=='training' else 1
        rows=[(d['q'][i],d['labels'][i],d['edge_types'][i],int(d['n'][i])) for i in range(N)]*count
        with parallel_config(backend='loky',inner_max_num_threads=1):
            parts=Parallel(n_jobs=args.workers,batch_size=1,return_as='generator')(delayed(corruption_chunk)(rows[i:i+64],str(args.data/'representation.pkl'),args.seed+i+(100000 if split=='dev' else 0)) for i in range(0,len(rows),64));allrows=[]
            for k,v in enumerate(parts):
                allrows.extend(v)
                if k%16==0:print(split,len(allrows),'/',len(rows),'secs',round(time.perf_counter()-start,1),flush=True)
        np.savez_compressed(out/f'{split}_corrupt.npz',**pack(allrows,d['x'].shape[1]));print('READY',split,len(allrows),flush=True)

def onpolicy_worker(spec,rep_path):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);packet,q,x,l,a=spec;labels=packet['atom_prob'].argmax(-1);adj,_=solve_generic(packet['prob'],packet['degree'],packet['e']);rep=load_trusted_artifact(open(rep_path,'rb'));z=encode_graphs(rep,[graph_from_typed(adj,labels)])[0]
    # Generic feature/label alignment to a clean same-condition training graph.
    # No motif roles, target ordering, or structural error is used.
    cost=((z[:,None,:]-x[None,:,:])**2).mean(-1)+.03*(labels[:,None]!=l[None,:]);i,j=linear_sum_assignment(cost);order=j[np.argsort(i)];return z,q,labels,adj,l[order],a[np.ix_(order,order)],1.

def prepare_onpolicy(args):
    torch.set_num_threads(2);out=args.output;out.mkdir(exist_ok=True,parents=True);d=dict(np.load(args.data/'training.npz'));allq=np.unique(d['q'],axis=0);rng=np.random.default_rng(args.seed);net,head=load_models(args.models,args.variant,head_variant=args.head_variant);assert not net.motif_slots
    tasks=[];t=time.perf_counter()
    for draw in range(args.onpolicy_draws):
        packets=predict_conditions(net,head,allq,draw_seed=args.seed+draw)
        for p,q in zip(packets,allq):
            ix=rng.choice(np.flatnonzero(np.all(d['q']==q,axis=1)));n=p['n'];tasks.append((p,q,d['x'][ix,:n],d['labels'][ix,:n],d['edge_types'][ix,:n,:n]))
    rows=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        for k,r in enumerate(Parallel(n_jobs=args.workers,return_as='generator',batch_size=1)(delayed(onpolicy_worker)(s,str(args.data/'representation.pkl')) for s in tasks),1):
            rows.append(r)
            if k%64==0:print('onpolicy',k,'/',len(tasks),'seconds',round(time.perf_counter()-t,1),flush=True)
    np.savez_compressed(out/'training_onpolicy.npz',**pack(rows,d['x'].shape[1]));print('READY onpolicy',len(rows),flush=True)

def data(path):
    d=np.load(path);return {k:torch.tensor(d[k],dtype=torch.long if k in ('labels','adj','target_labels','target_adj') else torch.bool if k=='mask' else torch.float32) for k in ('x','q','labels','adj','target_labels','target_adj','mask')}
def batch(d,ix,dev):
    w=int(d['mask'][ix].sum(1).max());return {k:(v[ix,:w,:w] if k in ('adj','target_adj') else v[ix,:w] if k!='q' else v[ix]).to(dev) for k,v in d.items()}
def train(args):
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed);dev=torch.device(args.device);out=args.output;tr=data(out/'training_corrupt.npz');val=data(out/'dev_corrupt.npz');rng=np.random.default_rng(args.seed)
    m=ConditionalGraphDenoiser(32,4,9,3,width=args.width,layers=args.layers).fit_normalizers(tr['x'],tr['mask'],tr['q']).to(dev)
    if args.resume:m.load_state_dict(torch.load(out/f'{args.resume}.pt',map_location=dev,weights_only=True)['state'])
    op=data(out/args.onpolicy_file) if args.onpolicy_mix else None
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=.001);best=float('inf');t=time.perf_counter()
    def loss(b,edit_weight=1.):return denoising_loss(m,**b,edit_weight=edit_weight)
    @torch.no_grad()
    def measure(d):
        m.eval();r=[]
        for i in range(0,len(d['q']),64):
            b=batch(d,np.arange(i,min(i+64,len(d['q']))),dev);l,comp=loss(b);r.append([float(l),*[float(comp[k]) for k in ('label','degree','existence','edge_type')]])
        return dict(zip(('loss','label','degree','existence','edge_type'),np.mean(r,0).tolist()))
    for step in range(args.steps):
        m.train();d=op if op is not None and rng.random()<args.onpolicy_mix else tr;b=batch(d,rng.integers(len(d['q']),size=args.batch),dev);opt.zero_grad(set_to_none=True);l,comp=loss(b,edit_weight=args.edit_weight if d is op else 1.);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if (step+1)%200==0 or step==args.steps-1:
            stat=measure(val);print(args.name,step+1,stat,'secs',round(time.perf_counter()-t,1),flush=True)
            # Corruption-only validation chooses checkpoint for baseline; on-policy
            # arm fixed number of steps, no heldout/fresh feedback.
            if op is not None or stat['loss']<best:
                best=stat['loss'];checkpoint=dict(config=m.config,state={k:v.detach().cpu() for k,v in m.state_dict().items()},step=step+1,dev=stat,teacher_file=args.onpolicy_file if op is not None else None,edit_weight=args.edit_weight);torch.save(checkpoint,out/f'{args.name}.pt')
                if args.onpolicy_file=='training_teacher.npz' and (step+1) in (400,800):torch.save(checkpoint,out/f'{args.name}_step{step+1}.pt')
    print('COMPLETE',args.name,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();r=Path('.artifacts/artificial_joint_set/factorial_reverse');p.add_argument('--mode',choices=['prepare','onpolicy','train'],required=True);p.add_argument('--data',type=Path,default=r);p.add_argument('--output',type=Path,default=r/'graph_denoising');p.add_argument('--models',type=Path,default=r/'models_whole');p.add_argument('--variant',default='joint_matched');p.add_argument('--head-variant',default='generic_head_matched_adapted');p.add_argument('--seed',type=int,default=914);p.add_argument('--workers',type=int,default=3);p.add_argument('--threads',type=int,default=3);p.add_argument('--device',default='cpu');p.add_argument('--copies',type=int,default=2);p.add_argument('--onpolicy-draws',type=int,default=3);p.add_argument('--steps',type=int,default=3000);p.add_argument('--batch',type=int,default=64);p.add_argument('--width',type=int,default=96);p.add_argument('--layers',type=int,default=3);p.add_argument('--lr',type=float,default=.001);p.add_argument('--name',default='corruption');p.add_argument('--resume');p.add_argument('--onpolicy-mix',type=float,default=0.);p.add_argument('--onpolicy-file',default='training_onpolicy.npz');p.add_argument('--edit-weight',type=float,default=1.);a=p.parse_args();{'prepare':prepare,'onpolicy':prepare_onpolicy,'train':train}[a.mode](a)
