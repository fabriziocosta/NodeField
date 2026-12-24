"""Benchmark exact Hungarian node matching vs batched device costs/sparse candidates.

No training default changes. Actual expanded training examples (up to 38
nodes) and controlled synthetic larger sets are profiled. The sparse method
still constructs all costs, then solves a restricted row+column top-k union;
its fallback ensures feasibility but NOT full-matrix optimality. Full exact
reference cost gaps and tied/non-tied correspondence differences are reported.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import assignment,fitted_inputs,crop_training_batch
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import ROOT,synchronize
from conditional_node_field_graph_generator.experiments.train_molecular_pair_screening import frozen_models


def prepare_real(args):
    path=args.output/'real_assignment_inputs.npz'
    if path.exists():
        with np.load(path) as f:
            if int(f['batch_size'])==args.real_batch and set(args.real_sizes)<=set(f['size_list']):return {k:f[k] for k in ('p','x','labels','slots','n','adj')}
    device=torch.device('cpu');ev,inv,sig,net,_,xs,ys,_,_=frozen_models(args.model_dir,device)
    with np.load(args.model_dir/'training.npz') as d:
        assert str(d['signature'])==sig;ns=d['n'];rng=np.random.default_rng(args.seed);ix=[]
        for n in args.real_sizes:
            pool=np.flatnonzero(ns==n);ix.extend(rng.choice(pool,args.real_batch,replace=len(pool)<args.real_batch))
        ix=np.asarray(ix);data={k:torch.as_tensor(v) for k,v in fitted_inputs({k:d[k][ix] for k in ('x','q','n','labels','adj')},ev,xs,ys,inv).items()}
    pred=[]
    with torch.no_grad():
        for st in range(0,len(ix),args.real_batch):
            ids=np.arange(st,min(st+args.real_batch,len(ix)));b={k:v[ids] for k,v in data.items()}
            z,_=net(b['q'],b['goal'],b['n'],b['e'],b['counts'],b['slots']);pred.append(z.numpy())
    out={k:v.numpy() for k,v in data.items() if k in ('x','labels','slots','n','adj')};out['p']=np.concatenate(pred)
    np.savez_compressed(path,**out,batch_size=args.real_batch,size_list=args.real_sizes,signature=sig,selected=ix)
    return out


def synthetic(n,B,scenario,pool,lab_pool,seed,real=None):
    rng=np.random.default_rng(seed+n);d=pool.shape[-1]
    if scenario=='composed_real_pairs':
        if real is None:raise ValueError('Real frozen node proposals are required.')
        xx=[];pp=[];ll=[];ss=[]
        for g in range(B):
            pn=[];xn=[];sl=[];la=[];remaining=n
            while remaining:
                i=rng.integers(len(real['n']));size=int(real['n'][i]);count=min(size,remaining)
                a=real['p'][i,:size];b=real['x'][i,:size];s=real['slots'][i,:size];l=real['labels'][i,:size]
                # Preserve an actual optimal correspondence in the truncated
                # final fragment; then randomly reorder the composed sets.
                if count<size:
                    cost=np.maximum((np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T)/a.shape[-1],0.)+.1*(s[:,None]!=l[None,:])
                    match=linear_sum_assignment(cost)[1];pidx=rng.choice(size,count,replace=False);tidx=match[pidx]
                else:pidx=tidx=np.arange(size)
                pn.append(a[pidx]);xn.append(b[tidx]);sl.append(s[pidx]);la.append(l[tidx]);remaining-=count
            pi,xi=rng.permutation(n),rng.permutation(n);pp.append(np.concatenate(pn)[pi]);xx.append(np.concatenate(xn)[xi]);ss.append(np.concatenate(sl)[pi]);ll.append(np.concatenate(la)[xi])
        p=np.stack(pp);x=np.stack(xx);labels=np.stack(ll);slots=np.stack(ss)
    elif scenario=='independent_gaussian':
        p=rng.normal(size=(B,n,d)).astype(np.float32);x=rng.normal(size=p.shape).astype(np.float32)
        labels=rng.choice(lab_pool,size=(B,n));slots=rng.choice(lab_pool,size=(B,n))
    else:
        xx=[];pp=[];ll=[];ss=[]
        for b in range(B):
            if scenario=='repeated_real_rows':
                prototype=rng.choice(len(pool),max(4,n//8),replace=False);ix=rng.choice(prototype,n,replace=True);noise=.25
            else:ix=rng.choice(len(pool),n,replace=True);noise=.65
            a=pool[ix].copy();l=lab_pool[ix];perm=rng.permutation(n)
            z=a[perm]+rng.normal(scale=noise,size=a.shape).astype(np.float32);s=l[perm].copy()
            # Small soft label mismatch as with an inferred inventory; most
            # nodes still have the intended atom class after permutation.
            if scenario=='noisy_real_permuted':
                bad=rng.random(n)<.05;s[bad]=rng.choice(lab_pool,bad.sum())
            xx.append(a);pp.append(z);ll.append(l);ss.append(s)
        x=np.stack(xx);p=np.stack(pp);labels=np.stack(ll);slots=np.stack(ss)
    # Adjacency is only gathered to include alignment application cost. It is
    # not used to choose assignment or imply chemically valid large examples.
    adj=np.zeros((B,n,n),np.int64);u=np.arange(n-1);adj[:,u,u+1]=adj[:,u+1,u]=1
    return dict(p=p,x=x,labels=labels.astype(np.int64),slots=slots.astype(np.int64),n=np.full(B,n,np.int64),adj=adj)


def numpy_cost(b,batched=True,type_cost=.1,dot_only=False):
    p=b['p'].detach().cpu().numpy();x=b['x'].detach().cpu().numpy();slots=b['slots'].cpu().numpy();labels=b['labels'].cpu().numpy();sizes=b['n'].cpu().numpy()
    if batched and len(p)>=4 and sizes[0]<=64 and np.all(sizes==sizes[0]):
        k=int(sizes[0]);a,c=p[:,:k],x[:,:k]
        d=(-2*a@c.transpose(0,2,1))/a.shape[-1] if dot_only else (np.sum(a*a,2)[:,:,None]+np.sum(c*c,2)[:,None,:]-2*a@c.transpose(0,2,1))/a.shape[-1]
        return list((d if dot_only else np.maximum(d,0.))+type_cost*(slots[:,:k,None]!=labels[:,None,:k]))
    out=[]
    for i,n in enumerate(sizes):
        a,c=p[i,:n],x[i,:n];d=(-2*a@c.T)/a.shape[-1] if dot_only else (np.sum(a*a,1)[:,None]+np.sum(c*c,1)[None,:]-2*a@c.T)/a.shape[-1]
        out.append((d if dot_only else np.maximum(d,0.))+type_cost*(slots[i,:n,None]!=labels[i,None,:n]))
    return out


def device_cost(b,type_cost=.1,dot_only=False):
    """Vectorize squared distances on tensor device; keep type penalty FP64 CPU.

    MPS distance arithmetic is FP32 (same nominal precision as NumPy) but
    accumulation order can differ. Exact CPU solver still used; benchmark
    compares actual reference costs/correspondence, not bitwise equality claim.
    """
    p,x=b['p'].detach(),b['x'].detach();dot=-2*torch.bmm(p,x.transpose(1,2))
    d=dot/p.shape[-1] if dot_only else (p.square().sum(-1)[:,:,None]+x.square().sum(-1)[:,None,:]+dot)/p.shape[-1]
    d=(d if dot_only else d.clamp_min(0.)).cpu().numpy();slots=b['slots'].cpu().numpy();labels=b['labels'].cpu().numpy();sizes=b['n'].cpu().numpy()
    return [d[i,:n,:n]+type_cost*(slots[i,:n,None]!=labels[i,None,:n]) for i,n in enumerate(sizes)]


def solve_dense(d):return linear_sum_assignment(d)[1],False,len(d)**2


def solve_sparse_union(d,k):
    """Approximate min cost over row+column nearest union, dense if infeasible."""
    n=len(d)
    if k>=n:return solve_dense(d)
    row_idx=np.argpartition(d,k-1,axis=1)[:,:k]
    col_idx=np.argpartition(d,k-1,axis=0)[:k,:]
    # Deduplicate union; CSR duplicate entries must not sum edge costs.
    flat=np.unique(np.r_[(np.arange(n)[:,None]*n+row_idx).ravel(),(col_idx*n+np.arange(n)[None,:]).ravel()]);r,c=flat//n,flat%n
    try:
        ri,ci=min_weight_full_bipartite_matching(csr_matrix((d[r,c]+1.,(r,c)),shape=d.shape));order=np.empty(n,dtype=int);order[ri]=ci
        return order,False,len(flat)
    except ValueError:return linear_sum_assignment(d)[1],True,len(flat)


def apply_orders(b,orders):
    full=np.tile(np.arange(b['p'].shape[1]),(len(orders),1))
    for i,o in enumerate(orders):full[i,:len(o)]=o
    order=torch.as_tensor(full,dtype=torch.long,device=b['x'].device)
    x=b['x'].gather(1,order[...,None].expand(-1,-1,b['x'].shape[-1]));labels=b['labels'].gather(1,order)
    adj=b['adj'].gather(1,order[...,None].expand(-1,-1,b['adj'].shape[-1])).gather(2,order[:,None,:].expand(-1,b['adj'].shape[1],-1))
    return x,labels,adj


def profile(b,device,reps,warm,ks,scenario,mode,dot_only_benchmark=False):
    ref=numpy_cost(b);ref_orders=[solve_dense(d)[0] for d in ref]
    # Exact equivalence of our benchmark reference to production matching.
    a=assignment(b['p'],b['x'],b['labels'],b['adj'],b['slots'],b['n']);g=apply_orders(b,ref_orders)
    for u,v in zip(a,g):torch.testing.assert_close(u,v,atol=0,rtol=0)
    ref_total=np.asarray([d[np.arange(len(d)),o].sum() for d,o in zip(ref,ref_orders)])
    methods=['current_numpy_dense','device_batched_dense']+(['numpy_dot_dense','device_dot_dense'] if dot_only_benchmark else [f'numpy_sparse_k{k}' for k in ks])
    times={m:[] for m in methods};last={};rng=np.random.default_rng(914)
    def one(method,record=True):
        synchronize(device);start=time.perf_counter();cost=device_cost(b,dot_only='dot' in method) if method.startswith('device') else numpy_cost(b,dot_only='dot' in method);synchronize(device);t1=time.perf_counter()
        k=int(method.split('k')[-1]) if 'sparse' in method else None
        solved=[solve_dense(d) if k is None else solve_sparse_union(d,k) for d in cost];t2=time.perf_counter()
        orders,fb,edges=zip(*solved);apply_orders(b,orders);synchronize(device);t3=time.perf_counter()
        if record:times[method].append((1000*(t1-start),1000*(t2-t1),1000*(t3-t2),1000*(t3-start)))
        last[method]=(cost,orders,fb,edges)
    for _ in range(warm):
        for method in methods:one(method,False)
    for _ in range(reps):
        for i in rng.permutation(len(methods)):one(methods[i])
    rows=[]
    for method in methods:
        cost,orders,fb,edges=last[method];t=np.asarray(times[method]);new=np.asarray([d[np.arange(len(d)),o].sum() for d,o in zip(ref,orders)]);gap=new-ref_total
        relative=gap/np.maximum(np.abs(ref_total),1e-12);same=np.asarray([np.array_equal(a,b) for a,b in zip(orders,ref_orders)])
        row_same=np.asarray([np.mean(a==b) for a,b in zip(orders,ref_orders)])
        rows.append(dict(mode=mode,scenario=scenario,device=str(device),method=method,n=int(b['n'][0].cpu()),batch=len(b['n']),padded_width=b['p'].shape[1],reps=reps,
            cost_ms=float(np.median(t[:,0])),solver_ms=float(np.median(t[:,1])),gather_ms=float(np.median(t[:,2])),total_ms=float(np.median(t[:,3])),
            min_total_ms=float(t[:,3].min()),max_total_ms=float(t[:,3].max()),mean_cost_gap=float(gap.mean()),max_cost_gap=float(gap.max()),
            mean_relative_cost_gap=float(relative.mean()),max_relative_cost_gap=float(relative.max()),mean_gap_per_node=float(np.mean(gap/b['n'].cpu().numpy())),
            same_assignment_fraction=float(same.mean()),mean_same_row_fraction=float(row_same.mean()),max_cost_matrix_error=float(max(np.max(np.abs(a-b)) for a,b in zip(cost,ref))) if 'dot' not in method else np.nan,
            sparse_fallbacks=int(sum(fb)),candidate_fraction=float(np.mean([e/len(d)**2 for e,d in zip(edges,ref)]))))
    # Direct timed entry point (including exactly production implementation)
    # validates that our split-stage baseline has similar total time.
    direct=[]
    for _ in range(reps):
        synchronize(device);start=time.perf_counter();assignment(b['p'],b['x'],b['labels'],b['adj'],b['slots'],b['n']);synchronize(device);direct.append(1000*(time.perf_counter()-start))
    rows[0]['production_assignment_ms']=float(np.median(direct))
    return rows


def run(args):
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(args.threads);device=torch.device(args.device);real=prepare_real(args)
    n=real['n'];m=np.arange(real['x'].shape[1])[None]<n[:,None];pool=real['x'][m].astype(np.float32);lab=real['labels'][m]
    rows=[];dest=args.output/f'matching_{args.mode}_{args.device}{args.label}.csv'
    def bench(d,scenario,mode):
        b={k:torch.as_tensor(v,device=device) for k,v in d.items()}
        r=profile(b,device,args.reps,args.warm,args.ks,scenario,mode,args.dot);rows.extend(r);pd.DataFrame(rows).to_csv(dest,index=False)
        print(mode,scenario,int(d['n'][0]),[(a['method'],round(a['total_ms'],3),round(100*a['mean_relative_cost_gap'],5),a['sparse_fallbacks']) for a in r],flush=True)
        del b
        if device.type=='mps':torch.mps.empty_cache()
    if args.mode=='real':
        for size in args.real_sizes:
            ix=np.flatnonzero(n==size);d={k:v[ix,:size,:size] if k=='adj' else v[ix,:size] if k!='n' else v[ix] for k,v in real.items()}
            bench(d,'frozen_generated_vs_true','real')
    else:
        for scenario in args.scenarios:
            for size in args.sizes:bench(synthetic(size,args.batch,scenario,pool,lab,args.seed,real),scenario,'synthetic')
    print('COMPLETE',dest,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['real','synthetic'],default='synthetic');p.add_argument('--model-dir',type=Path,default=ROOT/'expanded_model');p.add_argument('--output',type=Path,default=ROOT/'matching_scaling');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=1);p.add_argument('--sizes',type=int,nargs='+',default=[64,128,256,512]);p.add_argument('--real-sizes',type=int,nargs='+',default=[10,16,22,28,34,38]);p.add_argument('--batch',type=int,default=8);p.add_argument('--real-batch',type=int,default=64);p.add_argument('--reps',type=int,default=5);p.add_argument('--warm',type=int,default=2);p.add_argument('--ks',type=int,nargs='+',default=[8,16,32]);p.add_argument('--scenarios',nargs='+',choices=['independent_gaussian','noisy_real_permuted','repeated_real_rows','composed_real_pairs'],default=['independent_gaussian','noisy_real_permuted','repeated_real_rows','composed_real_pairs']);p.add_argument('--label',default='');p.add_argument('--dot',action='store_true',help='Benchmark row/column norm cancellation instead of sparse variants.');p.add_argument('--seed',type=int,default=914);run(p.parse_args())
