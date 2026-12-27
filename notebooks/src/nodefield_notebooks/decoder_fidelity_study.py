"""Research ablations: freeze node fields and measure decoder mismatch.

The benchmark asks whether the decoder can recover fidelity from an unchanged
sampled field. All held-out scores are computed on actual decoded graphs.
No repair, graph filtering, rejection, best-of-N selection or reference-graph
inputs are used. Readout weights alone change between adaptation arms.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from nodefield import NodeField
from nodefield.reconstruction.typed_graph_head import TypedGraphHead, typed_loss
from nodefield.training.head_adaptation import sampled_head_batches, mixed_head_batches
from .abstract_anchor_refinement import _study_data
from .reconstruction_supervision import replay_batches
from .error_sources import heldout_references
from .flow_study import evaluate_draws
from .reporting import read_manifest


def weights(model):
    return {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}


def fingerprint(model):
    digest=hashlib.sha256()
    for k,v in model.state_dict().items():
        digest.update(k.encode())
        digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fresh_head(model,seed):
    """Architecture-identical, matched new initialization for both fields."""
    old=model.head
    torch.manual_seed(seed)
    return TypedGraphHead(
        old.node_dim,old.condition_dim,hidden_dim=old.node.out_features,
        layers=len(old.transformer.layers),
        heads=old.transformer.layers[0].self_attn.num_heads,
        max_degree=old.max_degree,n_labels=old.n_labels,n_edge_types=old.n_edge_types,
        pair_distance_weight=old.pair_distance_weight,max_pair_distance=old.max_pair_distance,
    ).to(model.device)


def evaluate(model,references,output,name,split,*,seed,draws=3):
    """Count every draw; if decoding fails, assign the zero-vector L2 penalty."""
    started=perf_counter()
    table,div,timing=evaluate_draws(model,references,draws=draws,seed=seed)
    table['relative_l2_all']=table['relative_l2'].fillna(1.)
    table['violations_all']=table['violations'].fillna(np.inf)
    table.to_csv(output/f'{split}_{name}.csv',index=False)
    div.to_csv(output/f'{split}_{name}_diversity.csv',index=False)
    group=table.groupby('query')
    row=dict(name=name,split=split,queries=len(references),draws=draws,
             seconds=perf_counter()-started,
             **{k:float(group[k].mean().mean()) for k in
                ('relative_l2_all','valid','feasible','violations_all','decoded',
                 'head_edge_ap','head_label_accuracy','embedding_rmse','relative_context_error')},
             unique_typed=float(div.unique_typed.mean()),**timing)
    print(row,flush=True)
    return row


def checkpoint_choice(rows, baseline, *, validity_margin=.05, support_margin=.05):
    """Select actual dev fidelity without silently trading away structural quality."""
    eligible=[r for r in rows if r['valid']>=baseline['valid']-validity_margin
              and r['feasible']>=baseline['feasible']-support_margin]
    if not eligible:
        return None
    return min(eligible,key=lambda r:(r['relative_l2_all'],r['violations_all'],r['step']))


def _training_snapshots(model,real,output,*,draws,seed,refresh=False):
    target=output/'synthetic.pt'
    if target.exists() and not refresh:
        cached=torch.load(target,map_location='cpu',weights_only=False)
        if (cached['seed']==seed and cached['draws']==draws
                and cached['field_sha']==fingerprint(model.backbone)):
            return cached['batches']
    synthetic=[sampled_head_batches(model,real,seed=seed+i*7919,verbose=1)
               for i in range(draws)]
    torch.save(dict(seed=seed,draws=draws,field_sha=fingerprint(model.backbone),
                    batches=synthetic),target)
    return synthetic


def fit_decoder_curve(model,real,synthetic,validation,output,*,name,seed,steps,
                      lr=2e-4,fraction=.5,checkpoints=(200,400,600),
                      init='warm',validation_seed=3971,rank_weight=0.,jitter_rms=0.,consistency_weight=0.,consistency_mode='logit'):
    """Matched fixed head-only updates with actual dev graph checkpoints.

    Cache inference-style sampled training embeddings once. Identical
    reference node alignment, batch schedule and optimizer budget apply to
    both frozen fields. No validation sample enters a training objective.
    """
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    settings=model.settings.training
    field_sha=fingerprint(model.backbone)
    if init=='fresh':
        model.head=fresh_head(model,seed-1)
    model.backbone.eval()
    model.head.requires_grad_(True)
    model.head.train()
    optimizer=torch.optim.AdamW(model.head.parameters(),lr=lr)
    torch.manual_seed(seed)
    batches=[b for i,part in enumerate(synthetic) for b in
             mixed_head_batches(real,part,fraction,offset=i)] if fraction else real
    generated_rows=[(b.nodes!=real[i%len(real)].nodes).any(-1).any(-1) for i,b in enumerate(batches)]
    checkpoints=sorted(set([c for c in checkpoints if c<=steps]+[steps]))
    rng=np.random.default_rng(seed)
    order=iter(rng.permutation(len(batches)))
    rows=[];history=[];consistency_scale=None
    start=perf_counter();train_seconds=0.
    for step in tqdm(range(1,steps+1),desc=name,unit='step',mininterval=1):
        try:i=next(order)
        except StopIteration:
            order=iter(rng.permutation(len(batches)));i=next(order)
        begin=perf_counter()
        batch=batches[i].to(model.device)
        clean=batch.nodes
        noisy=clean
        if jitter_rms:
            active=batch.mask&generated_rows[i].to(model.device)[:,None]
            # Independent RNG makes supervision/dropout streams identical.
            noise=torch.as_tensor(np.random.default_rng(seed+3000000+step).standard_normal(clean.shape),
                                  dtype=clean.dtype,device=clean.device)
            denom=active.sum(1).clamp_min(1)*clean.shape[-1]
            rms=((noise.square()*active[...,None]).sum((1,2))/denom).sqrt().clamp_min(1e-8)
            noisy=clean+jitter_rms*noise*active[...,None]/rms[:,None,None]
        x=noisy if model.head_transform is None else model.head_transform(noisy)
        optimizer.zero_grad(set_to_none=True)
        loss=typed_loss(model.head,x,batch.q,batch.mask,batch.labels,batch.adjacency)
        typed=loss
        stability=loss.new_zeros(())
        if rank_weight:
            loss=loss+rank_weight*decoder_rank_loss(model.head,x,batch.q,batch.mask,batch.adjacency)
        if consistency_weight and jitter_rms:
            original=clean if model.head_transform is None else model.head_transform(clean)
            stability=local_head_consistency(model.head,original,x,batch.q,batch.mask,
                    generated_rows[i].to(model.device),mode='probability' if consistency_mode=='balanced_probability' else consistency_mode)
            if consistency_mode=='balanced_probability':
                from .conditioning_feedback_study import gradient_ratio
                if consistency_scale is None or step%20==0:
                    params=tuple(p for p in model.head.parameters() if p.requires_grad)
                    value,*_=gradient_ratio(loss,stability,params,consistency_weight,maximum=100.)
                    consistency_scale=value if consistency_scale is None else .75*consistency_scale+.25*value
            else:consistency_scale=consistency_weight
            loss=loss+consistency_scale*stability
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite typed/robustness loss in {name} at {step=}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head.parameters(),settings.gradient_clip)
        optimizer.step()
        if model.device.type=='mps':torch.mps.synchronize()
        train_seconds+=perf_counter()-begin
        history.append(dict(step=step,loss=float(loss.detach().cpu()),
                         typed=float(typed.detach().cpu()),stability=float(stability.detach().cpu()),
                         consistency_scale=consistency_scale or 0.))
        if step in checkpoints:
            # Evaluation seeds inference. Preserve training RNG for fair curves.
            cpu_rng=torch.get_rng_state()
            mps_rng=torch.mps.get_rng_state() if model.device.type=='mps' else None
            try:
                model.head.eval()
                row=evaluate(model,validation,output,f'{name}_step{step}','validation',seed=validation_seed)
            finally:
                torch.set_rng_state(cpu_rng)
                if mps_rng is not None:torch.mps.set_rng_state(mps_rng)
                model.head.train()
            row.update(step=step,train_seconds=train_seconds,init=init,lr=lr,fraction=fraction,sample_draws=len(synthetic),rank_weight=rank_weight,jitter_rms=jitter_rms,consistency_weight=consistency_weight,consistency_mode=consistency_mode)
            rows.append(row)
            torch.save(weights(model.head),output/f'{name}_step{step}.pt')
            pd.DataFrame(rows).to_csv(output/f'{name}_curve.csv',index=False)
            pd.DataFrame(history).to_csv(output/f'{name}_training.csv',index=False)
    model.head.eval()
    assert fingerprint(model.backbone)==field_sha, "Frozen sampled field changed"
    print(name,'train seconds',train_seconds,'total seconds',perf_counter()-start,flush=True)
    return rows


def _load_head(model,path):
    model.head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model.head.eval()


def frozen_field_decoder_matrix(early_arm,late_model,output,*,train_limit=2048,batch_size=128,
                                steps=600,draw_count=2,seed=3951,validation_seed=3971,
                                test_seed=3972,test_offset=64,test_count=36,device='mps',
                                learning_rate=2e-4,initializations=('warm','fresh')):
    """Cross-score early and late fields against the same initial/adapted heads.

    The saved late trajectory must differ only in its node field (original
    typed head must be bitwise identical). Matched self-adaptation and
    cross-adaptation isolate head mismatch from deterioration of node geometry.
    Test the prespecified terminal heads on all fields; validation selects an
    optional candidate for future use and never observes the test panel.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    early_arm=Path(early_arm);late_model=Path(late_model)
    protocol,manifest,train,val,_=_study_data(early_arm,train_limit=train_limit)
    test=heldout_references(manifest,limit=test_offset+test_count,
                            seed=protocol.get('reference_seed',291))[test_offset:]
    assert len(test)==test_count
    paths=dict(early=early_arm/'model.pkl',late=late_model)
    early=NodeField.load(paths['early'],device='cpu')
    late=NodeField.load(paths['late'],device='cpu')
    assert fingerprint(early.head)==fingerprint(late.head),"Original heads differ"
    assert fingerprint(early.backbone)!=fingerprint(late.backbone),"No field difference"
    original=weights(early.head)
    original_sha=fingerprint(early.head)
    early.domain_adapter.workers=3
    meta=dict(early_arm=str(early_arm.resolve()),late_model=str(late_model.resolve()),
              original_head_sha=original_sha,field_shas={k:fingerprint(m.backbone) for k,m in
                     [('early',early),('late',late)]},train_count=len(train),validation_count=len(val),
              test_count=len(test),test_offset=test_offset,reference_seed=protocol.get('reference_seed',291),
              train_seed=seed,validation_seed=validation_seed,test_seed=test_seed,steps=steps,
              sample_draws=draw_count,batch_size=batch_size,fraction=.5,initializations=list(initializations),
              primary_metric='relative_l2_all: zero-vector error=1 for missing decoded graphs',
              selection='minimum dev relative L2 subject to validity and support within 5pp of baseline',
              test_policy='prespecified original and terminal self/cross heads; no test selection')
    (output/'protocol.json').write_text(json.dumps(meta,indent=2))
    cache=output/'replay.pt'
    if cache.exists():
        real=torch.load(cache,map_location='cpu',weights_only=False)
    else:
        real=replay_batches(early,manifest,train,batch_size=batch_size)
        torch.save(real,cache)
    del early,late
    results=[];selected={};final_heads={}
    torch.save(original,output/'original_head.pt')
    for field,path in paths.items():
        pathout=output/field;pathout.mkdir(exist_ok=True)
        model=NodeField.load(path,device=device)
        model.domain_adapter.workers=2
        baseline=evaluate(model,val,pathout,'original','validation',seed=validation_seed)
        results.append(dict(field=field,head='original',**baseline))
        synthetic=_training_snapshots(model,real,pathout,draws=draw_count,seed=seed)
        for init in initializations:
            model.head.load_state_dict(original)
            name=f'{field}_{init}'
            existing=pathout/f'{name}_curve.csv'
            if existing.exists() and (pathout/f'{name}_step{steps}.pt').exists():
                curve=pd.read_csv(existing).to_dict('records')
            else:
                curve=fit_decoder_curve(model,real,synthetic,val,pathout,name=name,seed=seed,
                    steps=steps,lr=learning_rate,init=init,validation_seed=validation_seed,
                    checkpoints=tuple(sorted(set((max(1,steps//3),max(1,2*steps//3),steps)))))
            for r in curve:results.append(dict(field=field,head=name,**r))
            chosen=checkpoint_choice(curve,baseline)
            final_heads[name]=pathout/f'{name}_step{steps}.pt'
            if chosen is not None and chosen['relative_l2_all']<baseline['relative_l2_all']:
                selected[name]=pathout/f"{name}_step{chosen['step']}.pt"
                _load_head(model,selected[name])
                model.save(pathout/f'{init}_selected_model.pkl')
        pd.DataFrame(results).to_csv(output/'validation.csv',index=False)
        del synthetic,model
        if device=='mps':torch.mps.empty_cache()
    (output/'selected.json').write_text(json.dumps({k:str(v) for k,v in selected.items()},indent=2))
    test_rows=[]
    for field,path in paths.items():
        model=NodeField.load(path,device=device)
        model.domain_adapter.workers=2
        for source,headpath in {'original':output/'original_head.pt',**final_heads}.items():
            _load_head(model,headpath)
            row=evaluate(model,test,output,f'{field}_vs_{source}','test',seed=test_seed)
            test_rows.append(dict(field=field,head=source,**row))
            if source.startswith(field):
                model.save(output/field/f'{source}_terminal_model.pkl')
            pd.DataFrame(test_rows).to_csv(output/'test_matrix.csv',index=False)
        del model
        if device=='mps':torch.mps.empty_cache()
    return pd.DataFrame(results),pd.DataFrame(test_rows)


def refine_target_permutation(predicted,truth,labels,adjacency,node_probability,
                              edge_probability,*,weight=.25,passes=4):
    """Improve graph-target alignment without changing graph identity.

    The current permutation already comes from embedding Hungarian matching.
    Minimize geometric unary cost plus a fixed teacher's typed node and edge
    negative log-likelihood, greedily swapping two ground-truth vertices.
    Edges and labels move with the permutation. Nonedges and edges each have
    unit total weight, so sparse graphs do not train only nonexistence.
    No graph oracle or domain-specific structural rule participates.
    """
    n,d=predicted.shape
    if n<2 or weight==0:return np.arange(n)
    order=np.arange(n)
    geom=((predicted[:,None,:]-truth[None,:,:])**2).mean(-1)/n
    unary=geom-weight*np.log(np.maximum(node_probability[:,labels],1e-7))/n
    pair=-np.log(np.maximum(edge_probability,1e-7))*weight
    connected=np.count_nonzero(np.triu(adjacency>0,1))
    absent=n*(n-1)//2-connected
    pair[...,0]/=max(absent,1)
    pair[...,1:]/=max(connected,1)
    u,v=np.triu_indices(n,1);k=np.arange(n)[None,:]
    active=(k!=u[:,None])&(k!=v[:,None])
    for _ in range(passes):
        a=adjacency[order[:,None],order[None,:]]
        cu,cv=pair[u[:,None],k,a[u]],pair[v[:,None],k,a[v]]
        ru,rv=pair[u[:,None],k,a[v]],pair[v[:,None],k,a[u]]
        delta=((ru+rv-cu-cv)*active).sum(1)
        delta+=unary[u,order[v]]+unary[v,order[u]]-unary[u,order[u]]-unary[v,order[v]]
        best=delta.argmin()
        if delta[best]>=-1e-7:break
        i,j=u[best],v[best]
        order[i],order[j]=order[j],order[i]
    return order


@torch.no_grad()
def structure_aligned_snapshots(model,real,synthetic,*,weight=.25,passes=4):
    """Reuse the same sampled latent tensors; change only training permutations."""
    from nodefield.training.node_matching import align_node_sets
    output=[];changed=vertices=graphs=0
    model.head.eval()
    for snapshots in synthetic:
        part=[]
        for original,sample in tqdm(zip(real,snapshots,strict=True),total=len(real),
                                    desc=f'Structural target alignment {weight:g}'):
            target,labels,adj=align_node_sets(sample.nodes,original.nodes,original.labels,
                original.adjacency,original.slots,original.node_counts,
                model.settings.training.type_weight,target_groups=original.target_groups)
            assert torch.equal(labels,sample.labels) and torch.equal(adj,sample.adjacency)
            b=sample.to(model.device)
            x=b.nodes if model.head_transform is None else model.head_transform(b.nodes)
            node,degree,edge=(x.detach().cpu().numpy() for x in model.head.predict(x,b.q,b.mask))
            orders=torch.arange(sample.nodes.shape[1])[None,:].expand(len(node),-1).clone()
            for i,n_ in enumerate(sample.node_counts.numpy()):
                n=int(n_)
                ix=refine_target_permutation(sample.nodes[i,:n].numpy(),target[i,:n].numpy(),
                    labels[i,:n].numpy(),adj[i,:n,:n].numpy(),node[i,:n],edge[i,:n,:n],
                    weight=weight,passes=passes)
                orders[i,:n]=torch.as_tensor(ix)
                changed+=np.count_nonzero(ix!=np.arange(n));vertices+=n;graphs+=1
            l=sample.labels.gather(1,orders)
            a=sample.adjacency.gather(1,orders[:,:,None].expand_as(sample.adjacency))
            a=a.gather(2,orders[:,None,:].expand_as(a))
            part.append(replace(sample,labels=l,adjacency=a))
        output.append(part)
    print('Structural target matching',dict(weight=weight,passes=passes,
          changed_fraction=changed/max(vertices,1),graphs=graphs),flush=True)
    return output


class ResidualEmbeddingAdapter(torch.nn.Module):
    """Small shared per-node denoising map; starts exactly at identity."""
    def __init__(self,node_dim,width=128):
        super().__init__()
        self.network=torch.nn.Sequential(torch.nn.LayerNorm(node_dim),
            torch.nn.Linear(node_dim,width),torch.nn.GELU(),torch.nn.Linear(width,node_dim))
        torch.nn.init.zeros_(self.network[-1].weight)
        torch.nn.init.zeros_(self.network[-1].bias)

    def forward(self,x):
        return x+self.network(x)


def fit_embedding_adapter_curve(model,real,synthetic,validation,output,*,name='adapter',
                                seed=3951,steps=600,lr=2e-4,fraction=.5,graph_weight=.25,
                                validation_seed=3971):
    """Freeze field and decoder; learn a small node-coordinate correction.

    The adapter is pointwise and shared across rows, hence permutation
    equivariant. Supervise on matched real embeddings and typed graph loss.
    The frozen decoder supplies a stable structural observer.
    """
    from nodefield.training.node_matching import align_node_sets
    from nodefield.generation.joint_set import graph_balanced_mse
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    assert model.head_transform is None,'This ablation assumes native decoder coordinates'
    old_field=fingerprint(model.backbone);old_head=fingerprint(model.head)
    torch.manual_seed(seed)
    model.head_transform=ResidualEmbeddingAdapter(model.head.node_dim).to(model.device)
    model.head.eval().requires_grad_(False)
    cache=[]
    for i,part in enumerate(synthetic):
        for original,sample,batch in zip(real,part,mixed_head_batches(real,part,fraction,offset=i),strict=True):
            aligned,_,_=align_node_sets(sample.nodes,original.nodes,original.labels,
                original.adjacency,original.slots,original.node_counts,
                model.settings.training.type_weight,target_groups=original.target_groups)
            # mixed_head_batches follows this same deterministic selection.
            j=len(cache)%len(real)
            positions=torch.arange(len(original.q))
            if fraction==.5:select=(positions+j+i)%2==1
            else:
                select=(torch.floor((positions+1)*fraction)>torch.floor(positions*fraction))
                if (j+i)%2:select=select.flip(0)
            target=torch.where(select[:,None,None],aligned,original.nodes)
            cache.append((batch,target))
    optimizer=torch.optim.AdamW(model.head_transform.parameters(),lr=lr)
    checkpoints=sorted(set((steps//3,2*steps//3,steps)))
    rng=np.random.default_rng(seed)
    order=iter(rng.permutation(len(cache)))
    rows=[];history=[];seconds=0.
    for step in tqdm(range(1,steps+1),desc=name,mininterval=1):
        try:i=next(order)
        except StopIteration:order=iter(rng.permutation(len(cache)));i=next(order)
        start=perf_counter()
        batch,target=cache[i];batch=batch.to(model.device);target=target.to(model.device)
        optimizer.zero_grad(set_to_none=True)
        z=model.head_transform(batch.nodes)
        embedding=graph_balanced_mse(z,target,batch.mask)
        graph=typed_loss(model.head,z,batch.q,batch.mask,batch.labels,batch.adjacency)
        loss=embedding+graph_weight*graph
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.head_transform.parameters(),model.settings.training.gradient_clip)
        optimizer.step()
        if model.device.type=='mps':torch.mps.synchronize()
        seconds+=perf_counter()-start
        history.append(dict(step=step,loss=float(loss.detach().cpu()),
                            embedding=float(embedding.detach().cpu()),graph=float(graph.detach().cpu())))
        if step in checkpoints:
            model.head_transform.eval()
            cpu_rng=torch.get_rng_state()
            mps_rng=torch.mps.get_rng_state() if model.device.type=='mps' else None
            try:
                row=evaluate(model,validation,output,f'{name}_step{step}','validation',seed=validation_seed)
            finally:
                torch.set_rng_state(cpu_rng)
                if mps_rng is not None:torch.mps.set_rng_state(mps_rng)
                model.head_transform.train()
            row.update(step=step,train_seconds=seconds,lr=lr,fraction=fraction,graph_weight=graph_weight)
            rows.append(row)
            torch.save(weights(model.head_transform),output/f'{name}_step{step}.pt')
            pd.DataFrame(rows).to_csv(output/f'{name}_curve.csv',index=False)
            pd.DataFrame(history).to_csv(output/f'{name}_training.csv',index=False)
    model.head_transform.eval()
    assert fingerprint(model.backbone)==old_field and fingerprint(model.head)==old_head
    print(name,'seconds',seconds,flush=True)
    return rows


def full_strong_decoder_study(arm,output,*,replay_path=None,train_limit=2048,
                              batch_size=128,steps=600,draw_count=2,seed=3951,
                              validation_seed=3971,test_seed=3972,device='mps',
                              recipes=None,run_adapter=True):
    """Select a decoder adaptation recipe against actual validation fidelity.

    The encoder, flow, condition observer, inventory and feasibility estimator
    all stay fixed. Compare generated-data mix, structure-aware supervision,
    and a small input-coordinate adapter against ordinary imitation control.
    Only the prespecified base/control/adaptation choice sees test graphs.
    """
    arm=Path(arm);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if replay_path and Path(replay_path).exists():
        shared=torch.load(replay_path,map_location='cpu',weights_only=False)
        protocol,manifest,real,val,test=tuple(shared[k] for k in
               ('protocol','manifest','batches','val','test'))
        train_count=sum(len(b.q) for b in real)
    else:
        protocol,manifest,train,val,test=_study_data(arm,train_limit=train_limit)
        initial=NodeField.load(arm/'model.pkl',device='cpu')
        initial.domain_adapter.workers=3
        real=replay_batches(initial,manifest,train,batch_size=batch_size)
        train_count=len(train)
        del initial
    if recipes is None:
        recipes=(('real_only',0.,0.),('warm25',.25,0.),('warm50',.5,0.),
                 ('warm75',.75,0.),('warm100',1.,0.),('align025',.5,.25),('align100',.5,1.))
    config=dict(source=str(arm.resolve()),train_count=train_count,validation_count=len(val),
                test_count=len(test),seed=seed,validation_seed=validation_seed,test_seed=test_seed,
                steps=steps,draw_count=draw_count,recipes=recipes,
                selection='minimum validation NSPPK L2 with support and validity no more than 5pp below baseline',
                test_policy='baseline, equal-budget real-only and ordinary warm50 controls, selected recipe only')
    (output/'protocol.json').write_text(json.dumps(config,indent=2))
    model=NodeField.load(arm/'model.pkl',device=device)
    model.domain_adapter.workers=2
    original=weights(model.head)
    baseline=evaluate(model,val,output,'original','validation',seed=validation_seed)
    baseline.update(step=0,recipe='original')
    allrows=[baseline]
    synthetic=_training_snapshots(model,real,output,draws=draw_count,seed=seed)
    candidates=dict(original=(baseline,None,'head'))
    for name,fraction,structural_weight in recipes:
        model.head.load_state_dict(original)
        model.head.requires_grad_(True)
        model.head_transform=None
        curvefile=output/f'{name}_curve.csv'
        if curvefile.exists() and (output/f'{name}_step{steps}.pt').exists():
            rows=pd.read_csv(curvefile).to_dict('records')
        else:
            data=structure_aligned_snapshots(model,real,synthetic,weight=structural_weight) if structural_weight else synthetic
            rows=fit_decoder_curve(model,real,data,val,output,name=name,seed=seed,steps=steps,
                fraction=fraction,validation_seed=validation_seed,
                checkpoints=(steps//3,2*steps//3,steps))
            if structural_weight:del data
        for row in rows:row['recipe']=name
        allrows.extend(rows)
        selected=checkpoint_choice(rows,baseline)
        if selected is not None:
            candidates[name]=(selected,output/f"{name}_step{selected['step']}.pt",'head')
        pd.DataFrame(allrows).to_csv(output/'validation.csv',index=False)
    if run_adapter:
        name='adapter'
        model.head.load_state_dict(original)
        model.head_transform=None
        curvefile=output/f'{name}_curve.csv'
        if curvefile.exists() and (output/f'{name}_step{steps}.pt').exists():
            rows=pd.read_csv(curvefile).to_dict('records')
        else:
            rows=fit_embedding_adapter_curve(model,real,synthetic,val,output,name=name,
                   seed=seed,steps=steps,validation_seed=validation_seed)
        for row in rows:row['recipe']=name
        allrows.extend(rows)
        selected=checkpoint_choice(rows,baseline)
        if selected is not None:
            candidates[name]=(selected,output/f"{name}_step{selected['step']}.pt",'adapter')
        pd.DataFrame(allrows).to_csv(output/'validation.csv',index=False)
    best=min(candidates,key=lambda k:(candidates[k][0]['relative_l2_all'],
                                      candidates[k][0]['violations_all']))
    (output/'selected.json').write_text(json.dumps(dict(best=best,step=candidates[best][0]['step'],
              eligible={k:dict(step=t[0]['step'],val_l2=t[0]['relative_l2_all']) for k,t in candidates.items()}),
              indent=2))
    # Test controls at equal terminal steps, not selected on test.
    controls={n:({'step':steps},output/f'{n}_step{steps}.pt','head') for n in ('real_only','warm50')
              if (output/f'{n}_step{steps}.pt').exists()}
    tests={'original':candidates['original'],**controls,
           **({f'selected_{best}':candidates[best]} if best!='original' else {})}
    testrows=[]
    for name,(selection,path,kind) in tests.items():
        model.head.load_state_dict(original)
        model.head_transform=None
        if path is not None:
            if kind=='adapter':
                model.head_transform=ResidualEmbeddingAdapter(model.head.node_dim).to(device)
                model.head_transform.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                model.head_transform.eval()
            else:_load_head(model,path)
        row=evaluate(model,test,output,name,'test',seed=test_seed)
        row.update(recipe=name,step=selection['step'])
        testrows.append(row)
        if name.startswith('selected_'):
            model.save(output/'selected_model.pkl')
        pd.DataFrame(testrows).to_csv(output/'test.csv',index=False)
    return pd.DataFrame(allrows),pd.DataFrame(testrows)


def refresh_field_controls(fields,replay_path,output,*,steps=200,draw_count=2,seed=3951,
                           validation_seed=3971,test_seed=3972,fraction=.5,device='mps'):
    """Matched head refresh across fields from independent feedback experiment.

    Keep the decoder initialization exactly identical across fields. Fixed
    terminal head updates are the prespecified comparison; development curves
    also report whether a field can recover the original support/validity.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    shared=torch.load(replay_path,map_location='cpu',weights_only=False)
    real,val,test=shared['batches'],shared['val'],shared['test']
    first=NodeField.load(next(iter(fields.values())),device='cpu')
    original=weights(first.head);sha=fingerprint(first.head);del first
    results=[];baselines=[];testrows=[]
    (output/'protocol.json').write_text(json.dumps(dict(fields={k:str(v) for k,v in fields.items()},
      replay_path=str(replay_path),steps=steps,draw_count=draw_count,fraction=fraction,
      seed=seed,validation_seed=validation_seed,test_seed=test_seed,train_count=sum(len(b.q) for b in real),
      validation_count=len(val),test_count=len(test),test_rule='prespecified original and terminal refresh for every field',
      original_head_sha=sha),indent=2))
    for name,path in fields.items():
        model=NodeField.load(path,device=device)
        assert fingerprint(model.head)==sha, (name,'head differs from common starting point')
        model.domain_adapter.workers=2
        folder=output/name;folder.mkdir(exist_ok=True)
        row=evaluate(model,val,folder,'original','validation',seed=validation_seed)
        baselines.append(dict(field=name,step=0,**row))
        synthetic=_training_snapshots(model,real,folder,draws=draw_count,seed=seed)
        curve=fit_decoder_curve(model,real,synthetic,val,folder,name='refresh',seed=seed,
                  steps=steps,fraction=fraction,validation_seed=validation_seed,checkpoints=(steps//2,steps))
        results.extend(dict(field=name,**r) for r in curve)
        model.save(folder/'model.pkl')
        del synthetic,model
        pd.DataFrame(baselines+results).to_csv(output/'validation.csv',index=False)
        if device=='mps':torch.mps.empty_cache()
    for name,path in fields.items():
        model=NodeField.load(path,device=device)
        model.domain_adapter.workers=2
        row=evaluate(model,test,output,f'{name}_original','test',seed=test_seed)
        testrows.append(dict(field=name,step=0,**row))
        _load_head(model,output/name/f'refresh_step{steps}.pt')
        row=evaluate(model,test,output,f'{name}_refresh','test',seed=test_seed)
        testrows.append(dict(field=name,step=steps,**row))
        pd.DataFrame(testrows).to_csv(output/'test.csv',index=False)
        del model
        if device=='mps':torch.mps.empty_cache()
    return pd.DataFrame(baselines+results),pd.DataFrame(testrows)


def synchronized_adaptation_study(arm,replay_path,output,*,field_steps=400,head_steps=400,
        chunks=4,feedback_ratio=.3,field_lr=2e-5,head_lr=2e-4,
        fraction=.5,seed=3951,validation_seed=3971,test_seed=3972,device='mps',
        snapshot_batches_per_chunk=None,inspect_every_chunks=1,
        recipes=(('head_only','none','head_only'),('phased_ordinary','none','phased'),
                 ('alternating_ordinary','none','alternating'),
                 ('phased_context','relative','phased'),
                 ('alternating_context','relative','alternating'))):
    """Matched factorial: frozen-head field learner versus synchronized decoder.

    All joint arms perform the same count of field and head optimizer updates,
    with independent identically seeded batch orders. Each head chunk reuses a
    freshly drawn snapshot from its current field and keeps a fixed proportion
    of real rows. Phased and alternating arms receive the same count of head
    refreshes/samples; only the placement of these updates changes.
    """
    from nodefield.training.loss import joint_training_loss
    from .conditioning_feedback_study import gradient_ratio,relative_squared
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    assert field_steps%chunks==0 and head_steps%chunks==0
    shared=torch.load(replay_path,map_location='cpu',weights_only=False)
    real,val,test=shared['batches'],shared['val'],shared['test']
    meta=dict(arm=str(arm),replay_path=str(replay_path),field_steps=field_steps,head_steps=head_steps,
              chunks=chunks,feedback_ratio=feedback_ratio,field_lr=field_lr,head_lr=head_lr,
              fraction=fraction,seed=seed,validation_seed=validation_seed,test_seed=test_seed,
              training_count=sum(len(b.q) for b in real),validation_count=len(val),test_count=len(test),
              recipes=recipes,snapshot_batches_per_chunk=snapshot_batches_per_chunk,inspect_every_chunks=inspect_every_chunks,
              selection='eligible minimum validation L2; 5pp validity/support margin',
              terminal_comparison='all scheduled arms at equal terminal steps; selected best eligible optional')
    (output/'protocol.json').write_text(json.dumps(meta,indent=2))
    baseline_model=NodeField.load(Path(arm)/'model.pkl',device=device)
    baseline_model.domain_adapter.workers=2
    baseline=evaluate(baseline_model,val,output,'original','validation',seed=validation_seed)
    baseline.update(field_step=0,head_step=0,arm='original')
    del baseline_model
    allrows=[baseline];best_selection=dict(original=(baseline,Path(arm)/'model.pkl'))
    terminals={}
    for name,objective,schedule in recipes:
        folder=output/name;folder.mkdir(exist_ok=True)
        model=NodeField.load(Path(arm)/'model.pkl',device=device)
        model.domain_adapter.workers=2
        settings=replace(model.settings.training,head_steps=0,node_steps=field_steps,
            seed=seed,patience=None,restore_best=False,feasibility_learning=None,
            rollout_weight=0.,rollout_context_weight=0.,learning_rate=field_lr)
        model.settings=replace(model.settings,training=settings)
        params=tuple(p for p in model.backbone.parameters() if p.requires_grad)
        field_optimizer=torch.optim.AdamW(params,lr=field_lr)
        head_optimizer=torch.optim.AdamW(model.head.parameters(),lr=head_lr)
        field_step=head_step=0;field_secs=head_secs=sample_secs=0.;scale=None
        rows=[];history=[];choice=None
        rng_field=np.random.default_rng(seed)
        order_field=iter(rng_field.permutation(len(real)))
        def inspect(stage):
            nonlocal choice
            row=evaluate(model,val,folder,f'{stage}_f{field_step}_h{head_step}','validation',seed=validation_seed)
            row.update(arm=name,stage=stage,field_step=field_step,head_step=head_step,
                       field_seconds=field_secs,head_seconds=head_secs,sampling_seconds=sample_secs)
            rows.append(row)
            if row['valid']>=baseline['valid']-.05 and row['feasible']>=baseline['feasible']-.05:
                key=(row['relative_l2_all'],row['violations_all'],head_step+field_step)
                if choice is None or key<choice[0]:
                    choice=(key,row)
                    model.save(folder/'selected_model.pkl')
            pd.DataFrame(rows).to_csv(folder/'validation.csv',index=False)
            pd.DataFrame(history).to_csv(folder/'training.csv',index=False)
            print('Synchronized',name,stage,field_step,head_step,flush=True)
        def field_update(count):
            nonlocal field_step,field_secs,scale,order_field
            model.backbone.train();model.head.eval().requires_grad_(False)
            for _ in tqdm(range(count),desc=f'{name}: field',mininterval=1):
                field_step+=1
                try:i=next(order_field)
                except StopIteration:order_field=iter(rng_field.permutation(len(real)));i=next(order_field)
                begin=perf_counter()
                torch.manual_seed(seed+field_step)
                b=real[i].to(device)
                field_optimizer.zero_grad(set_to_none=True)
                base=joint_training_loss(model.backbone,model.head,b,settings=settings,
                    context=model.context,head_transform=model.head_transform)
                loss=base.total
                aux=loss.new_zeros(())
                if objective=='relative':
                    aux=relative_squared(model.context.predict(base.nodes,base.mask),b.reverse_target)
                    if scale is None or field_step%20==0:
                        update,*_=gradient_ratio(base.total,aux,params,feedback_ratio)
                        scale=update if scale is None else .75*scale+.25*update
                    loss=loss+scale*aux
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,settings.gradient_clip)
                field_optimizer.step()
                if model.device.type=='mps':torch.mps.synchronize()
                field_secs+=perf_counter()-begin
                if field_step%20==0 or field_step==1:
                    history.append(dict(stage='field',step=field_step,loss=float(loss.detach().cpu()),
                                  aux=float(aux.detach().cpu()),feedback_weight=scale or 0.))
            model.backbone.eval();model.head.requires_grad_(True)
        def head_update(count,chunk):
            nonlocal head_step,head_secs,sample_secs
            model.backbone.eval();model.head.eval().requires_grad_(True)
            begin=perf_counter()
            snapshot=real
            if snapshot_batches_per_chunk is not None:
                start=chunk*snapshot_batches_per_chunk
                snapshot=[real[i%len(real)] for i in range(start,start+snapshot_batches_per_chunk)]
            generated=sampled_head_batches(model,snapshot,seed=seed+chunk*7919,verbose=1)
            sample_secs+=perf_counter()-begin
            mixture=list(mixed_head_batches(snapshot,generated,fraction,offset=chunk))
            rng=np.random.default_rng(seed+chunk*7919)
            order=iter(rng.permutation(len(mixture)))
            model.head.train()
            for _ in tqdm(range(count),desc=f'{name}: head',mininterval=1):
                head_step+=1
                try:i=next(order)
                except StopIteration:order=iter(rng.permutation(len(mixture)));i=next(order)
                begin=perf_counter()
                torch.manual_seed(seed+2000000+head_step)
                b=mixture[i].to(device)
                head_optimizer.zero_grad(set_to_none=True)
                x=b.nodes if model.head_transform is None else model.head_transform(b.nodes)
                loss=typed_loss(model.head,x,b.q,b.mask,b.labels,b.adjacency)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.head.parameters(),settings.gradient_clip)
                head_optimizer.step()
                if model.device.type=='mps':torch.mps.synchronize()
                head_secs+=perf_counter()-begin
                if head_step%20==0 or head_step==1:
                    history.append(dict(stage='head',step=head_step,loss=float(loss.detach().cpu())))
            model.head.eval()
        if schedule=='phased':
            field_update(field_steps)
            inspect('before_refresh')
        for chunk in range(chunks):
            if schedule=='alternating':
                field_update(field_steps//chunks)
            head_update(head_steps//chunks,chunk)
            if (chunk+1)%inspect_every_chunks==0 or chunk+1==chunks:
                inspect('after_refresh')
        terminal=folder/'terminal_model.pkl';model.save(terminal)
        terminals[name]=terminal
        if choice is not None:best_selection[name]=(choice[1],folder/'selected_model.pkl')
        allrows.extend(rows)
        pd.DataFrame(allrows).to_csv(output/'validation.csv',index=False)
        model=None
        if device=='mps':torch.mps.empty_cache()
    best=min(best_selection,key=lambda k:(best_selection[k][0]['relative_l2_all'],
                                         best_selection[k][0]['violations_all']))
    (output/'selected.json').write_text(json.dumps(dict(best=best,field_step=best_selection[best][0]['field_step'],
        head_step=best_selection[best][0]['head_step']),indent=2))
    tests=dict(original=Path(arm)/'model.pkl',**terminals)
    if best!='original':tests[f'selected_{best}']=best_selection[best][1]
    testrows=[]
    for name,path in tests.items():
        model=NodeField.load(path,device=device)
        model.domain_adapter.workers=2
        row=evaluate(model,test,output,name,'test',seed=test_seed)
        testrows.append(dict(arm=name,**row))
        pd.DataFrame(testrows).to_csv(output/'test.csv',index=False)
        model=None
        if device=='mps':torch.mps.empty_cache()
    return pd.DataFrame(allrows),pd.DataFrame(testrows)


def pair_ranking_loss(positive_score,negative_score,positive,negative):
    """Graph-balanced edge/nonedge pair ranking, with safe empty graphs."""
    active=positive[:,:,None]&negative[:,None,:]
    diffs=negative_score[:,None,:]-positive_score[:,:,None]
    losses=(torch.nn.functional.softplus(diffs)*active).sum((1,2))
    return (losses/active.sum((1,2)).clamp_min(1)).mean()


def decoder_rank_loss(head,x,q,mask,adjacency):
    """Rank real typed edges above nonedges using the decoder's exact scores.

    The MILP uses log odds of the best allowed edge type versus no edge.
    Extra supervision ranks the true edge/type score against each nonedge's
    best type rather than rewarding average classification of many negatives.
    """
    _,_,exist,types,u,v=head.forward_upper(x,q,mask)
    active=mask[:,u]&mask[:,v]
    target=adjacency[:,u,v]
    positive=active&(target>0)
    negative=active&(target==0)
    logtype=types.log_softmax(-1)
    correct=logtype.gather(-1,(target-1).clamp_min(0)[...,None]).squeeze(-1)
    best=logtype.max(-1).values
    return pair_ranking_loss(exist+correct,exist+best,positive,negative)


def local_head_consistency(head,clean,noisy,q,mask,generated,*,mode='logit'):
    """Local probability/logit stability on generated rows, dropout disabled.

    The clean readout provides a fixed target for its infinitesimal neighbor.
    The main supervised typed graph objective still uses the real graph.
    """
    previous=head.training
    head.eval()
    def logits(x):
        a,d,e,t,u,v=head.forward_upper(x,q,mask)
        return a,d,e,t,u,v
    try:
        with torch.no_grad():
            a,d,e,t,u,v=logits(clean)
        b,c,f,g,_,_=logits(noisy)
        nodes=mask&generated[:,None]
        pair=mask[:,u]&mask[:,v]&generated[:,None]
        # Shift-invariant categorical log-probability consistency and raw
        # existence logit consistency preserve the actual typed ranking.
        mse=lambda z,w,active:(((z-w).square().mean(-1))*active).sum()/active.sum().clamp_min(1)
        if mode=='probability':
            return (mse(b.softmax(-1),a.softmax(-1),nodes)
                    +mse(c.softmax(-1),d.softmax(-1),nodes)
                    +(((f.sigmoid()-e.sigmoid()).square())*pair).sum()/pair.sum().clamp_min(1)
                    +mse(g.softmax(-1),t.softmax(-1),pair))
        if mode!='logit':raise ValueError(f'Unknown consistency mode: {mode}')
        return (mse(b.log_softmax(-1),a.log_softmax(-1),nodes)
                +mse(c.log_softmax(-1),d.log_softmax(-1),nodes)
                +(((f-e).square())*pair).sum()/pair.sum().clamp_min(1)
                +mse(g.log_softmax(-1),t.log_softmax(-1),pair))
    finally:
        head.train(previous)


@torch.no_grad()
def rescore_nodes(model,packets,node_rows):
    """Recompute typed scores at the same graph sizes, q and inventories."""
    assert len(packets)==len(node_rows)
    scale=model.condition_scale
    if torch.is_tensor(scale):scale=scale.detach().cpu().numpy()
    model.head.eval()
    out=[None]*len(packets)
    sizes=np.asarray([p.node_count for p in packets])
    for n in np.unique(sizes):
        ixs=np.flatnonzero(sizes==n)
        z=torch.as_tensor(np.stack([node_rows[i] for i in ixs]),device=model.device,dtype=torch.float32)
        q=torch.as_tensor(np.stack([packets[i].condition for i in ixs])/
                          (1. if scale is None else scale),device=model.device,dtype=torch.float32)
        mask=torch.ones(z.shape[:2],dtype=torch.bool,device=model.device)
        x=z if model.head_transform is None else model.head_transform(z)
        a,d,e=(x.detach().cpu().numpy() for x in model.head.predict(x,q,mask))
        for j,i in enumerate(ixs):
            out[i]=replace(packets[i],nodes=node_rows[i],node_probabilities=a[j],degrees=d[j],edge_probabilities=e[j])
    return out


def descriptor_stability(model,references,output,name,*,rms_values=(.025,.05),draws=3,seed=3971):
    """Paired actual descriptor changes under fixed-size local latent jitter.

    Both baseline and perturbation are rescored at identical size groups, then
    passed through the same ordinary discrete decoder. No hidden graph or
    realized context is used to choose a generated graph.
    """
    from nodefield.generation.feasibility_repair import FeasibilityRepair
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cond=np.repeat(model.domain_adapter.conditions(references),draws,axis=0)
    scale=np.maximum(np.linalg.norm(cond,axis=1),1e-12)
    packets=model.propose(cond,seed=seed)
    nodes=[p.nodes.copy() for p in packets]
    # Fixed common random directions across all heads of the same field.
    rng=np.random.default_rng(seed+88751)
    direction=[rng.standard_normal(x.shape).astype(np.float32) for x in nodes]
    direction=[x/max(float(np.sqrt(np.mean(x*x))),1e-8) for x in direction]
    base=rescore_nodes(model,packets,nodes)
    def decode(props):
        with FeasibilityRepair.resolve(model,0,None,seed,workers=2) as decoder:
            candidates=decoder.decode_many(props)
        index=[i for i,c in enumerate(candidates) if c is not None]
        q=np.zeros_like(cond)
        if index:q[index]=model.domain_adapter.descriptor([candidates[i].graph for i in index])
        return q,np.asarray([c is not None for c in candidates],bool)
    baseline,available=decode(base)
    baseline_l2=np.linalg.norm(baseline-cond,axis=1)/scale
    rows=[]
    for rms in rms_values:
        perturbed=[z+rms*d for z,d in zip(nodes,direction)]
        p=rescore_nodes(model,packets,perturbed)
        actual,decoded=decode(p)
        delta=np.linalg.norm(actual-baseline,axis=1)
        err=np.linalg.norm(actual-cond,axis=1)/scale
        baseline_norm=np.maximum(np.linalg.norm(baseline,axis=1),1e-8)
        rows.extend(dict(query=i//draws,draw=i%draws,rms=rms,changed_descriptor=bool(delta[i]>1e-6),
               drift_target_norm=float(delta[i]/scale[i]),drift_actual_norm=float(delta[i]/baseline_norm[i]),
               base_target_l2=float(baseline_l2[i]),perturbed_target_l2=float(err[i]),
               base_decoded=bool(available[i]),perturbed_decoded=bool(decoded[i]))
               for i in range(len(cond)))
    table=pd.DataFrame(rows);table.to_csv(output/f'{name}_stability.csv',index=False)
    summary=table.groupby('rms').agg(changed=('changed_descriptor','mean'),
            mean_drift=('drift_target_norm','mean'),relative_actual_drift=('drift_actual_norm','mean'),
            base_l2=('base_target_l2','mean'),perturbed_l2=('perturbed_target_l2','mean'),
            base_decode=('base_decoded','mean'),perturbed_decode=('perturbed_decoded','mean')).reset_index()
    print(name,summary.to_string(index=False),flush=True)
    return summary


def jitter_decoder_study(arm,replay_path,synthetic_path,output,*,steps=400,
        recipes=(('no_jitter',0.,0.,0.),('jitter025',.025,0.,0.),('jitter050',.05,0.,0.),
                 ('jitter100',.1,0.,0.),('jitter050_consistent',.05,1.,0.),
                 ('jitter050_rank',.05,0.,.5)),
        seed=3951,validation_seed=3971,test_seed=3972,device='mps',
        drift_margin=.01):
    """Can a locally smoother decoder preserve actual conditioning fidelity?

    Head-only adaptation on identical real/generated snapshots. Jitter touches
    generated rows only; unchanged true targets are kept. All methods have
    the same number of optimizer updates. Choose fidelity and robustness
    checkpoints using the actual validation graphs, never held-out scores.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    shared=torch.load(replay_path,map_location='cpu',weights_only=False)
    real,val,test=shared['batches'],shared['val'],shared['test']
    synthetic=torch.load(synthetic_path,map_location='cpu',weights_only=False)['batches']
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    model.domain_adapter.workers=2
    original=weights(model.head)
    baseline=evaluate(model,val,output,'original','validation',seed=validation_seed)
    baseline_stable=descriptor_stability(model,val,output,'validation_original',draws=2,seed=validation_seed)
    baseline.update(step=0,recipe='original',drift=float(baseline_stable.mean_drift.mean()))
    allrows=[baseline];allstable=[baseline_stable.assign(recipe='original',split='validation')]
    choice=dict(original=(baseline,None))
    (output/'protocol.json').write_text(json.dumps(dict(arm=str(arm),recipes=recipes,steps=steps,seed=seed,
      validation_seed=validation_seed,test_seed=test_seed,train_count=sum(len(b.q) for b in real),
      validation_count=len(val),test_count=len(test),fraction=.5,
      stability='common Gaussian directions with exactly per-graph RMS .025/.05; all discrete decodes',
      robustness_selection='minimum mean descriptor drift among candidates within .01 L2 and 5pp valid/support of original'),
      indent=2))
    for name,rms,consistent,rank in recipes:
        model.head.load_state_dict(original)
        rows=fit_decoder_curve(model,real,synthetic,val,output,name=name,seed=seed,steps=steps,
                   jitter_rms=rms,consistency_weight=consistent,rank_weight=rank,
                   checkpoints=(steps//2,steps),validation_seed=validation_seed)
        # Choose the more faithful eligible checkpoint in each recipe;
        # include the equal-update terminal if neither satisfies the guard.
        picked=checkpoint_choice(rows,baseline) or rows[-1]
        path=output/f"{name}_step{picked['step']}.pt"
        _load_head(model,path)
        stable=descriptor_stability(model,val,output,f"validation_{name}_step{picked['step']}",
                                    draws=2,seed=validation_seed)
        picked.update(recipe=name,drift=float(stable.mean_drift.mean()))
        allrows.extend(dict(recipe=name,**{k:v for k,v in r.items() if k!='recipe'}) for r in rows)
        allstable.append(stable.assign(recipe=name,split='validation',step=picked['step']))
        if (picked['valid']>=baseline['valid']-.05 and picked['feasible']>=baseline['feasible']-.05):
            choice[name]=(picked,path)
        pd.DataFrame(allrows).to_csv(output/'validation.csv',index=False)
        pd.concat(allstable,ignore_index=True).to_csv(output/'stability.csv',index=False)
    best_fidelity=min(choice,key=lambda k:(choice[k][0]['relative_l2_all'],choice[k][0]['drift']))
    eligible={k:v for k,v in choice.items() if v[0]['relative_l2_all']<=baseline['relative_l2_all']+drift_margin}
    best_stability=min(eligible,key=lambda k:(eligible[k][0]['drift'],eligible[k][0]['relative_l2_all']))
    (output/'selected.json').write_text(json.dumps(dict(best_fidelity=best_fidelity,best_stability=best_stability,
     choices={k:dict(step=v[0]['step'],drift=v[0]['drift'],l2=v[0]['relative_l2_all']) for k,v in choice.items()}),
     indent=2))
    tests=dict(original=None,no_jitter_terminal=output/f'no_jitter_step{steps}.pt')
    for name in (best_fidelity,best_stability):
        if name!='original':
            tests[f'selected_{name}']=choice[name][1]
    testrows=[]
    for name,path in tests.items():
        model.head.load_state_dict(original if path is None else torch.load(path,map_location='cpu',weights_only=True))
        row=evaluate(model,test,output,name,'test',seed=test_seed)
        stable=descriptor_stability(model,test,output,f'test_{name}',draws=3,seed=test_seed)
        allstable.append(stable.assign(recipe=name,split='test'))
        testrows.append(row)
        if name.startswith('selected_'):model.save(output/f'{name}_model.pkl')
        pd.DataFrame(testrows).to_csv(output/'test.csv',index=False)
        pd.concat(allstable,ignore_index=True).to_csv(output/'stability.csv',index=False)
    return pd.DataFrame(allrows),pd.DataFrame(testrows)


def paired_query_intervals(contrasts,*,metrics=('relative_l2_all','valid','feasible','violations_all','head_edge_ap'),
                           replicates=6000,seed=2891):
    """Paired query bootstrap, including differences of improvements.

    contrasts maps a label to [(CSV path, coefficient), ...]. All rows
    must share the same independent request population; draws are averaged
    within query before resampling. Intervals quantify query uncertainty
    only, not hyperparameter or training-seed uncertainty.
    """
    rng=np.random.default_rng(seed)
    rows=[]
    for name,terms in contrasts.items():
        data=None
        queries=None
        for file,coefficient in terms:
            q=pd.read_csv(file).groupby('query')[list(metrics)].mean().astype(float)
            if queries is None:queries=q.index
            elif not queries.equals(q.index):raise ValueError(f'Mismatched query panel for {name}')
            data=coefficient*q if data is None else data+coefficient*q
        a=data.to_numpy()
        idx=rng.integers(len(a),size=(replicates,len(a)))
        interval=np.quantile(a[idx].mean(1),[.025,.975],axis=0)
        rows.extend(dict(contrast=name,metric=k,estimate=float(a[:,i].mean()),
                         lower=float(interval[0,i]),upper=float(interval[1,i]),queries=len(a))
                    for i,k in enumerate(metrics))
    return pd.DataFrame(rows)


def register_decoder_checkpoint(checkpoint,source_arm,destination,*,experiment):
    """Register a research-only model for the ordinary generation notebook.

    Keep the fitted source corpus and configuration, record the extra
    decoder/field adaptation separately, and verify the checkpoint hash.
    A hard link avoids duplicating large model bytes on the same disk.
    No production latest pointer is touched.
    """
    import os
    from dataclasses import asdict
    checkpoint=Path(checkpoint);source_arm=Path(source_arm);destination=Path(destination)
    if (source_arm/'manifest.json').exists():
        source=read_manifest(source_arm)
    else:
        protocol=json.loads((source_arm.parent/'protocol.json').read_text())
        source=read_manifest(protocol['source'])
        source=dict(source,config=json.loads((source_arm/'config.json').read_text()),
                    dataset=dict(source['dataset'],train_count=protocol['train_count'],
                                 validation_count=protocol['validation_count'],
                                 evaluation_test_count=protocol['test_count']))
    model=NodeField.load(checkpoint,device='cpu')
    config=dict(source['config'])
    backbone=model.backbone.config
    anchored=getattr(model.backbone,'anchor_prior',None) is not None
    field_model='anchored_flow' if anchored else 'flow'
    config.update(field_model=field_model,flow_steps=backbone['flow_steps'],
                  flow_solver=backbone['flow_solver'],flow_temperature=backbone['flow_temperature'],
                  flow_prior='anchored' if anchored else backbone['prior_mode'],
                  generation=asdict(model.settings.generation))
    dataset=dict(source['dataset'],field_model=field_model,flow_prior=config['flow_prior'],
                 flow_steps=config['flow_steps'],flow_solver=config['flow_solver'],
                 flow_temperature=config['flow_temperature'],experiment_checkpoint=True,
                 node_representation=model.domain_adapter.node_representation,
                 context_reconstruction=model.context.mode if model.context is not None else 'none',
                 condition_provider=type(model.domain_adapter.condition_provider).__name__,
                 feedback_mode='direct' if model.domain_adapter.condition_provider.observed else 'learned',
                 decoder_experiment=experiment,head_adaptation=True)
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/'model.pkl'
    raw_digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if not path.exists():os.link(checkpoint,path)
    elif hashlib.sha256(path.read_bytes()).hexdigest()!=raw_digest:
        raise FileExistsError(f'Different research model already registered at {path}')
    manifest=dict(source,schema=source['schema'],config=config,dataset=dataset,
                  model_sha256=raw_digest,research_study=dict(source=str(source_arm.resolve()),
                  source_checkpoint=str(checkpoint.resolve()),decoder_experiment=experiment))
    # Do not reuse the source model's generation or training timings as new
    # measurements. Additional neural/validation results are in experiment CSV.
    manifest.pop('requests',None);manifest.pop('decoded',None)
    manifest.pop('generation_seconds',None)
    if 'training_seconds' in manifest:
        manifest['research_study']['source_training_seconds']=manifest.pop('training_seconds')
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2))
    NodeField.load(destination,device='cpu')  # integrity check, no extra training
    return manifest


def decoder_study_summary(output):
    """Combine completed measured test rows; missing arms stay missing."""
    output=Path(output)
    paths={'frozen_matrix':output/'frozen_matrix/test_matrix.csv',
           'context_combo_short':output/'context_combo_short/test.csv',
           'context_combo_trust':output/'context_combo_trust/test.csv',
           'full_strong':output/'full_strong/test.csv',
           'full_strong_confirmation':output/'full_strong_confirmation/test.csv',
           'synchronized_full':output/'synchronized_full/test.csv',
           'jitter_full':output/'jitter_full/test.csv',
           'bounded_consistency':output/'bounded_consistency/test.csv'}
    results=[]
    for study,path in paths.items():
        if not path.exists():continue
        for row in pd.read_csv(path).to_dict('records'):
            results.append(dict(study=study,variant=row['name'],queries=row['queries'],
                draws=row['draws'],relative_l2=row['relative_l2_all'],
                valid=row['valid'],feasible=row['feasible'],violations=row['violations_all'],
                decoded=row['decoded'],edge_ap=row['head_edge_ap'],embedding_rmse=row['embedding_rmse'],
                context_proxy_error=row['relative_context_error'],seconds=row['seconds']))
    return pd.DataFrame(results)


def bounded_consistency_retry(arm,replay_path,synthetic_path,prior_jitter_study,output,*,
                              steps=400,seed=3951,device='mps'):
    """One predeclared retry after the unbounded consistency loss diverged.

    Use bounded probabilities and target 20% of graph-supervision gradient,
    measured periodically; retain the same noisy data and update budget.
    Only test if actual development fidelity/support/validity meet the
    original guard; otherwise retain the failed attempt as dev diagnostics.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    shared=torch.load(replay_path,map_location='cpu',weights_only=False)
    real,val,test=shared['batches'],shared['val'],shared['test']
    synthetic=torch.load(synthetic_path,map_location='cpu',weights_only=False)['batches']
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    model.domain_adapter.workers=1
    baseline=pd.read_csv(Path(prior_jitter_study)/'validation.csv').query("recipe=='original'").iloc[0].to_dict()
    stable=pd.read_csv(Path(prior_jitter_study)/'stability.csv')
    previous=stable[(stable.recipe=='jitter050')&(stable.split=='validation')].mean_drift.mean()
    name='bounded_probability20'
    rows=fit_decoder_curve(model,real,synthetic,val,output,name=name,seed=seed,steps=steps,
        jitter_rms=.05,consistency_weight=.2,consistency_mode='balanced_probability',
        checkpoints=(steps//2,steps))
    chosen=checkpoint_choice(rows,baseline) or rows[-1]
    _load_head(model,output/f"{name}_step{chosen['step']}.pt")
    observed=descriptor_stability(model,val,output,'validation_bounded',draws=2,seed=3971)
    drift=float(observed.mean_drift.mean())
    eligible=(chosen['valid']>=baseline['valid']-.05 and chosen['feasible']>=baseline['feasible']-.05
        and chosen['relative_l2_all']<=baseline['relative_l2_all']+.01 and drift<=previous)
    (output/'selected.json').write_text(json.dumps(dict(step=chosen['step'],eligible=bool(eligible),
      drift=drift,ordinary_jitter_drift=float(previous),context_l2=chosen['relative_l2_all'],
      valid=chosen['valid'],support=chosen['feasible'],gradient_target=.2,seed=seed),indent=2))
    if eligible:
        row=evaluate(model,test,output,'bounded','test',seed=3972)
        descriptor_stability(model,test,output,'test_bounded',draws=3,seed=3972)
        pd.DataFrame([row]).to_csv(output/'test.csv',index=False)
        model.save(output/'selected_model.pkl')
    return rows,eligible


def descriptor_stability_intervals(baseline,comparisons,*,replicates=6000,seed=2891):
    """Paired bootstrap at each perturbation size; no pooling different noise scales."""
    ref=pd.read_csv(baseline)
    metrics=['changed_descriptor','drift_target_norm','drift_actual_norm','base_target_l2','perturbed_target_l2']
    rows=[];rng=np.random.default_rng(seed)
    for name,path in comparisons.items():
        candidate=pd.read_csv(path)
        for rms in sorted(ref.rms.unique()):
            a=ref[ref.rms==rms].groupby('query')[metrics].mean().astype(float)
            b=candidate[candidate.rms==rms].groupby('query')[metrics].mean().astype(float)
            if not a.index.equals(b.index):raise ValueError('Different stability query panels')
            d=(b-a).to_numpy()
            i=rng.integers(len(d),size=(replicates,len(d)))
            interval=np.quantile(d[i].mean(1),[.025,.975],axis=0)
            rows.extend(dict(contrast=name,rms=rms,metric=k,estimate=d[:,j].mean(),
                 lower=interval[0,j],upper=interval[1,j],queries=len(d)) for j,k in enumerate(metrics))
    return pd.DataFrame(rows)


def all_data_decoder_arm(arm,replay_all,small_arm,output,*,steps=600,seed=3951,
                          generated_fraction=.75,draw_count=2,device='mps'):
    """Matched fixed-update data scaling of the selected decoder adaptation.

    Reuse the identical full-field coordinate system and real split. The
    only deliberate change is the number of unique adaptation examples
    (and the corresponding number of independently sampled embeddings).
    Keep the same ratio, sample-draw count, optimizer-step cap and seed.
    This is not equal unique examples or nominal epoch count.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    shared=torch.load(replay_all,map_location='cpu',weights_only=False)
    real,val,test=shared['batches'],shared['val'],shared['test']
    train_count=sum(len(b.q) for b in real)
    model=NodeField.load(Path(arm)/'model.pkl',device=device)
    model.domain_adapter.workers=1
    trans=model.domain_adapter.node_transformer
    while trans is not None:
        for attr in ('workers','n_jobs'):
            if hasattr(trans,attr):setattr(trans,attr,1)
        trans=getattr(trans,'node_transformer',None)
    small=pd.read_csv(Path(small_arm)/'validation.csv')
    baseline=small[small.recipe=='original'].iloc[0].to_dict()
    chosen_small=small[(small.recipe=='warm75')&(small.step==steps)].iloc[0].to_dict()
    (output/'protocol.json').write_text(json.dumps(dict(arm=str(arm),replay_all=str(replay_all),
        small_arm=str(small_arm),train_count=train_count,small_train_count=2048,
        steps=steps,seed=seed,generated_fraction=generated_fraction,sample_draws=draw_count,
        validation_seed=3971,test_seed=3972,validation_count=len(val),test_count=len(test),
        guard='terminal actual validation L2 <= selected small matched step, no >5pp validity/support degradation vs original or selected small arm',
        test_rule='only if the matched terminal development guard passes'),indent=2))
    start=perf_counter()
    # Avoid duplicating hundreds of MB of reproducible sampled tensors on disk.
    synthetic=[sampled_head_batches(model,real,seed=seed+i*7919,verbose=1) for i in range(draw_count)]
    sample_seconds=perf_counter()-start
    rows=fit_decoder_curve(model,real,synthetic,val,output,name='all_data_warm75',seed=seed,
        steps=steps,fraction=generated_fraction,checkpoints=(steps,))
    terminal=rows[-1]
    eligible=(terminal['relative_l2_all']<=chosen_small['relative_l2_all']
       and terminal['valid']>=max(baseline['valid']-.05,chosen_small['valid']-.05)
       and terminal['feasible']>=max(baseline['feasible']-.05,chosen_small['feasible']-.05))
    summary=dict(train_count=train_count,sampling_seconds=sample_seconds,
         sample_examples=train_count*draw_count,eligible=bool(eligible),terminal=terminal,
         selected_small={k:chosen_small[k] for k in ('relative_l2_all','valid','feasible','violations_all','train_seconds')})
    (output/'selected.json').write_text(json.dumps(summary,indent=2))
    model.save(output/'model.pkl')
    del synthetic,real,shared
    if eligible:
        row=evaluate(model,test,output,'all_data_warm75','test',seed=3972)
        pd.DataFrame([row]).to_csv(output/'test.csv',index=False)
    print('All data arm',summary,flush=True)
    return summary
