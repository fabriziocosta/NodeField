"""Generic latent and reconstructed-node condition feedback experiment.

Raw q is not NSPPK. The source graph is not read when generating. Candidate
graphs are re-embedded with the same actual node representation; a frozen
permutation-invariant reverse model predicts q. Optional second graph
descriptor regressor and optional learned category inventory are independent
components. The artificial checker appears only in the reporting adapter.
"""
from __future__ import annotations
import argparse, json, time
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import numpy as np
import networkx as nx
from joblib import Parallel, delayed, parallel_config, load
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,ConditionFeedback,PredictedConditionFeedback
from conditional_node_field_graph_generator.reencoding import RewireMoves, MoveContext, EdgeMove, _connected
from conditional_node_field_graph_generator.typed_reconstruction import solve_generic, graph_from_typed, typed_prior_search
from conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction import encode_from_representation

@dataclass(frozen=True)
class Arm:
    name:str
    node_weight:float=0.
    graph_weight:float=0.
    prior_weight:float=.005
    inventory:str='none'
    projection:str='none'
    projection_radius:float=.025
    variant:str='joint_matched'
    head_variant:str='generic_head_matched_adapted'
    budget:int=96
    support_weight:float=0.
    gradient_mix:float=0.
    screen_factor:int=0
    embedding_weight:float=1.
    node_support_weight:float=0.
    projection_noise:float=0.
    flow_temperature:float=1.
    exact_screen:bool=False
    archive_selection:str="none"

def get_arms():
    """Pre-specified validation options. Fresh test must use fixed selections."""
    a=[Arm('initial',budget=0),Arm('node_embedding_prior'),
       Arm('node_reverse_01',node_weight=.01),
       Arm('node_reverse_03',node_weight=.03),
       Arm('node_reverse_10',node_weight=.10),
       Arm('graph_reverse_03',graph_weight=.03),
       Arm('hybrid_reverse_03',node_weight=.015,graph_weight=.015),
       Arm('project_only',projection='gn',budget=0),
       Arm('project_node_reverse',node_weight=.03,projection='gn'),
       Arm('adam_projection_only',projection='adam',budget=0),
       Arm('adam_projection_node_reverse',node_weight=.03,projection='adam'),
       Arm('learned_inventory_initial',inventory='labels',budget=0),
       Arm('learned_inventory_node',inventory='labels',node_weight=.03),
       Arm('learned_inventory_pairs_initial',inventory='pairs',budget=0),
       Arm('learned_inventory_pairs_prior',inventory='pairs'),
       Arm('learned_inventory_pairs_node01',inventory='pairs',node_weight=.01),
       Arm('learned_inventory_pairs_node03',inventory='pairs',node_weight=.03),
       Arm('learned_inventory_pairs_node10',inventory='pairs',node_weight=.1),
       Arm('learned_inventory_pairs_graph03',inventory='pairs',graph_weight=.03),
       Arm('learned_inventory_pairs_hybrid',inventory='pairs',node_weight=.015,graph_weight=.015),
       Arm('learned_inventory_pairs_project',inventory='pairs',projection='gn',node_weight=.03),
       Arm('learned_inventory_pairs_adam',inventory='pairs',projection='adam',node_weight=.03),
       Arm('node_reverse_grad',node_weight=.03,gradient_mix=1.),
       Arm('node_reverse_grad_screen',node_weight=.03,gradient_mix=1.,screen_factor=4),
       Arm('node_reverse_grad_support',node_weight=.03,support_weight=.02,gradient_mix=1.,screen_factor=4),
       Arm('project_reverse_grad',node_weight=.03,projection='gn',gradient_mix=1.,screen_factor=4),
       Arm('node_reverse_soft_field',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4),
       Arm('node_reverse_support',node_weight=.03,support_weight=.02),
       Arm('pairs_reverse_grad',inventory='pairs',node_weight=.03,gradient_mix=1.),
       Arm('pairs_reverse_grad_screen',inventory='pairs',node_weight=.03,gradient_mix=1.,screen_factor=4),
       Arm('pairs_reverse_grad_support',inventory='pairs',node_weight=.03,gradient_mix=1.,screen_factor=4,support_weight=.02),
       Arm('pairs_reverse_support',inventory='pairs',node_weight=.03,support_weight=.02),
       Arm('pairs_reverse_soft_field',inventory='pairs',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4),
       Arm('node_reverse_local_support',node_weight=.03,node_support_weight=.003),
       Arm('node_reverse_local_support_grad',node_weight=.03,node_support_weight=.003,gradient_mix=1.,screen_factor=4,embedding_weight=.1),
       Arm('node_reverse_local_support_grad10',node_weight=.03,node_support_weight=.01,gradient_mix=1.,screen_factor=4,embedding_weight=.1),
       Arm('project_reverse_local_support_grad',node_weight=.03,projection='gn',node_support_weight=.003,gradient_mix=1.,screen_factor=4,embedding_weight=.1),
       Arm('pairs_reverse_local_support',inventory='pairs',node_weight=.03,node_support_weight=.003),
       Arm('pairs_reverse_local_support_grad',inventory='pairs',node_weight=.03,node_support_weight=.003,gradient_mix=1.,screen_factor=4,embedding_weight=.1),
       Arm('pairs_reverse_local_support_grad10',inventory='pairs',node_weight=.03,node_support_weight=.01,gradient_mix=1.,screen_factor=4,embedding_weight=.1),
       Arm('noise_project_015',projection='noise_gn',projection_noise=.015,budget=0),
       Arm('noise_project_03',projection='noise_gn',projection_noise=.03,budget=0),
       Arm('noise_project_06',projection='noise_gn',projection_noise=.06,budget=0),
       Arm('noise_support_03',projection='noise_support',projection_noise=.03,budget=0),
       Arm('support_projection',projection='support_adam',budget=0),
       Arm('codebook_snap',projection='codebook_snap',budget=0),
       Arm('codebook_reverse',projection='codebook_reverse',budget=0),
       Arm('codebook_support',projection='codebook_support',budget=0),
       Arm('pairs_noise_project_03',inventory='pairs',projection='noise_gn',projection_noise=.03,budget=0),
       Arm('pairs_support_projection',inventory='pairs',projection='support_adam',budget=0),
       Arm('pairs_codebook_reverse',inventory='pairs',projection='codebook_reverse',budget=0),
       Arm('flow_sample',projection='flow',budget=0),
       Arm('flow_conditioned',projection='flow_gn',projection_radius=.04,budget=0),
       Arm('flow_conditioned_cool',projection='flow_gn',projection_radius=.04,flow_temperature=.7,budget=0),
       Arm('flow_support',projection='flow_support',budget=0),
       Arm('flow_pairs',inventory='pairs',projection='flow',budget=0),
       Arm('flow_conditioned_pairs',inventory='pairs',projection='flow_gn',projection_radius=.04,budget=0),
       Arm('flow_conditioned_pair_search',inventory='pairs',projection='flow_gn',projection_radius=.04,node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003),
       Arm('learned_pairs_types_initial',inventory='pairs_types',budget=0),
       Arm('learned_pairs_types_project',inventory='pairs_types',projection='gn',budget=0),
       Arm('learned_pairs_types_reverse',inventory='pairs_types',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4),
       Arm('learned_pairs_types_reverse_support',inventory='pairs_types',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003),
       Arm('learned_pairs_types_reverse256',inventory='pairs_types',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,budget=256),
       Arm('archive_node_exact',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='node'),
       Arm('archive_hybrid_exact',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='hybrid'),
       Arm('archive_project_hybrid',projection='gn',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='hybrid'),
       Arm('pairs_archive_node',inventory='pairs_types',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='node'),
       Arm('pairs_archive_hybrid',inventory='pairs_types',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='hybrid'),
       Arm('pairs_project_archive_hybrid',inventory='pairs_types',projection='gn',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='hybrid'),
       Arm('pairs_archive_hybrid256',inventory='pairs_types',node_weight=.03,embedding_weight=.1,gradient_mix=1.,screen_factor=4,node_support_weight=.003,exact_screen=True,archive_selection='hybrid',budget=256)]
    return {x.name:x for x in a}

def load_node_estimators(paths):
    from conditional_node_field_graph_generator.context_reconstruction import load_context_estimator
    return [load_context_estimator(p) for p in paths]

def mean_node_map(models):
    import torch
    return lambda x,m:torch.stack([f(x,m) for f in models]).mean(0)

def project_packet(packet,q,head,q_scale,models,mode,radius,noise=0.,seed=914,node_support=None,codebook=None):
    start=time.perf_counter()
    import torch
    from conditional_node_field_graph_generator.condition_projection import project_set_condition
    from conditional_node_field_graph_generator.node_set_condition import refine_node_conditions
    z=torch.as_tensor(packet['z'],dtype=torch.float32)[None];m=torch.ones(z.shape[:2],dtype=torch.bool)
    qt=torch.as_tensor(q,dtype=torch.float32)[None];f=mean_node_map(models);scale=models[0].q_std
    with torch.no_grad():before=float(((f(z,m)-qt)/scale).square().mean().sqrt())
    origin=z
    if noise:
        g=torch.Generator().manual_seed(int(seed));perturb=torch.randn(z.shape,generator=g)*noise
        z=z+perturb
    if mode in ('gn','noise_gn'):
        from conditional_node_field_graph_generator.context_reconstruction import ContextReconstruction,ContextReconstructionSettings,estimator_mode
        new=ContextReconstruction(ContextReconstructionSettings(estimator_mode(models[0]),steps=6,damping=.01,max_rmse=radius),models).correct(z,m,qt)
    elif mode in ('support_adam','noise_support'):
        new=refine_node_conditions(models,z,m,qt,steps=30,anchor=2.,radius=.5,
              support_loss=node_support.nonnegative_error,support_weight=.2)
    elif mode.startswith('codebook'):
        if mode=='codebook_snap':new=torch.as_tensor(codebook.candidates(z[0].numpy(),1)[:,0])[None]
        else:
            new=torch.as_tensor(codebook.project(z[0].numpy(),f,qt[0],scale,k=8,steps=5,
                support_loss=node_support.nonnegative_error if mode=='codebook_support' else None))[None]
    elif mode=='adam':
        new=refine_node_conditions(models,z,m,qt,steps=30,anchor=2.,radius=.5)
    else:new=z
    with torch.no_grad():
        atom,degree,prob=head.predict(new,qt/q_scale,m)
        after=float(((f(new,m)-qt)/scale).square().mean().sqrt());displacement=float((new-origin).square().mean().sqrt())
    return dict(packet,z=new[0].numpy(),atom_prob=atom[0].numpy(),degree=degree[0].numpy(),prob=prob[0].numpy(),
                projection_before=before,projection_after=after,projection_rmse=displacement,projection_seconds=time.perf_counter()-start)

def project_draw(packets,q,head,q_scale,models,mode,radius,noise=0.,seed=914,node_support=None,codebook=None,flow=None,flow_temperature=1.):
    """Batch differentiable projections by graph size, leaving discrete
    dictionary projection separate. Each objective acts per graph."""
    if mode.startswith('codebook'):
        return [project_packet(p,c,head,q_scale,models,mode,radius,noise,seed+i,node_support,codebook)
                for i,(p,c) in enumerate(zip(packets,q))]
    import torch
    from conditional_node_field_graph_generator.condition_projection import project_set_condition
    from conditional_node_field_graph_generator.node_set_condition import refine_node_conditions
    result=[None]*len(packets);f=mean_node_map(models);scale=models[0].q_std
    sizes=np.array([len(p['z']) for p in packets])
    for n in np.unique(sizes):
        start=time.perf_counter();ix=np.flatnonzero(sizes==n)
        origin=torch.as_tensor(np.stack([packets[i]['z'] for i in ix]),dtype=torch.float32)
        z=origin.clone();m=torch.ones(z.shape[:2],dtype=torch.bool);qt=torch.as_tensor(np.asarray(q)[ix],dtype=torch.float32)
        with torch.no_grad():before=((f(origin,m)-qt)/scale).square().mean(1).sqrt()
        if noise:
            for j,i in enumerate(ix):z[j]+=noise*torch.randn(z[j].shape,generator=torch.Generator().manual_seed(seed+int(i)))
        if mode.startswith('flow'):
            standard_noise=torch.stack([torch.randn(z[j].shape,generator=torch.Generator().manual_seed(seed+int(i))) for j,i in enumerate(ix)])
            new=flow.sample(origin,qt,m,steps=8,noise=standard_noise,temperature=flow_temperature)
            if mode=='flow_gn':new=project_set_condition(f,new,m,qt,scale=scale,steps=6,damping=.01,max_rmse=radius).nodes
            elif mode=='flow_support':
                new=refine_node_conditions(models,new,m,qt,steps=30,anchor=2.,radius=.5,support_loss=node_support.nonnegative_error,support_weight=.2)
        elif mode in ('gn','noise_gn'):
            from conditional_node_field_graph_generator.context_reconstruction import ContextReconstruction,ContextReconstructionSettings,estimator_mode
            new=ContextReconstruction(ContextReconstructionSettings(estimator_mode(models[0]),steps=6,damping=.01,max_rmse=radius),models).correct(z,m,qt)
        elif mode in ('support_adam','noise_support'):
            new=refine_node_conditions(models,z,m,qt,steps=30,anchor=2.,radius=.5,
                support_loss=node_support.nonnegative_error,support_weight=.2)
        elif mode=='adam':new=refine_node_conditions(models,z,m,qt,steps=30,anchor=2.,radius=.5)
        else:new=z
        with torch.no_grad():
            atom,degree,prob=head.predict(new,qt/q_scale,m);after=((f(new,m)-qt)/scale).square().mean(1).sqrt()
            displacement=(new-origin).square().mean((1,2)).sqrt()
        elapsed=(time.perf_counter()-start)/len(ix)
        for j,i in enumerate(ix):
            result[i]=dict(packets[i],z=new[j].numpy(),atom_prob=atom[j].numpy(),degree=degree[j].numpy(),prob=prob[j].numpy(),
                           projection_before=float(before[j]),projection_after=float(after[j]),projection_rmse=float(displacement[j]),projection_seconds=elapsed)
    return result

def pair_validity(groups,counts):
    i,j=np.triu_indices(len(groups),1)
    g=len(np.unique(groups));size=max(max(pair) for pair in counts)+1
    a=np.minimum(groups[i],groups[j]);b=np.maximum(groups[i],groups[j])
    pair=a*size+b
    target=np.zeros(size*size,int)
    for (u,v),c in counts.items():target[u*size+v]=c
    return lambda x: np.array_equal(np.bincount(pair[x[i,j]>0],minlength=len(target)),target)

class RestrictedMoves:
    """Generic local relocations that preserve any learned pair inventory.

    No cycle/path/branch recognition. Mix compatible relocations with ordinary
    degree-preserving swaps and type changes filtered by learned count validity.
    """
    def __init__(self,groups,validity,prob):
        self.groups=np.asarray(groups);self.validity=validity;self.prob=np.asarray(prob)
        self.base=RewireMoves(relabel_values=range(1,prob.shape[-1]))
        self.i,self.j=np.triu_indices(len(groups),1)
        self.pairs=np.stack([np.minimum(groups[self.i],groups[self.j]),np.maximum(groups[self.i],groups[self.j])],axis=-1)
        self.best=1+prob[self.i,self.j,1:].argmax(1)
        self.pool=[np.flatnonzero((self.pairs==v).all(1)) for v in np.unique(self.pairs,axis=0)]
    def __call__(self,a,context):
        rng=context.rng;lim=context.limit;errors=np.asarray(context.node_errors)
        p=self.prob;seen=set();present=a[self.i,self.j]>0
        moves=[]
        for ix in self.pool:
            e=ix[present[ix]];ne=ix[~present[ix]]
            if not len(e) or not len(ne):continue
            total=len(e)*len(ne);ids=rng.choice(total,min(total,lim*4),replace=False)
            for k in ids:
                u,v=e[k//len(ne)],ne[k%len(ne)]
                old=(int(self.i[u]),int(self.j[u]));new=(int(self.i[v]),int(self.j[v]))
                moves.append(EdgeMove((old,),((*new,int(self.best[v])),)))
        # Generic learned edge likelihood plus error localization, with exploration.
        if moves:
            score=[]
            for m in moves:
                u,v=m.remove[0];w,z,k=m.insert[0]
                odds=np.log(max(p[w,z,k],1e-9)/max(p[w,z,0],1e-9))-np.log(max(p[u,v,a[u,v]],1e-9)/max(p[u,v,0],1e-9))
                score.append(errors[u]+errors[v]+errors[w]+errors[z]+.05*odds)
            order=rng.permutation(len(moves));ranked=order[np.argsort(-np.asarray(score)[order],kind='stable')]
            order=np.r_[ranked[:max(1,lim//2)],order,ranked]
            count=0
            for i in order:
                m=moves[i]
                if m in seen:continue
                seen.add(m)
                if not _connected(m._apply_known(a)):continue
                yield m;count+=1
                if count>=lim//2:break
        else:count=0
        for m in self.base(a,MoveContext(errors,rng,lim*5,context.edge_probability)):
            if m in seen:continue
            b=m._apply_known(a)
            if not self.validity(b) or not _connected(b):continue
            yield m;seen.add(m);count+=1
            if count>=lim:return
        if moves:
            for k in ranked:
                m=moves[k]
                if m in seen or not _connected(m._apply_known(a)):continue
                yield m;count+=1
                if count>=lim:return

_CACHE={}
def worker(spec,paths):
    from threadpoolctl import threadpool_limits
    import torch
    threadpool_limits(limits=1);torch.set_num_threads(1)
    packet,q,n,e,seed,split,draw,arm=spec
    key=str(paths['rep'])
    if key not in _CACHE:_CACHE[key]=load_trusted_artifact(open(paths['rep'],'rb'))
    rep=_CACHE[key]
    inv=None
    if arm.inventory!='none':
        key=str(paths['inventory'])
        if key not in _CACHE:_CACHE[key]=load(key)
        inv=_CACHE[key]
    models=[]
    if arm.node_weight:
        key=tuple(paths['nodes'])
        if key not in _CACHE:_CACHE[key]=load_node_estimators(key)
        models=_CACHE[key]
    graph_model=None
    if arm.graph_weight or arm.archive_selection=='hybrid':
        key=str(paths['graph'])
        if key not in _CACHE:_CACHE[key]=load_trusted_artifact(open(key,'rb'))
        graph_model=_CACHE[key]
    support=None
    if arm.support_weight:
        key=str(paths['support'])
        if key not in _CACHE:_CACHE[key]=load_trusted_artifact(open(key,'rb'))
        support=_CACHE[key]
    node_support=None
    if arm.node_support_weight:
        from conditional_node_field_graph_generator.experiments.train_node_set_support import load_support
        key=str(paths['node_support'])
        if key not in _CACHE:_CACHE[key]=load_support(key)
        node_support=_CACHE[key]
    z=np.asarray(packet['z'])[:n];atom=np.asarray(packet['atom_prob'])[:n]
    override=packet.get('_initial_override')
    labels=np.asarray([label for _,label in override['nodes']],int) if override is not None else (inv.assign(atom,q) if inv is not None else atom.argmax(-1))
    prob=np.asarray(packet['prob'])[:n,:n];degree=np.asarray(packet['degree'])[:n]
    pair_counts=None;validity=None;moves=None
    if inv is not None:
        hard=arm.inventory=='pairs_types'
        prob=inv.adjust_edge_types(prob,labels,.5,hard=hard)
        if arm.inventory in ('pairs','pairs_types') and inv.stable_pairs:
            pair_counts=inv.predict_pairs(q,e)
            groups=inv.label_group[labels]
            validity=pair_validity(groups,pair_counts)
            if hard:
                pair_check=validity;ii,jj=np.triu_indices(n,1)
                def learned_validity(x):
                    z=x[ii,jj].astype(int);b=z>0
                    return pair_check(x) and inv.allowed_edge_types[groups[ii[b]],groups[jj[b]],z[b]-1].all()
                validity=learned_validity
    t=time.perf_counter()
    if override is None:
        a,diag=solve_generic(prob,degree,e,pair_groups=(groups if pair_counts is not None else None),pair_counts=pair_counts)
    else:
        a=np.zeros((n,n),np.int8)
        for u,v,k in override['edges']:a[u,v]=a[v,u]=k+1
        diag=dict(milp_calls=0,fallback=False,selected_start=True)
    enforced=bool(validity is not None and validity(a))
    if enforced:moves=RestrictedMoves(groups,validity,prob)
    else:validity=None
    terms=[]
    if models:
        f=mean_node_map(models)
        from conditional_node_field_graph_generator.deepsets_cache import CachedDeepSetsInference
        cached_maps=[CachedDeepSetsInference(model) if hasattr(model,"context") and model.context is None and paths.get("cached_deepsets",False) else model for model in models]
        @torch.no_grad()
        def node_prediction(b):
            x=torch.as_tensor(b.extras['node_embeddings'],dtype=torch.float32)
            m=torch.ones(x.shape[:2],dtype=torch.bool)
            return torch.stack([p(x,m) for p in cached_maps]).mean(0).numpy()
        terms.append(PredictedConditionFeedback(q,node_prediction,models[0].q_std.numpy(),weight=arm.node_weight,name='node_reverse'))
    if graph_model and arm.graph_weight:
        terms.append(PredictedConditionFeedback(q,lambda b:graph_model.predict_graphs(b.graphs),graph_model.condition_scale,weight=arm.graph_weight,name='graph_reverse'))
    if node_support is not None:
        from conditional_node_field_graph_generator.condition_feedback import ScalarErrorFeedback
        @torch.no_grad()
        def local_support(b):
            x=torch.as_tensor(b.extras['node_embeddings'],dtype=torch.float32);m=torch.ones(x.shape[:2],dtype=torch.bool)
            qt=torch.as_tensor(q,dtype=torch.float32).expand(len(x),-1)
            return node_support.nonnegative_error(x,m,qt).numpy()
        terms.append(ScalarErrorFeedback(local_support,weight=arm.node_support_weight,name='node_support'))
    if support:
        from conditional_node_field_graph_generator.condition_feedback import ScalarErrorFeedback
        terms.append(ScalarErrorFeedback(lambda b:support.score_candidates(b.graphs,b.condition),weight=arm.support_weight,name='support'))
    feedback=ConditionFeedback(terms) if terms else None
    from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
    cached_encoder=CachedLocalNodeEncoder(rep) if paths.get('cached_node',True) and isinstance(rep,dict) else None
    node_cache={};archive={}
    def extract(batch,graphs=None):
        if graphs is None:graphs=[graph_from_typed(x,labels) for x in batch]
        nodes=np.asarray(cached_encoder(graphs) if cached_encoder is not None else encode_from_representation(rep,graphs),dtype=float).reshape(len(batch),len(labels),-1)
        # Only adjacency-aligned rows. No hidden target graph is involved.
        if arm.gradient_mix:
            for a,x in zip(batch,nodes):node_cache[a.tobytes()]=x
        if arm.archive_selection!='none':
            for a,x in zip(batch,nodes):archive[a.tobytes()]=(a.copy(),x.copy())
        return nodes
    def cached_extract(batch):
        if len(batch)==1 and batch[0].tobytes() in node_cache:return np.asarray([node_cache[batch[0].tobytes()]])
        return extract(batch)
    def encode(batch):
        graphs=[graph_from_typed(x,labels) for x in batch]
        nodes=extract(batch,graphs)
        if feedback is None:return nodes
        return nodes,feedback.encode(CandidateFeedbackBatch(np.asarray(q),graphs,batch,labels,extras={'node_embeddings':nodes}))
    guided=None
    if arm.gradient_mix:
        from conditional_node_field_graph_generator.condition_guided_moves import ConditionGuidedMoves
        ii,jj=np.triu_indices(n,1);ln=-np.log(np.maximum(prob[ii,jj],1e-9))
        def extra(matrix,nodes):
            match=((nodes-z[None])**2).mean((1,2))*arm.embedding_weight
            prior=ln[np.arange(len(ii))[None],matrix[:,ii,jj].astype(int)].sum(1)/e
            return match+arm.prior_weight*prior
        @torch.no_grad()
        def exact_screen(nodes):
            x=torch.as_tensor(nodes,dtype=torch.float32);mask=torch.ones(x.shape[:2],dtype=torch.bool)
            target=torch.as_tensor(q,dtype=torch.float32).expand(len(x),-1)
            value=((f(x,mask)-target)/models[0].q_std).square().mean(1)*arm.node_weight
            if node_support is not None:value=value+arm.node_support_weight*node_support.nonnegative_error(x,mask,target)
            return value.numpy()
        guided=ConditionGuidedMoves(cached_extract,f,q,models[0].q_std.numpy(),
                   base=moves if moves is not None else RewireMoves(relabel_values=[1,2,3]),validity=validity,
                   gradient_mix=arm.gradient_mix,screen_factor=arm.screen_factor,condition_weight=arm.node_weight,extra_score=extra,
                   additional_loss=(lambda x,m:node_support.nonnegative_error(x,m,torch.as_tensor(q,dtype=torch.float32).expand(len(x),-1))*arm.node_support_weight/max(arm.node_weight,1e-12)) if node_support is not None else None,exact_screen=exact_screen if arm.exact_screen else None)
        moves=guided
    initial=a.copy();stats={}
    if arm.budget:
        result=typed_prior_search(a,z,encode,labels,prob,degree,arm.budget,seed,arm.prior_weight,moves=moves,feedback=feedback,validity=validity,embedding_weight=arm.embedding_weight)
        a=result.adjacency;stats=dict(evaluated=result.evaluated,initial_components=result.initial_components,final_components=result.final_components)
    if arm.archive_selection!='none':
        if 'final_components' in stats:stats['search_final_components']=stats.pop('final_components')
        # Include initial and the final candidate even if node reassignment
        # produced an adjacency not directly encoded during move screening.
        for candidate in (initial,a):
            if candidate.tobytes() not in archive:extract(np.asarray([candidate]))
        candidates=list(archive.values());node_errors=[];support_errors=[]
        with torch.no_grad():
            for start in range(0,len(candidates),128):
                xx=torch.as_tensor(np.stack([x for _,x in candidates[start:start+128]]),dtype=torch.float32)
                mm=torch.ones(xx.shape[:2],dtype=torch.bool);qq=torch.as_tensor(q,dtype=torch.float32).expand(len(xx),-1)
                node_errors.extend(((f(xx,mm)-qq)/models[0].q_std).square().mean(1).numpy().tolist())
                support_errors.extend(node_support.nonnegative_error(xx,mm,qq).numpy().tolist() if node_support else [0.]*len(xx))
        ne=np.asarray(node_errors)/.005844509008933812;se=np.asarray(support_errors)
        rank=np.argsort(.5*ne+.5*se,kind='stable')
        ix=int(rank[0]);stats['archive_candidates']=len(candidates);stats['archive_shortlist']=0
        if arm.archive_selection=='hybrid':
            short=rank[:min(12,len(rank))];gs=[graph_from_typed(candidates[i][0],labels) for i in short]
            ge=graph_model.score_candidates(gs,q)/.019199469455576455
            score=.4*ne[short]+.4*ge+.2*se[short]
            ix=int(short[np.argmin(score)]);stats['archive_shortlist']=len(short)
        a=candidates[ix][0];stats['archive_node_error']=float(node_errors[ix]);stats['archive_support_error']=float(support_errors[ix])
    if cached_encoder is not None:stats['node_cache']=cached_encoder.stats()
    if guided is not None:stats.update(gradient_calls=guided.gradient_calls,screened_encodes=guided.screened,screened_proposals=guided.generated)
    elapsed=time.perf_counter()-t
    # Evaluation-only boundary. No condition grammar calls above this line.
    from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar,ERROR_NAMES
    from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import realized_parameters
    truth=ArtificialCondition.from_vector(q);checker=ArtificialGrammar(truth)
    def record(ad,stage):
        g=graph_from_typed(ad,labels);err=checker.error(g)
        return dict(stage=stage,method=arm.name,split=split,draw=draw,seed=seed,condition=list(truth.vector),exact_class=bool(err.valid),
            error=float(err.total),errors=dict(zip(ERROR_NAMES,map(float,err.vector))),realized=realized_parameters(g),
            valid_graph=bool(len(g)==n and g.number_of_edges()==e and nx.is_connected(g)),inventory_enforced=enforced,
            nodes=[[int(v),int(d['label'])] for v,d in g.nodes(data=True)],edges=[[int(u),int(v),int(d['label'])] for u,v,d in g.edges(data=True)])
    row=record(a,'final');row.update(stats,seconds=elapsed+float(packet.get('projection_seconds',0.)),decode_search_seconds=elapsed,projection_seconds=float(packet.get('projection_seconds',0.)),projection_before=packet.get('projection_before'),projection_after=packet.get('projection_after'),projection_rmse=packet.get('projection_rmse'),**diag)
    row['initial']=record(initial,'initial')
    return row

def run(data,model_dir,out,arms,split,draws,workers,node_paths,graph_path=None,support_path=None,cached_node=True,node_support_path=None,flow_path=None,cached_deepsets=False,context_reconstruction=None):
    import torch
    from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models
    from conditional_node_field_graph_generator.joint_generation import predict_joint_packets
    from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition
    data,model_dir,out=map(Path,(data,model_dir,out));out.mkdir(parents=True,exist_ok=True)
    learned_slots=json.loads((model_dir/'config.json').read_text()).get('model_type')=='learned_inventory_joint_set'
    if learned_slots:
        from conditional_node_field_graph_generator.experiments.train_learned_inventory_joint_set import load_models
        slot_inventory=load(data/'learned_inventory.pkl')
    d=np.load(data/f'{split}.npz');q=np.unique(d['q'],axis=0)
    # The dataset supplies size for each q, just like any external graph-size
    # adapter; do not inspect heldout training_example identities or labels.
    conditions=[ArtificialCondition.from_vector(row) for row in q]
    ns=[c.node_count for c in conditions];es=[c.edge_count for c in conditions]
    torch.set_num_threads(2);models=load_node_estimators(node_paths) if any(a.projection!='none' for a in arms) else []
    if context_reconstruction is not None and node_paths:
        from conditional_node_field_graph_generator.context_reconstruction import estimator_mode
        check=models if models else load_node_estimators(node_paths)
        if any(estimator_mode(m)!=context_reconstruction for m in check):
            raise ValueError('Reverse estimator does not match context_reconstruction setting')
    latent_support=None;codebook=None;flow=None
    if any(a.projection.startswith('flow') for a in arms):
        from conditional_node_field_graph_generator.experiments.train_artificial_node_set_flow import load_flow
        flow=load_flow(flow_path)
    if any(a.projection in ('support_adam','noise_support','codebook_support','flow_support') for a in arms):
        from conditional_node_field_graph_generator.experiments.train_node_set_support import load_support
        latent_support=load_support(node_support_path)
    if any(a.projection.startswith('codebook') for a in arms):
        from conditional_node_field_graph_generator.node_set_codebook import NodeSetCodebook
        tr=np.load(data/'training.npz');codebook=NodeSetCodebook(tr['x'][tr['mask']],scale=models[0].x_std.numpy(),max_vectors=30000)
    paths=dict(rep=str(data/'representation.pkl'),inventory=str(data/'learned_inventory.pkl'),nodes=list(map(str,node_paths)),graph=str(graph_path) if graph_path else None,support=str(support_path) if support_path else None,cached_node=cached_node,cached_deepsets=cached_deepsets,node_support=str(node_support_path) if node_support_path else None)
    packets={};t=time.perf_counter();tasks=[]
    for arm in arms:
        key=(arm.variant,arm.head_variant)
        if key not in packets:
            net,head=load_models(model_dir,variant=arm.variant,head_variant=arm.head_variant)
            if net.motif_slots:raise ValueError('This benchmark requires whole-set generator')
            slot_counts=np.stack([slot_inventory.predict_groups(c,n) for c,n in zip(q,ns)]) if learned_slots else None
            base=[predict_joint_packets(net.set_model,head,q,ns,es,condition_scale=net.q_scale,inventory_counts=slot_counts,draw_seed=914+draw) for draw in range(draws)]
            packets[key]=(net,head,base,{})
        net,head,base,projections=packets[key]
        pk=(arm.projection,arm.projection_radius,arm.projection_noise,arm.flow_temperature)
        if pk not in projections:
            templates=base
            if arm.projection.startswith('flow'):
                slot_counts=np.stack([slot_inventory.predict_groups(c,n) for c,n in zip(q,ns)]) if learned_slots else None
                deterministic=predict_joint_packets(net.set_model,head,q,ns,es,condition_scale=net.q_scale,inventory_counts=slot_counts)
                templates=[deterministic]*draws
            projections[pk]=base if arm.projection=='none' else [project_draw(b,q,head,net.q_scale,models,arm.projection,arm.projection_radius,arm.projection_noise,914+draw*1009,latent_support,codebook,flow,arm.flow_temperature) for draw,b in enumerate(templates)]
        for draw,b in enumerate(projections[pk]):
            for i,p in enumerate(b):
                tasks.append((p,q[i],int(ns[i]),int(es[i]),914+i*draws+draw,split,draw,arm))
    rows=[]
    proposal_seconds=time.perf_counter()-t
    (out/'protocol.json').write_text(json.dumps(dict(proposal_seconds=proposal_seconds,arms=[asdict(a) for a in arms],split=split,draws=draws,conditions=q.tolist(),model_dir=str(model_dir),paths=paths),indent=2))
    with (out/'partial.jsonl').open('w') as f,parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,batch_size=1,return_as='generator_unordered')(delayed(worker)(s,paths) for s in tasks)
        for k,r in enumerate(stream,1):
            rows.append(r);f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
            if k%24==0 or k==len(tasks):print('reverse reconstruction',k,'/',len(tasks),round(time.perf_counter()-t,1),'s',flush=True)
    (out/'generation.json').write_text(json.dumps(dict(rows=rows),allow_nan=False))
    import pandas as pd
    frame=pd.DataFrame(rows)
    s=frame.groupby('method').agg(draws=('exact_class','size'),valid=('valid_graph','mean'),exact=('exact_class','sum'),mean_error=('error','mean'),seconds=('seconds','median'),inventory_enforced=('inventory_enforced','mean')).reset_index()
    s.to_csv(out/'summary.csv',index=False);print(s.to_string(index=False),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--models',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=('dev','classdev','heldout','fresh','seen'),default='classdev');p.add_argument('--draws',type=int,default=2);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--arms',nargs='+',default=['initial','node_embedding_prior','node_reverse_03']);p.add_argument('--node-paths',nargs='+',type=Path);p.add_argument('--graph-path',type=Path);p.add_argument('--support-path',type=Path)
    p.add_argument('--context-reconstruction',choices=['linear','nonlinear'],default='nonlinear');p.add_argument('--cache-deepsets',action='store_true');p.add_argument('--flow-path',type=Path);p.add_argument('--reference-node',action='store_true');p.add_argument('--node-support-path',type=Path);p.add_argument('--budget',type=int);p.add_argument('--variant');p.add_argument('--head-variant')
    a=p.parse_args();available=get_arms();arms=[available[x] for x in a.arms]
    from dataclasses import replace
    arms=[replace(x,**({'budget':a.budget} if a.budget is not None and x.budget else {}),**({'variant':a.variant} if a.variant else {}),**({'head_variant':a.head_variant} if a.head_variant else {})) for x in arms]
    run(a.data,a.models or a.data/'models_whole',a.out,arms,a.split,a.draws,a.workers,a.node_paths or sorted((a.data/('node_set_condition_linear_map' if a.context_reconstruction=='linear' else 'node_set_condition')).glob('estimator_*.pt')),a.graph_path,a.support_path,cached_node=not a.reference_node,node_support_path=a.node_support_path or a.data/'node_set_support'/'support.pt',flow_path=a.flow_path or a.data/'node_set_flow'/'flow.pt',cached_deepsets=a.cache_deepsets,context_reconstruction=a.context_reconstruction)
