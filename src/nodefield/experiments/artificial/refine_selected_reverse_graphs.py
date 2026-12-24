"""Select diverse condition-matched starts, then refine only the selected graph.

The selector has previously ranked actual graph re-embeddings using frozen
condition maps. Regenerate aligned node-field proposals from their saved
condition/seed, preserve each selected initial adjacency exactly, and refine
only that candidate under a fixed search budget.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch
from joblib import Parallel,delayed,parallel_config,load
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import worker,get_arms,load_node_estimators,project_draw
from conditional_node_field_graph_generator.joint_generation import predict_joint_packets
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition

def run(data,model_dir,selected_path,pool,selector,out,variant,head_variant,refine_arm,split,workers,graph_model):
    data,model_dir,out=map(Path,(data,model_dir,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    sel=[r for r in json.loads(Path(selected_path).read_text()) if r['pool']==pool and r['selector']==selector]
    if not sel:raise ValueError('No selected records match pool and selector')
    q=np.unique(np.load(data/f'{split}.npz')['q'],axis=0);cs=[ArtificialCondition.from_vector(x) for x in q]
    ns=[c.node_count for c in cs];es=[c.edge_count for c in cs];qindex={tuple(x):i for i,x in enumerate(q)}
    if json.loads((model_dir/'config.json').read_text()).get('model_type')=='learned_inventory_joint_set':
        from conditional_node_field_graph_generator.experiments.train_learned_inventory_joint_set import load_models
        inv=load(data/'learned_inventory.pkl');counts=np.stack([inv.predict_groups(x,n) for x,n in zip(q,ns)])
    else:
        from conditional_node_field_graph_generator.experiments.artificial_joint_set_generator import load_models
        counts=None
    net,head=load_models(model_dir,variant=variant,head_variant=head_variant)
    estimators=sorted((data/'node_set_condition').glob('estimator_*.pt'));models=load_node_estimators(estimators)
    start_arm=get_arms()[pool.split('/')[-1]];arm=replace(get_arms()[refine_arm],inventory=start_arm.inventory,projection='none')
    support_path=data/'node_set_support'/'support.pt';flow_path=data/'node_set_flow'/'flow.pt'
    latent_support=None;flow=None;codebook=None
    if start_arm.projection in ('support_adam','noise_support','flow_support','codebook_support'):
        from conditional_node_field_graph_generator.experiments.train_node_set_support import load_support
        latent_support=load_support(support_path)
    if start_arm.projection.startswith('flow'):
        from conditional_node_field_graph_generator.experiments.train_artificial_node_set_flow import load_flow
        flow=load_flow(flow_path)
    if start_arm.projection.startswith('codebook'):
        from conditional_node_field_graph_generator.node_set_codebook import NodeSetCodebook
        tr=np.load(data/'training.npz');codebook=NodeSetCodebook(tr['x'][tr['mask']],scale=models[0].x_std.numpy(),max_vectors=30000)
    packet_cache={};spec=[]
    for r in sel:
        g=r['record'];draw=int(g['draw']);i=qindex[tuple(g['condition'][:4])]
        if draw not in packet_cache:
            pp=predict_joint_packets(net.set_model,head,q,ns,es,condition_scale=net.q_scale,inventory_counts=counts,draw_seed=None if flow else 914+draw)
            if start_arm.projection!='none':pp=project_draw(pp,q,head,net.q_scale,models,start_arm.projection,start_arm.projection_radius,start_arm.projection_noise,914+draw*1009,latent_support,codebook,flow,start_arm.flow_temperature)
            packet_cache[draw]=pp
        p=dict(packet_cache[draw][i],_initial_override=g);p['projection_seconds']=0. # already counted in portfolio generation
        spec.append((p,q[i],ns[i],es[i],int(g['seed']),split,int(r['replicate']),arm))
    paths=dict(rep=str(data/'representation.pkl'),inventory=str(data/'learned_inventory.pkl'),nodes=list(map(str,estimators)),
               graph=str(graph_model),cached_node=True,node_support=str(support_path),support=None)
    rows=[];t=time.perf_counter()
    with (out/'partial.jsonl').open('w') as f,parallel_config(backend='loky',inner_max_num_threads=1):
        jobs=Parallel(n_jobs=workers,batch_size=1,return_as='generator_unordered')(delayed(worker)(s,paths) for s in spec)
        for i,r in enumerate(jobs,1):
            r.update(method=pool+'/'+selector+'+refine',portfolio_pool=pool,portfolio_selector=selector)
            rows.append(r);f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
            if i%8==0 or i==len(spec):print('selected refinement',i,len(spec),round(time.perf_counter()-t,1),flush=True)
    (out/'generation.json').write_text(json.dumps(dict(rows=rows),allow_nan=False))
    frame=pd.DataFrame(rows);before=[r['initial'] for r in rows]
    summary=dict(requests=len(rows),initial_exact=sum(r['exact_class'] for r in before),final_exact=sum(r['exact_class'] for r in rows),
                 initial_error=float(np.mean([r['error'] for r in before])),final_error=float(frame.error.mean()),median_refine_seconds=float(frame.seconds.median()),valid=int(frame.valid_graph.sum()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--models',required=True);p.add_argument('--selected',required=True);p.add_argument('--pool',required=True);p.add_argument('--selector',required=True);p.add_argument('--out',required=True)
    p.add_argument('--variant',required=True);p.add_argument('--head-variant',required=True);p.add_argument('--refine-arm',default='archive_hybrid_exact');p.add_argument('--split',default='classdev');p.add_argument('--workers',type=int,default=3);p.add_argument('--graph-model',required=True)
    a=p.parse_args();run(a.data,a.models,a.selected,a.pool,a.selector,a.out,a.variant,a.head_variant,a.refine_arm,a.split,a.workers,a.graph_model)
