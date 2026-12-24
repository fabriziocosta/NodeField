"""Equal-count arc continuation: reuse the last realized molecular graph.

Compare independent neural reconstruction to two continuation policies at
the same per-step graph-search budget. Both policies start from the same
generated t=0 graph. Graph continuation keeps its atom inventory fixed; this
is a deliberate limitation, not a hidden interpolation constraint.
"""
from __future__ import annotations
import argparse,time
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel,delayed,parallel_config
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from rdkit import Chem
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,typed_graph,molecule
from conditional_node_field_graph_generator.experiments.molecular_arc_interpolation import progress
from conditional_node_field_graph_generator.experiments.molecular_interpolated_conditions import relative,cosine
from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import initialize_model
from conditional_node_field_graph_generator.conditional_node_field_generator import ConditionalNodeFieldModule

def adaptive_reencode(ev,atoms,adj,z,q,budget,seed):
    from conditional_node_field_graph_generator.reencoding import reencode_adjacency
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import GRAPH_WEIGHT,FEASIBILITY_WEIGHT
    current=ev.raw.graph_kernel.transform([typed_graph(atoms,adj)]).toarray()[0]
    residual=relative(current,q)
    # When residual is large, graph-level movement should dominate. A small
    # smoothness preference remains; it increases as conditioning improves.
    node_weight=.1/(1.+4.*residual)
    scale=np.sqrt(node_weight);norm=np.linalg.norm(q)
    def encode(batch):
        node=ev.encode_batch(atoms,batch,graph=False)[0]*scale
        vectors=ev.raw.graph_kernel.transform([typed_graph(atoms,b) for b in batch]).toarray()/norm
        vectors=np.c_[vectors,np.sqrt(ev.violations(atoms,batch)/len(atoms))]
        return node,vectors
    weights=np.r_[np.full(len(q),.5*GRAPH_WEIGHT),FEASIBILITY_WEIGHT]
    result=reencode_adjacency(adj,z*scale,encode,validity=lambda x:molecule(atoms,x,allow_aromatic=True) is not None,
        condition_target=np.r_[q/norm,0.],condition_weight=float(weights.sum()),condition_feature_weights=weights,
        allow_node_reassignment=True,reassignment_groups=atoms,preserve_edge_labels=False,
        edge_label_values=[1,2,3],max_evaluations=budget,max_iterations=20,beam_width=2,
        batch_size=32,neighbors_per_state=32,seed=seed)
    return result.adjacency,result.evaluated,node_weight

def process(start,conditions,variant,source,scaler_path,budget,seed):
    from conditional_node_field_graph_generator.experiments.molecular_nsppk_worker import _EVAL_MODEL as ev
    torch.set_num_threads(1)
    atoms=np.asarray(start['atoms'],int);adj=np.asarray(start['adjacency'],int)
    rows=[dict(start,generator=variant)]
    field=None
    if variant in ('warm_joint_field','warm_joint_adaptive'):
        with Path(scaler_path).open('rb') as f:xs,ys,signature=load_trusted_artifact(f)
        source=Path(source)
        sd=torch.load(source/'proposal_aware.pt',map_location='cpu',weights_only=True)
        if bytes(signature)!=bytes(sd.pop('proposal_scaler_signature')):raise ValueError("Scaler mismatch")
        base=torch.load(next((source/'field').glob('**/last.ckpt')),map_location='cpu',weights_only=False)
        config=dict(base['hyper_parameters']);config['normalize_node_inputs']=False
        field=ConditionalNodeFieldModule(**config);field.load_state_dict(sd,strict=True);field.eval()
        cap=field.number_of_rows_per_example;idx=np.arange(32,field.input_feature_dimension)
    aa=np.asarray(conditions[0]['q']);bb=np.asarray(conditions[-1]['q'])
    for c in conditions[1:]:
        q=np.asarray(c['q']);n,e=c['n'],c['e']
        assert len(atoms)==n and np.count_nonzero(np.triu(adj,1))==e
        raw=ev.raw.node_kernel.transform([typed_graph(atoms,adj)])[0].toarray().astype(float)
        z=ev.node_scaler.transform(raw).astype(np.float32)
        if field is not None:
            x=np.zeros((1,cap,raw.shape[1]),np.float32);x[0,:n]=xs.transform(raw)
            mask=torch.as_tensor(np.arange(cap)[None]<n);cond=torch.as_tensor(ys.transform(np.r_[q,n,e][None]),dtype=torch.float32)
            root=ev.raw.node_kernel.graph_projection(q[None])[0]
            goal=torch.as_tensor((root*xs.scale_[idx]+n*xs.min_[idx])[None],dtype=torch.float32)
            u=field.generate(cond,total_steps=5,initial_embeddings=torch.as_tensor(x),initial_node_mask=mask,
                             refinement_step_size=.01,refinement_noise_scale=0.,additive_feature_indices=idx,additive_sum_target=goal)
            z=ev.node_scaler.transform(xs.inverse_transform(u.detach().numpy()[0,:n])).astype(np.float32)
        method='graph_raw_only_feasibility' if field is None else 'graph_raw_plus_feasibility'
        if variant=='warm_joint_adaptive':new,count,node_weight=adaptive_reencode(ev,atoms,adj,z,q,budget,seed+c['step'])
        else:new,count=ev.refine(atoms,adj,z,q,method,budget,seed+c['step']);node_weight=None
        mol=molecule(atoms,new)
        r={k:v for k,v in c.items() if k!='q'};r.update(generator=variant,draw=start['draw'],valid=False,novel=False,smiles=None,node_weight=node_weight)
        if mol is None:
            # Invalid move cannot replace the current realized molecule.
            new=adj;mol=molecule(atoms,new)
        if mol is not None:
            adj=np.asarray(new);v=ev.raw.graph_kernel.transform([typed_graph(atoms,adj)]).toarray()[0]
            hat,off=progress(v,aa,bb);s=Chem.MolToSmiles(mol,isomericSmiles=False)
            r.update(valid=True,novel=s not in ev.train_smiles,smiles=s,cosine=cosine(v,q),relative_l2=relative(v,q),
                     realized_progress=hat,off_plane=off,endpoint_a_l2=relative(v,aa),endpoint_b_l2=relative(v,bb),
                     realized_n=len(atoms),realized_e=int(np.count_nonzero(np.triu(adj,1))),actual_q=v.tolist(),
                     atoms=atoms.tolist(),adjacency=adj.tolist(),evaluated=int(count),violations=float(ev.violations(atoms,[adj])[0]))
        rows.append(r)
    return rows

def run(source,scalers,arc_results,out,budget,workers,existing=None):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    path=source/'evaluation-model.pkl';assert path.exists()
    d=read_json_gz(arc_results);m=d['metadata'];pairs=[p for p in m['pairs'] if p['same_counts']]
    ids={p['arc'] for p in pairs};conditions=[c for c in m['conditions'] if c['arc'] in ids]
    tasks=[]
    for arc in sorted(ids):
        cc=sorted([c for c in conditions if c['arc']==arc],key=lambda r:r['step'])
        for draw in range(m['draws']):
            r=next(r for r in d['rows'] if r['arc']==arc and r['draw']==draw and r['step']==0 and r['generator']=='sequential_joint_5')
            assert r['valid']
            for v in (('warm_joint_adaptive',) if existing else ('warm_graph_only','warm_joint_field')):
                tasks.append((r,cc,v,source,scalers,budget,914+arc*100+draw))
    rows=[];now=time.perf_counter()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=workers,initializer=initialize_model,initargs=(str(path.resolve()),),batch_size=1,return_as='generator_unordered')(
            delayed(process)(*task) for task in tasks)
        for i,rs in enumerate(stream,1):
            rows.extend(rs);print(f"Arc continuation trajectories {i}/{len(tasks)} in {time.perf_counter()-now:.1f}s",flush=True)
    # Include the exact independent reference on the same paths, not
    # independent sampling only on an easier subset.
    if existing:
        rows += read_json_gz(existing)["rows"]
    else:
        rows += [r for r in d["rows"] if r["arc"] in ids and r["generator"]=="sequential_joint_5"]
    m=dict(m,pairs=pairs,conditions=conditions,method="Equal-N/E graph continuation and joint field feedback, fixed atom inventory")
    rows.sort(key=lambda r:(r['arc'],r['generator'],r['draw'],r['step']))
    write_json_gz(out/'arc-results.json.gz',dict(metadata=m,rows=rows))
    print(f"COMPLETE {len(rows)} paired continuation outcomes",flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','scalers','arc-results','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--budget',type=int,default=64);p.add_argument('--workers',type=int,default=5)
    p.add_argument('--existing',type=Path);a=p.parse_args();run(a.source,a.scalers,a.arc_results,a.out,a.budget,a.workers,a.existing)
