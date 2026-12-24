"""Independent validity, candidate mask and raw NSPPK checks for ranker study."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import ROOT
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,molecule
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph


def validate(path):
    path=Path(path);payload=read_json_gz(path/'quality.json.gz');rows=payload['rows']
    with (path/'quality_packets.pkl').open('rb') as f:tasks=load_trusted_artifact(f)
    with (path/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    meta=payload['metadata'];initial=[r for r in rows if r['method']=='initial'];refined=[r for r in rows if r['method']=='graph_raw_plus_feasibility']
    assert len(initial)==len(tasks)*(len(meta['ks'])+1+bool(meta['teacher_k']))
    assert len(refined)==meta['refine_targets']*(len(meta['ks'])+1)
    assert len({(r['target_id'],r['variant'],r['method']) for r in rows})==len(rows)
    valid=[];graphs=[];restricted_checked=0;invalid=0
    for r in rows:
        p,variants,t,req,refine=tasks[r['target_id']];assert r['target_smiles']==t.smiles and t.smiles not in ev.train_smiles
        if not r['valid']:
            assert r['adjacency'] is None;invalid+=1;continue
        a=np.asarray(r['adjacency'],np.int8);atoms=np.asarray(r['atoms'],int);n=len(p['atoms']);u,v=np.triu_indices(n,1)
        assert np.array_equal(atoms,p['atoms']) and a.shape==(n,n) and np.array_equal(a,a.T) and np.all(np.diag(a)==0)
        assert len(atoms)==r['target_n'] and int(np.count_nonzero(a[u,v]))==p['required_edges']
        mol=molecule(atoms,a,allow_aromatic=True);assert mol is not None
        smi=Chem.MolToSmiles(mol,isomericSmiles=False);assert smi==r['smiles'] and bool(smi not in ev.train_smiles)==r['novel']
        keep=variants[r['variant']]['candidate_mask']
        if r['method']=='initial' and keep is not None and not r['fallback_used']:
            assert np.all(keep[a[u,v]>0]);restricted_checked+=1
        valid.append((r,p['q']));graphs.append(typed_graph(atoms,a))
    # The original fitted NSPPK implementation, not the fast candidate
    # encoder or the screening score, recomputes actual raw descriptors.
    errors=[]
    for start in range(0,len(graphs),32):
        g=graphs[start:start+32];a=ev.raw.graph_kernel.transform(g).toarray()
        for v,(r,q) in zip(a,valid[start:start+32]):
            c=float(np.dot(v,q)/(np.linalg.norm(v)*np.linalg.norm(q)));l2=float(np.linalg.norm(v-q)/np.linalg.norm(q))
            errors.append((abs(c-r['graph_cosine']),abs(l2-r['raw_relative_l2'])))
    maxerr=np.max(errors,axis=0);assert (maxerr<3e-6).all(),maxerr
    agreements=[]
    for r in initial:
        if r['variant']!='dense' or not r['valid']:continue
        p,variants,t,req,refine=tasks[r['target_id']];u,v=np.triu_indices(r['target_n'],1);a=np.asarray(r['adjacency']);chosen=a[u,v]>0
        for name,var in variants.items():
            if var['candidate_mask'] is None:continue
            keep=var['candidate_mask'];agreements.append(dict(target_id=r['target_id'],n=r['target_n'],bin=r['target_bin'],variant=name,dense_edges=int(chosen.sum()),candidate_pairs=int(keep.sum()),dense_solution_edge_recall=float(keep[chosen].mean()),dense_solution_entirely_retained=bool(keep[chosen].all())))
    pd.DataFrame(agreements).to_csv(path/'dense_solution_candidate_recall.csv',index=False)
    result=dict(total_rows=len(rows),valid_rows=len(valid),invalid_rows=invalid,initial_rows=len(initial),refined_rows=len(refined),
        exact_ne_all_valid=True,chemistry_rechecked=True,raw_cosine_l2_recomputed=True,heldout_identity_disjoint=True,restricted_initial_masks_checked=restricted_checked,
        max_cosine_error=float(maxerr[0]),max_raw_l2_error=float(maxerr[1]),novelty_rechecked=True)
    (path/'quality_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,default=ROOT/'pair_screening');validate(p.parse_args().path)
