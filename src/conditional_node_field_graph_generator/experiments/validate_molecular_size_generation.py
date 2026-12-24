"""Independent reference-kernel and chemistry checks of size-expanded generation."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from rdkit import Chem
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule,read_json_gz

def validate(root):
    root=Path(root);d=read_json_gz(root/'generation.json.gz');rows=d['rows']
    with (root/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    targets={s:parse_large(s) for s in {r['target_smiles'] for r in rows}}
    qs={s:ev.raw.graph_kernel.transform([typed_graph(t.atoms,t.adjacency)]).toarray()[0] for s,t in targets.items()}
    valid=0;max_cos=0.;max_l2=0.;seen=set();st=time.perf_counter();checks=[]
    for r in rows:
        key=(r['target_id'],r['draw'],r['variant'],r['method']);assert key not in seen;seen.add(key)
        if not r['valid']:
            assert r['adjacency'] is None and r['smiles'] is None;continue
        atoms=np.array(r['atoms'],int);a=np.array(r['adjacency'],int);m=molecule(atoms,a,allow_aromatic=True);assert m is not None
        s=Chem.MolToSmiles(m,isomericSmiles=False);assert s==r['smiles'];assert bool(s not in ev.train_smiles)==r['novel']
        raw=ev.raw.graph_kernel.transform([typed_graph(atoms,a)]).toarray()[0].astype(np.float64);q=qs[r['target_smiles']].astype(np.float64)
        n=int(q[0]);e=int(q[1]/2);assert len(atoms)==n==r['realized_n'] and int(raw[0])==n
        assert int(raw[1]/2)==e==r['realized_edges']
        c=float(raw@q/(np.linalg.norm(raw)*np.linalg.norm(q)));l=float(np.linalg.norm(raw-q)/np.linalg.norm(q));max_cos=max(max_cos,abs(c-r['graph_cosine']));max_l2=max(max_l2,abs(l-r['raw_relative_l2']))
        valid+=1;checks.append((r['target_id'],r['method'],c,l))
    assert max_cos<2e-6 and max_l2<2e-6,(max_cos,max_l2)
    summary=dict(requests=len(rows),valid=valid,verified_chemistry=True,verified_novelty_union=True,verified_exact_ne=True,reference_graph_kernel=True,max_cosine_error=max_cos,max_relative_l2_error=max_l2,seconds=time.perf_counter()-st)
    (root/'validation.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='+');a=p.parse_args()
    for r in a.root:validate(r)
