"""Post-generation held-out correspondence of full raw root allocations."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import typed_graph

def run(source,dest):
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    with (source/'proposal-packets.pkl').open('rb') as f:d=load_trusted_artifact(f)
    with (source/'evaluation-model.pkl').open('rb') as f:ev=load_trusted_artifact(f)
    targets={};records=[]
    for p,t,r in d['tasks']:
        if 'raw_root_allocation' not in p:continue
        i=r['target_id']
        if i not in targets:
            targets[i]=ev.raw.node_kernel.root_kernel.transform([typed_graph(t.atoms,t.adjacency)])[0].toarray().astype(float)
        true=targets[i];pred=np.asarray(p['raw_root_allocation'],float);q=np.asarray(p['q'])
        cost=np.maximum(0.,(pred*pred).sum(1)[:,None]+(true*true).sum(1)[None,:]-2*pred@true.T)
        a,b=linear_sum_assignment(cost);matched=true[b];x=pred[a]
        positive=x>1e-5;near_integer=np.abs(x-np.rint(x))<1e-4
        records.append(dict(variant=r['variant'],target_id=i,draw=r['draw'],
           raw_root_set_relative_l2=float(np.linalg.norm(x-matched)/np.linalg.norm(matched)),
           raw_sum_relative_l2=float(np.linalg.norm(pred.sum(0)-q)/np.linalg.norm(q)),
           fractional_positive_fraction=float((positive&~near_integer).sum()/max(1,positive.sum())),
           zero_query_support_violations=int((pred[:,q==0]>1e-6).sum())))
    df=pd.DataFrame(records);assert len(df)
    df.to_csv(dest/'raw_root_allocation_diagnostic.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    stats=df.groupby('variant').mean(numeric_only=True).drop(columns=['target_id','draw']).reset_index()
    stats.to_csv(dest/'raw_root_allocation_summary.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(stats.round(7).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--dest',required=True,type=Path)
    a=p.parse_args();run(a.source,a.dest)
