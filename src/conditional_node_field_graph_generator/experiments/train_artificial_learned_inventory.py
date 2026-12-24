"""Fit generic learned inventory using training records only, never graph checker."""
import argparse,json
from pathlib import Path
import numpy as np
from joblib import dump
from conditional_node_field_graph_generator.learned_inventory import LearnedLabelInventory

def run(data):
    train=np.load(data/'training.npz')
    model=LearnedLabelInventory().fit(train['q'],train['labels'],train['mask'],train['edge_types'],9,3)
    summary=dict(groups=model.groups,degree=model.degree,cv=model.cv,stable_groups=model.stable_groups,
                 pair_degree=model.pair_degree,pair_cv=model.pair_cv,stable_pairs=model.stable_pairs,allowed_edge_types=model.allowed_edge_types.tolist(),metrics={})
    for name in ('dev','classdev','heldout','fresh'):
        if not (data/f'{name}.npz').exists():continue
        d=np.load(data/f'{name}.npz');ok=[];pair=[]
        for q,l,m,n,e,a in zip(d['q'],d['labels'],d['mask'],d['n'],d['e'],d['edge_types']):
            g=model.label_group[l[m]];truth=np.bincount(g,minlength=len(model.groups))
            ok.append(np.array_equal(truth,model.predict_groups(q,n)))
            p={k:0 for k in model.pair_groups}
            for u,v in zip(*np.where(np.triu(a[:n,:n],1)>0)):p[tuple(sorted((g[u],g[v])))]+=1
            pair.append(p==model.predict_pairs(q,e))
        summary['metrics'][name]=dict(n=len(ok),exact_group_counts=float(np.mean(ok)),exact_pair_counts=float(np.mean(pair)))
    dump(model,data/'learned_inventory.pkl')
    (data/'learned_inventory.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);a=p.parse_args();run(a.data)
