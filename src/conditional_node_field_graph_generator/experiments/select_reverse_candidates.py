"""Select graph proposals with learned condition scores only, then evaluate.

A fixed candidate budget (multiple independent joint node fields) is an
alternative to long discrete rewiring searches. Selection consumes only
the actual graph, requested q and frozen train-only reverse/support models.
The recorded checker outcomes are read after the score-based choice.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import networkx as nx
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators,mean_node_map

def as_graph(r):
    g=nx.Graph();g.add_nodes_from((v,{'label':l}) for v,l in r['nodes']);g.add_edges_from((u,v,{'label':l}) for u,v,l in r['edges'])
    return g

def score_rows(rows,rep,models,graph_model,graph_support=None,node_support=None):
    torch.set_num_threads(2);encoder=CachedLocalNodeEncoder(rep);f=mean_node_map(models);std=models[0].q_std
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[len(r['nodes'])].append(i)
    out=[None]*len(rows)
    for size,indices in groups.items():
        for start in range(0,len(indices),64):
            sel=indices[start:start+64];g=[as_graph(rows[i]) for i in sel];q=np.array([rows[i]['condition'][:4] for i in sel],np.float32)
            x=torch.as_tensor(np.asarray(encoder(g)));m=torch.ones(x.shape[:2],dtype=torch.bool);qt=torch.from_numpy(q)
            with torch.no_grad():
                pred=f(x,m);ne=((pred-qt)/std).square().mean(1).numpy()
                ns=node_support.nonnegative_error(x,m,qt).numpy() if node_support else np.zeros(len(sel))
            gd=graph_model.predict_graphs(g) if graph_model else np.zeros_like(q)
            ge=graph_model.condition_error(gd,q) if graph_model else np.zeros(len(sel))
            # Support can exploit raw graph embedding already available in its
            # own fitted representation; its implementation handles batching.
            gs=graph_support.score_candidates(g,q) if graph_support else np.zeros(len(sel))
            for j,i in enumerate(sel):out[i]=dict(node_reverse=float(ne[j]),graph_reverse=float(ge[j]),graph_support=float(gs[j]),node_support=float(ns[j]),predicted=pred[j].tolist())
    return out,encoder.stats()

def run(data,paths,out,graph_model_path,graph_support_path,scale_path,node_support_path=None,block=8):
    data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    rows=[]
    for alias,path in paths:
        records=json.loads(Path(path).read_text())['rows']
        rows.extend(dict(r,source=alias,pool=alias+'/'+r['method']) for r in records)
    rep=load_trusted_artifact(open(data/'representation.pkl','rb'));models=load_node_estimators(sorted((data/'node_set_condition').glob('estimator_*.pt')))
    gm=load_trusted_artifact(open(graph_model_path,'rb'))
    gs=load_trusted_artifact(open(graph_support_path,'rb')) if graph_support_path else None
    if node_support_path:
        from conditional_node_field_graph_generator.experiments.train_node_set_support import load_support
        ns=load_support(node_support_path)
    else:ns=None
    scores,cache=score_rows(rows,rep,models,gm,gs,ns)
    scales=json.loads(Path(scale_path).read_text());scales=scales.get('fixed_score_scales',scales)
    # Explicit calibration frozen from the classdev-only diagnostic.
    # On fresh test, neither candidate outcomes nor fresh distribution change scales.
    nscale=float(scales['node_reverse']);gscale=float(scales['graph_reverse']);sscale=float(scales.get('support_error',1.))
    selectors={'first':lambda s:0.,
               'node':lambda s:s['node_reverse']/nscale,
               'graph':lambda s:s['graph_reverse']/gscale,
               'hybrid':lambda s:.5*s['node_reverse']/nscale+.5*s['graph_reverse']/gscale}
    if gs:
        selectors.update(graph_support=lambda s:s['graph_support']/sscale,
                         node_graph_support=lambda s:.25*s['node_reverse']/nscale+.75*s['graph_support']/sscale,
                         all_graph=lambda s:.4*s['node_reverse']/nscale+.4*s['graph_reverse']/gscale+.2*s['graph_support']/sscale)
    if ns:
        # Fixed bounded -log probability term; no outcomes used for calibration.
        selectors.update(node_support=lambda s:s['node_support'],
                         node_condition_support=lambda s:.5*s['node_reverse']/nscale+.5*s['node_support'],
                         hybrid_node_support=lambda s:.4*s['node_reverse']/nscale+.4*s['graph_reverse']/gscale+.2*s['node_support'])
    pools=defaultdict(list)
    for i,r in enumerate(rows):pools[(r['pool'],tuple(r['condition'][:4]),r['draw']//block)].append(i)
    selected=[];query_scores=[]
    for (pool,q,replicate),ix in sorted(pools.items()):
        ix=sorted(ix,key=lambda i:rows[i]['draw'])
        for k in sorted(set([1,min(2,block),min(4,block),block])):
            candidates=ix[:k]
            if len(candidates)<k:continue
            for name,score in selectors.items():
                # The selection function only receives prediction scores.
                j=min(candidates,key=lambda i:(score(scores[i]),rows[i]['draw']))
                # The outcome/checker fields are accessed exclusively below.
                result=rows[j];selected.append(dict(pool=pool,condition=q,replicate=replicate,proposals=k,selector=name,
                    selected_draw=int(result['draw']),exact=bool(result['exact_class']),error=float(result['error']),valid=bool(result['valid_graph']),
                    oracle_any_exact=any(rows[i]['exact_class'] for i in candidates),oracle_min_error=min(rows[i]['error'] for i in candidates),
                    elapsed_seconds=sum(rows[i]['seconds'] for i in candidates),**scores[j]))
                if k==block:
                    query_scores.append(dict(pool=pool,replicate=replicate,selector=name,proposals=k,record=result,prediction=scores[j]))
    df=pd.DataFrame(selected)
    summary=df.groupby(['pool','proposals','selector']).agg(requests=('exact','size'),exact=('exact','sum'),mean_error=('error','mean'),
        valid=('valid','mean'),oracle_exact=('oracle_any_exact','sum'),oracle_mean_error=('oracle_min_error','mean'),median_decode_seconds=('elapsed_seconds','median')).reset_index()
    summary.to_csv(out/'summary.csv',index=False);df.to_csv(out/'selected.csv',index=False)
    (out/'selected_graphs.json').write_text(json.dumps(query_scores,allow_nan=False))
    (out/'scores.json').write_text(json.dumps(dict(candidate_count=len(rows),cache=cache,score_seconds=time.perf_counter()-start,scales=scales,selectors=list(selectors)),indent=2))
    print(summary[summary.proposals==block].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--source',nargs=2,action='append',required=True,metavar=('ALIAS','GENERATION_JSON'))
    p.add_argument('--out',required=True);p.add_argument('--graph-model',required=True);p.add_argument('--graph-support');p.add_argument('--node-support');p.add_argument('--scales',required=True);p.add_argument('--block',type=int,default=8);a=p.parse_args()
    run(a.data,a.source,a.out,a.graph_model,a.graph_support,a.scales,a.node_support,a.block)
