"""Classdev-only postselection score study, no fresh/test candidate access."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits
import torch
from conditional_node_field_graph_generator.nsppk_graph_embedding import load_predictor
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators,mean_node_map
from conditional_node_field_graph_generator.experiments.artificial_joint_set_reconstruction import encode_from_representation
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph
from conditional_node_field_graph_generator.experiments.evaluate_artificial_reverse_condition import pair_accuracy


def run(data,archive,reverse,out,workers=2):
    start=time.perf_counter();data=Path(data);reverse=Path(reverse);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    classes=set(map(tuple,np.unique(np.load(data/'classdev.npz')['q'],axis=0)))
    rows=json.loads(Path(archive).read_text())['rows'];entries=[];seen=set()
    for r in rows:
        if r.get('split')!='classdev' or r.get('stage') not in (None,'final') or not r.get('nodes'):continue
        q=tuple(r['condition'][:4]);assert q in classes
        key=json.dumps([q,r['draw'],r['nodes'],r['edges']],sort_keys=True)
        if key in seen:continue
        seen.add(key);g=nx.Graph();g.add_nodes_from((int(u),{'label':int(l)}) for u,l in r['nodes']);g.add_edges_from((int(u),int(v),{'label':int(t)}) for u,v,t in r['edges']);entries.append((g,q,r))
    print('unique classdev final candidates',len(entries),flush=True)
    model_paths=sorted((data/'node_set_condition').glob('estimator_*.pt'));assert model_paths
    torch.set_num_threads(workers);models=load_node_estimators([str(p) for p in model_paths]);nodef=mean_node_map(models)
    with (data/'representation.pkl').open('rb') as f:rep=load_trusted_artifact(f)
    with (reverse/'support.pkl').open('rb') as f:support=load_trusted_artifact(f)
    graph=load_predictor(reverse/'model_cached.pkl' if (reverse/'model_cached.pkl').exists() else reverse/'model.pkl')
    groups=defaultdict(list)
    for i,(g,_,_) in enumerate(entries):groups[len(g)].append(i)
    npred=np.zeros((len(entries),4),float)
    with torch.no_grad(),threadpool_limits(limits=workers):
        for n,idx in groups.items():
            for j in range(0,len(idx),64):
                ix=idx[j:j+64];gs=[entries[k][0] for k in ix];x=torch.as_tensor(encode_from_representation(rep,gs),dtype=torch.float32);mask=torch.ones(x.shape[:2],dtype=torch.bool);npred[ix]=nodef(x,mask).numpy()
        gx=[];sup=[]
        for j in range(0,len(entries),64):
            chunk=entries[j:j+64];gs=[r[0] for r in chunk];q=np.asarray([r[1] for r in chunk],float);x=graph.embed(gs);gx.extend(graph.score_candidates(gs,q,actual_descriptor=x));sup.extend(support.score_candidates(gs,q,actual_descriptor=x))
    q=np.asarray([r[1] for r in entries],float);node_scale=models[0].q_std.numpy();ns=((npred-q)/node_scale).astype(float);ns=np.mean(ns**2,axis=1)
    records=[]
    for i,(g,v,r) in enumerate(entries):
        actual=score_graph(v,g)
        rec=dict(condition_key=str(tuple(v)),draw=r['draw'],method=r['method'],grammar_error=actual['grammar_error'],exact_class=actual['exact_class'],node_reverse=float(ns[i]),graph_reverse=float(gx[i]),support_error=float(sup[i]),source_index=i)
        rec['all_measurable']=all(p['measurable'] for p in actual['parameters'].values());rec['parameter_mae']=float(np.mean([p['absolute_error'] for p in actual['parameters'].values()])) if rec['all_measurable'] else None
        records.append(rec)
    f=pd.DataFrame(records);terms=['node_reverse','graph_reverse','support_error'];scale={k:max(float(f[k].median()),1e-9) for k in terms}
    # All score calibration and optional weight selection use classdev only.
    # The held-out/fresh reconstruction candidate sets are never read here.
    choices={k:{k:1.} for k in terms}
    for a,b in [('node_reverse','support_error'),('node_reverse','graph_reverse'),('graph_reverse','support_error')]:
        for w in (.25,.5,.75):choices[f'{a}_{w:g}+{b}_{1-w:g}']={a:w,b:1-w}
    choices['equal_three']={k:1/3 for k in terms}
    metrics=[];selection=[]
    for name,weights in choices.items():
        score=sum(w*f[k]/scale[k] for k,w in weights.items());f[name+'_selection']=score
        g=f.loc[f.groupby(['condition_key','draw'])[name+'_selection'].idxmin()]
        p=pair_accuracy(f,name+'_selection','grammar_error',('condition_key','draw'));s=float(spearmanr(f.grammar_error,score).statistic)
        metrics.append(dict(score=name,weights=json.dumps(weights),grammar_spearman=s,pair_count=p['pairs'],pair_accuracy=p['accuracy'],selected=len(g),selected_exact_rate=float(g.exact_class.mean()),selected_mean_error=float(g.grammar_error.mean()),selected_all_measurable_rate=float(g.all_measurable.mean()),selected_parameter_mae_measurable=float(g.parameter_mae.mean())))
        selection.extend(dict(score=name,**r) for r in g[['condition_key','draw','method','grammar_error','exact_class','source_index']].to_dict('records'))
    # Explicit checker oracle bound is evaluation only, never a candidate score.
    bound=f.loc[f.groupby(['condition_key','draw']).grammar_error.idxmin()]
    table=pd.DataFrame(metrics).sort_values(['selected_exact_rate','selected_mean_error'],ascending=[False,True]);table.to_csv(out/'classdev-score-selection.csv',index=False);f.to_csv(out/'classdev-candidate-scores.csv',index=False);pd.DataFrame(selection).to_csv(out/'classdev-selected.csv',index=False)
    best=table.iloc[0].to_dict();report=dict(rows=len(f),conditions=len(classes),requests=len(bound),fixed_score_scales=scale,best_classdev=best,oracle_upper_bound_exact_rate=float(bound.exact_class.mean()),oracle_mean_error=float(bound.grammar_error.mean()),elapsed_seconds=time.perf_counter()-start,no_heldout_or_fresh_read=True)
    (out/'classdev-selection-summary.json').write_text(json.dumps(report,indent=2)+'\n');print(table.round(4).to_string(index=False),flush=True);print('COMPLETE',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/factorial_reverse'));p.add_argument('--archive',type=Path,default=Path('.artifacts/artificial_joint_set/factorial_reverse/reverse_classdev/generation.json'));p.add_argument('--reverse',type=Path,default=Path('.artifacts/artificial_joint_set/reverse_condition_factorial'));p.add_argument('--out',type=Path,default=Path('.artifacts/artificial_joint_set/reverse_condition_factorial/classdev_selection'));p.add_argument('--workers',type=int,default=2);a=p.parse_args();run(a.data,a.archive,a.reverse,a.out,a.workers)
