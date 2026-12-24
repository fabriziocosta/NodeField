"""Independent measurement of fixed artificial reverse-conditioning experiments."""
from __future__ import annotations
import argparse,json,time,ast
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import networkx as nx
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators
from conditional_node_field_graph_generator.cached_node_encoding import CachedLocalNodeEncoder
from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition,ArtificialGrammar
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import realized_parameters,PARAMETERS

def graph(r):
    g=nx.Graph();g.add_nodes_from((int(i),dict(label=int(l))) for i,l in r['nodes']);g.add_edges_from((int(u),int(v),dict(label=int(l))) for u,v,l in r['edges']);return g

def read_spec(s):
    p=Path(s['path']);d=json.loads(p.read_text());rows=[]
    if s.get('portfolio'):
        sel=d if isinstance(d,list) else d['rows']
        table=pd.read_csv(p.parent/'selected.csv')
        table=table[(table.pool==s['pool'])&(table.selector==s['selector'])&(table.proposals==8)]
        scoring=json.loads((p.parent/'scores.json').read_text())
        score_bundle=8*scoring['score_seconds']/scoring['candidate_count']
        seconds={(tuple(ast.literal_eval(r.condition)),int(r.replicate)):float(r.elapsed_seconds) for _,r in table.iterrows()}
        for r in sel:
            if r['pool']!=s['pool'] or r['selector']!=s['selector']:continue
            g=dict(r['record']);g['draw']=int(r['replicate']);g['seconds']=seconds[(tuple(g['condition'][:4]),g['draw'])]+score_bundle;g['time_scope']='8-proposal summed decoding + average batched ranking'
            g['portfolio_prediction']=r['prediction'];rows.append(g)
    else:
        d=d['rows'] if isinstance(d,dict) else d
        for r in d:
            if s.get('method') is None or r['method']==s['method']:
                rows.append(r['initial'] | {'draw':r['draw'],'seconds':r['seconds']} if s.get('initial_record') else r)
    if s.get('portfolio_parent'):
        parent=read_spec(s['portfolio_parent']);cost={(tuple(r['condition'][:4]),int(r['draw'])):r['seconds'] for r in parent}
        for row in rows:
            row['incremental_seconds']=row['seconds'];row['seconds']+=cost[(tuple(row['condition'][:4]),int(row['draw']))]
            row['time_scope']='8-proposal budget + existing-graph denoising'
    if len(rows)!=48:raise ValueError(f"{s['name']} has {len(rows)} records, expected 48")
    return rows

def bootstrap(a,b,rng):
    """Paired bootstrap across independent parameter classes, not draws."""
    a=a.set_index(['qkey','draw']);b=b.set_index(['qkey','draw']);ix=a.index.intersection(b.index)
    if len(ix)!=48:return None
    keys=sorted(set(k[0] for k in ix));metrics={}
    for metric in ('exact','error','judge_mae'):
        d=(b.loc[ix,metric].astype(float)-a.loc[ix,metric].astype(float)).groupby(level=0).mean().to_numpy()
        v=d[rng.integers(len(d),size=(5000,len(d)))].mean(1)
        metrics[metric]=dict(delta=float(d.mean()),low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)))
    return metrics

def run(manifest,data,out):
    torch.set_num_threads(2);data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    specs=json.loads(Path(manifest).read_text());records=[];params=[];compact=[]
    rep=load_trusted_artifact(open(data/'representation.pkl','rb'));encoder=CachedLocalNodeEncoder(rep)
    judge=load_node_estimators([data/'node_set_condition_judge'/'estimator_916.pt'])[0]
    for s in specs:
        rs=read_spec(s);gs=[graph(r) for r in rs];groups=defaultdict(list)
        for i,g in enumerate(gs):groups[len(g)].append(i)
        predictions={}
        for n,ix in groups.items():
            x=torch.as_tensor(np.asarray(encoder([gs[i] for i in ix])));m=torch.ones(x.shape[:2],dtype=torch.bool)
            with torch.no_grad():p=judge(x,m).numpy()
            predictions.update(zip(ix,p))
        for i,(r,g) in enumerate(zip(rs,gs)):
            c=ArtificialCondition.from_vector(r['condition'][:4]);err=ArtificialGrammar(c).error(g);actual=realized_parameters(g)
            prev=r.get('error',r.get('grammar_error'))
            if prev is None or abs(float(err.total)-float(prev))>1e-8 or bool(err.valid)!=bool(r['exact_class']):raise AssertionError(f"Independent checker disagrees: {s['name']}, {r['condition']}")
            valid=len(g)==c.node_count and g.number_of_edges()==c.edge_count and nx.is_connected(g);q=np.asarray(c.vector[:4])
            if not valid:raise AssertionError('Invalid graph in final comparison')
            rec=dict(method=s['name'],scope=s['scope'],qkey=','.join(map(str,q)),draw=int(r['draw']),exact=bool(err.valid),error=float(err.total),
                     valid=valid,judge_mae=float(np.mean(np.abs(predictions[i]-q))),seconds=float(r['seconds']),
                     node_count=len(g),edge_count=g.number_of_edges(),
                     evaluated=0 if 'reverse_evals' in r else r.get('evaluated',0),
                     refinement_solves=r.get('evaluated',0) if 'reverse_evals' in r else 0,
                     reverse_calls=r.get('reverse_evals',0),screened=r.get('screened_encodes',r.get('screened',0)),archive=r.get('archive_candidates',0),
                     time_scope=r.get('time_scope','single proposal measured decode/refinement'),
                     incremental_seconds=r.get('incremental_seconds',0.))
            records.append(rec)
            compact.append(dict(rec,condition=q.tolist(),nodes=r['nodes'],edges=r['edges'],realized=actual,judge_prediction=predictions[i].tolist()))
            for pname,target in zip(PARAMETERS,q):
                v=actual[pname];ls=actual['arm_lengths'] if pname=='ray_length' else None
                measurable=v is not None
                exact=bool(measurable and (all(a==target for a in ls) if ls is not None else v==target))
                ae=float(np.mean([abs(a-target) for a in ls])) if ls else (float(abs(v-target)) if measurable else None)
                params.append(dict(method=s['name'],scope=s['scope'],parameter=pname,qkey=rec['qkey'],draw=rec['draw'],target=float(target),actual=float(v) if measurable else None,measurable=measurable,exact=exact,absolute_error=ae))
    frame=pd.DataFrame(records);pm=pd.DataFrame(params)
    summary=frame.groupby(['scope','method'],sort=False).agg(draws=('exact','size'),exact=('exact','sum'),mean_checker_error=('error','mean'),independent_reverse_mae=('judge_mae','mean'),valid=('valid','sum'),median_seconds=('seconds','median'),mean_search_full_evals=('evaluated','mean'),mean_refinement_solves=('refinement_solves','mean'),mean_denoiser_reverse_calls=('reverse_calls','mean'),mean_screened_encodes=('screened','mean'),mean_archive=('archive','mean'),median_incremental_seconds=('incremental_seconds','median'),time_scope=('time_scope','first')).reset_index()
    ps=[]
    for (s,m,p),rs in pm.groupby(['scope','method','parameter'],sort=False):
        obs=rs[rs.measurable]
        ps.append(dict(scope=s,method=m,parameter=p,coverage=float(rs.measurable.mean()),exact_rate=float(rs.exact.mean()),
                       mae=float(obs.absolute_error.mean()) if len(obs) else None,pearson=float(obs.target.corr(obs.actual)) if len(obs)>1 and obs.actual.nunique()>1 and obs.target.nunique()>1 else None))
    pairs=[];rng=np.random.default_rng(182)
    for s in specs:
        if not s.get('baseline'):continue
        a=frame[frame.method==s['baseline']];b=frame[frame.method==s['name']]
        result=bootstrap(a,b,rng)
        if result:
            for metric,v in result.items():pairs.append(dict(baseline=s['baseline'],method=s['name'],metric=metric,**v))
    summary.to_csv(out/'fresh_summary.csv',index=False);pd.DataFrame(ps).to_csv(out/'fresh_parameters.csv',index=False);pd.DataFrame(pairs).to_csv(out/'fresh_paired.csv',index=False)
    # Compact graph examples and all selected actual graph records, no raw
    # training data or large checkpoints distributed in the report.
    (out/'fresh_graphs.json').write_text(json.dumps(compact,allow_nan=False,separators=(',',':')))
    (out/'fresh_verification.json').write_text(json.dumps(dict(methods=len(specs),graphs=len(records),all_valid=True,checker_matches=True,judge_train_only=True,seconds=time.perf_counter()-start),indent=2))
    print(summary.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.manifest,a.data,a.out)
