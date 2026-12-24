"""Frozen reverse predictor on actual generated, potentially malformed graphs.

No generated candidate is used for fitting or model selection here. Realized
motif parameters are evaluated only when independently measurable; invalid
motifs are not assigned requested labels. Compare reverse feedback to exact
class discrepancy only after reconstruction.
"""
from __future__ import annotations
import argparse,json,time,collections
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import spearmanr
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from threadpoolctl import threadpool_limits
from conditional_node_field_graph_generator.nsppk_graph_embedding import load_predictor
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import score_graph
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import PARAMETERS


def load_archives(paths):
    seen=set();out=[]
    for path in paths:
        path=Path(path);m=json.loads(path.read_text())
        for r in m['rows']:
            if not r.get('heldout',False) or not r.get('nodes'):continue
            q=list(r['condition'][:4]);key=json.dumps([q,r['nodes'],r['edges']],sort_keys=True)
            if key in seen:continue
            seen.add(key);g=nx.Graph();g.add_nodes_from((int(u),{'label':int(t)}) for u,t in r['nodes']);g.add_edges_from((int(u),int(v),{'label':int(t)}) for u,v,t in r['edges'])
            out.append((g,q,r,path.parent.name))
    return out


def corr(x,y,rank=False):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:return None
    return float(spearmanr(x,y).statistic if rank else np.corrcoef(x,y)[0,1])


def pair_accuracy(frame,score,target='grammar_error',groups=('condition_key',)):
    result=[]
    for _,g in frame.groupby(list(groups),sort=False):
        a=g[score].to_numpy();b=g[target].to_numpy()
        i,j=np.triu_indices(len(a),1);keep=(b[i]!=b[j])&np.isfinite(a[i])&np.isfinite(a[j])
        d=np.sign(a[i[keep]]-a[j[keep]]);t=np.sign(b[i[keep]]-b[j[keep]]);result.extend(((d==t)+.5*(d==0)).tolist())
    return dict(pairs=len(result),accuracy=float(np.mean(result)) if result else None)


def run(reverse,archives,out=None,support=True,workers=2):
    start=time.perf_counter();reverse=Path(reverse);out=Path(out or reverse/'generated_diagnostics');out.mkdir(parents=True,exist_ok=True)
    model=load_predictor(reverse/'model.pkl');smodel=None
    if support and (reverse/'support.pkl').exists():
        with (reverse/'support.pkl').open('rb') as f:smodel=load_trusted_artifact(f)
    entries=load_archives(archives);print('actual unique heldout generated graphs',len(entries),flush=True)
    rows=[]
    with threadpool_limits(limits=workers):
        for i in range(0,len(entries),128):
            batch=entries[i:i+128];gs=[e[0] for e in batch];q=np.asarray([e[1] for e in batch],float);x=model.embed(gs);p=model.predict_embeddings(x);err=model.condition_error(p,q)
            s=smodel.score_candidates(gs,q,actual_descriptor=x) if smodel else np.full(len(gs),np.nan)
            for j,(g,v,r,archive) in enumerate(batch):
                actual=score_graph(v,g);m=dict(archive=archive,method=r['method'],seed=r.get('seed',0),sample=r.get('sample',0),condition_key=str(tuple(v)),grammar_error=actual['grammar_error'],exact_class=actual['exact_class'],reverse_score=float(err[j]),support_error=float(s[j]),all_parameters_measurable=all(p['measurable'] for p in actual['parameters'].values()))
                for k,pp in actual['parameters'].items():
                    z=PARAMETERS.index(k);m[f'requested_{k}']=pp['requested'];m[f'actual_{k}']=pp['realized'];m[f'predicted_{k}']=float(p[j,z]);m[f'measurable_{k}']=pp['measurable'];m[f'actual_error_{k}']=pp['absolute_error']
                m['parameter_mae']=float(np.mean([v['absolute_error'] for v in actual['parameters'].values()])) if m['all_parameters_measurable'] else np.nan
                rows.append(m)
    f=pd.DataFrame(rows);f.to_csv(out/'generated_predictions.csv',index=False)
    param=[]
    for k in PARAMETERS:
        g=f[f[f'measurable_{k}']];y=g[f'actual_{k}'].to_numpy();p=g[f'predicted_{k}'].to_numpy();q=g[f'requested_{k}'].to_numpy()
        param.append(dict(parameter=k,graphs=len(f),measurable=len(g),coverage=len(g)/len(f),reverse_mae_to_actual=float(np.mean(abs(p-y))),request_mae_to_actual=float(np.mean(abs(q-y))),reverse_pearson_actual=corr(y,p),reverse_spearman_actual=corr(y,p,True),requested_pearson_actual=corr(y,q)))
    pd.DataFrame(param).to_csv(out/'generated_parameter_metrics.csv',index=False)
    report=dict(rows=len(f),all_measurable=int(f.all_parameters_measurable.sum()),exact_valid=int(f.exact_class.sum()),archives=list(map(str,archives)),parameter_metrics=param)
    for term in ['reverse_score']+(['support_error'] if smodel else []):
        report[term]=dict(grammar_spearman=corr(f.grammar_error,f[term],True),parameter_mae_spearman=corr(f.loc[f.all_parameters_measurable,'parameter_mae'],f.loc[f.all_parameters_measurable,term],True),within_condition_pair_ranking=pair_accuracy(f,term),within_condition_parameter_ranking=pair_accuracy(f[f.all_parameters_measurable],term,'parameter_mae'))
    report['seconds']=time.perf_counter()-start
    (out/'generated_summary.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reverse',type=Path,required=True);p.add_argument('--archives',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--workers',type=int,default=2);p.add_argument('--no-support',action='store_true');a=p.parse_args();run(a.reverse,a.archives,a.out,not a.no_support,a.workers)
