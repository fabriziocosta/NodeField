"""Fixed distilled denoiser transfer to an existing selected graph portfolio.

Run classdev first; no hyperparameters are tuned. Use only visible existing
graphs and provided conditions, never the portfolio's stored checker score.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel,delayed,parallel_config
from conditional_node_field_graph_generator.experiments.evaluate_artificial_graph_denoiser import worker
from conditional_node_field_graph_generator.experiments.artificial_joint_metrics import flatten_parameter_records

def evaluate(a):
    raw=json.loads(a.initial_results.read_text())
    rows=[r for r in raw if r['pool']=='diverse/noise_project_015' and r['selector']=='all_graph']
    assert len(rows)==48,len(rows)
    conditions=sorted(set(tuple(r['record']['condition'][:4]) for r in rows))
    specs=[]
    for r in rows:
        record=r['record'];q=np.array(record['condition'][:4],dtype=np.float32);i=conditions.index(tuple(q));draw=r['replicate']
        # Restrict the record to observable graph categories and connectivity.
        specs.append(((None,q,i,draw),{'nodes':record['nodes'],'edges':record['edges']}))
    assert len({(s[0][2],s[0][3]) for s in specs})==48
    start=time.perf_counter()
    with parallel_config(backend='loky',inner_max_num_threads=1):
        rr=Parallel(n_jobs=a.workers,batch_size=1)(delayed(worker)(spec,a.data/'representation.pkl',[a.denoiser],a.judge,a.independent,[0.],[2],record) for spec,record in specs)
    result=[r for batch in rr for r in batch]
    for r in result:r['heldout']=a.split=='fresh'
    d=pd.DataFrame(result)
    summary=d.groupby('method').agg(draws=('sample','size'),exact=('exact_class','mean'),grammar_error=('grammar_error','mean'),reverse_score=('reverse_score','mean'),judge_mae=('judge_mae','mean'),independent_mae=('independent_mae','mean'),accepted=('accepted','mean'),evaluated=('evaluated','mean'),reverse_evals=('reverse_evals','mean'),median_seconds=('seconds','median')).reset_index()
    a.output.mkdir(parents=True,exist_ok=True);summary.to_csv(a.output/'summary.csv',index=False)
    flat,params=flatten_parameter_records(result);flat.to_csv(a.output/'parameter_rows.csv',index=False);params.to_csv(a.output/'parameter_summary.csv',index=False)
    (a.output/'results.json').write_text(json.dumps(dict(split=a.split,rows=result),allow_nan=False))
    print(summary.to_string(index=False),flush=True);print('wall seconds',time.perf_counter()-start)

if __name__=='__main__':
    r=Path('.artifacts/artificial_joint_set/factorial_reverse');p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial-results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['classdev','fresh'],required=True)
    p.add_argument('--data',type=Path,default=r);p.add_argument('--denoiser',type=Path,default=r/'graph_denoising/distilled_step800.pt')
    p.add_argument('--judge',type=Path,default=r/'node_set_condition_judge/estimator_916.pt');p.add_argument('--independent',type=Path,nargs='+',default=[r/'node_set_condition/estimator_914.pt',r/'node_set_condition/estimator_915.pt']);p.add_argument('--workers',type=int,default=3)
    evaluate(p.parse_args())
