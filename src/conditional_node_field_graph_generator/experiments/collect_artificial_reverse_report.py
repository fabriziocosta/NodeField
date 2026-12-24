"""Collect compact reproducible experimental report tables (no large checkpoints)."""
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from conditional_node_field_graph_generator.experiments.artificial_reverse_reconstruction import load_node_estimators,mean_node_map
from conditional_node_field_graph_generator.experiments.summarize_artificial_reverse_mapping import run as summarize

def collect(base,out):
    base,out=Path(base),Path(out);out.mkdir(parents=True,exist_ok=True);multi=base.parent/'factorial_multiscale'
    for source,name in [
        (base/'metadata.json','factorial_metadata.json'),(base/'learned_inventory.json','learned_inventory.json'),
        (base/'cached_node_encoding.json','cached_node_encoding.json'),(base/'cached_reverse_search.json','cached_reverse_search.json'),
        (base/'node_set_support/summary.json','node_set_support_summary.json'),(base/'node_set_flow/summary.json','node_set_flow_summary.json'),
        (base/'models_learned_slots/training_summary.json','learned_slots_training.json'),(multi/'models_whole/training_summary.json','multiscale_training.json'),
        (base/'multistart_fresh_selection_diverse/scores.json','portfolio_scoring.json'),
        (base/'multistart_historical_selection/summary.csv','historical_fixed_portfolio.csv'),
        (base/'refine_selected_classdev_generic/summary.json','archive_selected_whole_negative.json'),
        (base/'refine_selected_classdev_pairs/summary.json','archive_selected_pairs_negative.json')]:
        if source.exists():shutil.copyfile(source,out/name)
    # Fixed reference examples for visualization only, never used to
    # generate or select any prediction.
    fd=np.load(base/'fresh.npz');_,first=np.unique(fd['q'],axis=0,return_index=True);reference=[]
    for i in first:
        n=int(fd['n'][i]);q=list(map(int,fd['q'][i]));a=fd['edge_types'][i,:n,:n]
        reference.append(dict(method='Reference (evaluation only)',qkey=','.join(map(str,q)),draw=0,condition=q,
                              exact=True,error=0.,nodes=[[v,int(l)] for v,l in enumerate(fd['labels'][i,:n])],
                              edges=[[int(u),int(v),int(a[u,v])-1] for u,v in zip(*np.where(np.triu(a,1)>0))]))
    (out/'fresh_reference_graphs.json').write_text(json.dumps(reference,separators=(',',':')))
    torch.set_num_threads(2);rows=[]
    lin=json.loads((base/'node_set_condition_linear/summary.json').read_text())['fresh']
    def append(name,mae,r,exact):
        rows.append(dict(model=name,cycle_mae=mae[0],path_mae=mae[1],rays_mae=mae[2],arm_mae=mae[3],
                         cycle_pearson=r[0],path_pearson=r[1],rays_pearson=r[2],arm_pearson=r[3],all_rounded_exact=exact))
    append('Learned linear sum + count',lin['mae'],lin['pearson'],lin['all_rounded_exact'])
    for name,root,paths in [
        ('DeepSets (no attention)',base,sorted((base/'node_set_condition_deepsets').glob('estimator_*.pt'))),
        ('Attention ensemble',base,sorted((base/'node_set_condition').glob('estimator_*.pt'))),
        ('Independent judge',base,sorted((base/'node_set_condition_judge').glob('estimator_*.pt'))),
        ('Multiscale 96D ensemble',multi,sorted((multi/'node_set_condition').glob('estimator_*.pt')))]:
        d=np.load(root/'fresh.npz');x=torch.from_numpy(d['x']);m=torch.from_numpy(d['mask']);q=d['q'];f=mean_node_map(load_node_estimators(paths))
        with torch.no_grad():p=torch.cat([f(x[i:i+64],m[i:i+64]) for i in range(0,len(x),64)]).numpy()
        append(name,np.abs(p-q).mean(0).tolist(),[float(np.corrcoef(p[:,i],q[:,i])[0,1]) for i in range(q.shape[1])],float(np.mean((np.rint(p)==q).all(1))))
    pd.DataFrame(rows).to_csv(out/'reverse_clean_comparison.csv',index=False)
    exploration=[]
    for root in [base,multi]:
        for p in sorted(root.glob('reverse_classdev*/summary.csv')):
            d=pd.read_csv(p);d.insert(0,'experiment',root.name+'/'+p.parent.name);exploration.append(d)
    for p in sorted(base.glob('multistart_classdev_selection*/summary.csv')):
        d=pd.read_csv(p);d=d[d.proposals==8].copy();d['method']=d['pool']+' | '+d['selector'];d['draws']=d['requests'];d['seconds']=d['median_decode_seconds'];d.insert(0,'experiment',p.parent.name);exploration.append(d[['experiment','method','draws','valid','exact','mean_error','seconds']])
    for p in sorted((base/'graph_denoising').glob('classdev*/summary.csv')):
        d=pd.read_csv(p);d['exact']=(d['exact']*d['draws']).round();d['mean_error']=d['grammar_error'];d['seconds']=d['median_seconds'];d['valid']=1.;d.insert(0,'experiment','denoising/'+p.parent.name)
        exploration.append(d[['experiment','method','draws','valid','exact','mean_error','seconds']])
    pd.concat(exploration,ignore_index=True).to_csv(out/'classdev_summary.csv',index=False)
    specs=[]
    def add(name,scope,path,method=None,baseline=None,**extra):
        p=base/path;assert p.exists(),p
        s=dict(name=name,scope=scope,path=str(p),method=method,**extra)
        if baseline:s['baseline']=baseline
        specs.append(s)
    whole='strict whole';inv='learned inventory'
    add('Whole baseline (matched continuation)',whole,'node_aux_control_fresh/generation.json','baseline_initial')
    add('Whole reverse auxiliary',whole,'reverse_fresh_whole/generation.json','initial','Whole baseline (matched continuation)')
    add('Whole projected auxiliary',whole,'reverse_fresh_whole/generation.json','project_only','Whole reverse auxiliary')
    add('Whole gradient node-only',whole,'reverse_fresh_whole/generation.json','node_reverse_soft_field','Whole reverse auxiliary')
    add('Whole gradient refinement',whole,'reverse_fresh_whole/generation.json','project_reverse_local_support_grad','Whole projected auxiliary')
    add('Whole gradient DeepSets',whole,'reverse_fresh_deepsets/generation.json','node_reverse_soft_field','Whole gradient node-only')
    add('Whole native (teacher start)',whole,'graph_denoising/fresh_distilled/results.json','initial')
    add('Whole distilled denoiser',whole,'graph_denoising/fresh_distilled/results.json','distilled_step800_anchor0_round2','Whole native (teacher start)')
    add('Whole teacher search',whole,'graph_denoising/teacher_fresh_records/results.json','reverse_teacher','Whole native (teacher start)')
    port='multistart_fresh_selection_diverse/selected_graphs.json'
    add('Whole noisy first',whole,port,portfolio=True,pool='diverse/noise_project_015',selector='first')
    add('Whole noisy portfolio',whole,port,baseline='Whole noisy first',portfolio=True,pool='diverse/noise_project_015',selector='all_graph')
    add('Whole noisy 03 first',whole,port,portfolio=True,pool='diverse/noise_project_03',selector='first')
    add('Whole noisy node-only portfolio',whole,port,baseline='Whole noisy 03 first',portfolio=True,pool='diverse/noise_project_03',selector='node')
    add('Learned-slot native',inv,'reverse_fresh_inventory/generation.json','initial')
    add('Learned-slot distilled',inv,'graph_denoising/fresh_learnedslots_distilled/results.json','distilled_step800_anchor0_round2','Learned-slot native')
    add('Learned inventory initial',inv,'reverse_fresh_inventory/generation.json','learned_inventory_pairs_initial','Learned-slot native')
    add('Learned inventory projection',inv,'reverse_fresh_inventory/generation.json','learned_pairs_types_project','Learned inventory initial')
    add('Learned inventory refinement',inv,'reverse_fresh_inventory/generation.json','learned_pairs_types_reverse','Learned inventory initial')
    add('Learned inventory portfolio first',inv,port,portfolio=True,pool='diverse/pairs_noise_project_03',selector='first')
    add('Learned inventory portfolio',inv,port,baseline='Learned inventory portfolio first',portfolio=True,pool='diverse/pairs_noise_project_03',selector='node')
    # Optional transfer, included only if classdev-frozen and final agent
    # artifact exists. Its method names are explicit and recorded separately.
    portfolio_denoise=base/'graph_denoising/fresh_portfolio/results.json'
    if portfolio_denoise.exists():
        d=json.loads(portfolio_denoise.read_text())['rows'];methods=sorted({r['method'] for r in d if r['method']!='initial' and 'raw' not in r['method']})
        if len(methods)==1 and sum(r['method']==methods[0] for r in d)==48:
            add('Whole portfolio distilled',whole,'graph_denoising/fresh_portfolio/results.json',methods[0],'Whole noisy portfolio',portfolio_parent=dict(path=str(base/port),portfolio=True,pool='diverse/noise_project_015',selector='all_graph',name='portfolio parent'))
    (out/'fresh_manifest.json').write_text(json.dumps(specs,indent=2)+'\n')
    summarize(out/'fresh_manifest.json',base,out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('.artifacts/artificial_joint_set/factorial_reverse'));p.add_argument('--out',type=Path,default=Path('docs/experiment_results/condition_reverse_mapping'));a=p.parse_args();collect(a.data,a.out)
