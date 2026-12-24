"""Independently validate and assess interpolated molecular reconstructions."""
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from rdkit import Chem,DataStructs
from rdkit.Chem import Draw,rdFingerprintGenerator
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import GRAPH_KERNEL,parse_case,typed_graph,molecule,read_json_gz
from conditional_node_field_graph_generator.experiments.molecular_arc_interpolation import make_conditions,progress
from conditional_node_field_graph_generator.experiments.molecular_interpolated_conditions import cosine,relative
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)

def analyze(source,cohort,dest):
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    data=read_json_gz(source/'arc-results.json.gz');m=data['metadata'];manifest=read_json_gz(cohort)
    train={parse_case(s).smiles for s in manifest['train'][:m['train_size']]};held=set(manifest['heldout'])
    all_ends={s for p in m['pairs'] for s in (p['a'],p['b'])}
    assert all_ends<=held and not {parse_case(s).smiles for s in all_ends}&train
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(parse_case(manifest['train'][0]).atoms,parse_case(manifest['train'][0]).adjacency)])
    endpoints={}
    for p in m['pairs']:
        ca,cb=parse_case(p['a']),parse_case(p['b'])
        endpoints[p['arc']]=kernel.transform([typed_graph(c.atoms,c.adjacency) for c in (ca,cb)]).toarray().astype(float)
    cond={(r['arc'],r['mode'],r['step']):r for r in m['conditions']}
    for arc,p in enumerate(m['pairs']):
        q=endpoints[arc];expected=make_conditions(q,[(0,1,p['same_counts'],p['endpoint_cosine'])],m['steps'])
        for c in expected:
            key=(arc,c['mode'],c['step'])
            if key in cond:
                assert np.allclose(c['q'],cond[key]['q'],rtol=1e-6,atol=1e-6)
                assert (c['n'],c['e'])==(cond[key]['n'],cond[key]['e'])
    rows=[]
    for rr in data['rows']:
        r=dict(rr);r['generator']=r.get('generator','root_dictionary')
        key=(r['arc'],r['mode'],r['step']);c=cond[key];q=np.asarray(c['q'])
        assert r['n']==c['n'] and r['e']==c['e']
        if r['valid']:
            atoms,a=np.asarray(r['atoms']),np.asarray(r['adjacency'])
            mol=molecule(atoms,a);assert mol is not None
            sm=Chem.MolToSmiles(mol,isomericSmiles=False)
            assert sm==r['smiles'] and (sm not in train)==r['novel']
            g=kernel.transform([typed_graph(atoms,a)]).toarray()[0]
            assert np.array_equal(g,np.asarray(r['actual_q']))
            assert np.isclose(cosine(g,q),r['cosine'],atol=1e-6) and np.isclose(relative(g,q),r['relative_l2'],atol=1e-6)
            aa,bb=endpoints[r['arc']];t_hat,off=progress(g,aa,bb)
            assert np.isclose(t_hat,r['realized_progress'],atol=1e-6) and np.isclose(off,r['off_plane'],atol=1e-6)
            r['count_exact']=bool(len(atoms)==c['n'] and np.count_nonzero(np.triu(a,1))==c['e'])
            r['cycle_rank_exact']=bool(np.count_nonzero(np.triu(a,1))-len(atoms)==c['e']-c['n'])
            r['progress_error']=abs(t_hat-c['target_progress'])
            r['beats_retrieval']=r['relative_l2']<c['nearest_training_l2']
            path=[np.asarray(cond[k]['q']) for k in sorted(cond) if k[:2]==key[:2]]
            r['nearest_requested_step']=int(np.argmin([relative(g,p) for p in path]))
            r['step_error']=abs(r['nearest_requested_step']-r['step'])
        else:r.update(count_exact=False,cycle_rank_exact=False,beats_retrieval=False)
        rows.append(r)
    df=pd.DataFrame(rows)
    assert not df.duplicated(['generator','arc','mode','draw','step']).any()
    assert len(df)==len(m['conditions'])*m['draws']*df.generator.nunique()
    for _,g in df.groupby(['generator','mode','arc','draw']):
        assert len(g)==m['steps']
    df["best_generated_endpoint_l2"]=np.nan
    df["beats_generated_endpoints"]=np.nan
    trajectories=[]
    for keys,g in df.groupby(['generator','mode','arc','draw']):
        g=g.sort_values('step');v=g[g.valid];arc=keys[2];mode=keys[1]
        endpoint_rows=v[v.step.isin([0,m['steps']-1])]
        ep=[np.asarray(r.actual_q) for r in endpoint_rows.itertuples()]
        for r in v.itertuples():
            if r.step in (0,m['steps']-1) or not ep:continue
            q=np.asarray(cond[(arc,mode,r.step)]['q'])
            base=min(relative(z,q) for z in ep)
            df.loc[r.Index,'best_generated_endpoint_l2']=base
            df.loc[r.Index,'beats_generated_endpoints']=float(r.relative_l2<base)
        adj=[];strict=[];stalled=[];angular=[];actual_len=ideal_len=0.;fp=[]
        for i in range(1,len(g)):
            x,y=g.iloc[i-1],g.iloc[i]
            if not (x.valid and y.valid):continue
            p,z=np.asarray(x.actual_q),np.asarray(y.actual_q)
            a,b=(np.asarray(cond[(arc,mode,int(k))]['q']) for k in (x.step,y.step))
            actual_len+=np.linalg.norm(z-p);ideal_len+=np.linalg.norm(b-a)
            step=float(y.realized_progress-x.realized_progress)
            adj.append(float(step>=-1e-6));strict.append(float(step>1e-6));stalled.append(float(abs(step)<=1e-6))
            angular.append(cosine(p,z))
            fp.append(DataStructs.TanimotoSimilarity(FP.GetFingerprint(Chem.MolFromSmiles(x.smiles)),FP.GetFingerprint(Chem.MolFromSmiles(y.smiles))))
        nonconstant=bool(len(v)>1 and np.ptp(v.realized_progress.to_numpy())>1e-6)
        corr=float(spearmanr(v.target_progress,v.realized_progress).statistic) if nonconstant else np.nan
        displacement=float(v.realized_progress.iloc[-1]-v.realized_progress.iloc[0]) if len(v)>1 else np.nan
        trajectories.append(dict(generator=keys[0],mode=mode,arc=arc,draw=keys[3],same_counts=bool(g.same_counts.iloc[0]),
            valid_steps=len(v),requests=len(g),progress_spearman=corr,progress_mae=v.progress_error.mean(),
            monotone_fraction=np.mean(adj) if adj else np.nan,strict_progress_fraction=np.mean(strict) if strict else np.nan,
            stall_fraction=np.mean(stalled) if stalled else np.nan,
            nonconstant_progress=nonconstant,realized_displacement=displacement,
            adjacent_cosine=np.mean(angular) if angular else np.nan,
            adjacent_morgan=np.mean(fp) if fp else np.nan,path_length_ratio=actual_len/ideal_len if ideal_len else np.nan,
            distinct_valid_molecules=v.smiles.nunique()/max(1,len(v))))
    tt=pd.DataFrame(trajectories)
    summaries=[]
    for (gen,mode),g in df.groupby(['generator','mode']):
        h=g[g.valid];middle=h[~h.step.isin([0,m['steps']-1])]
        tr=tt[(tt.generator==gen)&(tt['mode']==mode)]
        summaries.append(dict(generator=gen,mode=mode,requests=len(g),valid_count=len(h),novel_all=g.novel.mean(),
            exact_count_all=g.count_exact.mean(),cosine_all=g.cosine.fillna(0).mean(),relative_l2_valid=h.relative_l2.mean(),
            mean_integer_lower_bound=h.integer_l2_lower_bound.mean(),progress_mae=h.progress_error.mean(),
            monotone_fraction=tr.monotone_fraction.mean(),strict_progress_fraction=tr.strict_progress_fraction.mean(),
            stall_fraction=tr.stall_fraction.mean(),nonconstant_progress_fraction=tr.nonconstant_progress.mean(),
            realized_displacement=tr.realized_displacement.mean(),progress_spearman=tr.progress_spearman.mean(),
            path_length_ratio=tr.path_length_ratio.mean(),adjacent_morgan=tr.adjacent_morgan.mean(),
            distinct_valid_molecules=tr.distinct_valid_molecules.mean(),nearest_step_mae=h.step_error.mean(),
            beats_nearest_training_all=g.beats_retrieval.mean(),
            beats_generated_endpoints=middle.beats_generated_endpoints.dropna().mean()))
    stats=pd.DataFrame(summaries)
    df.drop(columns=['actual_q','atoms','adjacency'],errors='ignore').to_csv(dest/'step_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    tt.to_csv(dest/'trajectory_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    stats.to_csv(dest/'summary.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    shutil.copy2(source/'arc-results.json.gz',dest/'arc-results.json.gz')
    for (gen,mode),g in df.groupby(['generator','mode']):
        mols=[];legs=[]
        for p in m['pairs']:
            arc=p['arc'];x=g[(g.arc==arc)&(g.draw==0)].sort_values('step')
            mols.append(Chem.MolFromSmiles(p['a']));legs.append(f"Arc {arc+1}: ref A")
            for r in x.itertuples():
                mols.append(Chem.MolFromSmiles(r.smiles) if r.valid else Chem.MolFromSmiles(''))
                legs.append(f"t={r.t:.3f}\ncos {r.cosine:.3f}" if r.valid else f"t={r.t:.3f}\ninvalid")
            mols.append(Chem.MolFromSmiles(p['b']));legs.append("ref B")
        Draw.MolsToGridImage(mols,molsPerRow=m['steps']+2,subImgSize=(155,145),legends=legs,useSVG=False).save(dest/f'{gen}_{mode}_gallery.png')
    (dest/'validation.json').write_text(json.dumps(dict(rows=len(df),valid=int(df.valid.sum()),checked_graph_vectors=int(df.valid.sum()),arcs=len(m['pairs']),train_size=m['train_size'],all_conditions_recomputed=True,all_valid_graphs_reembedded=True),indent=2)+'\n')
    lines=['# Molecular arc reconstruction evaluation','','Independent check: actual graph re-embedding and original arc vectors, not hidden targets. Novel is relative to training.', '',
           '| Generator | Path | Valid/all | Exact N/E | Cosine | Relative L2 | Progress MAE | Adjacent nondecreasing | Strict progress | Stalls | Nonconstant paths | Progress Spearman | Beats generated endpoints |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats.itertuples():
        lines.append(f'| {r.generator} | {r.mode} | {r.valid_count}/{r.requests} | {r.exact_count_all:.1%} | {r.cosine_all:.3f} | {r.relative_l2_valid:.3f} | {r.progress_mae:.3f} | {r.monotone_fraction:.1%} | {r.strict_progress_fraction:.1%} | {r.stall_fraction:.1%} | {r.nonconstant_progress_fraction:.1%} | {r.progress_spearman:.3f} | {r.beats_generated_endpoints:.1%} |')
    (dest/'README.md').write_text('\n'.join(lines)+'\n')
    print(stats.round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','cohort','dest'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();analyze(a.source,a.cohort,a.dest)
