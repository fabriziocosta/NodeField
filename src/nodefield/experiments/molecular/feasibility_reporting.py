"""Portable tables, matched uncertainty and node-level molecular visualizations."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import numpy as np


def _paired_ci(delta, seed=19, draws=3000):
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(1)
    return dict(delta=float(delta.mean()), lo=float(np.quantile(samples, .025)),
                hi=float(np.quantile(samples, .975)), n=len(delta))


def teacher_comparison(reports, tag):
    """Paired query-level confidence intervals, not independent-draw intervals."""
    rows = []
    for a, b in [('count', 'gate'), ('local', 'gate'), ('local', 'count')]:
        first, second = reports.get(f'{tag}_{a}'), reports.get(f'{tag}_{b}')
        if first is None or second is None:
            continue
        x, y = first['rows'], second['rows']
        assert [r['query'] for r in x] == [r['query'] for r in y]
        for field in ('final_feasible','accepted','final_violations','final_fidelity'):
            pairs = [(p[field],q[field]) for p,q in zip(x,y)
                     if p[field] is not None and q[field] is not None]
            if pairs:
                rows.append(dict(comparison=f'{a} − {b}', metric=field,
                    **_paired_ci(np.array(pairs,dtype=float)[:,0]-np.array(pairs,dtype=float)[:,1])))
    return rows


def student_comparison(finals, baseline='baseline'):
    """Average two held-out draw-seed differences per request before bootstrap."""
    if baseline not in finals:
        return []
    reference = finals[baseline]['reports']
    rows = []
    for name, study in finals.items():
        if name == baseline:
            continue
        for field in ('strict','strict_cosine','best_cosine','first_violations','min_violations','feasible'):
            deltas = []
            for key, base in reference.items():
                other = study['reports'][key]
                by_query = {r['query']:r for r in other['rows']}
                values = []
                # Missing decoded diagnostics do not silently become zero violations.
                for row in base['rows']:
                    x,y=by_query[row['query']][field], row[field]
                    values.append(float(x)-float(y) if x is not None and y is not None else np.nan)
                deltas.append(values)
            delta=np.asarray(deltas,float)
            keep=np.isfinite(delta).all(0)
            if keep.any():
                rows.append(dict(comparison=f'{name} − {baseline}',metric=field,
                                 **_paired_ci(delta[:,keep].mean(0))))
    return rows


def _graph_json(graph, estimator):
    nodes = list(graph)
    ids = {u:i for i,u in enumerate(nodes)}
    return dict(nodes=[graph.nodes[u]['label'] for u in nodes],
                edges=[[ids[u],ids[v],d['label']] for u,v,d in graph.edges(data=True)],
                diagnostics=estimator.node_violations([graph])[0].tolist())


def collect_report(run, checkpoint, output):
    """Collect only portable metrics and a few rendered example graph records."""
    import torch
    from nodefield import NodeField
    run,output=Path(run),Path(output)
    teachers, students, finals, observed_finals = {}, {}, {}, {}
    for p in sorted(run.glob('*.json')):
        data=json.loads(p.read_text())
        if 'mode' in data and 'rows' in data:
            teachers[p.stem]=data
        elif p.name.endswith('_eval.json'):
            students[p.stem.removesuffix('_eval')]=data
        elif p.name.endswith('_val.json'):
            name=p.stem.removesuffix('_val')
            students.setdefault(name,{}).update(data)
        elif (isinstance(data,dict) and data.get('panel_type')=='observed_conditions') or p.name.endswith('_realconditions_final.json'):
            observed_finals[p.stem.removesuffix('_realconditions_final')]=data
        elif p.name.endswith('_observed_final.json') and not p.name.endswith('_beats_observed_final.json'):
            observed_finals[p.stem.removesuffix('_observed_final')]=data
        elif p.name.endswith('_final.json'):
            finals[p.stem.removesuffix('_final')]=data
    calibration = json.loads((run/"calibration.json").read_text()) if (run/"calibration.json").exists() else {}
    known = set(json.loads((run/"training_identities.json").read_text())) if (run/"training_identities.json").exists() else None
    selected = json.loads((run/'selection.json').read_text()) if (run/'selection.json').exists() else {}
    model=NodeField.load(checkpoint,device='cpu')
    estimator=model.ensure_feasibility()
    novelty = {}
    if known is not None:
        from nodefield.domains.molecular.adapter import canonical_molecular_identity
        for tag in teachers:
            if not (run/f'{tag}.pt').exists():
                continue
            records=torch.load(run/f'{tag}.pt',weights_only=False)
            keys=[canonical_molecular_identity(r.final.graph) for r in records if r.accepted]
            novelty[tag]=dict(accepted=len(keys),unique=len(set(keys)),
                              novel=sum(k not in known for k in keys),
                              unique_novel=len(set(keys)-known))
        for study in finals.values():
            for panel in study['reports'].values():
                keys=[row['strict_smiles'] for row in panel['rows'] if row['strict_smiles'] is not None]
                panel['summary'].update(strict_unique=len(set(keys)),
                                        strict_novel=sum(k not in known for k in keys))
    examples=[]
    tag=next((x for x in ('testteacher_local','teacher_local','pilot_local')
              if (run/f'{x}.pt').exists()),None)
    if tag:
        records=torch.load(run/f'{tag}.pt',weights_only=False)
        good=sorted((r for r in records if r.accepted and r.initial_violations and r.final_violations==0),
                    key=lambda r:(r.initial_violations-r.final_violations,r.initial_fidelity-r.final_fidelity),
                    reverse=True)
        for r in good[:6]:
            examples.append(dict(panel=tag,query=r.query,initial=_graph_json(r.initial.graph,estimator),
                final=_graph_json(r.final.graph,estimator),initial_fidelity=r.initial_fidelity,
                final_fidelity=r.final_fidelity,initial_violations=r.initial_violations,
                final_violations=r.final_violations))
    data=torch.load(run/'inputs.pt',weights_only=False)
    observed_comparison={}
    for tag, trial in teachers.items():
        if tag.startswith(('pilot_','teacher_')) and 'train_nearest' in data:
            nearest=data['train_nearest']
        elif tag.startswith('gap_') and 'gap_nearest' in data:
            nearest=data['gap_nearest']
        elif tag.startswith('displacement_'):
            panel=tag.removesuffix('_local')
            if panel+'_nearest' in data:
                nearest=data[panel+'_nearest']
            elif (run/f'{panel}_nearest.npy').exists():
                nearest=np.load(run/f'{panel}_nearest.npy')
            else:continue
        elif tag.startswith('endpoint_') and (run/f'{tag.removesuffix("_local")}_nearest.npy').exists():
            nearest=np.load(run/f'{tag.removesuffix("_local")}_nearest.npy')
        else:
            continue
        records=[r for r in trial['rows'] if r['accepted']]
        observed_comparison[tag]=dict(
            observed_mean=float(np.mean(nearest[:len(trial['rows'])])),
            accepted=len(records),
            beats_observed=int(sum(r['final_fidelity']<nearest[r['query']]-1e-6 for r in records)),
            accepted_condition_error=float(np.mean([r['final_fidelity'] for r in records])) if records else None)
    gap=json.loads((run/'gap_hypotheses.json').read_text()) if (run/'gap_hypotheses.json').exists() else {}
    displacement={path.stem.removesuffix('_hypotheses'):json.loads(path.read_text())
                  for path in run.glob('displacement*_hypotheses.json')}
    manifest=data['manifest']
    ds=manifest['dataset']
    meta=dict(checkpoint=Path(checkpoint).parent.name,model_sha256=manifest['model_sha256'],
              training_count=ds['train_count'],feasibility_training_count=estimator.training_count,
              min_size=ds['min_size'],max_size=ds['max_size'],train_hypotheses=len(data['train']),
              validation_hypotheses=len(data['val']),test_hypotheses=len(data['test']),
              replay_count=sum(len(b.q) for b in data['replay']),split=ds['split'])
    readout=json.loads((run/"risk_readout.json").read_text()) if (run/"risk_readout.json").exists() else {}
    structural=json.loads((run/'structural_displacement.json').read_text()) if (run/'structural_displacement.json').exists() else {}
    result=dict(meta=meta,teachers=teachers,students=students,finals=finals,observed_finals=observed_finals,
                observed_comparisons=student_comparison(observed_finals)+student_comparison(observed_finals,"real_240_75_0.0001"),selection=selected,readout=readout,
                calibration=calibration,novelty=novelty,observed_comparison=observed_comparison,gap=gap,displacement=displacement,structural_displacement=structural,
                comparisons={tag:teacher_comparison(teachers,tag) for tag in ('pilot','teacher','testteacher')},
                student_comparisons=student_comparison(finals)+student_comparison(finals,"real_240_75_0.0001"),examples=examples)
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.name+'.tmp')
    def scalar(value):
        if isinstance(value,np.generic):return value.item()
        raise TypeError(f'Cannot serialize {type(value).__name__}')
    with gzip.open(temporary,'wt') as stream:
        json.dump(result,stream,allow_nan=False,default=scalar)
    temporary.replace(output)
    return result


def load_report(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def teacher_table(report, tag):
    import pandas as pd
    return pd.DataFrame([dict(policy=mode,seconds=r['seconds'],**r['summary'])
                        for mode in ('gate','count','local')
                        if (r:=report['teachers'].get(f'{tag}_{mode}')) is not None])


def student_table(report, *, test=False):
    import pandas as pd
    studies=report['finals' if test else 'students']
    result=[]
    for name, study in studies.items():
        for seed, evaluation in study['reports'].items():
            result.append(dict(arm=name,seed=seed,seconds=evaluation['seconds'],
                               **evaluation['summary']))
    return pd.DataFrame(result)


def plot_teacher(report, tag):
    import matplotlib.pyplot as plt
    t=teacher_table(report,tag)
    fig, axes=plt.subplots(1,3,figsize=(12,3.6))
    x=np.arange(len(t))
    axes[0].bar(x,t.final_feasible/t.requested*100,color=['#8a97a8','#3a91ad','#339d76'])
    axes[0].axhline(100*t.baseline_feasible.iloc[0]/t.requested.iloc[0],ls='--',color='#555555',label='First draw')
    axes[0].set(ylabel='Feasible requests (%)',ylim=(0,105));axes[0].legend(frameon=False)
    axes[1].bar(x,t.final_violations,color=['#8a97a8','#3a91ad','#339d76'])
    axes[1].axhline(t.baseline_violations.iloc[0],ls='--',color='#555555')
    axes[1].set(ylabel='Mean violations')
    axes[2].bar(x,t.final_fidelity,color=['#8a97a8','#3a91ad','#339d76'])
    axes[2].axhline(t.baseline_fidelity.iloc[0],ls='--',color='#555555')
    axes[2].set(ylabel='Condition error (lower is better)')
    for ax in axes:
        ax.set_xticks(x,t.policy);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    return fig


def plot_students(report, *, test=True):
    import matplotlib.pyplot as plt
    t=student_table(report,test=test)
    g=t.groupby('arm').agg(strict=('strict','sum'),requested=('requested','sum'),
        cosine=('all_strict_cosine','mean'),violations=('mean_first_violations','mean'),
        hard_cosine=('hard_cosine','mean')).sort_values('cosine')
    fig,axes=plt.subplots(1,3,figsize=(13,max(3.0,.35*len(g))))
    for ax,values,label in zip(axes,(100*g.strict/g.requested,g.cosine,g.violations),
                              ('Feasible requests (%)','All-request cosine','First-draw violations')):
        ax.barh(np.arange(len(g)),values,color='#339d76')
        ax.set_yticks(np.arange(len(g)),g.index if ax==axes[0] else [])
        ax.set_xlabel(label);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    return fig


def _molecule_image(row):
    from io import BytesIO
    import networkx as nx
    from PIL import Image
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    from nodefield.domains.molecular.adapter import molecule_from_graph
    graph=nx.Graph()
    graph.add_nodes_from((i,{'label':x}) for i,x in enumerate(row['nodes']))
    graph.add_edges_from((u,v,{'label':label}) for u,v,label in row['edges'])
    mol=molecule_from_graph(graph)
    rdDepictor.Compute2DCoords(mol)
    risk=np.asarray(row['diagnostics']).sum(1)
    max_risk=max(1.,float(risk.max()))
    atoms=np.flatnonzero(risk>0).tolist()
    colors={i:(1.,0.88-.63*float(risk[i]/max_risk),.78-.57*float(risk[i]/max_risk)) for i in atoms}
    drawer=rdMolDraw2D.MolDraw2DCairo(420,280)
    drawer.DrawMolecule(mol,highlightAtoms=atoms,highlightAtomColors=colors)
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText())).copy()


def plot_examples(report,n=4):
    import matplotlib.pyplot as plt
    examples=report['examples'][:n]
    fig,axes=plt.subplots(len(examples),2,squeeze=False,figsize=(8,2.8*len(examples)))
    for row, ax in zip(examples,axes):
        for phase,a in zip(('initial','final'),ax):
            a.imshow(_molecule_image(row[phase]))
            a.set_title(f'{phase.title()}: V={row[phase+"_violations"]:.0f}, e={row[phase+"_fidelity"]:.3f}')
            a.axis('off')
    fig.suptitle('Red nodes participate in previously unobserved features',y=1.)
    fig.tight_layout()
    return fig
