"""Render the artificial semantic-parameter joint set transfer study."""
from pathlib import Path
import nbformat as nb
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nb.v4.new_code_cell(s.strip()))
md('''# 17 — Joint node sets with explicit artificial structural conditioning

**The conditioning vector is not NSPPK.** It is the four numerical structural parameters: cycle length, path length, number of arms, and arm length. These parameters determine legitimate total node/edge counts under the original grammar. Node representations are train-fitted 32-dimensional local NSPPK vectors, but there is no graph-NSPPK target or additive root-sum projection here. All nine node labels and three edge categories are learned; the reference graph is never supplied to generation.

We transfer the parallel set Transformer, Hungarian training correspondence and differentiable typed graph realization from the molecular work. **Best exploratory learned result: 11/32 exact unseen composites (34.4%), checker error 15.094; historical native motif decoder 2/32.** The new best uses learned condition and edge feedback to screen cheap candidate moves before the same 96 node re-embedding evaluations. The experiment isolates the effect of motif-aware slots versus a generic whole-set architecture, the original 576 versus expanded 3,072 examples, node-only refinement versus learned condition feedback, and direct parameter-class fidelity. The actual grammar checker is independent evaluation. A separately trained conditional critic learns its error from **training** graph perturbations; it does not call the checker during generation. Explicit old grammar-repair methods are shown as a distinct nonlearned prior.''')
code('''from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Image,Markdown
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src'/'conditional_node_field_graph_generator').is_dir());A=ROOT/'.artifacts/artificial_joint_set/wide';D=ROOT/'docs/experiment_results/artificial_joint_set'
plt.style.use('seaborn-v0_8-whitegrid');plt.rcParams.update({'figure.dpi':105,'axes.spines.top':False,'axes.spines.right':False})
def csv(p):
 f=A/p;return pd.read_csv(f) if f.exists() else pd.DataFrame()
def j(p):
 f=A/p;return json.loads(f.read_text()) if f.exists() else {}
def show(x):
 if not x.empty:display(x.round(4))
''')
md('''## 1. A real parameter-class holdout, not a graph identity holdout

The historical wide design has 48 observed and 16 entirely unseen parameter combinations; heldout classes are matched in N/E to training conditions. The four requested parameters each span four values. The historical-sized training set has 12 independently labeled examples per class; the expanded set has 64 per class. Additional randomized examples do not expose new parameter combinations.''')
code('''m=j('metadata.json');print('Training:',m['train_count'],'graphs across',len(m['train_classes']),'parameter classes.');print('Data validation:',j('validation.json'))
with np.load(A/'heldout.npz') as h:
 print('Held-out graphs:',len(h['q']),'node size range:',h['n'].min(),h['n'].max());
 for i,k in enumerate(['cycle_length','path_length','num_rays','ray_length']):print(k,np.unique(h['q'][:,i]))
fig,axs=plt.subplots(1,2,figsize=(10,3.6));t=np.array(m['train_classes']);h=np.array(m['heldout_classes']);
for ax,i,jj in [(axs[0],0,1),(axs[1],2,3)]:
 ax.scatter(t[:,i],t[:,jj],s=70,alpha=.4,label='Train');ax.scatter(h[:,i],h[:,jj],s=50,marker='x',label='Unseen');ax.set_xlabel(['Cycle length','Path length','Arms','Arm length'][i]);ax.set_ylabel(['Cycle length','Path length','Arms','Arm length'][jj]);ax.legend(frameon=False)
plt.tight_layout();plt.show()
''')
md('''## 2. The learned node set and differentiable graph realization

The generic whole-set branch uses only the four condition coordinates and the derived N/E. The motif-tagged branch includes three component tags and q-derived motif sizes, a legitimate structural prior but not a generally available inventory. Hungarian alignment pairs generated rows with true training nodes; the realization head aims to predict labels, degrees and edge types from the generated node vectors. Lower differentiable graph loss need not imply that a discrete graph satisfies the requested grammar.''')
code('''model_dirs=['models','models_whole','original_12_per_class/models']
data=[]
for p in model_dirs:
 s=j(p+'/training_summary.json')
 for variant,split in s.get('evaluation',{}).items():
  for typ,r in split.items():data.append(dict(model=p,variant=variant,split=typ,**r))
show(pd.DataFrame(data))
if data:
 d=pd.DataFrame(data);t=d[d.split=='heldout'];fig,axs=plt.subplots(1,2,figsize=(10,3.8));
 for ax,k,yl in [(axs[0],'node_rmse','Held-out node RMSE'),(axs[1],'graph_loss','Held-out learned graph loss')]:
  pivot=t.pivot(index='model',columns='variant',values=k);pivot.plot.bar(ax=ax,rot=15);ax.set_ylabel(yl);ax.set_xlabel('');ax.legend(frameon=False)
 plt.tight_layout();plt.show()
''')
md('''## 3. Actual reconstructed graphs and the old baseline

The generic graph solver has only connectedness, exact N/E, the learned node and edge labels, and a soft learned degree/edge likelihood. No deterministic cycle/path/star construction is counted as learned generation. In the old benchmark, some methods explicitly repair components using the known grammar; those are separately identified. Exact class recovery is a joint criterion: all required structural and interface/type properties must hold simultaneously.''')
code('''legacy=csv('legacy_comparison.csv');show(legacy)
C=csv('reconstruction_comparison.csv');show(C)
if not C.empty:
 # Per experimental family, compare the most successful attempted native or learned-feedback method.
 best=C.sort_values(['exact','error'],ascending=[False,True]).groupby('experiment',sort=False).head(1).sort_values('exact',ascending=False)
 print('Known-checker experiments are explicit nonlearned feedback controls, not learned performance.')
 show(best[['experiment','method','draws','valid','exact','error','node_mse','median_seconds','mean_evaluated']])
 fig,axs=plt.subplots(1,2,figsize=(12,max(4,.48*len(best))));labels=best.experiment+' | '+best.method.str.replace('joint_','',regex=False)
 pos=np.arange(len(best));axs[0].barh(pos,best.exact,color='#187d82');axs[1].barh(pos,best.error,color='#a35c48');axs[0].set_yticks(pos,labels,fontsize=8);axs[1].set_yticks(pos,[]);axs[0].invert_yaxis();axs[1].invert_yaxis();axs[0].set_xlabel('Exact grammar fraction');axs[1].set_xlabel('Mean dedicated grammar error (lower is better)');plt.tight_layout();plt.show()
''')
md('''## 4. Why node-only search is not sufficient for semantic conditioning

For the molecular case, the raw graph descriptor is itself a target in the graph re-embedding search. Here the desired condition is an abstract 4-vector, not the graph descriptor. Reducing local node-vector error can move the graph away from its requested parameter class. Learned likelihood from the generic graph head can regularize the search. A learned inverse-condition critic is a more direct, flexible alternative: estimate the supplied conditioning's error from a candidate graph. The critic is trained using known valid training graphs, generic valid-shape rewires/label/type corruptions and mismatched same-N/E training conditions; supervised log grammar error is available **during training only**, not evaluated inside the learned search.''')
code('''s=j('critic-summary.json');print({k:v for k,v in s.items() if k not in ['training','dev','heldout']});show(pd.DataFrame({k:v for k,v in s.items() if k in ['training','dev','heldout']}).T.reset_index(names='split'))
s=j('critic-onpolicy-summary.json');
if s:
    print('Training-only on-policy examples:',s['onpolicy_examples'],'from',s['train_conditions'],'seen classes; weight',s['onpolicy_weight'])
    rows=[]
    for k in ('seen_separate','existing_heldout_unique_after_freeze'):
        for mode,v in s[k].items():rows.append(dict(split=k,critic=mode,**v))
    show(pd.DataFrame(rows))

if not C.empty:
 t=C[(C.experiment.str.contains('critic|regularized|adapted',case=False)) | ((C.experiment=='reconstruction')&C.method.isin(['joint_matched_initial','joint_matched_node_search','joint_realizable_initial','joint_realizable_node_search']))].copy();t=t[~t.method.str.contains('count_prior')];show(t.sort_values(['exact','error'],ascending=[False,True]))
 fig,axs=plt.subplots(1,2,figsize=(11,4.2));t=t.sort_values('exact',ascending=False).head(12);lab=t.method.str.replace('joint_','',regex=False);x=np.arange(len(t));axs[0].barh(x,t.exact,color='#187d82');axs[1].barh(x,t.error,color='#a35c48');axs[0].set_yticks(x,lab,fontsize=8);axs[1].set_yticks(x,[]);axs[0].invert_yaxis();axs[1].invert_yaxis();axs[0].set_xlabel('Exact class fraction');axs[1].set_xlabel('Mean checker error');plt.tight_layout();plt.show()
''')
md('''## 5. The four parameter-level error functions

A correlation of 1.0 can be misleading if only a minority of outputs have the relevant recognizable subgraph. We therefore show unconditional exact recovery together with measurable coverage and Pearson correlation conditional on measurable shapes. Missing/broken motifs are not imputed. Arm-length validity requires all branches to have the requested length, not simply their average.''')
code('''P=csv('reconstruction_parameters_verified.csv')
if not P.empty:
    show(P[['archive','method','parameter','draws','measurable','coverage','pearson','mean_absolute_error','exact_rate']])
    if not C.empty:
        learned=C[~C.method.str.contains('known_checker|count_prior',regex=True)];chosen=learned.sort_values(['exact','error'],ascending=[False,True]).iloc[0];archive,method=chosen.experiment,chosen.method
        p=P[(P.archive==archive)&(P.method==method)&(P.split=='heldout')];print('Most successful exploratory learned arm on this held-out cohort:',archive,method)
        show(p[['parameter','draws','coverage','pearson','spearman','mean_absolute_error','exact_rate']]);fig,ax=plt.subplots(figsize=(8,3.5));x=np.arange(len(p));ax.bar(x-.17,p.coverage,.34,label='Measurable coverage');ax.bar(x+.17,p.exact_rate,.34,label='Exact / all requests');ax.set_xticks(x,p.parameter,rotation=15);ax.set_ylim(0,1.05);ax.legend(frameon=False);plt.tight_layout();plt.show()
        f=A/archive/'parameter_verified.csv'
        if f.exists():
            raw=pd.read_csv(f);raw=raw[raw.method==method];fig,axs=plt.subplots(1,4,figsize=(13,3.1));
            for ax,k in zip(axs,['cycle_length','path_length','num_rays','ray_length']):
                t=raw[raw.parameter==k];t=t[t.measurable.astype(bool)&t.realized.notna()];ax.scatter(t.requested,t.realized,alpha=.6);vals=raw[raw.parameter==k].requested;ax.plot([vals.min(),vals.max()],[vals.min(),vals.max()],'--',color='grey');ax.set_title(k.replace('_',' '));ax.set_xlabel('Requested');ax.set_ylabel('Realized')
            plt.tight_layout();plt.show()
''')
md('''## 6. Inspect the generated graphs

These are actual reconstructed samples, not schematic illustrations or a grammar constructor. Labels/edge types and validity are maintained as in the experiment. Where a graph fails the dedicated checker, the illustration is still retained.''')
code('''for f in [A/'comparison_gallery.png',A/'reconstruction_critic/generated_gallery.png',A/'reconstruction_onpolicy/generated_gallery.png',A/'reconstruction_onpolicy_screen/generated_gallery.png',A/'reconstruction_onpolicy_combined_screen/generated_gallery.png',A/'reconstruction_known_checker256/generated_gallery.png']:
 if f.exists():display(Markdown(f'**{f.parent.name} — generated samples**'));display(Image(filename=str(f)))
for dir in sorted(A.glob('reconstruction*')):
 if dir.is_dir() and (dir/'validation.json').exists():print(dir.name,j(str(dir.relative_to(A)/'validation.json')))
''')
md('''## 7. Interpretation

The transferable part of NodeField is conditional learning of unordered node vectors and a learned realization model. The graph-level objective is **not** interchangeable between a raw NSPPK condition and an arbitrary semantic condition. With a semantic condition, a learned inverse-condition/feasibility scorer must provide information about whether the reconstructed graph belongs to the requested parameter class; minimizing node-vector error alone does not establish this.

The motif-tagged model uses an informative prior available in this special grammar. A generic whole-set model is the stricter flexibility test. Compare exact class success, unconditional parameter recovery, and measured coverage before concluding that the model learns the condition. The on-policy condition critic + learned typed-head feedback + screened candidate pool achieved 11/32 exact classes; the strict whole-set/no-motif branch remained poor. The strongest reported arm is exploratory because multiple alternatives were evaluated on the same held-out 16 classes; independent new class combinations are required for a confirmed generalization claim.''')
path=Path('notebooks/experiments/17_artificial_joint_set_conditioning.ipynb');n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (py312)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}});nb.write(n,path);print(path,len(cells))
