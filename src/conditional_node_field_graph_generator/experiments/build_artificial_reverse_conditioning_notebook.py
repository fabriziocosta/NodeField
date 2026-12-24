"""Build a portable, rendered notebook from actual frozen experiment results."""
from pathlib import Path
import nbformat as nb
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nb.v4.new_code_cell(s.strip()))
md("""# 19 — General reverse conditioning for joint node-field graph generation

**The graph condition need not be an NSPPK vector.** Learn a permutation-invariant differentiable function of the entire node set. A fixed sum is one special case; the same residual can guide generator training, correct the sampled field, and score the re-embedded actual graph.

**Architecture:** Arbitrary condition → joint node field → learned reverse condition (auxiliary loss, optional minimum-change projection) → typed graph decoder → actual graph → node NSPPK re-embedding → the same reverse map. A generic feasibility adapter enforces supplied size and connectivity. Optional learned support and graph-level reverse maps judge candidates; a learned denoising head amortizes local graph refinement. No known cycle/path/star construction or exact grammar checker is used in generation, scoring, or training. The exact checker is used only for evaluation.

The artificial input is (cycle length, path length, number of arms, arm length), not a graph descriptor. Distinguish strict whole-set generation (no category inventory constraints), optional data-discovered inventory (no supplied motif identities or formulas), and historical motif-tagged experiments in Notebook 17. Notebook 20 tests the same framework on molecules.""")
code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from IPython.display import display, Markdown
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src'/'conditional_node_field_graph_generator').is_dir())
D=ROOT/'docs/experiment_results/condition_reverse_mapping'
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi':110,'axes.spines.top':False,'axes.spines.right':False})
def read_json(name):return json.loads((D/name).read_text())
def read_csv(name):return pd.read_csv(D/name)
def show(df):display(df.round(4))
""")
md("""## 1. Independent parameter-class design

The 256 factorial combinations cover four values of every parameter. Fit on 192 classes with 32 independently labelled examples per class (6,144 graphs), reserve 24 different classes for development, retain 16 historical excluded classes and lock 24 entirely new classes for confirmation. The fresh generation test comprises 48 requests (two draws per class), and the fresh inverse-map test uses 192 real graphs (eight per class). All heldout sizes have a training counterpart; size alone cannot specify the requested structure. The original local NSPPK representation has 32 train-fitted coordinates. A multiscale alternative includes 64 longer-range root NSPPK coordinates (96 total) but never imposes their sum for an arbitrary four-dimensional q.""")
code("""m=read_json('factorial_metadata.json')
print('Training:',m['train_count'],'graphs across',len(m['train_classes']),'classes.')
print('Splits:',m['splits'])
t=np.array(m['train_classes']);v=np.array(m['classdev_classes']);f=np.array(m['fresh_classes'])
fig,axs=plt.subplots(1,2,figsize=(9,3.6))
for ax,(i,j) in zip(axs,[(0,1),(2,3)]):
 for x,label,marker,color in [(t,'Train','o','#90a4ae'),(v,'Classdev','s','#df9253'),(f,'Fresh','x','#267c80')]:
  ax.scatter(x[:,i],x[:,j],alpha=.32,s=48,marker=marker,label=label,c=color)
 ax.set_xlabel(['Cycle','Path','Arms','Arm length'][i]);ax.set_ylabel(['Cycle','Path','Arms','Arm length'][j]);ax.legend(frameon=False)
plt.tight_layout();plt.show()
""")
md("""## 2. Learn the reverse map, rather than assuming a sum

For an unordered masked set of node vectors, train a shared node encoder, optional attention, and pooled mean, dispersion and maximum to predict q. Compare a learned linear sum baseline, attention-free DeepSets, an attention ensemble, a multiscale ensemble and a separately trained judge. The model does not receive q, node labels, edges or motif information as input. Clean real-graph prediction is necessary but not sufficient for good generation.

The graph-level reverse regressor uses actual NSPPK graph embeddings. The support classifier distinguishes observed graph-condition pairs from known same-size mismatches and weak generic corruptions. These are complementary approximations, neither guarantees grammar membership.""")
code("""R=read_csv('reverse_clean_comparison.csv');show(R)
P=['cycle_mae','path_mae','rays_mae','arm_mae']
fig,ax=plt.subplots(figsize=(9,3.8));x=np.arange(len(P));w=.8/len(R)
for i,(_,r) in enumerate(R.iterrows()):ax.bar(x+(i-(len(R)-1)/2)*w,[r[k] for k in P],width=w,label=r['model'])
ax.set_xticks(x,['Cycle length','Path length','Number of arms','Arm length']);ax.set_ylabel('Fresh real-graph MAE');ax.legend(fontsize=8,frameon=False,ncol=2);plt.tight_layout();plt.show()
""")
md("""## 3. Generalized minimum-change projection and graph feedback

For a learned set-to-condition map, compute its Jacobian with respect to all node coordinates. A damped least-norm correction solves the linearized condition residual; accept only a lower residual and bound displacement. For an exact sum the Jacobian is constant, and one undamped correction distributes the discrepancy evenly over active nodes: precisely the original affine projection.

The map also gives gradients on the re-embedded actual graph, identifying where edits could change the condition. A wider set of generic rewires can be screened using first-order residual change or batched exact learned feedback. Candidate selection combines node reverse, graph reverse and learned support without invoking the grammar. An independent frozen judge assesses actual condition alignment, but remains a learned approximation; exact grammar checks are decisive for this synthetic benchmark.""")
code("""S=read_csv('classdev_summary.csv');show(S.sort_values(['exact','mean_error'],ascending=[False,True]).head(18))
print('Classdev is used for mode selection; the fixed fresh protocol is documented separately.')
""")
md("""## 4. Fixed fresh graph-generation experiments

These are actual decoded and re-embedded graphs from the 24 new conditions. All supplied N/E and connectivity are independently verified. Independent reverse MAE comes from a separate train-only local-node reverse network on actual graph re-embeddings, even for multiscale or learned-inventory generators. The structural checker measures true grammar error and exact graph membership only after generation.

Portfolio methods compare eight proposals per request with the first candidate of the same bundle. Do not compare their latency to one sample without accounting for the proposal generation and ranking. Selected fresh arms are frozen on classdev; exploratory alternatives do not select a fresh winner.""")
code("""F=read_csv('fresh_summary.csv');show(F)
V=read_json('fresh_verification.json');print(V)
fig,axs=plt.subplots(1,2,figsize=(11,max(5,.36*len(F))))
y=np.arange(len(F));cols=['#307d81' if s=='strict whole' else '#b0804b' if 'inventory' in s else '#6a7fbc' for s in F.scope]
axs[0].barh(y,F.exact/F.draws,color=cols);axs[0].set_yticks(y,F.method,fontsize=8);axs[0].set_xlim(0,1);axs[0].set_xlabel('Exact fresh graph class fraction')
axs[1].barh(y,F.mean_checker_error,color=cols);axs[1].set_yticks(y,[]);axs[1].set_xlabel('Mean independent structural error')
for ax in axs:ax.invert_yaxis()
plt.tight_layout();plt.show()
""")
md("""## 5. Actual reconstructed graphs

Each column shows the same requested condition q across methods, with one actual reference graph for evaluation (not used by the generator). Colors denote raw learned node labels. The annotation exact means the entire composite belongs to the requested class. Incorrect structures are not repaired by the evaluator. The gallery includes failures as well as successes.""")
code("""G=read_json('fresh_graphs.json')
preferred=[x for x in ['Whole baseline (matched continuation)','Whole reverse auxiliary','Whole distilled denoiser','Whole noisy portfolio','Whole portfolio distilled','Learned inventory refinement','Learned-slot native'] if x in set(F.method)]
if not preferred:preferred=F.method.tolist()[:5]
preferred=preferred[:6]
gallery_methods=['Reference (evaluation only)']+preferred
ix={(g['method'],g['qkey'],g['draw']):g for g in G+read_json('fresh_reference_graphs.json')}
keys=sorted(set(g['qkey'] for g in G),key=lambda s:tuple(map(int,s.split(','))))
keys=[keys[i] for i in np.linspace(0,len(keys)-1,min(5,len(keys)),dtype=int)]
fig,axs=plt.subplots(len(gallery_methods),len(keys),figsize=(2.65*len(keys),2.35*len(gallery_methods)),squeeze=False)
palette=plt.cm.tab10
for i,method in enumerate(gallery_methods):
 for j,qkey in enumerate(keys):
  ax=axs[i,j];ax.axis('off');r=ix.get((method,qkey,0))
  if r is None:continue
  g=nx.Graph();g.add_nodes_from((u,dict(label=l)) for u,l in r['nodes']);g.add_edges_from((u,v,dict(label=l)) for u,v,l in r['edges'])
  pos=nx.spring_layout(g,seed=914);nx.draw_networkx(g,pos,ax=ax,with_labels=False,node_size=65,node_color=[palette(d['label']%10) for _,d in g.nodes(data=True)],edge_color='#73828b',width=.8)
  ax.set_title(f"q=({qkey})\\nerror {r['error']:.1f}"+(' (exact)' if r['exact'] else ''),fontsize=9)
  if j==0:ax.text(-.06,.5,method,fontsize=8,rotation=90,transform=ax.transAxes,va='center')
plt.tight_layout();plt.show()
""")
md("""## 6. Requested versus actual structural parameters

Report correlation only when the corresponding structure is measurable; also report coverage and exact success across all requests. High correlation among measurable cases does not excuse missing structures. Ray-length exactness means every individual arm meets the requested length, not merely their mean. Paired intervals resample the 24 independent conditions, keeping the two draws together.""")
code("""P=read_csv('fresh_parameters.csv');show(P)
main=P[P.method.isin(preferred)]
fig,axs=plt.subplots(1,2,figsize=(11,max(4,.4*len(preferred))))
for ax,key,title in [(axs[0],'exact_rate','Parameter exact across all requests'),(axs[1],'coverage','Measurable structure coverage')]:
 pivot=main.pivot(index='method',columns='parameter',values=key).reindex(preferred)
 im=ax.imshow(pivot.to_numpy(),vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
 ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=25,ha='right',fontsize=8)
 ax.set_yticks(range(len(pivot)),pivot.index if key=='exact_rate' else ['']*len(pivot),fontsize=8);ax.set_title(title)
 for i in range(len(pivot)):
  for j in range(len(pivot.columns)):ax.text(j,i,f'{pivot.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if pivot.iloc[i,j]>.65 else '#1c2833')
plt.tight_layout();plt.show()
show(read_csv('fresh_paired.csv'))
""")
md("""## 7. Efficient reverse feedback

Actual NodeNSPPK local row reuse caches the complete local feature signature, then computes only unique misses in a batched sparse projection. Unlike global attention, attention-free DeepSets allows independent row feature reuse. We verify that cached actual node vectors are bit-for-bit identical and that a fixed-start 96-evaluation search returns the same adjacency and objective. The attention-free model is cheaper but less expressive, and caching its tiny row MLP does not necessarily pay off on small graphs.

Graph-level reverse KRR has a scalable landmark alternative and an exact cached RBF path. The denoising model provides an alternative to repeated discrete search: imitate the training-only reverse-search teacher, run a learned few-round decoder, accept only if reverse score improves, and check actual structural quality independently.""")
code("""C=read_json('cached_node_encoding.json');B=read_json('cached_reverse_search.json')
print('Node embedding:',C['graphs'],'actual candidates; identical:',C['bitwise_equal'],'speedup:',round(C['speedup'],2))
print('Fixed-start full search:',B['search_queries'],'queries; same final adjacency/objective:',B['identical_final_adjacencies'],B['identical_objective'],'speedup:',round(B['search_speedup'],2))
fig,axs=plt.subplots(1,2,figsize=(8,3.5))
axs[0].bar(['Reference','Exact cached'],[C['reference_seconds'],C['cached_seconds']],color=['#b9c5cc','#317f83']);axs[0].set_ylabel('Seconds');axs[0].set_title('Actual node encodings')
axs[1].bar(['Reference','Exact cached'],[B['reference_seconds'],B['cached_seconds']],color=['#b9c5cc','#317f83']);axs[1].set_title('End-to-end search');plt.tight_layout();plt.show()
""")
code("""T=F.set_index('method').loc[['Whole native (teacher start)','Whole teacher search','Whole distilled denoiser']]
fig,axs=plt.subplots(1,2,figsize=(9,3.5))
labels=['Initial','Full search','Distilled']
axs[0].bar(labels,T.mean_checker_error,color=['#b6c8cd','#547c9b','#327e79']);axs[0].set_title('Same 48 initial graphs');axs[0].set_ylabel('Mean structural error')
axs[1].bar(labels,T.median_seconds,color=['#b6c8cd','#547c9b','#327e79']);axs[1].set_ylabel('Median total seconds');axs[1].set_title('Reconstruction cost')
plt.tight_layout();plt.show()
""")
md("""## 8. Interpretation

A learned reverse map unifies training, latent correction and actual graph feedback in a domain-neutral interface. It does not assure realizability, especially when generated rows deviate from real node sets. Combine the training-time inverse residual with a proposal-aware decoder and independent verification of the reconstructed graph. Optional learned counts and pair inventories should only be hardened if training data demonstrate stable, predictable constraints; continuous q may not have repeated conditioning populations.

Model fitting and selection, stochastic proposals, clean reverse accuracy, actual graph outcomes and computational cost are separate measurements. See the detailed report and fixed fresh protocol in this repository. Notebook 20 treats known analytical NSPPK sums as a special case and compares learned/analytic feedback on molecules.""")
p=Path('notebooks/experiments/19_general_reverse_conditioning_artificial.ipynb')
obj=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (py312)','language':'python','name':'python3'}})
p.parent.mkdir(parents=True,exist_ok=True);nb.write(obj,p)
print(p)
