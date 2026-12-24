"""Render the modular direct/critic/hybrid conditioning comparison."""
from pathlib import Path
import nbformat as nb
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nb.v4.new_code_cell(s.strip()))
md('''# 18 — Modular conditional graph feedback

**Research question:** can a learned condition critic complement exact molecular NSPPK re-embedding on the same conditional reconstruction task, and can the same feedback interface support arbitrary semantic conditions?

**Result:** we established the modular interface and exact checkpoint/legacy-search parity. The direct NSPPK objective is strongest for exact fidelity. The on-policy structural critic gives a small actual structural-profile improvement, at the cost of descriptor fidelity and slightly lower fingerprint similarity. These are different goals, not a universal improvement.

The shared conditional joint-set Transformer and typed graph head are now domain-neutral modules. Additive coordinate projection is optional, and is distinct from graph-level reconstruction feedback. Molecular checkpoints retain their exact NSPPK sum projection; the artificial case uses raw four-dimensional structural parameters, no projection. The graph search accepts composable direct descriptor errors and learned nonnegative scalar discrepancies. Existing deterministic checkpoint outputs and exact baseline search behavior are verified against the pre-refactor implementation.''')
code('''from pathlib import Path
import json,gzip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Markdown,Image
from rdkit import Chem
from rdkit.Chem import Draw
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src'/'conditional_node_field_graph_generator').is_dir());A=ROOT/'.artifacts/molecular_hybrid_feedback';C=ROOT/'.artifacts/molecular_size_scaling/molecular_critic';D=ROOT/'docs/experiment_results/modular_condition_feedback'
plt.style.use('seaborn-v0_8-whitegrid');plt.rcParams.update({'figure.dpi':105,'axes.spines.top':False,'axes.spines.right':False})
def j(p):return json.loads(p.read_text()) if p.exists() else {}
def csv(p):return pd.read_csv(p) if p.exists() else pd.DataFrame()
def show(x):
 if not x.empty:display(x.round(5))
''')
md('''## 1. One architecture, separate feedback policies

**Conditional node set → learned typed graph decoder → valid initial graph → bounded generic rewiring → selected graph.**

The generator can constrain an additive subset of node coordinates if the supplied conditioning representation has an exact additive decomposition. For semantic or other non-additive inputs the projection is disabled. Both are distinct from what the reconstruction search minimizes. The latter can compose exact descriptor mismatch, learned conditional error and other independently defined score terms, such as feasibility.

For a molecular graph G and raw query q, the direct part is squared relative NSPPK L2, while the critic estimates actual structural profile mismatch conditioned on q. The two signals are not statistically independent: they are related to the same true graph, but may rank candidate structures differently. The hybrid weight and critic scale are fixed before evaluating held-out queries. The generator and decoder are unchanged across search arms.''')
code('''from conditional_node_field_graph_generator.condition_feedback import CandidateFeedbackBatch,DirectDescriptorFeedback,ScalarErrorFeedback,ConditionFeedback
q=np.array([2.,1.]);r=np.array([[2.,1.],[1.,2.]])
b=CandidateFeedbackBatch(condition=q,graphs=[None,None],actual_descriptor=r)
f=ConditionFeedback([DirectDescriptorFeedback(q,weight=.5),ScalarErrorFeedback(lambda batch:np.array([.3,.1]),weight=.5,name='learned_error')]);show(pd.DataFrame(f.discrepancies(b)));print('The search objective receives generic numeric residuals, targets and weights. The learned term uses sqrt(error) so the squared-residual objective is linear in its estimated nonnegative error.')
''')
md('''## 2. Train-only learned molecular critic

Training examples are real training molecules, structurally hard same-node/edge-count mismatches and chemically valid local perturbations. The critic's target is actual reference-vs-candidate typed structural profile mismatch (atom and bond composition, label-degree combinations, shortest path and local topology statistics). The true graph is used to create training labels only; during reconstruction the critic sees only the given raw q and candidate graph features. It does not use the exact scalar NSPPK L2/cosine as an input or train on held-out queries. Calibration weights use a development split drawn solely from the training population.''')
code('''c=j(C/'critic-summary.json');print('Target:',c.get('target'));print('Fit seconds:',c.get('seconds'),'Training molecules:',c.get('fit_molecules'),'Development molecules:',c.get('dev_molecules'));print('Scaffold validation:',j(C/'scaffold-validation.json'))
rows=[]
for split in ('train','dev'):
 if split in c:rows.append(dict(split=split,**{k:v for k,v in c[split].items() if k!='counts'}))
show(pd.DataFrame(rows));print('Development calibration:',c.get('score_to_squared_l2_scale'));print('Frozen actual generation diagnostic:',j(C/'heldout-100k-summary.json'));print('Alternate Morgan critic:',j(C/'critic-morgan-summary.json'));print('On-policy critic train-only dev:',j(C/'critic-onpolicy-summary.json'));print('The comparable-exact-distance-pair test checks whether the critic ranks actual structural error beyond what raw distance ranks. It is a diagnostic, not a generation result.')
''')
md('''## 3. Matched reconstruction comparison

All policies start with the same saved learned molecular node vectors, predicted inventory, and actual initial graph. Each uses the same candidate budget and existing chemical validity constraints and node/feasibility terms. Only the condition feedback is switched. The true requested molecule is used for independent evaluation after reconstruction, not provided to the search. Record actual NSPPK relative L2/cosine, structural profile mismatch, fingerprint similarity, validity, computational cost and paired uncertainty. An improved critic score alone is not evidence that the molecular reconstruction improved.''')
code('''meta=j(A/'metadata.json');print('Protocol:',meta);S=csv(A/'summary.csv');M=csv(A/'measurements.csv');P=csv(A/'paired.csv');show(S[S.size_bin=='all'] if not S.empty else S);show(P[(P.size_bin=='all')&P.metric.isin(['cosine_all','raw_relative_l2','structural_profile_error','morgan_similarity','violations','critic_score','valid_rate','search_seconds'])] if not P.empty else P);print('Independent validation:',j(A/'validation.json'))
''')
md('''## 4. Actual graphs and quality/latency trade-off

Every molecule shown here, when available, is an actual decoded graph. The source reference is displayed only for evaluating reconstruction. A valid and novel molecule need not be identical to the source; both exact conditioning fidelity and independent chemistry/structural metrics matter.''')
code('''if not S.empty:
 s=S[S.size_bin=='all'].set_index('method').loc[['initial','direct','critic','hybrid_direct50']].reset_index()
 metrics=['cosine_all','raw_l2_valid','structure_error_valid','morgan_valid','median_search_s'];fig,axs=plt.subplots(1,len(metrics),figsize=(14,3.5))
 for ax,k in zip(axs,metrics):
  ax.plot(s.method,s[k],'o-',color='#187d82');ax.tick_params(axis='x',rotation=52);ax.set_title(k.replace('_',' '))
 plt.tight_layout();plt.show()
if not M.empty:
 p=M.pivot(index='target_id',columns='method',values=['raw_relative_l2','structural_profile_error','morgan_similarity']);fig,axs=plt.subplots(1,2,figsize=(9,3.7));rows=[]
 for ax,arm in zip(axs,['critic','hybrid_direct50']):
  x=p['raw_relative_l2'][arm]-p['raw_relative_l2']['direct'];y=p['structural_profile_error'][arm]-p['structural_profile_error']['direct'];ax.scatter(x,y,alpha=.65);ax.axhline(0,color='grey',lw=1);ax.axvline(0,color='grey',lw=1);ax.set_xlabel('Δ exact raw L2 vs direct');ax.set_ylabel('Δ true structural error');ax.set_title(arm+' (lower-left is better)');rows.append(dict(arm=arm,both_strictly_improved=int(((x<0)&(y<0)).sum()),raw_improved=int((x<0).sum()),structure_improved=int((y<0).sum()),queries=len(x)))
 plt.tight_layout();plt.show();show(pd.DataFrame(rows))
# Candidate identity/graph display from the exact stored comparison if smiles columns are available.
if not M.empty:
 mode=next((k for k in ('method','feedback_mode','mode','arm') if k in M),None)
 idx=next((k for k in ('target_id','request','query_id','sample') if k in M),None)
 pred=next((k for k in ('smiles','generated_smiles','canonical_smiles','final_smiles') if k in M),None)
 target=next((k for k in ('target_smiles','reference_smiles','query_smiles') if k in M),None)
 if all((mode,idx,pred)):
  mols=[];labels=[]
  for k,t in list(M.groupby(idx))[:6]:
   if target:
    r=Chem.MolFromSmiles(str(t.iloc[0][target]));
    if r is not None:mols.append(r);labels.append(f'{k}: reference')
   for _,row in t.iterrows():
    r=Chem.MolFromSmiles(str(row[pred]));
    if r is not None:mols.append(r);labels.append(str(row[mode]))
  if mols:display(Draw.MolsToGridImage(mols,molsPerRow=min(5,len(M[mode].unique())+int(bool(target))),subImgSize=(240,185),legends=labels))
''')
md('''## 5. Prespecified weight sensitivity and alternate critic target

The primary structure-target critic is compared at direct fractions .25, .50 and .75; changing the blend is not a license to select a winner on these held-out queries. The alternate critic is fitted to a different supervised target, 1 minus the actual source-to-candidate Morgan fingerprint similarity, with a separate train-dev calibration. An optional on-policy critic retrains on valid proposals/local edits from **training** queries before freezing. These are distinct, exploratory tests rather than an unbiased model-selection set.''')
code('''for label,path in [('Structural weight sensitivity',A/'sensitivity'),('Alternate Morgan-target critic',A.parent/'molecular_hybrid_feedback_morgan'),('On-policy structural critic',A.parent/'molecular_hybrid_feedback_onpolicy')]:
 s=csv(path/'summary.csv');p=csv(path/'paired.csv')
 if not s.empty:
  display(Markdown('### '+label));show(s[s.size_bin=='all']);show(p[(p.size_bin=='all')&p.metric.isin(['cosine_all','raw_relative_l2','structural_profile_error','morgan_similarity','violations','valid_rate','search_seconds'])] if not p.empty else p);print('Validation:',j(path/'validation.json'))
''')
md('''## 6. Interpretation and limitations

Exact descriptor feedback gives a precise numerical measure in the requested representation. A learned critic can favor different structural matches or improve search ordering, but any benefit is an empirical question, especially because the critic is trained on finite valid perturbations and mismatches rather than every generated graph. Report held-out paired comparisons rather than tuning on the evaluation set. The on-policy critic produces a small real target-specific improvement (mean true structure error .11575 → .11401 for 50/50 hybrid) while worsening actual raw L2 (.46518 → .47061). All 100 outputs are valid and novel in each arm. Direct remains default for NSPPK-conditioned reconstruction; choose a separate learned score only to optimize a separately established structural or semantic goal. A conditional critic is an optional generic surrogate, not a replacement for an available stronger exact scoring function by default.''')
p=Path('notebooks/experiments/18_modular_condition_feedback.ipynb');n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (py312)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}});nb.write(n,p);print(p,len(cells))
