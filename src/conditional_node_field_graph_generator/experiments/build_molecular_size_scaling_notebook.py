"""Build Notebook 16, an offline view of the versioned scaling experiments."""
from pathlib import Path
import nbformat as nb

cells=[]
def md(s): cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nb.v4.new_code_cell(s.strip()))

md('''# 16 — Computational scaling with molecular graph size

**Question:** how do training and generation costs grow as the number of atoms increases, and can we reduce the expensive work without sacrificing the reconstruction objective?

The previously strongest learned model used a 20-slot joint-set transformer. Here we extend it to a 38-slot transformer and fit it on 16,084 real ZINC molecules (6–38 heavy atoms; warm-started from the original 30k model). The independent held-out cohort is 96 real molecules spanning 7–37 atoms, stratified into eight size bins and scaffold-disjoint from the old training pool and the new training set. The largest bin has 37-atom queries; only two 38-atom molecules were available for training. Inference receives the raw NSPPK condition and train-predicted inventory only; target molecules are used for scoring.

**Outcome.** Exact feature preparation 140→33 s; real B64 training at 38 atoms 65→45 ms; deterministic neural proposal batch 3.58→1.32 ms per graph. The V2 search preserves the same exact re-embedding objective and full traces, and the adaptive initializer recovers 96/96 valid novel exact-count molecules.

Separate experiments on larger real NCI molecules and synthetic tensor/graph shapes diagnose computational cost outside the trained population range. **Neither is evidence of learned generation quality beyond 38 atoms.** All timings are measured on the Mac in py312; CPU and Apple MPS results, per-example and batched timings, and exact vs approximate improvements are kept separate.''')
code('''from pathlib import Path
import json, gzip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
from rdkit import Chem
from rdkit.Chem import Draw
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src'/'conditional_node_field_graph_generator').is_dir())
A=ROOT/'.artifacts/molecular_size_scaling'
D=ROOT/'docs/experiment_results/molecular_size_scaling'
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.dpi':105,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
colors={'reference':'#a35c48','exact':'#a35c48','fast':'#187d82','optimized':'#187d82','sampled':'#496bb8','adaptive':'#496bb8','constructive':'#9673a6'}
def csv(rel):
    p=A/rel
    if not p.exists():print('Not available:',rel);return pd.DataFrame()
    return pd.read_csv(p)
def j(rel):
    p=A/rel
    return json.loads(p.read_text()) if p.exists() else {}
def gz(rel):
    p=A/rel
    return json.load(gzip.open(p,'rt')) if p.exists() else {}
def show(df,cols=None):
    if not df.empty:display((df[cols] if cols else df).round(4))
def tidy(ax,xlabel='Heavy atoms / nodes',ylabel=None):
    ax.set_xlabel(xlabel)
    if ylabel:ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
''')
md('''## 1. Real data range and training population

The test strata use fixed query identities and disjoint scaffold groups. Computational cost is measured against the actual graph size, not the padded slot count. Training size distribution is not balanced in the rare extreme-size strata; timing tests can repeat examples to maintain fixed batch size, but repeated timing inputs do not establish generalization.''')
code('''cohort=gz('cohort.json.gz')
bins=pd.DataFrame(cohort['bins']).T.rename_axis('size_bin').reset_index()
show(bins)
fig,ax=plt.subplots(figsize=(9,3.1));x=np.arange(len(bins));ax.bar(x-.17,bins['train'],.34,label='Training graphs',color='#187d82');ax.bar(x+.17,bins['targets'],.34,label='Held-out queries',color='#a35c48');ax.set_yscale('log');ax.set_xticks(x,bins.size_bin);tidy(ax,'Heavy-atom stratum','Graphs (log scale)');plt.tight_layout();plt.show()
''')
md('''## 2. Exact feature extraction, not a new descriptor

NSPPK re-embedding was repeatedly computing intermediate rooted feature information and provenance structures. The fast path shares graph and node computations, avoids unused bookkeeping, and caches exact hashes. It retains the original fitted NSPPK projection and numerical local-node coordinates. This matters both during training-data construction and inside the generation search, which repeatedly re-embeds candidate molecules.

The controlled size curve uses 96 real held-out molecules. The preparation experiment also repeats the complete 16,084-graph training extraction with six processes, independently checking every resulting tensor and raw count.''')
code('''F=csv('features/feature_summary.csv');T=csv('features/feature_total.csv');E=csv('features/feature_size_exponents.csv')
if not F.empty:
    f=F[(F.split=='heldout')&(F.cache=='stream')]
    fig,axs=plt.subplots(1,3,figsize=(13,3.6),sharex=True)
    for ax,task,title in zip(axs,['graph_only','graph_and_nodes','data_preparation'],['Graph NSPPK','Graph + projected nodes','Training data preparation']):
        t=f[f.task==task].sort_values('mean_atoms')
        ax.plot(t.mean_atoms,t.reference_mean_ms,'o-',color=colors['reference'],label='Reference');ax.plot(t.mean_atoms,t.optimized_mean_ms,'o-',color=colors['fast'],label='Exact fast');ax.set_title(title);tidy(ax,'Mean heavy atoms','ms / molecule');ax.set_yscale('log')
    fig.tight_layout();plt.show()
    show(f[f.task=='graph_and_nodes'][['size_bin','mean_atoms','reference_mean_ms','optimized_mean_ms','speedup_mean','max_abs_difference']])
    show(E[['task','split','cache','reference_size_exponent','optimized_size_exponent']]);assert F.max_abs_difference.max()==0
prep=pd.DataFrame([j('prep_reference/preparation-summary.json'),j('prep_optimized/preparation-summary.json')]);show(prep[['reference','size','capacity','workers','encoding_seconds','graphs_per_second','root_sum_max_abs_error','exact_arrays']]);print('Whole-cohort speedup:',round(prep.encoding_seconds.iloc[0]/prep.encoding_seconds.iloc[1],2),'×; identical arrays:',all(all(a.values()) for a in prep.exact_arrays))
V=csv('features/v2_repeat3/feature_summary.csv');show(V[(V.task=='graph_only')&(V.split=='heldout')&(V.cache=='stream')][['size_bin','mean_atoms','reference_mean_ms','optimized_mean_ms','speedup_mean','max_abs_difference']] if not V.empty else V)
''')
md('''### Larger actual graph encoding stress (not learned larger generation)

NCI's bundled sample contains 55 valid molecules with 39–122 heavy atoms. The larger examples show how exact local feature extraction scales at a fixed radius, distance and sparse molecular degree distribution. This empirical near-linear trend does not imply a linear worst-case bound for arbitrary dense graphs.''')
code('''L=csv('features/large_feature_summary.csv');show(L)
if not L.empty:
    fig,axs=plt.subplots(1,2,figsize=(9,3.4))
    for ax,task in zip(axs,['graph_only','graph_and_nodes']):
        t=L[L.task==task].sort_values('mean_atoms');ax.plot(t.mean_atoms,t.reference_mean_ms,'o-',label='Reference',color=colors['reference']);ax.plot(t.mean_atoms,t.optimized_mean_ms,'o-',label='Exact fast',color=colors['fast']);ax.set_title(task.replace('_',' '));tidy(ax,'Heavy atoms','ms / molecule')
    plt.tight_layout();plt.show()
I=csv('features/incremental_summary.csv');show(I[['dataset','size_bin','task','mean_atoms','affected_fraction','speedup_amortized','max_abs_difference']] if not I.empty else I)
print('Incremental root updates are exact but their dependency region covers most roots at ordinary ZINC sizes. Keep this option for larger graphs only if it pays off.')
''')
md('''## 3. Training: remove padding and duplicated undirected pairs

The original set transformer attended to every padded slot, and its typed reconstruction head constructed both (i,j) and (j,i) feature tensors although the edge function is symmetric. Active-size batching uses the same checkpoint normalization and only real slots; the upper-triangle implementation evaluates each undirected pair once and sums its expected degree contribution at both endpoints. Mathematical objectives and deterministic model outputs are retained. Same-size bucketing changes the grouping of minibatches (uniform marginal sampling, not the exact original stochastic optimization sequence).

**Actual B=64 training steps:** compare the same real graphs and trained 38-slot weights, legacy full-capacity dense realization versus cropped unordered-pair realization. Subsets of very rare sizes may repeat training examples solely to keep batch size fixed.''')
code('''R=csv('training/real_mps_b64_expanded.csv')
if not R.empty:
    r=R[R.variant.isin(['dense_full','upper_full','dense_crop','upper_crop'])].copy()
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for label,g in r.groupby('variant'):
        g=g.sort_values('n');axs[0].plot(g.n,g.step_ms,'o-',label=label.replace('_',' '));axs[1].plot(g.n,g.mps_after_realization_mb,'o-',label=label.replace('_',' '))
    tidy(axs[0],ylabel='Complete MPS step (ms)');tidy(axs[1],ylabel='Live MPS memory after realization (MiB)');plt.tight_layout();plt.show()
    t=r.pivot(index='n',columns='variant',values='step_ms');t['dense full / upper crop']=t.dense_full/t.upper_crop;show(t.reset_index())
    show(r[['n','variant','padded_width','pair_feature_mb','matching_ms','realization_forward_ms','backward_ms','step_ms']])
    active=r[r.variant=='upper_crop'];print('Empirical small-size power fit (fixed B64): exponent',round(np.polyfit(np.log(active.n),np.log(active.step_ms),1)[0],2))
print('Actual expanded training:',j('expanded_model/training-summary.json'))
print('Theoretical fixed-batch cost: O(B*N) per-node projection + O(B*N²) attention/pair head + worst-case O(B*N³) matching; measured small-size fit is not asymptotic.')
''')
md('''### Beyond the real training distribution: synthetic shape stress

A dense transformer and typed-pair head retain quadratic work as N grows; Hungarian assignment has cubic worst-case complexity. The exact improvements reduce redundant work and allocation but do not remove those bounds. The synthetic stress uses fixed B=8, 8–256 nodes, with randomized tensor values. Optional pair checkpointing trades additional compute for lower memory; it is not the default.''')
code('''fig,axs=plt.subplots(1,2,figsize=(10,3.5))
for ax,device in zip(axs,['mps','cpu']):
    t=csv(f'training/synthetic_{device}_b8.csv');t=t[t.variant.isin(['dense_crop','upper_crop']) & (t.status=='ok')]
    for label,g in t.groupby('variant'):
        g=g.sort_values('n');ax.plot(g.n,g.step_ms,'o-',label=label.replace('_',' '))
    ax.set_title(device.upper()+' synthetic B=8');ax.set_xscale('log');ax.set_yscale('log');tidy(ax,ylabel='Step time (ms)')
plt.tight_layout();plt.show()
for path in sorted((A/'training').glob('synthetic_cpu_b8_memory_isolated_*.csv')):
    t=pd.read_csv(path);show(t[['variant','n','step_ms','peak_process_rss_mb']])
''')
md('''### Node alignment: exact Hungarian matching is retained

GPU-batched costs and sparse top-k candidate matching were tested on actual frozen generated/true rows and controlled larger shapes. Sparse assignment can improve deliberately ambiguous Gaussian matching but generally becomes slower on near-realistic errors or incurs dense fallbacks/gaps. Cancelling row/column norm terms is mathematically objective-preserving for complete matching, and speeds up some ambiguous 512-node cases, but changes tied correspondences and hence possibly adjacency supervision. Keep the current exact matching implementation.''')
code('''M=csv('matching_scaling/matching_real_mps.csv');S=csv('matching_scaling/matching_synthetic_mps_dot.csv');
if not M.empty and not S.empty:
    fig,axs=plt.subplots(1,2,figsize=(10,3.5))
    for label,t in M[M.method.isin(['current_numpy_dense','device_batched_dense','numpy_sparse_k8'])].groupby('method'):t=t.sort_values('n');axs[0].plot(t.n,t.total_ms,'o-',label=label)
    for label,t in S[(S.scenario=='composed_real_pairs')&S.method.isin(['current_numpy_dense','numpy_dot_dense','device_dot_dense'])].groupby('method'):t=t.sort_values('n');axs[1].plot(t.n,t.total_ms,'o-',label=label)
    axs[0].set_title('Real B64 matching');axs[1].set_title('Synthetic composed node pairs B8');tidy(axs[0],ylabel='Matching + gather (ms)');tidy(axs[1],ylabel='Matching + gather (ms)');plt.tight_layout();plt.show()
    show(S[(S.n==512)&S.method.isin(['current_numpy_dense','numpy_dot_dense'])][['scenario','method','total_ms','mean_cost_gap','same_assignment_fraction','mean_same_row_fraction']])
''')
md('''### Exploratory sampled nonbond loss for expensive pair MLPs

All true edges are scored, but only K·N nonedges are sampled, with inverse inclusion-probability weights. Edge-existence BCE is an unbiased estimate of the complete pair loss and true-bond, atom and degree labels remain exact. The nonlinear consistency penalties on estimated probability sums are not exact. The method therefore remains optional until trained-quality equivalence is established. The cheap pair selection and transformer still have quadratic work.''')
code('''S=csv('sampled_stress/sampled_stress_summary.csv')
if not S.empty:
    fig,axs=plt.subplots(1,2,figsize=(9,3.4))
    for label,t in S.groupby('variant'):
        t=t.sort_values('n');axs[0].plot(t.n,t.step_ms,'o-',label=label);axs[1].plot(t.n,t.post_forward_live_mib,'o-',label=label)
    tidy(axs[0],ylabel='Synthetic B=8 step (ms)');tidy(axs[1],ylabel='Live memory after forward (MiB)');plt.tight_layout();plt.show();show(S)
    for label,t in S[S.n>=64].groupby('variant'):print(label,'64–256 synthetic B8 exponent',round(np.polyfit(np.log(t.n),np.log(t.step_ms),1)[0],2))
print('Matched real-data training:',j('expanded_model/sampled_realization_summary.json'))
C=csv('expanded_model/sampled_realization_times.csv')
if not C.empty:
    fig,ax=plt.subplots(figsize=(8,3));
    for label,t in C[C.steps>=8].groupby('variant'):ax.plot(t.n,t.median_ms,'o-',label=label)
    tidy(ax,ylabel='Real training step (ms)');plt.tight_layout();plt.show()
''')
md('''## 4. Neural proposal generation: batch by active population

The expensive graph reconstruction is not the transformer forward pass itself. Given the same 96 raw conditioning vectors, deterministic node sets and typed probabilities are generated by the full padded reference, cropped single requests, and equal-size batches. Batch the recurrently requested sizes, preserve numerical conditioning and verify assigned atom inventories. The input graph encoding is not counted here because the deployment input is already a vector.''')
code('''P=csv('expanded_model_benchmark/proposal_inference.csv');show(csv('expanded_model_benchmark/proposal_inference_summary.csv'));print(j('expanded_model_benchmark/proposal_equivalence.json'))
if not P.empty:
    p=P.assign(ms_per_graph=P.total_ms/P.batch_size).groupby(['mode','n']).ms_per_graph.median().reset_index();fig,ax=plt.subplots(figsize=(9,3.5))
    for label,g in p.groupby('mode'):ax.plot(g.n,g.ms_per_graph,'o-',label=label.replace('_',' '),ms=3)
    tidy(ax,ylabel='Proposal + typed packet (ms/molecule)');plt.tight_layout();plt.show()
''')
md('''## 5. Actual learned molecular generation, from raw conditioning only

The original 20-slot checkpoint cannot serve larger queries. On matched small queries compare against it; the expanded 38-slot checkpoint and later decoder adaptation are evaluated separately. Every plot and graph below comes from actual generated and independently re-embedded molecules. The fixed budget is 64 candidate graphs for each search objective; all-request cosine includes invalid attempts as zero, while raw error is measured on valid reconstructions.''')
code('''names={'Old 30k (≤20)':'generation_old_small','Expanded, fixed decoder':'generation_expanded_frozen','Expanded, adapted decoder':'generation_expanded_adapted','Extra exact realization':'generation_expanded_exact_extra','Extra sampled realization':'generation_expanded_sampled_extra'}
G={label:csv(path+'/generation_summary.csv') for label,path in names.items() if (A/path/'generation_summary.csv').exists()}
fig,axs=plt.subplots(2,2,figsize=(12,7))
for label,g in G.items():
    t=g[g.method=='graph_raw_plus_feasibility'].sort_values('n');axs[0,0].plot(t.n,t.cosine_all,'o-',label=label);axs[0,1].plot(t.n,t.valid/t.requests,'o-',label=label);axs[1,0].plot(t.n,t.raw_l2_valid,'o-',label=label);axs[1,1].plot(t.n,t.median_seconds,'o-',label=label)
for ax,yl in zip(axs.flat,['All-request NSPPK cosine','Valid fraction','Relative raw L2 (valid)','64-eval refinement (s; measured wall latency)']):tidy(ax,ylabel=yl)
fig.tight_layout();plt.show()
f=G['Expanded, fixed decoder'];g=f[f.method=='graph_raw_plus_feasibility'].sort_values('n');show(g[['target_bin','n','requests','valid','valid_novel','exact_ne','cosine_all','raw_l2_valid','target_node_rmse','median_seconds']]);print('Independent reference-kernel verification:',j('generation_expanded_frozen/validation.json'))
''')
code('''f=G['Expanded, fixed decoder'];initial=f[f.method=='initial'].sort_values('n');search=f[f.method=='graph_raw_plus_feasibility'].sort_values('n');fig,ax=plt.subplots(figsize=(9,3.5));ax.plot(search.n,search.proposal_ms_per_graph/1000,'o-',label='Neural packet (batched)');ax.plot(initial.n,initial.median_seconds,'o-',label='Typed MILP initial graph');ax.plot(search.n,search.median_seconds,'o-',label='64 graph re-embedding evaluations');ax.set_yscale('log');tidy(ax,ylabel='Median stage latency (s; log scale)');plt.tight_layout();plt.show()
# Reference and actual generated graph, one median-fidelity valid output per bin.
df=pd.DataFrame(gz('generation_expanded_frozen/generation.json.gz')['rows']);v=df[(df.method=='graph_raw_plus_feasibility')&df.valid];mols=[];legends=[]
for k,t in v.groupby('target_bin',sort=False):
    r=t.iloc[np.argmin(np.abs(t.graph_cosine-t.graph_cosine.median()))];mols.extend([Chem.MolFromSmiles(r.target_smiles),Chem.MolFromSmiles(r.smiles)]);legends.extend([f'{k}: reference ({r.target_n} atoms)',f'Generated | cosine {r.graph_cosine:.3f}'])
if mols:display(Draw.MolsToGridImage(mols,molsPerRow=2,subImgSize=(350,230),legends=legends))
''')
md('''### Independent confirmation: new scaffold groups, same trained weights

A separate 42-query cohort excludes all training scaffolds and previous query scaffold groups. There were no eligible new 37–38-atom scaffold groups remaining, so this confirmation spans actual sizes 10–34 only. Compare the exact and sampled realization continuations and the adaptive decoder on the same new conditioning vectors.''')
code('''from conditional_node_field_graph_generator.experiments.molecular_paired_summary import paired_difference
print('Cohort validation:',j('cohort-validation.json'))
CC={label:pd.DataFrame(gz(path+'/generation.json.gz').get('rows',[])) for label,path in {'Exact continuation':'confirmation_exact_extra','Sampled continuation':'confirmation_sampled_extra','Exact + adaptive':'confirmation_adaptive'}.items() if (A/path/'generation.json.gz').exists()}
if CC:
    CC={label:g[g.method=='graph_raw_plus_feasibility'] for label,g in CC.items()};out=[]
    for label,g in CC.items():out.append(dict(variant=label,requests=len(g),valid=int(g.valid.sum()),cosine_all=g.graph_cosine.fillna(0).mean(),raw_l2_valid=g.loc[g.valid,'raw_relative_l2'].mean()))
    show(pd.DataFrame(out))
    a=CC.get('Exact continuation');
    if a is not None:
        for label,b in CC.items():
            if label=='Exact continuation':continue
            print(label,'minus exact continuation');show(paired_difference(a,b,keys=['target_id','draw'],group='target_id',metrics=['graph_cosine','raw_relative_l2','valid']))
''')
md('''## 6. Faster reconstruction search can purchase fidelity

Replaying the already-generated learned packets from the same valid initial graph isolates the re-embedding optimization (same graph, seed, constraints, objective and evaluation budget). For a subset, verify that the 64-evaluation result, loss, and entire beam trace are identical to the original implementation. Then increase the fast budget to 128 and 256 on the same valid starts. Budgets are run independently and are not guaranteed to be nested.''')
code('''B=csv('budget/budget_summary.csv'); paired=csv('budget/paired_64_speedup.csv');print(j('budget/budget_metadata.json'))
if not paired.empty:
    show(paired[['target_bin','n','reference','fast','speedup']]);print('Median matched replay speedup',paired.speedup.median())
    fig,axs=plt.subplots(1,3,figsize=(13,3.4))
    for budget,g in B[B.method=='fast'].groupby('budget'):
        g=g.sort_values('n');axs[0].plot(g.n,g.median_seconds,'o-',label=f'{budget} fast evals');axs[1].plot(g.n,g.mean_cosine,'o-',label=str(budget));axs[2].plot(g.n,g.mean_raw_l2,'o-',label=str(budget))
    g=B[B.method=='reference'].sort_values('n');axs[0].plot(g.n,g.median_seconds,'o--',label='64 reference (subset)',color=colors['reference']);tidy(axs[0],ylabel='Seconds');tidy(axs[1],ylabel='Cosine');tidy(axs[2],ylabel='Raw relative L2');plt.tight_layout();plt.show()
    d=csv('budget/budget_timings.csv');show(d[d.method=='fast'].groupby('budget')[['seconds','cosine','raw_l2']].mean().reset_index())
''')
md('''## 7. Solver scaling and alternative initialization strategies

The typed decoder must solve a constrained graph construction problem. Exact MILP assembly and feasibility calculation can be made cheaper without changing the objective. The MILP itself, however, has combinatorial worst-case runtime. Screening limits candidate pairs using learned scores with a fallback; constructive initialization finds a valence-constrained graph quickly, but may be worse in descriptor fidelity. These are not equivalent to the full learned decoder objective.

For the exact pre/post search curve, the oracle stratum supplies true node vectors and atom labels solely to stress computational capacity; the saved learned-packet stratum is evaluated separately. The adaptive policy is evaluated on the actual expanded learned packets.''')
code('''DS=csv('decoder/summary.csv');r=DS[(DS.source.str.contains('oracle',case=False)) & (DS.stage=='graph_raw_plus_feasibility')] if not DS.empty else DS
if not r.empty:
    fig,ax=plt.subplots(figsize=(8,3.4));
    for label,t in r.groupby('method'):t=t.sort_values('n_mean');ax.plot(t.n_mean,t.median_seconds,'o-',label=label)
    tidy(ax,ylabel='64-eval search seconds');plt.tight_layout();plt.show()
print('Exact paired search study:',j('decoder/metadata.json'))
V=csv('decoder/v2/summary.csv');show(V[(V.stage=='graph_raw_plus_feasibility')][['size_bin','method','requests','seconds','same_trace','same_adjacency']] if not V.empty else V);print('V2 trace equivalence:',j('decoder/v2/metadata.json'))
C=csv('decoder/constructive/paired_comparison.csv');show(C[C.size_bin.isin(['all','21+','33+','37-38'])] if not C.empty else C)
CS=csv('decoder/constructive/measurements.csv')
if not CS.empty:
    s=CS.groupby(['size_bin','method']).agg(n=('n','mean'),valid=('final_valid','mean'),decode=('decode_seconds','median'),total=('total_seconds','median'),cosine=('final_cosine','mean')).reset_index();fig,axs=plt.subplots(1,3,figsize=(13,3.5));
    for lab,t in s.groupby('method'):
        t=t.sort_values('n');axs[0].plot(t.n,t.decode,'o-',label=lab);axs[1].plot(t.n,t.valid,'o-',label=lab);axs[2].plot(t.n,t.cosine,'o-',label=lab)
    axs[0].set_yscale('log');tidy(axs[0],ylabel='Initial solver (s; log)');tidy(axs[1],ylabel='Valid fraction');tidy(axs[2],ylabel='Cosine (valid)');plt.tight_layout();plt.show()
''')
md('''### Adaptive screened solver with constructive fallback (V2, actual learned requests)

At N≤20 use the full solver; above 20 screen the dense typed predictions to plausible incident pairs, reserving a fallback to the full graph. If no valid exact-N/E graph can be obtained, use the constructive method only as a fallback. This is a practical size-aware policy rather than an exact surrogate for the MILP score.''')
code('''AD=csv('decoder/adaptive/paired_comparison.csv');show(AD[['size_bin','requests','ref_valid','alt_valid','ref_cosine_all','alt_cosine_all','raw_change','raw_lo95','raw_hi95','ref_median_decode_s','alt_median_decode_s','median_total_speedup']] if not AD.empty else AD)
if not AD.empty:
    t=AD[~AD.size_bin.isin(['all','21+','33+'])].copy();t['low']=t.size_bin.str.split('-').str[0].astype(int);t=t.sort_values('low');fig,axs=plt.subplots(1,2,figsize=(9,3.3));xx=np.arange(len(t));axs[0].plot(xx,t.ref_median_decode_s,'o-',label='All pairs');axs[0].plot(xx,t.alt_median_decode_s,'o-',label='Adaptive');axs[0].set_yscale('log');axs[1].plot(xx,t.ref_valid/t.requests,'o-',label='All pairs');axs[1].plot(xx,t.alt_valid/t.requests,'o-',label='Adaptive');
    for ax,yl in zip(axs,['Initial solver latency (s)','Valid exact N/E fraction']):ax.set_xticks(xx,t.size_bin,rotation=30);tidy(ax,'Heavy-atom bin',yl)
    plt.tight_layout();plt.show()
''')
md('''### Larger real molecules: oracle computational stress, not a trained model

At 39–122 atoms, the fitted feature encoder and typed decoder can be timed on true node embeddings and known atom counts, but this does not exercise learned conditioning-only node generation. Whether MILP finds a chemically valid solution within its time limit is itself a scaling diagnostic. A constructed fallback can generate a valid exact-count starting graph, while raw NSPPK fidelity must still be measured.''')
code('''N=csv('decoder/nci_large/measurements.csv')
if not N.empty:
    t=N[N.stage=='graph_raw_plus_feasibility'];show(t[['n','method','seconds','evaluated','same_final_adjacency','same_trace']])
    fig,ax=plt.subplots(figsize=(8,3.4))
    for label,g in t.groupby('method'):
        g=g.sort_values('n');ax.plot(g.n,g.seconds,'o-',label=label)
    tidy(ax,ylabel='64-eval search seconds');plt.tight_layout();plt.show()
    show(N[N.stage.str.contains('milp|decode',case=False,regex=True)][['n','method','seconds','valid','exact_counts','cosine','raw_l2','candidate_pairs']])
''')
md('''## 8. Optional learned pair-ranker: cheap screening before the typed MLP

A low-dimensional symmetric score ranks likely edges from the same frozen node contexts, then the expensive typed-pair MLP sees the candidate union. The full dot-product matrix is still quadratic and row selection has overhead. This can pay at larger sizes; at ordinary 38-atom sizes the exact upper-triangle head is very cheap and screening may be slower. Candidate restriction is approximate and requires actual validity/fidelity tests, not just teacher-edge recall.''')
code('''Q=csv('pair_screening/heldout_recall.csv');show(Q.groupby(['kind','variant','k'])[['true_recall','teacher_top_e_recall','candidate_pairs','total_pairs']].mean().reset_index() if not Q.empty else Q)
H=csv('pair_screening/head_timing_synthetic_mps_connect.csv')
if not H.empty:
    h=H[(H.batch_size==8)&((H.method=='exact_upper')|(H.k==6))];fig,axs=plt.subplots(1,2,figsize=(9,3.4))
    for label,t in h.groupby('method'):t=t.sort_values('n');axs[0].plot(t.n,t.median_ms,'o-',label=label);axs[1].plot(t.n,t.candidate_pairs,'o-',label=label)
    tidy(axs[0],ylabel='B=8 typed head (ms)');tidy(axs[1],ylabel='Expensive pairs / graph');plt.tight_layout();plt.show()
QG=csv('pair_screening/quality_summary.csv');show(QG[['variant','method','requests','valid','exact_ne','cosine_all','raw_l2_valid','median_total_init_seconds','candidate_pairs']] if not QG.empty else QG);show(csv('pair_screening/quality_paired.csv'))
''')
md('''## 9. Bounded move-sampling stress on very large sparse graphs

The graph search samples a bounded number of moves per state. At very large N, explicitly allocating all absent-pair indices is unnecessarily expensive. Rank/select represents the complement using sorted present-edge ranks; rejection sampling gives the same error-weighted missing-pair distribution. Uniform sampling retains the exact seeded move sequence; weighted sampling has the same distribution but different precise random draws. The dense adjacency input and scan remain quadratic, but temporary pair-index memory shrinks markedly. Use this optimization automatically only from 512 nodes, where the measured timing crosses over; force it on smaller large graphs only if temporary memory is the governing constraint.''')
code('''M=csv('moves/move_sampling_summary.csv');show(M)
if not M.empty:
    t=M[M.dataset.str.contains('synthetic')];fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    for label,g in t.groupby('variant'):
        g=g.sort_values('n');axs[0].plot(g.n,g.median_ms,'o-',label=label);axs[1].plot(g.n,g.peak_mib,'o-',label=label)
    for ax in axs:ax.set_xscale('log');ax.set_yscale('log')
    tidy(axs[0],ylabel='96 sampled moves (ms)');tidy(axs[1],ylabel='Temporary traced memory (MiB)');plt.tight_layout();plt.show()
''')
md('''## 10. Dataset-size scalability (actual 100k graphs) and production throughput

A disk-backed packed representation stores only active node rows and typed edge triples across the dataset, reconstructing dense adjacency for the current minibatch. The vectorized batch path is bitwise identical to the original padded arrays. Whole-dataset memory is reduced without changing the learned objective, and batch padding stays cropped.

The 100k ZINC training corpus keeps the 16,084 expanded graph prefix and appends canonical unique molecules, excluding current held-out scaffold groups. The one-pass timing run uses a warm start and is not a convergence/data-volume quality comparison. Inventory fitting is a one-off step distinct from the neural epochs.''')
code('''p16=j('packed_16k_data/packed-manifest.json');p100=j('packed_100k_data/packed-manifest.json');show(pd.DataFrame([p16,p100]));show(pd.DataFrame([j('packed_batch_benchmark_v2/dense.json'),j('packed_batch_benchmark_v2/packed.json')]));print('Batch exact equivalence:',j('packed_batch_benchmark_v2/batch_equivalence.json'))
print('Actual 100k training run:',j('packed_100k_model/training-summary.json'))
rows=[]
for label,path in [('Expanded checkpoint','throughput_100'),('100k one-pass continuation','throughput_100k_model')]:
 d=gz(path+'/generation.json.gz');
 if d:
  r=pd.DataFrame(d['rows']);r=r[r.method=='graph_raw_plus_feasibility'];rows.append(dict(model=label,queries=len(r),valid=int(r.valid.sum()),cosine=r.graph_cosine.fillna(0).mean(),raw_L2=r.raw_relative_l2.mean(),workers=d['metadata']['workers'],adaptive_generation_wall_seconds=d['metadata']['reconstruction_wall_seconds']))
show(pd.DataFrame(rows))
''')
md('''## 11. Conclusions and limitations

- Training and neural generation now avoid padded rows and duplicate undirected features; this is an exact implementation improvement within the current set architecture. Feature extraction is exact. The measured acceleration enables more reconstruction evaluations for the same compute.
- At fixed search budget, the main remaining efficiency issue switches from feature calculations to graph initialization and search exploration as molecule size grows. A valid generated graph is not necessarily a faithful reconstruction; both must be measured. Approximate candidate ranking, screened MILP, and constructive fallback are separate policies with explicit quality checks.
- Keep local-radius NSPPK assumptions in mind: near-linear timing is measured on sparse molecules, not guaranteed for dense graphs. Full self-attention and exact assignment are still expensive at large N; a cheap top-k pair ranker and sampled realization loss can reduce the expensive pair computations but need not eliminate every quadratic operation. Larger synthetic timings and oracle NCI tests do not establish learned conditional generation beyond the training range.

The exact realization continuation is the preferred current learned generator. The sampled-pair objective gains memory at larger synthetic sizes but has higher error on the fresh real-molecule test; the screened/adaptive solver is a better near-term route for larger molecules.

See the experiment reports in `docs/experiment_results/molecular_size_scaling/` for exact settings, validation, reproducible commands, and the independent controls.''')

p=Path('notebooks/experiments/16_molecular_size_scaling.ipynb');p.parent.mkdir(parents=True,exist_ok=True);n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (py312)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}});nb.write(n,p);print(p,len(cells))
