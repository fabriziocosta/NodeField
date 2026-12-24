"""Build Notebook 20 from measured molecular reverse-conditioning artifacts."""
from pathlib import Path
import nbformat as nbf

OUT=Path("notebooks/experiments/20_general_reverse_conditioning_molecular.ipynb")
nb=nbf.v4.new_notebook()
cells=[]
md=lambda s:cells.append(nbf.v4.new_markdown_cell(s))
code=lambda s:cells.append(nbf.v4.new_code_cell(s))
md("""# 20 — General learned reverse conditioning: molecular graphs

**Research question.** Can a differentiable learned map from an unordered set of node vectors to its conditioning vector replace the special additive projection and provide useful guidance during graph generation?

This notebook uses real molecular graphs and the existing 100k-trained joint-set model as a common warm state. It distinguishes three targets and operations:

- **Known affine constraint:** the trailing 64 standardized root coordinates sum to a fixed SVD projection of the raw 2048-dimensional NSPPK condition.
- **Learned reverse law in the same 64 coordinates:** a set-to-condition regression trained on actual node vectors, without being told which coordinates are additive. A generic minimum-change projection uses its learned Jacobian.
- **Learned full raw condition:** predict all 2048 raw NSPPK counts per node from the node set, including information beyond the known 64-dimensional projection. This is a differentiable estimator, not an exact graph re-embedding.

The condition is exclusively raw NSPPK. Node and edge counts and predicted typed inventory are derived from that input. Reference molecules are used only for post-generation evaluation or an explicitly labeled oracle-node diagnostic. **A lower learned reverse error does not establish that the realized graph has lower actual NSPPK error.**""")
code("""from pathlib import Path
import json, gzip
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=next(x for x in [Path.cwd(),*Path.cwd().parents] if (x/'.artifacts').exists() and (x/'src'/'conditional_node_field_graph_generator'/'experiments').exists())
A=ROOT/'.artifacts/molecular_reverse_condition'
F=A/'final_summary'
pd.set_option('display.max_rows',100)
def j(p):return json.loads((A/p).read_text())
def z(p):return json.load(gzip.open(A/p,'rt'))
""")
md("""## 1. Learning the reverse mapping

A node has 32 local coordinates and 64 additive root coordinates. The learned reverse target is q/N, the average raw NSPPK count profile. Inverting the known truncated root projection is only an approximate raw-descriptor predictor. The learned full map can use all node features and their distribution, rather than the trailing-row sum alone.

A generic transformer estimator and pooled ridge regression (moments, optional random Fourier features) are fitted using 15,084 packed training examples. A 1,000-example train-development set determines the learned predictor **before** generator continuation and held-out evaluation. No graph edges, labels, original condition or reference identity enters the learned reverse estimator.""")
code("""deep=j('reverse_914_summary.json')
ridge=j('reverse_ridge_summary.json')
display(pd.DataFrame(ridge['trials']).sort_values('dev_raw_relative_l2').head(8))
print('Selected on training-development only:',ridge['selected_by_dev'])
display(pd.DataFrame({'Transformer reverse':deep['metrics']['learned'],
                      'selected learned set regression':ridge['metrics']['learned'],
                      'known root linear inverse':ridge['metrics']['linear_inverse'],
                      'analytic root sum':ridge['metrics']['analytic_root_sum']}).T)
x=np.load(A/'reverse_914_history.npy')
plt.figure(figsize=(9,3));plt.plot(pd.Series(x).rolling(50,min_periods=1).mean())
plt.ylabel('Mean raw relative squared error');plt.xlabel('Training step')
plt.title('Differentiable Transformer reverse-map fit (50-step mean)');plt.grid(alpha=.2);plt.show()
""")
md("""## 2. Rediscovering the exact affine law

Fit a separate ordinary set-to-condition linear regression in the same standardized 64-dimensional coordinates as the known additive goal, using all 96 mean node features and size. The estimator is not told the analytic coefficient matrix.

For a generic learned map f(X) and target c, locally solve the minimum-change constraint using its Jacobian J:

**delta = Jᵀ (JJᵀ + damping I)⁻¹ (c − f(X)).**

For a learned map that recovers the linear sum, the undamped one-step correction should reproduce the known affine projection. Test this on the same 100 generated held-out latent sets after generic perturbation, providing only the requested condition to both correction methods.""")
code("""display(pd.Series(j('reverse_projected_summary.json'),name='Learned projected map'))
display(pd.Series(j('learned_projection_benchmark/summary.json'),name='Perturbed generated nodes'))
d=pd.read_csv(A/'learned_projection_benchmark/measurements.csv')
fig,ax=plt.subplots(1,2,figsize=(11,3.4))
ax[0].scatter(d.n,d.before_known_relative,label='Before',alpha=.6)
ax[0].scatter(d.n,d.learned_known_relative,label='Learned projection',alpha=.6)
ax[0].scatter(d.n,d.analytic_known_relative,label='Analytic projection',alpha=.5)
ax[0].set_yscale('log');ax[0].set_xlabel('Heavy atoms');ax[0].set_ylabel('Known sum relative residual');ax[0].legend()
ax[1].scatter(d.n,1000*d.learned_s,label='Learned Jacobian')
ax[1].scatter(d.n,1000*d.analytic_s,label='Analytic closed-form')
ax[1].set_yscale('log');ax[1].set_xlabel('Heavy atoms');ax[1].set_ylabel('ms per projection');ax[1].legend()
fig.tight_layout();plt.show()
""")
md("""The learned map can rediscover an exact affine law from paired node sets and conditions, and the generic projector can reproduce its analytic correction. For a known linear case the analytic formula remains simpler and cheaper. There is no claim that an arbitrary nonlinear condition always has an exact realizable preimage.

## 3. Matched generator continuation, not merely inference-time bypass

All arms start from the same 100k warm checkpoint, same 16k representative training pool, same train/dev indices, same conditioned context and predicted inventory, frozen typed decoder, Hungarian alignment, optimizer schedule and random seed. They undergo 1,200 **actual training updates per arm**.

Exact: known affine output projection at every step. Unprojected: output sum projection disabled through continuation, no learned auxiliary. Learned: no hard output projection, additional full raw learned reverse loss. Exact+learned: hard affine output projection and learned full raw reverse loss. Learned projected: no hard output projection, learned 64-component projected-condition loss. Learned projected+raw: both learned losses, no hard projection.

The q-derived goal remains a shared contextual input for all matched arms. The no-projection arms are genuinely trained with the new output path; their common initialization was previously trained with the known constraint. Optional larger prespecified training-only weight sensitivities are separately labeled.""")
code("""train=[]
for p in [A/'generator_continuation_summary.json',A/'projected_high/generator_continuation_summary.json',A/'raw_high/generator_continuation_summary.json']:
    if not p.exists():continue
    for arm,v in json.loads(p.read_text()).items():
        label=arm if p.parent==A else p.parent.name+'/'+arm
        train.append(dict(arm=label,steps=v['steps'],projection=v['projection'],raw_weight=v['reverse_weight'],
                          projected_weight=v.get('projected_reverse_weight',0),seconds=v['elapsed_seconds'],**v['final']))
display(pd.DataFrame(train).round(5))
fig,ax=plt.subplots(figsize=(10,3.4))
for p in sorted(A.glob('*_history.npy')):
    if p.name.startswith('reverse'):continue
    h=np.load(p);ax.plot(pd.Series(h).rolling(50,min_periods=1).mean(),label=p.stem.replace('_history',''))
ax.set_xlabel('Continuation step');ax.set_ylabel('Total training objective (arm-specific weights)')
ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);plt.show()
""")
md("""The arm-specific total losses are not directly comparable because their auxiliary coefficients differ. Compare the actual dev node loss, graph realization proxy and same-coordinate condition error. Then independently measure real realized graph fidelity.

## 4. Actual held-out molecules

The oracle-node diagnostic uses true held-out node vectors only to measure estimator fidelity itself, not to generate graphs. Every actual generation arm receives the same 100 raw query descriptors and predicted inventories. Its own generated node packet goes through the typed decoder, adaptive exact N/E/connectivity/chemistry initializer, and the same exact raw NSPPK + node search budget.""")
code("""o=pd.read_csv(A/'evaluation_primary/oracle_reverse.csv')
display(o.mean(numeric_only=True).to_frame('Held-out actual-node diagnostic'))
s=pd.read_csv(F/'latent_summary.csv')
actual=s[s.method=='graph_raw_plus_feasibility']
display(actual[['experiment_variant','requests','valid','valid_novel','exact_ne','cosine','raw_l2','morgan','structural_error',
                'exact_identity','distinct_smiles','target_node_rmse','predicted_reverse_l2','exact_sum_error','median_latent_s','median_decode_search_s','evals']].round(5))
""")
code("""native=['warm_exact','exact','unprojected','learned','exact_learned','learned_projected','learned_projected_raw','high_learned_projected',
        'high_raw_learned','high_raw_exact_learned']
g=actual[actual.experiment_variant.isin(native)]
fig,ax=plt.subplots(1,3,figsize=(14,4.5))
for a,col,title in zip(ax,['raw_l2','predicted_reverse_l2','exact_sum_error'],
                       ['Actual NSPPK L2 (lower better)','Learned raw reverse error','Known projected sum residual']):
    a.barh(g.experiment_variant,g[col]);a.invert_yaxis();a.set_title(title);a.grid(axis='x',alpha=.2)
ax[2].set_xscale('log');fig.tight_layout();plt.show()
""")
code("""bins=pd.read_csv(F/'latent_size_summary.csv');bins=bins[bins.method=='graph_raw_plus_feasibility']
fig,ax=plt.subplots(1,2,figsize=(12,3.8))
for m in ['exact','unprojected','learned','learned_projected','warm_exact_learned_refine_raw']:
    d=bins[bins.experiment_variant==m]
    ax[0].plot(d.target_bin,d.raw_l2,marker='o',label=m)
    ax[1].plot(d.target_bin,1000*d.median_latent_s,marker='o',label=m)
for a in ax:a.tick_params(axis='x',rotation=45);a.grid(alpha=.2);a.set_xlabel('Heavy-atom bin')
ax[0].set_ylabel('Actual raw relative L2');ax[1].set_ylabel('Median latent ms');ax[1].set_yscale('log')
ax[0].legend(fontsize=8);fig.tight_layout();plt.show()
""")
md("""## 5. Learned versus analytic projection on identical proposals

Compare direct known affine projection and correction through the learned projected-condition map on the same unprojected generated rows. Tiny floating-point differences may cause different integer graph solutions despite nearly identical latent corrections.

A distinct intervention uses a learned full-raw map reduced to 64 raw SVD coordinates, and another minimizes full raw predicted condition error by bounded latent gradient refinement. For exact-constrained starting rows, the raw refinement preserves the known sum.""")
code("""display(pd.read_csv(F/'learned_vs_analytic_graph_parity.csv'))
for path in sorted(A.glob('evaluation*/learned_projection_metrics.csv')):
    if path.stat().st_size<=1:continue
    d=pd.read_csv(path)
    if len(d):
        keys=[c for c in ['before','after','displacement','analytic_projection_max_abs_error','analytic_projection_rmse'] if c in d]
        print(path.parent.name);display(d.groupby('variant')[keys].mean().round(8))
p=pd.read_csv(F/'latent_paired.csv')
display(p[(p.metric.isin(['raw_relative_l2','morgan_similarity','structural_profile_error','valid_rate'])) &
          (p.group=='graph_raw_plus_feasibility')].round(5))
""")
md("""## 6. Actual molecular renderings

Each row shows one representative query alongside the actual graph realized by each algorithm. These are fixed query examples selected across heavy-atom size bins, not selected for success. Labels report the actual independently computed raw descriptor error.""")
code("""from rdkit import Chem
from rdkit.Chem import Draw
full=[]
for f in sorted(A.glob('evaluation*/generation.json.gz')):
    if 'smoke' in str(f):continue
    r=pd.DataFrame(json.load(gzip.open(f,'rt'))['rows'])
    r['experiment']=f.parent.name;r['experiment_variant']=r.variant
    if f.parent.name=='evaluation_projected_high':r['experiment_variant']='high_'+r.variant
    if f.parent.name=='evaluation_raw_high':r['experiment_variant']='high_raw_'+r.variant
    full.append(r)
r=pd.concat(full,ignore_index=True);r=r[r.method=='graph_raw_plus_feasibility']
samples=r[r.experiment_variant=='warm_exact'].groupby('target_bin',sort=False).target_id.first().tolist()
samples=[samples[k] for k in np.linspace(0,len(samples)-1,5,dtype=int)] if len(samples)>=5 else samples
def grid(methods):
    methods=[m for m in methods if m in set(r.experiment_variant)];mols=[];legends=[]
    for k in samples:
        row=r[r.target_id==k].iloc[0]
        mols.append(Chem.MolFromSmiles(row.target_smiles));legends.append(f'Target, N={row.target_n}')
        for m in methods:
            x=r[(r.target_id==k)&(r.experiment_variant==m)].iloc[0]
            mols.append(Chem.MolFromSmiles(x.smiles) if x.valid else None)
            legends.append(f'{m} L2={x.raw_relative_l2:.3f}' if x.valid else m+' Invalid')
    display(Draw.MolsToGridImage(mols,molsPerRow=len(methods)+1,subImgSize=(245,190),legends=legends))
grid(['exact','unprojected','learned','exact_learned','learned_projected'])
""")
code("""grid(['learned','learned_analytic_projection','learned_learned_sum_projection','learned_learned_refine_raw'])
""")
md("""## 7. Learned vector feedback in actual graph revision

Hold the original packed-100k generated node vectors and saved starting typed graphs fixed. Compare direct actual raw NSPPK feedback, known exact 64-D compressed condition from candidate nodes, learned full raw reverse condition from candidate node sets, and a 50/50 direct/learned hybrid.

The learned vector-feedback weights are calibrated on 255 chemistry-valid local edits of training-dev graphs only. Other objective terms and the fixed 64-candidate budget remain unchanged. Independent actual graph descriptor and structure metrics are computed after candidate selection.""")
code("""display(pd.Series(j('graph_feedback/calibration.json'),name='Train-dev only calibration'))
display(pd.read_csv(F/'graph_feedback_summary.csv').round(5))
p=pd.read_csv(F/'graph_feedback_paired.csv')
display(p[p.metric.isin(['raw_relative_l2','cosine_all','morgan_similarity','structural_profile_error','valid_rate','seconds'])].round(5))
""")
code("""gf=pd.DataFrame(z('graph_feedback/generation.json.gz')['rows'])
mols=[];legends=[]
for k in samples:
    row=gf[gf.target_id==k].iloc[0]
    mols.append(Chem.MolFromSmiles(row.target_smiles));legends.append(f'Target, N={row.target_n}')
    for m in ['initial','direct','projected_exact','learned_reverse','hybrid']:
        x=gf[(gf.target_id==k)&(gf.method==m)].iloc[0]
        mols.append(Chem.MolFromSmiles(x.smiles) if x.valid else None)
        legends.append(f'{m} L2={x.raw_relative_l2:.3f}' if x.valid else m+' Invalid')
display(Draw.MolsToGridImage(mols,molsPerRow=6,subImgSize=(235,180),legends=legends))
""")
md("""## 8. Validation and interpretation

The learned affine reverse law establishes that a known additive identity can be recovered from examples and used by the generic projector. The learned full raw reverse map is a different approximate prediction problem. Distinguish its training/dev and latent performance from actual generated graph reconstruction.

The direct raw descriptor remains an informative baseline; when available and inexpensive, an approximate inverse need not improve it. The modular learned reverse interface is valuable when the map is unknown analytically, not because it must outperform an available exact operator.""")
code("""display(pd.DataFrame(j('final_summary/validation.json')).T)
""")
nb.cells=cells;nb.metadata.kernelspec={"display_name":"Python 3 (py312)","language":"python","name":"python3"}
OUT.parent.mkdir(parents=True,exist_ok=True);nbf.write(nb,OUT);print(OUT)
