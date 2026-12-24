"""Shared independent evaluation for molecular proposal/decoder ablations."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw
from nsppk import NSPPK

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    read_json_gz,parse_case,molecule,GRAPH_KERNEL,scaffold_group,FP,executor_map,
)
from conditional_node_field_graph_generator.experiments.molecular_inventory_prediction import inventory
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph,ELEMENTS

METHODS=("initial","graph_raw_plus_feasibility","graph_raw_only_feasibility")
METHOD_LABELS={"initial":"Initial","graph_raw_plus_feasibility":"Node + raw NSPPK + feasibility",
               "graph_raw_only_feasibility":"Raw NSPPK + feasibility only",
               "root_uniform":"Uniform root objective","root_targeted":"Root residual targeted",
               "root_targeted_sqrt":"Root residual + sqrt counts","root_targeted_node":"Root residual + node consistency",
               "more_reencoding":"More graph re-encoding","alternating_1":"Alternating projection 1","alternating_2":"Alternating projection 2",
               "feedback_search":"Matched field-guided graph re-encoding"}
VARIANT_LABELS={
    "raw_baseline":"Raw mixture","learned_inventory":"Learned atom/bond inventory",
    "local_support":"Local node support","inventory_support":"Inventory + support",
    "joint_size_inventory_support":"Learned size + inventory + support",
    "retrieval_seed":"Training-neighbor seed",
    "retrieval_count_seed":"Training neighbor, exact N/E",
    "retrieval_inventory_seed":"Training neighbor, inferred inventory",
    "root_sum":"Conditional root-sum dictionary",
    "root_sum_degree":"Root-sum, exact degree sum",
    "score_field":"NodeField score sampler","score_field_masked":"NodeField score sampler, fixed population","direct_mixture_head":"NodeField direct mixture + head",
    "mixture_warm_start":"NodeField mixture warm-start",
    **{f"mixture_joint_{s}":f"Sequential + joint {s} steps" for s in (0,5,20,50,100)},
    **{f"mixture_masked_{s}":f"Mask-fixed joint {s} steps" for s in (0,5,20,50)},
    **{f"mixture_masked_{s}_eta001":f"Mask-fixed gentle {s} steps" for s in (20,50)},
    **{f"mixture_fixed_head_{s}":f"Same topology head, joint {s} steps" for s in (0,1,5,20,50)},
    **{f"mixture_fixed_head_{s}_exact_rank":f"Exact predicted rank, joint {s} steps" for s in (0,1,5,20,50)},
    "score_field_masked_exact_rank":"Fixed-population score sampler, exact predicted rank",
    "mixture_64":"Mixture 64","mixture_256":"Mixture 256",
    "empirical_codebook":"Empirical codebook","conditional_codebook":"Condition-local codebook",
}


def load_variant_results(root):
    root=Path(root);frames=[];metas={}
    paths=[p for p in root.glob("*.json.gz") if p.name in ("challenge.json.gz","proposal-challenge.json.gz") or p.name.startswith("field-")]
    for path in paths:
        d=read_json_gz(path);m=d["metadata"];r=pd.DataFrame(d["rows"])
        frames.append(r);metas[m["train_size"]]=m
    if not frames:return pd.DataFrame(),{}
    return pd.concat(frames,ignore_index=True),metas


def validate_variants(rows,metas,manifest,*,fresh=False,workers=8):
    results={}
    for size,meta in sorted(metas.items()):
        g=rows[rows.train_size==size];n=len(meta["targets"]);variants=meta["variants"];methods=meta["methods"]
        assert len(g)==n*meta["draws"]*len(variants)*len(methods)
        assert not g.duplicated(["target_id","draw","variant","method"]).any()
        assert set(g.target_smiles)==set(meta["targets"])<=set(manifest["heldout"])
        if "additive_sum_relative_l2" in g:
            projected=g[g.variant.str.startswith(("additive_projected_","additive_proposal_aware_","residual_projected_","dictionary_projected_","dictionary_prior_projected_","surrogate_"))]
            if len(projected):assert projected.additive_sum_relative_l2.max()<1e-4
        if fresh:
            assert not set(meta["targets"])&set(manifest["targets"])
            excluded=meta.get("exclusion_targets",manifest["targets"])
            assert set(manifest["targets"])<=set(excluded)
            old_groups={scaffold_group(parse_case(s)) for s in excluded}
            assert not old_groups&{scaffold_group(parse_case(s)) for s in meta["targets"]}
        # Generation code independently checks disjoint training/query groups.
        # The archived data must also have no shared canonical identities.
        train=set(manifest["train"][:size]);assert not train&set(meta["targets"])
        target=[parse_case(s) for s in meta["targets"]]
        first=parse_case(manifest["train"][0])
        kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(first.atoms,first.adjacency)])
        qraw=kernel.transform([typed_graph(c.atoms,c.adjacency) for c in target]).toarray()
        qnorm=np.linalg.norm(qraw,axis=1);graphs=[]
        vs=g[g.valid]
        cycles=np.array([np.count_nonzero(np.triu(c.adjacency,1))-len(c.atoms)+1 for c in target])
        rows.loc[g.index,"target_cycle_rank"]=cycles[g.target_id.to_numpy(int)]
        rows.loc[g.index,"target_edges"]=np.array([np.count_nonzero(np.triu(c.adjacency,1)) for c in target])[g.target_id.to_numpy(int)]
        rows.loc[vs.index,"realized_cycle_rank"]=vs.realized_edges-vs.realized_n+1
        for r in vs.itertuples():
            atoms=np.asarray(r.atoms,int);a=np.asarray(r.adjacency,np.int8)
            mol=molecule(atoms,a);assert mol is not None
            assert Chem.MolToSmiles(mol,isomericSmiles=False)==r.smiles
            assert bool(r.novel)==(r.smiles not in train)
            assert r.target_smiles==meta["targets"][int(r.target_id)]
            if str(r.variant).endswith("_exact_rank"):
                assert r.realized_edges-r.realized_n+1==r.predicted_cycle_rank
            actual=inventory(target[int(r.target_id)])
            candidate=np.r_[len(atoms),np.bincount(atoms,minlength=len(ELEMENTS)),
                            np.bincount(a[np.triu_indices(len(atoms),1)],minlength=4)[1:]]
            rows.loc[r.Index,"atom_l1"]=float(np.abs(candidate[1:1+len(ELEMENTS)]-actual[1:1+len(ELEMENTS)]).sum())
            rows.loc[r.Index,"bond_l1"]=float(np.abs(candidate[1+len(ELEMENTS):]-actual[1+len(ELEMENTS):]).sum())
            if r.variant.startswith("retrieval_") and r.method=="initial":assert not r.novel
            graphs.append(typed_graph(atoms,a))
        vec=kernel.transform(graphs).toarray()
        target_raw=qraw[vs.target_id.to_numpy(int)];norm=np.linalg.norm(vec,axis=1);qn=qnorm[vs.target_id.to_numpy(int)]
        cosine=np.sum(vec*target_raw,axis=1)/(norm*qn)
        l2=np.linalg.norm(vec-target_raw,axis=1)/qn
        assert np.allclose(cosine,vs.graph_cosine,atol=2e-5)
        assert np.allclose(l2,vs.raw_relative_l2,atol=2e-5)
        # Does the generated molecule match its own query more than others?
        # Cohort-relative ranks, with tied ranks averaged; never used in generation.
        if n>1:
            sims=(vec@qraw.T)/(norm[:,None]*qnorm[None,:])
            distances=np.sqrt(np.maximum(0,(vec*vec).sum(1)[:,None]+(qraw*qraw).sum(1)[None,:]-2*vec@qraw.T))/qnorm[None,:]
            target_ids=vs.target_id.to_numpy(int); ix=np.arange(len(vs))
            true_cos=sims[ix,target_ids];true_l2=distances[ix,target_ids]
            other=np.ones_like(sims,dtype=bool);other[ix,target_ids]=False
            other_cos=np.where(other,sims,np.nan)
            other_l2=np.where(other,distances,np.nan)
            rows.loc[vs.index,"condition_cosine_margin"]=true_cos-np.nanmean(other_cos,axis=1)
            rows.loc[vs.index,"condition_l2_margin"]=np.nanmean(other_l2,axis=1)-true_l2
            rows.loc[vs.index,"condition_cosine_rank"]=1+(sims>true_cos[:,None]+1e-7).sum(1)+.5*((np.abs(sims-true_cos[:,None])<=1e-7).sum(1)-1)
            rows.loc[vs.index,"condition_l2_rank"]=1+(distances<true_l2[:,None]-1e-7).sum(1)+.5*((np.abs(distances-true_l2[:,None])<=1e-7).sum(1)-1)
        for _,group in g.groupby(["target_id","draw","variant"]):
            assert set(group.method)==set(methods)
            firstrow=group[group.method=="initial"].iloc[0]
            if firstrow.valid:
                if not meta.get("allow_inventory_alternatives",False):
                    assert all(a==firstrow.atoms for a in group[group.valid].atoms)
                else:
                    assert group[group.valid].realized_n.nunique()==1
                assert group[group.valid].realized_edges.nunique()==1
                if "predicted_atom_inventory" in firstrow and isinstance(firstrow.predicted_atom_inventory,list):
                    assert np.bincount(np.asarray(firstrow.atoms,int),minlength=len(ELEMENTS)).tolist()==firstrow.predicted_atom_inventory
            else:assert not group.valid.any()
        results[str(size)]=dict(outputs=len(g),valid=int(g.valid.sum()),paired=True,
            chemistry_rechecked=True,cosine_recomputed=True,raw_l2_recomputed=True,
            fresh_challenge=fresh,maximum_cosine_error=float(np.max(np.abs(cosine-vs.graph_cosine))),
            maximum_relative_l2_error=float(np.max(np.abs(l2-vs.raw_relative_l2))))
    return results


def summarize_variants(rows):
    r=[]
    for (size,variant,method),g in rows.groupby(["train_size","variant","method"],sort=False):
        v=g[g.valid];diversity=[]
        for _,h in v.groupby("target_id"):
            fps=[FP.GetFingerprint(Chem.MolFromSmiles(s)) for s in h.smiles]
            ds=[1-DataStructs.TanimotoSimilarity(fps[i],fps[j]) for i in range(len(fps)) for j in range(i)]
            if ds:diversity.append(np.mean(ds))
        r.append(dict(train_size=size,variant=variant,method=method,requests=len(g),valid_count=int(g.valid.sum()),
            valid_rate=g.valid.mean(),cosine_valid=v.graph_cosine.mean(),cosine_all=g.graph_cosine.fillna(0).mean(),
            relative_l2_valid=v.raw_relative_l2.mean(),novel_all=g.novel.eq(True).mean(),
            novel_valid=v.novel.mean(),valid_novel_cos90=(g.valid&g.novel.eq(True)&(g.graph_cosine.fillna(0)>=.9)).mean(),
            size_mae=(g.predicted_n-g.target_n).abs().mean(),realized_size_mae=(v.realized_n-v.target_n).abs().mean(),
            atom_l1=v.atom_l1.mean() if "atom_l1" in v else np.nan,bond_l1=v.bond_l1.mean() if "bond_l1" in v else np.nan,
            additive_sum_error=g.additive_sum_relative_l2.mean() if "additive_sum_relative_l2" in g else np.nan,
            surrogate_sum_error=g.surrogate_sum_relative_l2.mean() if "surrogate_sum_relative_l2" in g else np.nan,
            root_sum_l2=g.root_sum_l2.mean() if "root_sum_l2" in g else np.nan,
            root_initial_l2=g.root_initial_l2.mean() if "root_initial_l2" in g else np.nan,
            handshake_violation=g.handshake_violation.mean() if "handshake_violation" in g else np.nan,
            neighbor_inventory_l1=v.neighbor_inventory_l1.mean() if "neighbor_inventory_l1" in v else np.nan,
            size_exact_all=(g.valid & g.realized_n.eq(g.target_n)).mean(),
            edge_exact_all=(g.valid & g.realized_edges.eq(g.target_edges)).mean() if "target_edges" in g else np.nan,
            both_counts_exact_all=(g.valid & g.realized_n.eq(g.target_n) & g.realized_edges.eq(g.target_edges)).mean() if "target_edges" in g else np.nan,
            size_pearson_valid=v.realized_n.corr(v.target_n) if len(v)>1 else np.nan,
            edge_pearson_valid=v.realized_edges.corr(v.target_edges) if len(v)>1 and "target_edges" in v else np.nan,
            rank_pearson_valid=v.realized_cycle_rank.corr(v.target_cycle_rank) if len(v)>1 and "target_cycle_rank" in v else np.nan,
            atom_inventory_exact_all=(g.valid & g.atom_l1.eq(0)).mean() if "atom_l1" in g else np.nan,
            bond_inventory_exact_all=(g.valid & g.bond_l1.eq(0)).mean() if "bond_l1" in g else np.nan,
            target_cycle_rank=g.target_cycle_rank.mean() if "target_cycle_rank" in g else np.nan,
            realized_cycle_rank=v.realized_cycle_rank.mean() if "realized_cycle_rank" in v else np.nan,
            cycle_rank_mae=(v.realized_cycle_rank-v.target_cycle_rank).abs().mean() if "realized_cycle_rank" in v else np.nan,
            cycle_rank_exact_all=(g.valid & g.realized_cycle_rank.eq(g.target_cycle_rank)).mean() if "realized_cycle_rank" in g else np.nan,
            tree_all=(g.valid & g.realized_cycle_rank.eq(0)).mean() if "realized_cycle_rank" in g else np.nan,
            cyclic_recall_all=(g[g.target_cycle_rank>0].valid & g[g.target_cycle_rank>0].realized_cycle_rank.gt(0)).mean() if "realized_cycle_rank" in g else np.nan,
            condition_cosine_margin=v.condition_cosine_margin.mean() if "condition_cosine_margin" in v else np.nan,
            condition_l2_margin=v.condition_l2_margin.mean() if "condition_l2_margin" in v else np.nan,
            condition_top1_all=(g.valid & g.condition_cosine_rank.eq(1)).mean() if "condition_cosine_rank" in g else np.nan,
            condition_rank_valid=v.condition_cosine_rank.mean() if "condition_cosine_rank" in v else np.nan,
            morgan_valid=v.morgan_similarity.mean(),violations_valid=v.violations.mean(),node_rmse=v.node_rmse.mean(),
            unique_valid=v.groupby("target_id").smiles.nunique().sum()/max(1,len(v)),
            conditional_diversity=np.mean(diversity) if diversity else np.nan))
    return pd.DataFrame(r)


def plot_variants(stats,size):
    g=stats[stats.train_size==size]
    variants=list(g.variant.unique())
    fig,axs=plt.subplots(2,3,figsize=(16,8),layout="constrained")
    metrics=[("cosine_all","NSPPK cosine, all"),("relative_l2_valid","Raw relative L2, valid"),
             ("violations_valid","Learned violations, valid"),("novel_all","Valid and novel"),
             ("atom_l1","Atom inventory L1, valid"),("size_mae","Size MAE")]
    methods=[m for m in METHOD_LABELS if m in set(g.method)]
    width=.8/len(methods);idx=np.arange(len(variants))
    colors=["#78909c","#2578b8","#29986c","#c8842d","#9058a5","#ba4b5d"]
    for ax,(metric,name) in zip(axs.ravel(),metrics):
        for j,m in enumerate(methods):
            h=g[g.method==m].set_index("variant").reindex(variants)
            ax.bar(idx+(j-(len(methods)-1)/2)*width,h[metric],width,label=METHOD_LABELS.get(m,m),color=colors[j%len(colors)])
        ax.set_xticks(idx,[VARIANT_LABELS.get(v,v) for v in variants],rotation=25,ha="right",fontsize=8)
        ax.set_ylabel(name);ax.grid(axis="y",alpha=.2)
    axs[0,0].legend(fontsize=8)
    fig.suptitle(f"Molecular generation ablation, {size:,} training molecules",fontweight="bold")
    return fig


def variant_gallery(rows,size,targets=(0,8,16,24)):
    g=rows[rows.train_size==size]
    variants=list(g.variant.unique())
    mols=[];leg=[]
    available=set(g.method)
    preferred="graph_raw_only_feasibility" if "graph_raw_only_feasibility" in available else "alternating_2" if "alternating_2" in available else next(iter(available))
    for i in targets:
        x=g[g.target_id==i]
        if x.empty:continue
        mols.append(Chem.MolFromSmiles(x.target_smiles.iloc[0]));leg.append(f"Query {i}: target")
        for v in variants:
            r=x[(x.variant==v)&(x.method==preferred)&(x.draw==0)].iloc[0]
            mols.append(Chem.MolFromSmiles(r.smiles) if r.valid else Chem.MolFromSmiles(""))
            leg.append(f"{VARIANT_LABELS.get(v,v)}\ncos {r.graph_cosine:.3f}; {'novel' if r.novel else 'known'}" if r.valid else f"{VARIANT_LABELS.get(v,v)}\ninvalid")
    return Draw.MolsToGridImage(mols,molsPerRow=len(variants)+1,subImgSize=(225,185),legends=leg,useSVG=False)


def archive(source,dest,cohort,*,fresh=False):
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    candidates=[p for p in source.glob("*.json.gz") if p.name in ("challenge.json.gz","proposal-challenge.json.gz") or p.name.startswith("field-")]
    for p in candidates:shutil.copy2(p,dest/p.name)
    rows,meta=load_variant_results(dest)
    if not len(rows):return False
    m=read_json_gz(cohort)
    validation=validate_variants(rows,meta,m,fresh=fresh)
    (dest/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    metric_cols=["train_size","target_id","draw","variant","method","atom_l1","bond_l1",
                 "condition_cosine_margin","condition_l2_margin","condition_cosine_rank","condition_l2_rank",
                 "target_cycle_rank","realized_cycle_rank","target_edges"]
    rows[[c for c in metric_cols if c in rows]].to_csv(dest/"inventory_metrics.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    stats=summarize_variants(rows)
    stats.to_csv(dest/"summary.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    size=max(meta);fig=plot_variants(stats,size);fig.savefig(dest/"variant_comparison.png",dpi=130,bbox_inches="tight");plt.close(fig)
    variant_gallery(rows,size).save(dest/"variant_gallery.png")
    lines=["# Molecular vector-only proposal ablation","",
           "All hypotheses use only the raw NSPPK condition and training data. Chemistry validity and raw/vector similarity are independently recomputed.",
           "Fresh scaffold-heldout challenge with targets not used in the original learning curve." if fresh else "Maintained NodeField comparison on the fixed learning-curve targets.",
           "", "| Training | Proposal | Method | Valid/all | Cosine all | Raw L2 (valid) | Valid novel | Exact N/E | Exact rank | Atom L1 | Violations (valid) |",
           "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in stats.itertuples():
        lines.append(f"| {r.train_size:,} | {VARIANT_LABELS.get(r.variant,r.variant)} | {METHOD_LABELS.get(r.method,r.method)} | {r.valid_count}/{r.requests} | {r.cosine_all:.3f} | {r.relative_l2_valid:.3f} | {r.novel_all:.1%} | {r.both_counts_exact_all:.1%} | {r.cycle_rank_exact_all:.1%} | {r.atom_l1:.2f} | {r.violations_valid:.2f} |")
    lines+=["","[Summary](summary.csv.gz) · [Independent validation](validation.json) · [Measured inventory errors](inventory_metrics.csv.gz) · [Notebook 12](../../../notebooks/experiments/12_molecular_nsppk_conditioning.ipynb)."]
    (dest/"README.md").write_text("\n".join(lines)+"\n")
    print(f"Archived and independently verified {len(rows):,} variant outcomes",flush=True)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--fresh",action="store_true")
    a=p.parse_args();raise SystemExit(0 if archive(a.source,a.destination,a.cohort,fresh=a.fresh) else 2)
