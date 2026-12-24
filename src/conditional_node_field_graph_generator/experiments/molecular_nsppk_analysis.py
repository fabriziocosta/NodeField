"""Independent archive validation, summaries and visualizations for vector-only generation."""
from __future__ import annotations

import argparse
from pathlib import Path
from collections import defaultdict
import json
import math
import shutil
import gzip

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize
from rdkit import Chem,DataStructs
from rdkit.Chem import Draw
from nsppk import NSPPK

from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    GRAPH_KERNEL,read_json_gz,write_json_gz,parse_case,molecule,scaffold_group,FP,
)
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph

BASE_METHODS=("native","node_reembedding","graph_conditioned","graph_plus_feasibility")
METHODS=(*BASE_METHODS,"graph_raw_conditioned","graph_raw_plus_feasibility","graph_raw_only_feasibility","nearest_training")
LABELS={"native":"Native learned","node_reembedding":"Node re-embedding",
        "graph_conditioned":"Node + graph NSPPK","graph_plus_feasibility":"Node + graph + feasibility",
        "nearest_training":"Nearest training molecule",
        "graph_raw_conditioned":"Node + raw graph", "graph_raw_plus_feasibility":"Node + raw graph + feasibility",
        "graph_raw_only_feasibility":"Raw graph + feasibility (no node loss)"}
COLORS=["#64748b","#e38d42","#2878b5","#26966b","#815fc0","#b65196","#34938c","#999999"]


def load_results(root):
    root=Path(root); rows=[]; metadata={}
    manifest=read_json_gz(root/"cohort.json.gz")
    for path in sorted(root.glob("train-*.json.gz"),key=lambda p:int(p.name.split("-")[-1].split(".")[0])):
        payload=read_json_gz(path);meta=payload["metadata"];records=payload["rows"]
        assert len(records)==meta["expected_rows"]
        assert meta["targets"]==manifest["targets"]
        metadata[meta["train_size"]]=meta;rows.extend(records)
    frame=pd.DataFrame(rows)
    derived=root/"derived_raw_metrics.csv.gz"
    if len(frame) and derived.exists():
        extra=pd.read_csv(derived);keys=["train_size","task","target_id","draw","method"]
        frame=frame.drop(columns=["raw_relative_l2","raw_norm_ratio"],errors="ignore").merge(
            extra,on=keys,how="left",validate="one_to_one")
    return frame,metadata,manifest


def validate_archive(rows,metadata,manifest):
    """Recompute chemistry and raw graph NSPPK similarity independently."""
    assert set(manifest["train"]).isdisjoint(manifest["heldout"])
    assert set(manifest["targets"])<=set(manifest["heldout"])
    assert len(manifest["targets"])==len(set(manifest["targets"]))
    target_cases=[parse_case(s) for s in manifest["targets"]]
    assert all(x is not None for x in target_cases)
    first=parse_case(manifest["train"][0])
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(first.atoms,first.adjacency)])
    target_raw=kernel.transform([typed_graph(c.atoms,c.adjacency) for c in target_cases]).toarray()
    target_vectors=normalize(target_raw)
    results={}
    for size,meta in sorted(metadata.items()):
        g=rows[rows.train_size==size]
        m=meta.get("methods",BASE_METHODS if meta["feasibility"]!="disabled" else BASE_METHODS[:3])
        expected=len(manifest["targets"])+(len(manifest["targets"])*meta["draws"]+2*meta["diagnostics"])*len(m)
        assert len(g)==expected
        assert not g.duplicated(["task","target_id","draw","method"]).any()
        train=set(manifest["train"][:size])
        assert set(g.target_smiles)==set(manifest["targets"])
        assert g[g.task=="generated"].groupby(["target_id","draw"]).size().eq(len(m)).all()
        for (task,tid,draw),group in g[g.task!="retrieval"].groupby(["task","target_id","draw"]):
            assert set(group.method)==set(m)
            assert group.predicted_n.nunique()==1
            native=group[group.method=="native"].iloc[0]
            if not native.valid:assert not group.valid.any()
            else:
                for r in group[group.valid].itertuples():
                    assert r.atoms==native.atoms
                    assert r.realized_edges==native.realized_edges
            if task.startswith("oracle"):assert native.predicted_n==native.target_n
        valid=g[g.valid];graphs=[];qs=[]
        for r in valid.itertuples():
            atoms=np.asarray(r.atoms,int);a=np.asarray(r.adjacency,np.int8)
            mol=molecule(atoms,a)
            assert mol is not None
            assert Chem.MolToSmiles(mol,isomericSmiles=False)==r.smiles
            assert bool(r.novel)==(r.smiles not in train)
            assert r.realized_n==len(atoms)
            assert r.realized_edges==int(np.count_nonzero(np.triu(a,1)))
            assert r.target_smiles==manifest["targets"][int(r.target_id)]
            assert r.target_n==len(target_cases[int(r.target_id)].atoms)
            graphs.append(typed_graph(atoms,a));qs.append(target_vectors[int(r.target_id)])
        if graphs:
            candidate_raw=kernel.transform(graphs).toarray()
            vectors=normalize(candidate_raw)
            cos=np.sum(vectors*np.asarray(qs),axis=1)
            qraw=target_raw[valid.target_id.to_numpy(int)]
            target_norm=np.linalg.norm(qraw,axis=1)
            relative=np.linalg.norm(candidate_raw-qraw,axis=1)/target_norm
            ratio=np.linalg.norm(candidate_raw,axis=1)/target_norm
            if "raw_relative_l2" in valid and valid.raw_relative_l2.notna().all():
                assert np.allclose(relative,valid.raw_relative_l2,atol=1e-5)
            rows.loc[valid.index,"raw_relative_l2"]=relative
            rows.loc[valid.index,"raw_norm_ratio"]=ratio
            assert np.allclose(cos,valid.graph_cosine,atol=2e-5), float(np.max(np.abs(cos-valid.graph_cosine)))
            max_error=float(np.max(np.abs(cos-valid.graph_cosine)))
        else:max_error=0.
        results[str(size)]=dict(outputs=len(g),valid_outputs=len(valid),paired_requests=True,
                                independently_sanitized=True,raw_graph_nsppk_recomputed=True,
                                max_cosine_error=max_error,nested_training_prefix=True)
    return results


def summarize(rows):
    items=[]
    for (size,task,method),g in rows.groupby(["train_size","task","method"],sort=True):
        v=g[g.valid]
        diversity=[]
        if len(v):
            for _,gg in v.groupby("target_id"):
                fps=[FP.GetFingerprint(Chem.MolFromSmiles(s)) for s in gg.smiles]
                dist=[1-DataStructs.TanimotoSimilarity(fps[i],fps[j])
                      for i in range(len(fps)) for j in range(i)]
                if dist: diversity.append(float(np.mean(dist)))
        size_mae=float((g.predicted_n-g.target_n).abs().mean())
        items.append(dict(train_size=size,task=task,method=method,requests=len(g),
            valid_count=int(g.valid.sum()),valid_rate=float(g.valid.mean()),
            nsppk_cosine_valid=v.graph_cosine.mean(),
            nsppk_cosine_all=g.graph_cosine.fillna(0).mean(),
            cosine_ge_90_rate=float((g.valid&(g.graph_cosine.fillna(0)>=.9)).mean()),
            morgan_similarity_valid=v.morgan_similarity.mean(),novel_rate_valid=v.novel.mean(),
            novel_rate_all=float(g.novel.eq(True).mean()),
            exact_identity_rate=float(g.exact_identity.eq(True).mean()),
            within_query_unique_valid=(float(v.groupby("target_id").smiles.nunique().sum()/len(v)) if len(v) else np.nan),
            within_query_morgan_diversity=np.mean(diversity) if diversity else np.nan,
            predicted_size_mae=size_mae,violations_valid=v.violations.mean(),
            raw_relative_l2_valid=v.raw_relative_l2.mean() if "raw_relative_l2" in v else np.nan,
            raw_norm_ratio_valid=v.raw_norm_ratio.mean() if "raw_norm_ratio" in v else np.nan,
            node_rmse_valid=v.node_rmse.mean(),mean_evaluated=g.evaluated.mean(),
            median_seconds=g.seconds.median()))
    return pd.DataFrame(items)


def by_target(rows):
    g=rows[rows.task=="generated"].copy()
    g["cosine_all"]=g.graph_cosine.fillna(0)
    return g.groupby(["train_size","target_id","target_smiles","method"],sort=True).agg(
        draws=("valid","size"),valid_rate=("valid","mean"),mean_cosine_valid=("graph_cosine","mean"),
        mean_cosine_all=("cosine_all","mean"),mean_violations=("violations","mean"),
        target_n=("target_n","first"),mean_predicted_n=("predicted_n","mean"),
    ).reset_index()


def plot_learning_curve(stats):
    fig,axes=plt.subplots(2,4,figsize=(15,7.8),layout="constrained")
    metrics=[("nsppk_cosine_all","Mean target NSPPK cosine\n(failures = 0)"),
             ("valid_rate","Chemical/domain validity"),("cosine_ge_90_rate","Cosine ≥ 0.90 / all"),
             ("novel_rate_all","Valid and novel / all"),("violations_valid","Learned violation count\n(valid outputs)"),
             ("predicted_size_mae","Predicted size MAE (atoms)"),
             ("raw_relative_l2_valid","Full raw NSPPK relative L2"),
             ("morgan_similarity_valid","Morgan similarity (valid)")]
    query=stats[stats.task.isin(["generated","retrieval"])]
    sizes=sorted(query.train_size.unique())
    for ax,(metric,label) in zip(axes.ravel(),metrics):
        for method,color in zip(METHODS,COLORS):
            s=query[query.method==method].sort_values("train_size")
            if len(s):
                ax.plot(s.train_size,s[metric],marker="o",lw=1.8,color=color,label=LABELS[method],
                        linestyle="--" if method=="nearest_training" else "-")
        ax.set(xscale="log",xlabel="Training molecules",ylabel=label,xticks=sizes,xticklabels=[f"{x:,}" for x in sizes])
        if len(sizes)==1:ax.set_xlim(sizes[0]*.7,sizes[0]*1.4)
        if metric in ("nsppk_cosine_all","valid_rate","cosine_ge_90_rate","novel_rate_all"):ax.set_ylim(0,1.03)
        ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3,fontsize=9)
    fig.suptitle("NSPPK-vector-only molecular learning curve",y=1.04,fontweight="bold")
    return fig


def plot_oracle_gap(stats,size):
    d=stats[stats.train_size==size]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),layout="constrained")
    tasks=["generated","oracle_clean","oracle_noisy"]
    for ax,metric,label in zip(axes,["nsppk_cosine_all","node_rmse_valid"],
                  ["Target NSPPK cosine (invalid = 0)","Node embedding RMSE (valid only)"]):
        x=np.arange(len(tasks));width=.18
        for i,(method,color) in enumerate(zip(BASE_METHODS,COLORS)):
            g=d[d.method==method].set_index("task")
            values=[g.loc[t,metric] if t in g.index else np.nan for t in tasks]
            ax.bar(x+(i-1.5)*width,values,width,color=color,label=LABELS[method])
        ax.set_xticks(x,["Generated\nvector only","Known node\nembeddings","Known + noisy\nnode embeddings"])
        ax.set_ylabel(label);ax.grid(axis="y",alpha=.25)
    axes[0].legend(fontsize=8,loc="lower left")
    fig.suptitle(f"Where reconstruction fails: {size:,} training molecules")
    return fig


def molecule_gallery(rows,size,targets=(0,4,8,12),draw=0):
    """Fixed query and draw IDs, never select successful results post hoc."""
    allrows=rows[rows.train_size==size]
    mols=[];legends=[];methods=[m for m in METHODS if m in set(allrows.method)]
    if "graph_raw_plus_feasibility" in methods:
        methods=[m for m in ("native","graph_conditioned","graph_raw_plus_feasibility","graph_raw_only_feasibility","nearest_training") if m in methods]
    for i in targets:
        g=allrows[allrows.target_id==i]
        if g.empty:continue
        target=g.target_smiles.iloc[0]
        mols.append(Chem.MolFromSmiles(target));legends.append(f"Query {i}: target")
        for method in methods:
            r=g[(g.method==method)&(g.draw==(0 if method=="nearest_training" else draw))&
                (g.task==("retrieval" if method=="nearest_training" else "generated"))]
            if len(r)!=1:raise ValueError("Nonunique gallery row")
            r=r.iloc[0]
            mols.append(Chem.MolFromSmiles(r.smiles) if r.valid else Chem.MolFromSmiles(""))
            legends.append(f"{LABELS[method]}\ncos {r.graph_cosine:.3f}" if r.valid else f"{LABELS[method]}\ninvalid")
    return Draw.MolsToGridImage(mols,molsPerRow=len(methods)+1,subImgSize=(230,185),legends=legends,useSVG=False)


def archive(source,dest):
    source=Path(source);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if not (source/"cohort.json.gz").exists():raise FileNotFoundError(source/"cohort.json.gz")
    for p in [source/"cohort.json.gz",*source.glob("train-*.json.gz")]:
        shutil.copy2(p,dest/p.name)
    rows,metadata,manifest=load_results(dest)
    if not metadata:
        print("No complete training sizes yet");return False
    validation=validate_archive(rows,metadata,manifest)
    (dest/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    stats=summarize(rows)
    rows[["train_size","task","target_id","draw","method","raw_relative_l2","raw_norm_ratio"]].to_csv(dest/"derived_raw_metrics.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    for name,frame in [("summary",stats),("by_target",by_target(rows))]:
        frame.to_csv(dest/f"{name}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    fig=plot_learning_curve(stats);fig.savefig(dest/"learning_curve.png",dpi=130,bbox_inches="tight");plt.close(fig)
    size=max(metadata)
    fig=plot_oracle_gap(stats,size);fig.savefig(dest/"oracle_gap.png",dpi=130,bbox_inches="tight");plt.close(fig)
    molecule_gallery(rows,size).save(dest/"molecule_examples.png")
    lines=["# Real molecular NSPPK-vector-only benchmark","",
           "Molecular generation receives only the target graph NSPPK descriptor. It predicts the number of atoms, their labels and typed bonds; no target atom/bond inventory, degree, topology, branch count or target node embeddings are supplied. Known node embeddings are a separate oracle reconstruction diagnostic.","",
           f"ZINC cohort: {manifest['available']:,} deduplicated molecules, {len(manifest['train']):,} training candidates, {len(manifest['heldout']):,} held-out, {len(manifest['targets'])} fixed queries. Domain: {manifest['domain']}. Groups: {manifest['grouping']}.","",
           "Complete nested training sizes: "+", ".join(f"{s:,}" for s in sorted(metadata))+".","",
           "| Training | Method | Valid / requests | Mean cosine (all) | Mean cosine (valid) | ≥0.90 / all | Valid novel / all | Size MAE | Violations (valid) |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in stats[stats.task.isin(["generated","retrieval"])].itertuples():
        lines.append(f"| {r.train_size:,} | {LABELS[r.method]} | {r.valid_count}/{r.requests} | {r.nsppk_cosine_all:.3f} | "
                     f"{r.nsppk_cosine_valid:.3f} | {r.raw_relative_l2_valid:.3f} | {r.cosine_ge_90_rate:.1%} | {r.novel_rate_all:.1%} | "
                     f"{r.predicted_size_mae:.2f} | {r.violations_valid:.2f} |")
    lines+=["","The all-request cosine score assigns 0 to invalid outputs; validity and valid-only similarity are also reported separately. A high NSPPK cosine does not establish molecular identity. The nearest-training baseline is retrieval, not generation. Chemical validity is RDKit sanitization plus the stated domain, not a guarantee of stability, synthesis or biological utility.","",
            "## Drawings and detailed results","",
            "See the [executed notebook](../../../notebooks/experiments/12_molecular_nsppk_conditioning.ipynb) for learning curves, oracle diagnostics and fixed-ID molecule galleries. Visuals regenerate locally, with saved outputs embedded in the notebook.","",
            "- [Summary metrics](summary.csv.gz)","- [Per-query statistics](by_target.csv.gz)",
            "- [Independent validation of complete runs](validation.json)",
            "- [Nested scaffold-disjoint cohort manifest](cohort.json.gz)",
            "",
            "Raw per-size archives contain the actual atom labels, typed adjacency and canonical SMILES. A complete result is independently reconstructed and re-encoded prior to being included."]
    (dest/"README.md").write_text("\n".join(lines)+"\n")
    print(f"Archived and independently checked {len(rows)} outputs from sizes {sorted(metadata)}")
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning"))
    p.add_argument("--destination",type=Path,default=Path("docs/experiment_results/molecular_nsppk_conditioning"))
    a=p.parse_args();raise SystemExit(0 if archive(a.source,a.destination) else 2)
