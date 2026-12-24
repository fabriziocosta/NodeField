"""Validate and render matched molecular cycle-repair experiments."""
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,parse_case,molecule,GRAPH_KERNEL,GRAPH_WEIGHT,FEASIBILITY_WEIGHT
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.molecular_cycle_rank import cycle_rank

METHODS=("initial","fixed_edges","variable_edges","variable_edges_rank")
LABELS=dict(initial="Initial",fixed_edges="Fixed edge count",variable_edges="Variable edge count",variable_edges_rank="Variable + predicted rank")

def analyze(source,cohort,dest):
    source,dest=Path(source),Path(dest);dest.mkdir(parents=True,exist_ok=True)
    data=read_json_gz(source);meta=data["metadata"];rows=pd.DataFrame(data["rows"]);m=read_json_gz(cohort)
    assert len(rows)==len(meta["targets"])*meta["draws"]*len(meta["variants"])*len(METHODS)
    assert not rows.duplicated(["target_id","draw","variant","method"]).any()
    train=set(m["train"][:meta["train_size"]])
    assert not train&set(meta["targets"])
    first=parse_case(m["train"][0]);targets=[parse_case(s) for s in meta["targets"]]
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(first.atoms,first.adjacency)])
    q=kernel.transform([typed_graph(c.atoms,c.adjacency) for c in targets]).toarray()
    valid=rows[rows.valid];graphs=[]
    for r in valid.itertuples():
        a=np.asarray(r.adjacency,int);atoms=np.asarray(r.atoms,int);mol=molecule(atoms,a)
        assert mol is not None and Chem.MolToSmiles(mol,isomericSmiles=False)==r.smiles
        assert r.novel==(r.smiles not in train)
        assert r.realized_cycle_rank==np.count_nonzero(np.triu(a,1))-len(atoms)+1
        assert r.target_cycle_rank==cycle_rank(targets[r.target_id])
        graphs.append(typed_graph(atoms,a))
    vectors=kernel.transform(graphs).toarray();target=q[valid.target_id.to_numpy(int)]
    cos=(vectors*target).sum(1)/(np.linalg.norm(vectors,axis=1)*np.linalg.norm(target,axis=1))
    l2=np.linalg.norm(vectors-target,axis=1)/np.linalg.norm(target,axis=1)
    assert np.allclose(cos,valid.graph_cosine,atol=2e-5) and np.allclose(l2,valid.raw_relative_l2,atol=2e-5)
    def objective(x,rank):
        return .5*GRAPH_WEIGHT*x.raw_relative_l2**2+FEASIBILITY_WEIGHT*x.violations/x.realized_n+(.15*(x.realized_cycle_rank-x.predicted_cycle_rank)**2 if rank else 0.)
    for _,g in rows.groupby(["target_id","draw","variant"]):
        ini=g[g.method=="initial"].iloc[0];assert set(g.method)==set(METHODS)
        if not ini.valid:assert not g.valid.any();continue
        assert g.valid.all()
        assert all(a==ini.atoms for a in g.atoms)
        assert g[g.method=="fixed_edges"].realized_edges.iloc[0]==ini.realized_edges
        for r in g[g.method!="initial"].itertuples():
            assert objective(r,r.method=="variable_edges_rank")<=objective(ini,r.method=="variable_edges_rank")+2e-4
    stats=[]
    for (variant,method),g in rows.groupby(["variant","method"]):
        v=g[g.valid];cyclic=g[g.target_cycle_rank>0]
        stats.append(dict(variant=variant,method=method,requests=len(g),valid_count=len(v),
            cosine_all=g.graph_cosine.fillna(0).mean(),raw_l2_valid=v.raw_relative_l2.mean(),novel_all=g.novel.eq(True).mean(),
            cycle_rank_mae=(v.realized_cycle_rank-v.target_cycle_rank).abs().mean(),
            cycle_rank_exact_all=(g.valid&g.realized_cycle_rank.eq(g.target_cycle_rank)).mean(),
            mean_rank=v.realized_cycle_rank.mean(),target_rank=g.target_cycle_rank.mean(),
            cyclic_recall=(cyclic.valid&cyclic.realized_cycle_rank.gt(0)).mean(),
            trees_on_cyclic=(cyclic.valid&cyclic.realized_cycle_rank.eq(0)).mean(),
            violations_valid=v.violations.mean(),
            changed_rank=np.nan))
    s=pd.DataFrame(stats)
    for v in s.variant.unique():
        x=rows[rows.variant==v].pivot(index=["target_id","draw"],columns="method",values="realized_cycle_rank")
        for method in METHODS:
            s.loc[(s.variant==v)&(s.method==method),"changed_rank"]=((x[method]!=x.initial)&x.initial.notna()).mean()
    shutil.copy2(source,dest/source.name)
    s.to_csv(dest/"summary.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (dest/"validation.json").write_text(json.dumps(dict(outputs=len(rows),valid=len(valid),paired=True,chemistry_rechecked=True,
        exact_similarity_rechecked=True,fixed_edge_count_preserved=True,objective_nonincreasing=True),indent=2)+"\n")
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for ax,(metric,lab) in zip(axes.ravel(),[("cosine_all","NSPPK cosine, all"),("raw_l2_valid","Raw relative L2, valid"),
        ("cycle_rank_mae","Cycle rank MAE"),("cyclic_recall","Cyclic target recall"),("trees_on_cyclic","Trees for cyclic targets"),("violations_valid","Feasibility violations")]):
        idx=np.arange(len(METHODS));width=.8/len(meta["variants"])
        for i,variant in enumerate(meta["variants"]):
            g=s[s.variant==variant].set_index("method").reindex(METHODS)
            ax.bar(idx+(i-(len(meta["variants"])-1)/2)*width,g[metric],width,label=variant)
        ax.set_xticks(idx,[LABELS[x] for x in METHODS],rotation=20,ha="right");ax.set_ylabel(lab);ax.grid(axis="y",alpha=.2)
    axes[0,0].legend();fig.savefig(dest/"cycle_repair_comparison.png",dpi=130);plt.close(fig)
    mols=[];leg=[]
    for variant in meta["variants"]:
        x=rows[(rows.variant==variant)&(rows.target_cycle_rank>0)]
        start=x[(x.method=="initial")&x.valid&x.realized_cycle_rank.eq(0)]
        for r in start.head(3).itertuples():
            g=x[(x.target_id==r.target_id)&(x.draw==r.draw)]
            mols.append(Chem.MolFromSmiles(r.target_smiles));leg.append(f"Query rank {r.target_cycle_rank}")
            for method in METHODS:
                y=g[g.method==method].iloc[0];mols.append(Chem.MolFromSmiles(y.smiles) if y.valid else Chem.MolFromSmiles(""))
                leg.append(f"{method}\nrank {y.realized_cycle_rank:g}; cos {y.graph_cosine:.3f}" if y.valid else "invalid")
    if mols:Draw.MolsToGridImage(mols,molsPerRow=5,subImgSize=(210,180),legends=leg,useSVG=False).save(dest/"cycle_repair_gallery.png")
    text=["# Matched cycle repair","", "Variable-edge reencoding allows insertion/deletion under the same chemical validity and feasibility constraints. The rank-guided arm uses only a rank predicted from the NSPPK query. All results start from the identical graph, search budgets are matched, and invalid outputs count as failures.","",
        "| Proposal | Search | Valid | All cosine | Raw L2 | Rank MAE | Exact rank/all | Cyclic recall | Trees on cyclic |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s.itertuples():text.append(f"| {r.variant} | {r.method} | {r.valid_count}/{r.requests} | {r.cosine_all:.3f} | {r.raw_l2_valid:.3f} | {r.cycle_rank_mae:.3f} | {r.cycle_rank_exact_all:.1%} | {r.cyclic_recall:.1%} | {r.trees_on_cyclic:.1%} |")
    (dest/"README.md").write_text("\n".join(text)+"\n")
    print(f"Verified {len(rows)} matched cycle-repair outcomes",flush=True)
    return s

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path(".artifacts/molecular_cycle_repair/cycle-repair.json.gz"))
    p.add_argument("--cohort",type=Path,default=Path(".artifacts/molecular_nsppk_conditioning/cohort.json.gz"))
    p.add_argument("--dest",type=Path,default=Path("docs/experiment_results/molecular_cycle_repair"))
    a=p.parse_args();analyze(a.source,a.cohort,a.dest)
