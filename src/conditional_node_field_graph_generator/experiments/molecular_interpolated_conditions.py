"""Generate from interpolated NSPPK conditions without an oracle molecule."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import vstack
from joblib.externals import cloudpickle
from conditional_node_field_graph_generator.artifact_io import load_trusted_artifact

from rdkit import Chem
from rdkit.Chem import Draw
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import read_json_gz,write_json_gz,molecule,parse_case,typed_graph
from conditional_node_field_graph_generator.experiments.molecular_absolute_count_curve import project_integer_counts
from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import match_root_sum
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import exact_graph_counts

def relative(v,q):return float(np.linalg.norm(v-q)/np.linalg.norm(q))
def cosine(v,q):return float(v@q/(np.linalg.norm(v)*np.linalg.norm(q)))

def choose_pairs(banks,k):
    candidates=[]
    for i,a in banks.items():
        for j,b in banks.items():
            if j<=i or a["n"]!=b["n"] or a["edges"]!=b["edges"]:continue
            sim=cosine(a["q"],b["q"])
            if sim<.95:
                same=int(np.array_equal(a["atom_counts"],b["atom_counts"]))
                candidates.append((same,-abs(sim-.8),i,j))
    used=set();result=[]
    for _,_,i,j in sorted(candidates,reverse=True):
        if i in used or j in used:continue
        used.update((i,j));result.append((i,j))
        if len(result)>=k:break
    return result

def run(source,out,pairs,draws,budget):
    source,out=Path(source),Path(out);out.mkdir(parents=True,exist_ok=True)
    with (source/"root-banks.pkl").open("rb") as f:d=load_trusted_artifact(f)
    with (source/"evaluation-model.pkl").open("rb") as f:gen=load_trusted_artifact(f)
    data=read_json_gz(source/"challenge.json.gz")
    bs=d["banks"];selected=choose_pairs(bs,pairs)
    previous={}
    for r in data["rows"]:
        if r["variant"]=="root_sum" and r["method"]=="graph_raw_plus_feasibility" and r["valid"]:
            previous.setdefault(r["target_id"],[]).append(r)
    rows=[];mols=[];leg=[]
    for k,(i,j) in enumerate(selected):
        a,b=bs[i],bs[j];q=(a["q"]+b["q"])/2
        n,e,rank=exact_graph_counts(q);n,e,rank=int(n[0]),int(e[0]),int(rank[0])
        counts=project_integer_counts((a["atom_counts"]+b["atom_counts"])/2,n)
        bonds=project_integer_counts((a["bond_counts"]+b["bond_counts"])/2,e)
        bank=vstack([a["bank"],b["bank"]]).tocsr();labels=np.r_[a["labels"],b["labels"]]
        embeddings=np.concatenate([a["embeddings"],b["embeddings"]])
        nei=np.concatenate([a["neighbors"],b["neighbors"]]) if a["neighbors"] is not None else None
        endpoint_results=[]
        for t in (i,j):
            for r in previous.get(t,[]):
                v=gen.raw.graph_kernel.transform([typed_graph(np.asarray(r["atoms"]),np.asarray(r["adjacency"]))]).toarray()[0]
                endpoint_results.append(relative(v,q))
        baseline=min(endpoint_results) if endpoint_results else None
        mols.extend([Chem.MolFromSmiles(d["targets"][i]),Chem.MolFromSmiles(d["targets"][j])]);leg.extend(["Endpoint A (reference)","Endpoint B (reference)"])
        for draw in range(draws):
            sel,atoms,initial,rsum,_=match_root_sum(q,bank,labels,counts,d["seed"]+1000+k*draws+draw)
            z=embeddings[sel];degree=np.asarray(bank[sel,1].toarray()).ravel()
            atoms,adj=gen.decode(atoms,z,q,degree,bonds,e,nei[sel] if nei is not None else None,False)
            row=dict(pair=k,draw=draw,endpoint_a=i,endpoint_b=j,endpoint_cosine=cosine(a["q"],b["q"]),
                endpoint_generated_baseline_l2=baseline,n=n,edges=e,rank=rank,root_sum_l2=rsum,valid=False)
            if adj is not None:
                g,ev=gen.refine(atoms,adj,z,q,"graph_raw_plus_feasibility",budget,d["seed"]+k*draws+draw)
                mol=molecule(atoms,g)
                if mol is not None:
                    v=gen.raw.graph_kernel.transform([typed_graph(atoms,g)]).toarray()[0]
                    sm=Chem.MolToSmiles(mol,isomericSmiles=False)
                    row.update(valid=True,smiles=sm,novel=sm not in gen.train_smiles,cosine=cosine(v,q),
                         relative_l2=relative(v,q),distance_a=relative(v,a["q"]),distance_b=relative(v,b["q"]),
                         actual_rank=int(np.count_nonzero(np.triu(g,1))-len(atoms)+1))
                    mols.append(mol);leg.append(f"Midpoint draw {draw+1}\ncos {row['cosine']:.3f}")
            if not row["valid"]:mols.append(Chem.MolFromSmiles(""));leg.append("Invalid")
            rows.append(row)
        print(f"Interpolated pair {k+1}/{len(selected)}",flush=True)
    write_json_gz(out/"interpolations.json.gz",dict(metadata=dict(pairs=len(selected),draws=draws,budget=budget,source_train_size=d["size"]),rows=rows))
    if mols:Draw.MolsToGridImage(mols,molsPerRow=draws+2,subImgSize=(225,185),legends=leg,useSVG=False).save(out/"interpolation_gallery.png")
    valid=[r for r in rows if r["valid"]]
    text=["# Interpolated NSPPK conditions","","Endpoints have equal node and edge counts; the midpoint is the arithmetic average of their raw NSPPK vectors. The generation algorithm sees descriptor and inferred inventory only. Endpoint molecules are shown for evaluation context, not supplied to the decoder.","",
        f"Generated {len(valid)}/{len(rows)} chemically valid molecules; {sum(r['novel'] for r in valid)} novel."]
    if valid:
        text.extend([f"Mean cosine to midpoint: {np.mean([r['cosine'] for r in valid]):.3f}.",
                     f"Mean relative raw L2: {np.mean([r['relative_l2'] for r in valid]):.3f}.",
                     f"Correct cycle rank: {sum(r['actual_rank']==r['rank'] for r in valid)}/{len(valid)}.",
                     f"Closer to midpoint than either endpoint's best generated candidate: {sum(r['endpoint_generated_baseline_l2'] is not None and r['relative_l2']<r['endpoint_generated_baseline_l2'] for r in valid)}/{len(valid)}."])
    (out/"README.md").write_text("\n".join(text)+"\n");print("\n".join(text),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--pairs",type=int,default=8);p.add_argument("--draws",type=int,default=2);p.add_argument("--budget",type=int,default=128)
    a=p.parse_args();run(a.source,a.output,a.pairs,a.draws,a.budget)
