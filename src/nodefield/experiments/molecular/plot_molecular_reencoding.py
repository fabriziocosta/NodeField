"""Summarize and render measured molecule-reconstruction outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

DEFAULT = Path("docs/experiments/molecular/molecular_reencoding")
COLORS={"initializer":"#667085","reencode":"#3A86B8","reencode_condition":"#0B8F78",
        "reencode_uniform":"#C47839","reencode_strong_condition":"#9065B8"}
LABELS={"initializer":"Constrained initializer","reencode":"Embedding refinement",
        "reencode_condition":"Embedding + condition","reencode_uniform":"Uniform moves","reencode_strong_condition":"Condition weight 0.4"}
PRIMARY=list(COLORS)[:3]


def validate_measured_rows(rows,config,*,complete=True):
    """Verify the measured CSV's pairing, feasibility and objective accounting."""
    keys=["seed","scenario","example","condition"]
    if rows.duplicated(keys+["method"]).any():
        raise ValueError("Duplicate measured draw/method rows")
    baseline=rows[rows.method=="initializer"]
    for method in PRIMARY[1:]:
        compared=baseline.merge(rows[rows.method==method],on=keys,
                                suffixes=("_initial","_refined"),validate="one_to_one")
        if len(compared)!=len(baseline):
            raise ValueError("Primary method missing a paired draw")
        if not np.array_equal(compared.valid_initial,compared.valid_refined):
            raise ValueError("Refinement changed initialization feasibility")
    if (rows.loc[rows.valid==1,"inventory_exact"]!=1).any():
        raise ValueError("A valid reported molecule violates the requested inventory")
    if (rows.evaluations>config["budget"]).any():
        raise ValueError("Search budget exceeded")
    if ((rows.final_loss-rows.initial_loss)>1e-9).any():
        raise ValueError("Re-encoding increased its own objective")
    if complete:
        if set(baseline.seed)!=set(config["seeds"]):
            raise ValueError("Incomplete benchmark seed grid")
        for seed,g in baseline.groupby("seed"):
            for scenario in ("heldout_clean","heldout_noisy"):
                if (g.scenario==scenario).sum()!=min(config["heldout_n"],config["test_count"]):
                    raise ValueError(f"Incomplete {scenario} at seed {seed}")
            fixed=g[g.scenario=="generated"]
            for request in config["sweep"]:
                key=",".join(map(str,request))
                if (fixed.condition==key).sum()!=config["generated_n"]:
                    raise ValueError(f"Incomplete branch sweep at seed {seed}: {key}")
            large=min(config.get("large_holdout_n",0),config.get("large_size_pool",0))
            for scenario in ("heldout_large_clean","heldout_large_noisy"):
                if (g.scenario==scenario).sum()!=large:
                    raise ValueError(f"Incomplete {scenario} at seed {seed}")
            expected_cf=min(6,config["generated_n"])*len(config["sweep"])
            if (g.scenario=="generated_counterfactual").sum()!=expected_cf:
                raise ValueError(f"Incomplete frozen-proposal intervention at seed {seed}")
        cf=rows[(rows.scenario=="generated_counterfactual")&
                rows.method.isin(["initializer","reencode"])]
        for _,g in cf.groupby(["seed","example","method"]):
            if g.smiles.nunique(dropna=False)!=1 or g.rms.nunique(dropna=False)!=1:
                raise ValueError("The unconditioned counterfactual was not frozen")
    # Independent checks against the saved canonical depiction. For aromatic
    # molecules, a different sanitized Kekule representation can be equivalent,
    # so the hard typed matrix inventory was checked in the experiment itself.
    parsed={}
    for row in rows.itertuples(index=False):
        if not row.valid:
            if isinstance(row.smiles,str):
                raise ValueError("Invalid reported graph has a canonical SMILES")
            continue
        if row.smiles not in parsed:
            mol=Chem.MolFromSmiles(row.smiles)
            if mol is None or len(Chem.GetMolFrags(mol))!=1:
                raise ValueError("Could not sanitize a reported valid molecule")
            if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() or
                   a.GetSymbol() not in ("C","N","O","F") for a in mol.GetAtoms()):
                raise ValueError("Reported molecule outside supported chemistry domain")
            counts=[sum(a.GetSymbol()==symbol for a in mol.GetAtoms()) for symbol in ("C","N","O","F")]
            branch=sum(a.GetDegree()>=3 for a in mol.GetAtoms())
            aromatic=any(a.GetIsAromatic() for a in mol.GetAtoms())
            if aromatic and not config.get("allow_aromatic",False):
                raise ValueError("Unexpected aromatic molecule in nonaromatic benchmark")
            kmol=Chem.Mol(mol)
            if aromatic:
                Chem.Kekulize(kmol,clearAromaticFlags=True)
            bonds=[sum(b.GetBondTypeAsDouble()==o for b in kmol.GetBonds()) for o in (1,2,3)]
            parsed[row.smiles]=(counts,bonds,branch)
        counts,bonds,branch=parsed[row.smiles]
        desired=[int(v) for v in row.condition.split(",")]
        if counts!=desired[:4] or sum(bonds)!=sum(desired[4:7]) or branch!=row.branch:
            raise ValueError("Measured count disagrees with canonical molecule")
        if not config.get("allow_aromatic",False) and bonds!=desired[4:7]:
            raise ValueError("Nonaromatic bond inventory mismatch")
        if abs(branch-row.requested_branch)!=row.branch_error:
            raise ValueError("Incorrect branch-count error")
    return {"rows":len(rows),"paired_requests":len(baseline),
            "valid_molecule_rows":int(rows.valid.sum()),"unique_valid_molecules":len(parsed),
            "seeds":sorted(map(int,rows.seed.unique())),
            "complete_grid_checked":complete}


def summarize(frame):
    rows=[]
    for keys,g in frame.groupby(["scenario","method"],sort=False):
        valid=g["valid"].astype(bool)
        generated=keys[0].startswith("generated")
        actual_generation=generated and keys[0]!="generated_counterfactual"
        rows.append({
            "scenario":keys[0],"method":keys[1],"n":len(g),"invalid":int((~valid).sum()),
            "valid_rate":g.valid.mean(),"inventory_exact_rate":g.inventory_exact.mean(),
            "branch_exact_rate":(valid & (g.branch_error==0)).mean(),
            "branch_mae_valid":g.loc[valid,"branch_error"].mean(),
            "embedding_rmse_valid":g.loc[valid,"rms"].mean(),
            "exact_graph_rate":np.nan if generated else g.exact.fillna(0).mean(),
            "fingerprint_similarity_valid":g.similarity.mean(),
            "novel_rate_valid":g.loc[valid,"novel"].mean() if actual_generation else np.nan,
            "unique_rate_valid":g.loc[valid,"smiles"].nunique()/max(1,int(valid.sum())) if actual_generation else np.nan,
            "median_init_seconds":g.init_seconds.median(),
            "median_refine_seconds_valid":g.loc[valid,"refine_seconds"].median(),
            "mean_evaluations_valid":g.loc[valid,"evaluations"].mean(),
            "mean_encoder_batches_valid":g.loc[valid,"encoder_batches"].mean(),
        })
    return pd.DataFrame(rows)


def paired_deltas(frame):
    """Count paired improvements and regressions, not only aggregate means."""
    keys=["seed","scenario","example","condition"]
    baseline=frame[frame.method=="initializer"]
    rows=[]
    for method,g in frame[frame.method!="initializer"].groupby("method"):
        joined=baseline.merge(g,on=keys,suffixes=("_initial","_refined"),validate="one_to_one")
        for scenario,h in joined.groupby("scenario"):
            valid=h[(h.valid_initial==1)&(h.valid_refined==1)]
            e=valid.rms_refined-valid.rms_initial
            b=valid.branch_error_refined-valid.branch_error_initial
            target=valid[valid.exact_initial.notna()]
            rows.append({"scenario":scenario,"method":method,"paired_draws":len(h),
                         "valid_pairs":len(valid),
                         "embedding_rmse_mean_delta_valid":e.mean(),
                         "rmse_reduced":int((e < -1e-8).sum()),
                         "rmse_increased":int((e > 1e-8).sum()),
                         "branch_error_mean_delta_valid":b.mean(),
                         "branch_error_reduced":int((b < 0).sum()),
                         "branch_error_increased":int((b > 0).sum()),
                         "exact_graph_gains":int(((target.exact_refined==1)&(target.exact_initial==0)).sum()),
                         "exact_graph_losses":int(((target.exact_refined==0)&(target.exact_initial==1)).sum())})
    return pd.DataFrame(rows)


def plot_bench(frame, out):
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    group=frame[frame.method.isin(PRIMARY)]
    heldout=group[group.scenario.str.startswith("heldout")]
    keys=["heldout_clean","heldout_noisy"]
    width=.24
    for i,method in enumerate(PRIMARY):
        g=heldout[heldout.method==method]
        exact=g.groupby("scenario")["exact"].apply(lambda x:x.fillna(0).mean()).reindex(keys)
        rmse=g.groupby("scenario")["rms"].mean().reindex(keys)
        x=np.arange(2)+(i-1)*width
        axes[0,0].bar(x,exact*100,width,label=LABELS[method],color=COLORS[method])
        axes[0,1].bar(x,rmse,width,color=COLORS[method])
    for ax,title,y in [(axes[0,0],"Unseen molecule recovery","Exact canonical molecule (%)"),
                       (axes[0,1],"Match to target embeddings","Scaled node RMSE (valid only)")]:
        ax.set_xticks(range(2),["Clean embeddings","Noisy embeddings"])
        ax.set_title(title,loc="left",fontweight="bold");ax.set_ylabel(y)
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
    axes[0,0].set_ylim(0,105);axes[0,0].legend(frameon=False,fontsize=8)
    generated=group[group.scenario=="generated"]
    targets=sorted(generated.requested_branch.unique())
    axes[1,0].plot(targets,targets,"--",color="#999999",label="Exact steering")
    for method in PRIMARY:
        g=generated[generated.method==method]
        # Inter-seed means and min–max; not sampling confidence intervals.
        per_seed=g.groupby(["requested_branch","seed"]).branch.mean().unstack()
        mean=per_seed.mean(axis=1)
        axes[1,0].plot(mean.index,mean,"o-",color=COLORS[method],label=LABELS[method])
        axes[1,0].fill_between(mean.index,per_seed.min(axis=1),per_seed.max(axis=1),
                               color=COLORS[method],alpha=.12)
    axes[1,0].set(xticks=targets,xlabel="Requested number of branch atoms",ylabel="Actual mean branch atoms")
    axes[1,0].set_title("Soft conditioning, fixed atom/bond inventory",loc="left",fontweight="bold")
    axes[1,0].legend(fontsize=7,frameon=False)
    for i,method in enumerate(PRIMARY):
        g=generated[generated.method==method].copy()
        g["success"]=(g.valid==1)&(g.branch_error==0)
        actual=g.groupby("requested_branch").success.mean().reindex(targets)
        axes[1,1].bar(np.arange(len(targets))+(i-1)*width,actual*100,width,color=COLORS[method])
    axes[1,1].set(xticks=range(len(targets)),xticklabels=targets,ylim=(0,105),
                  xlabel="Requested branch count",ylabel="Exact branch count (%)")
    axes[1,1].set_title("Fraction of draws satisfying requested count",loc="left",fontweight="bold")
    for ax in axes[1]:
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
    fig.suptitle("Real NCI molecules · paired conditional proposal and reconstruction experiment",
                 fontsize=14,fontweight="bold")
    fig.savefig(out/"molecular_benchmark.svg")
    plt.close(fig)


def plot_branch_confusion(frame,out):
    g=frame[(frame.scenario=="generated")&frame.method.isin(PRIMARY)].copy()
    targets=sorted(g.requested_branch.unique())
    actual=sorted({int(x) for x in g.branch.dropna()}|set(targets))
    labels=[str(x) for x in actual]+["Invalid"]
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
    for ax,method in zip(axes,PRIMARY):
        h=g[g.method==method]
        matrix=np.zeros((len(targets),len(labels)))
        for i,t in enumerate(targets):
            batch=h[h.requested_branch==t]
            n=len(batch)
            if n:
                for j,b in enumerate(actual):
                    matrix[i,j]=100*((batch.valid==1)&(batch.branch==b)).sum()/n
                matrix[i,-1]=100*(batch.valid==0).sum()/n
        im=ax.imshow(matrix,cmap="YlGnBu",vmin=0,vmax=100,aspect="auto")
        for i in range(len(targets)):
            for j in range(len(labels)):
                if matrix[i,j]>0:
                    ax.text(j,i,f"{matrix[i,j]:.0f}%",ha="center",va="center",
                            color="white" if matrix[i,j]>55 else "#203044",fontsize=8)
        ax.set(xticks=range(len(labels)),xticklabels=labels,yticks=range(len(targets)),
               yticklabels=targets,xlabel="Realized branches",title=LABELS[method])
        ax.tick_params(axis="x",rotation=45)
        ax.set_ylabel("Requested branches")
    fig.colorbar(im,ax=axes,label="Fraction of all requested draws (%)",shrink=.7)
    fig.savefig(out/"branch_confusion.svg")
    plt.close(fig)


def plot_counterfactual(frame,out):
    g=frame[frame.scenario=="generated_counterfactual"]
    if g.empty:
        return
    methods=[*PRIMARY,"reencode_strong_condition"]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    targets=sorted(g.requested_branch.unique())
    axes[0].plot(targets,targets,"--",color="#999999",label="Exact steering")
    for method in methods:
        rows=g[g.method==method]
        if rows.empty:
            continue
        agg=rows.groupby("requested_branch")
        axes[0].plot(targets,agg.branch.mean().reindex(targets),"o-",
                     label=LABELS[method],color=COLORS[method])
        axes[1].plot(targets,agg.rms.mean().reindex(targets),"o-",color=COLORS[method])
    axes[0].set(xticks=targets,xlabel="Counterfactual target branches",ylabel="Actual mean branches")
    axes[1].set(xticks=targets,xlabel="Counterfactual target branches",ylabel="Scaled node RMSE (valid only)")
    axes[0].legend(frameon=False,fontsize=8)
    axes[0].set_title("Same embeddings; change only condition",loc="left",fontweight="bold")
    axes[1].set_title("Condition fidelity vs embedding fidelity",loc="left",fontweight="bold")
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
    fig.savefig(out/"counterfactual_steering.svg")
    plt.close(fig)


def grid(smiles, legends, path, columns=3, size=(280,190)):
    # Missing outputs deliberately render blank with explanatory caption.
    mols=[Chem.MolFromSmiles(s) if isinstance(s,str) and s else None for s in smiles]
    highlights=[[] if mol is None else [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetDegree()>=3]
                for mol in mols]
    options=rdMolDraw2D.MolDrawOptions()
    options.legendFontSize=15
    options.legendFraction=.18
    options.bondLineWidth=2.
    options.setHighlightColour((.18,.65,.51,.30))
    image=Draw.MolsToGridImage(mols,molsPerRow=columns,subImgSize=size,legends=legends,
                              highlightAtomLists=highlights,drawOptions=options)
    # RDKit skips the legend when its molecule is None. Make failed
    # reconstructions explicit instead of leaving an unexplained blank cell.
    if any(mol is None for mol in mols):
        from PIL import ImageDraw, ImageFont
        canvas = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 15)
        except OSError:
            font = ImageFont.load_default()
        for i, mol in enumerate(mols):
            if mol is not None:
                continue
            col, row = i % columns, i // columns
            label = legends[i]
            if "invalid" not in label.lower() and "failed" not in label.lower():
                label += "\nNo valid molecule"
            bounds = canvas.multiline_textbbox((0, 0), label, font=font, align="center")
            x = col * size[0] + (size[0] - (bounds[2] - bounds[0])) / 2
            y = row * size[1] + (size[1] - (bounds[3] - bounds[1])) / 2
            canvas.multiline_text((x, y), label, fill="#667085", font=font, align="center", spacing=4)
    image.save(path)


def render_examples(frame, out):
    classes=json.loads((out/"training_class_examples.json").read_text())
    smis=[];titles=[]
    for entry in classes:
        b=entry["condition"][-1]
        train=entry["train_smiles"]
        heldout=entry["heldout_smiles"]
        if not train:
            smis.append(heldout[0] if heldout else None)
            titles.append(f"Target {b}: held-out only (not training)")
        else:
            for s in train[:2]:
                smis.append(s);titles.append(f"Training class: {b} branches")
    grid(smis,titles,out/"real_classes.png",columns=3,size=(300,210))
    # Fixed first two draws of first seed for every branch class. No selecting
    # visually appealing or correctly refined results.
    seed=int(frame.seed.min())
    examples=frame[(frame.seed==seed)&(frame.scenario=="generated")&
                   (frame.example<2)&(frame.method.isin(PRIMARY))]
    smis=[];titles=[]
    for (_,draw),g in examples.groupby(["requested_branch","example"],sort=True):
        for method in PRIMARY:
            row=g[g.method==method].iloc[0]
            actual=f"{int(row.branch)}" if row.valid else "invalid"
            smis.append(row.smiles if row.valid else None)
            titles.append(f"Target {int(row.requested_branch)} / draw {int(draw)+1}\n{LABELS[method]}: {actual}")
    grid(smis,titles,out/"generated_examples.png",columns=3,size=(300,210))
    # First 4 noisy holdouts of first seed: target, initial, refined.
    examples=frame[(frame.seed==seed)&(frame.scenario=="heldout_noisy")&(frame.example<4)]
    smis=[];titles=[]
    for draw,g in examples.groupby("example",sort=True):
        row=g[g.method=="initializer"].iloc[0]
        smis.append(row.target_smiles);titles.append(f"Held-out target {int(draw)+1}")
        for method in ("initializer","reencode"):
            row=g[g.method==method].iloc[0]
            actual=f"similarity {row.similarity:.2f}" if row.valid else "invalid"
            smis.append(row.smiles if row.valid else None)
            titles.append(f"{LABELS[method]}\n{actual}")
    grid(smis,titles,out/"reconstructed_examples.png",columns=3,size=(300,210))
    large=frame[(frame.seed==seed)&(frame.scenario=="heldout_large_noisy")&(frame.example<4)]
    if not large.empty:
        smis=[];titles=[]
        for draw,g in large.groupby("example",sort=True):
            row=g[g.method=="initializer"].iloc[0]
            smis.append(row.target_smiles);titles.append(f"Large held-out target {int(draw)+1} ({row.n} atoms)")
            for method in ("initializer","reencode"):
                row=g[g.method==method].iloc[0]
                actual=f"similarity {row.similarity:.2f}" if row.valid else "invalid"
                smis.append(row.smiles if row.valid else None)
                titles.append(f"{LABELS[method]}\n{actual}")
        grid(smis,titles,out/"large_reconstructed_examples.png",columns=3,size=(340,240))


def generate(output=DEFAULT,*,strict=True):
    out=Path(output)
    rows=pd.read_csv(out/"paired_results.csv")
    config=json.loads((out/"configuration.json").read_text())
    validation=validate_measured_rows(rows,config,complete=strict)
    (out/"validation.json").write_text(json.dumps(validation,indent=2)+"\n")
    summarize(rows).to_csv(out/"summary.csv",index=False)
    paired_deltas(rows).to_csv(out/"paired_deltas.csv",index=False)
    seed_rows=[]
    for seed,g in rows.groupby("seed"):
        s=summarize(g);s.insert(0,"seed",seed);seed_rows.append(s)
    pd.concat(seed_rows).to_csv(out/"per_seed_summary.csv",index=False)
    plot_bench(rows,out)
    plot_branch_confusion(rows,out)
    plot_counterfactual(rows,out)
    render_examples(rows,out)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--allow-partial",action="store_true",help="Inspect incomplete debugging runs only.")
    args=parser.parse_args()
    generate(args.output,strict=not args.allow_partial)
