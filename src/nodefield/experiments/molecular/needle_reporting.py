"""Persist and audit paired oracle-search trials without exposing targets to search."""
from __future__ import annotations
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd

from .needle_search import summarize_search, panel_summary
from .pca_needle_search import pca_round_table


@lru_cache(maxsize=100000)
def molecular_inventory(smiles):
    """Atom-type multiset and total bonds, calculated only after search."""
    from rdkit import Chem
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Recorded molecule could not be parsed")
    return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms()).items())),mol.GetNumBonds()


def trial_record(problem, result, settings, trial):
    """Serialize a complete search, including all scored unique graphs."""
    from dataclasses import asdict
    return dict(trial=trial,settings=asdict(settings),summary=summarize_search(problem,result),
        rounds=pca_round_table(result).to_dict("records"),
        generated=[dict(round=r.round,smiles=p.smiles,distance=p.distance)
                   for r in result.rounds for p in r.generated],
        dynamics=[dict(generation=r.round,**{k:r.sampling[k] for k in
                      ("coordinates","slot_scores","point_scores","realized_coordinates",
                       "realized_slots","mean_coordinates","mean_after_coordinates")
                      if k in r.sampling}) for r in result.rounds])


def audited_panel(records, strategies, problems, *, expected_trials=None):
    """Build summary, round, candidate and matched-budget tables.

    Only trials with every requested strategy are included. The supplied
    problems are revealed after search solely for diagnostic verification.
    """
    by={}
    for r in records:
        key=(r["trial"],r["summary"]["strategy"])
        if key in by:
            raise ValueError(f"Duplicate trial/strategy record {key}")
        by[key]=r
    complete=sorted(t for t in {t for t,_ in by} if all((t,s) in by for s in strategies))
    if expected_trials is not None and len(complete)!=expected_trials:
        raise ValueError(f"Expected {expected_trials} fully paired trials, found {len(complete)}")
    rows=[]; rounds=[]; candidates=[]; matched=[]; diagnostics=[]
    for t in complete:
        problem=problems[t]
        target_inventory=molecular_inventory(problem.target_smiles)
        visible={p.smiles for p in problem.available}
        inventories={molecular_inventory(p.smiles) for p in problem.available}
        quota=min(len(by[t,s]["generated"]) for s in strategies)
        for s in strategies:
            record=by[t,s]; row=dict(trial=t,**record["summary"])
            if row["target_index"]!=problem.target_index or row["target_smiles"]!=problem.target_smiles:
                raise ValueError("Recorded test split or target differs from benchmark")
            if not np.isclose(row["closest_removed"],problem.removed[0].distance,atol=1e-10,rtol=1e-7):
                raise ValueError("Recorded hidden threshold differs from benchmark")
            if not np.isclose(row["closest_available"],problem.available[0].distance,atol=1e-10,rtol=1e-7):
                raise ValueError("Recorded visible threshold differs from benchmark")
            gen=record["generated"]
            identities=[p["smiles"] for p in gen]
            if len(set(identities))!=len(identities) or set(identities)&visible:
                raise ValueError("Duplicate oracle queries or scored initial seed")
            if len(gen)!=row["oracle_calls"]:
                raise ValueError("Oracle call count does not match generated graphs")
            ds=np.array([p["distance"] for p in gen],dtype=float)
            if not np.isfinite(ds).all():
                raise ValueError("Nonfinite oracle score")
            if len(ds):
                if not np.isclose(ds.min(),row["best_generated"],rtol=1e-7,atol=1e-10):
                    raise ValueError("Minimum score does not match recorded winner")
            elif row["best_generated"] is not None and np.isfinite(row["best_generated"]):
                raise ValueError("A winner was recorded without any oracle call")
            if bool(len(ds) and ds.min()<row["closest_removed"]-1e-9)!=row["beats_removed"]:
                raise ValueError("Incorrect strict-win threshold")
            if (problem.target_smiles in identities)!=row["exact_recovery"]:
                raise ValueError("Incorrect exact-recovery flag")
            cfg=record.get("settings",{})
            if cfg and "samples" in cfg:
                cap=cfg["samples"]*cfg["rounds"]
                if len(gen)>cap or row["proposals"]>cap*cfg["attempts_per_sample"]:
                    raise ValueError("Search exceeded the declared raw or oracle budget")
            round_rows=record["rounds"]
            if round_rows:
                end=round_rows[-1]
                if end["oracle_calls"]!=len(gen) or end["proposals"]!=row["proposals"]:
                    raise ValueError("Final round totals differ from summary")
                if np.any(np.diff([r["best_distance"] for r in round_rows])>1e-9):
                    raise ValueError("Cumulative best distance increased")
            observed=[molecular_inventory(x) for x in identities]
            row.update(removed_smiles=problem.removed[0].smiles,
                       available_smiles=problem.available[0].smiles,
                       visible_same_atom_edge_inventory=target_inventory in inventories,
                       target_inventory_found=target_inventory in observed,
                       distinct_generated_inventories=len(set(observed)),
                       new_inventory_fraction=float(np.mean([v not in inventories for v in observed])) if observed else 0.,
                       seed=cfg.get("seed",row.get("seed")))
            rows.append(row)
            rounds.extend(dict(trial=t,strategy=s,**r) for r in round_rows)
            candidates.extend(dict(trial=t,strategy=s,oracle_query=i+1,**r) for i,r in enumerate(gen))
            best=float(ds[:quota].min()) if quota else None
            matched.append(dict(trial=t,strategy=s,oracle_budget=quota,best_generated=best,
                                closest_removed=row["closest_removed"],
                                beats_removed=best is not None and best<row["closest_removed"]-1e-9))
            for g in record.get("dynamics",[]):
                if "coordinates" not in g:
                    continue
                coords=np.asarray(g["coordinates"],dtype=float)
                actual=np.asarray(g["realized_coordinates"],dtype=float)
                for i,a in zip(g["realized_slots"],actual):
                    z=coords[i]
                    denom=np.linalg.norm(z)*np.linalg.norm(a)
                    diagnostics.append(dict(trial=t,strategy=s,generation=g["generation"],slot=i,
                        proposed_norm=np.linalg.norm(z),realized_norm=np.linalg.norm(a),
                        coordinate_alignment=float(z@a/denom) if denom>1e-12 else None,
                        coordinate_error=np.linalg.norm(a-z),oracle_distance=g["slot_scores"][i]))
    summary=pd.DataFrame(rows)
    matched=pd.DataFrame(matched)
    aggregate=(panel_summary(summary).join(matched.groupby("strategy",sort=False).agg(
        matched_wins=("beats_removed","sum"),common_calls=("oracle_budget","mean")))
        if len(summary) else pd.DataFrame())
    return dict(summary=summary,rounds=pd.DataFrame(rounds),candidates=pd.DataFrame(candidates),
                matched=matched,aggregate=aggregate,coordinates=pd.DataFrame(diagnostics))


def paired_oracle_comparison(summary,candidates,reference):
    """Pairwise matched oracle budgets and exact discordant-pair sign tests."""
    from scipy.stats import binomtest
    curves={(t,s):g.sort_values("oracle_query").distance.to_numpy()
            for (t,s),g in candidates.groupby(["trial","strategy"])}
    rows=[]
    for s in summary.strategy.unique():
        if s==reference:
            continue
        q=summary[summary.strategy.isin([s,reference])]
        pivot=q.pivot(index="trial",columns="strategy",values="oracle_calls").dropna()
        only_s=only_ref=wins_s=wins_ref=0
        differences=[]; budgets=[]
        for t, row in pivot.iterrows():
            budget=int(min(row[s],row[reference]))
            budgets.append(budget)
            threshold=float(q.loc[q.trial==t,"closest_removed"].iloc[0])
            a=curves[t,s][:budget].min() if budget else np.inf
            b=curves[t,reference][:budget].min() if budget else np.inf
            wa,wb=a<threshold-1e-9,b<threshold-1e-9
            wins_s+=wa; wins_ref+=wb
            only_s+=wa and not wb; only_ref+=wb and not wa
            if budget:
                differences.append(a-b)
        n=only_s+only_ref
        rows.append(dict(strategy=s,reference=reference,needles=len(pivot),
            mean_common_queries=float(np.mean(budgets)),wins=wins_s,reference_wins=wins_ref,
            exclusive_wins=only_s,exclusive_reference_wins=only_ref,
            paired_sign_p=binomtest(only_s,n,.5).pvalue if n else 1.,
            median_distance_difference=float(np.median(differences)) if differences else np.nan))
    return pd.DataFrame(rows)
