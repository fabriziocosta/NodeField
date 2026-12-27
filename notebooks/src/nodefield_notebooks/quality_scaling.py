"""Paired analysis and quality interventions for artificial augmentation studies."""
from pathlib import Path
import json

import cloudpickle
import numpy as np
import pandas as pd


def load_candidates(folder, split):
    folder = Path(folder)
    with (folder/f"{split}_graphs.pkl").open("rb") as stream:
        data = cloudpickle.load(stream)
    conditions = pd.DataFrame({
        "query": data["query"], "draw": data["draw"],
        "condition": [tuple(q[:5]) for q in data["requested"]],
        "graph": data["graphs"],
    })
    table = pd.read_csv(folder/f"{split}.csv").merge(
        conditions, on=["query", "draw"], validate="one_to_one")
    if len(table) != len(conditions):
        raise ValueError("A decoded candidate is missing its score")
    return table


def paired_summary(folders, split, *, reference, excluded=(), seed=291, bootstrap=10000):
    """Compare best-of-budget error on the same requested parameter classes."""
    excluded = {tuple(q) for q in excluded}
    tables = {name: load_candidates(folder, split) for name, folder in folders.items()}
    if reference not in tables:
        raise ValueError("Reference arm not found")
    shared = set(tables[reference].condition)
    for table in tables.values():
        if set(table.condition) != shared:
            raise ValueError("Arms must have identical requested conditions")
    selected = sorted(shared-excluded)
    if not selected:
        raise ValueError("No shared classes after excluding seen conditions")
    wanted = set(selected)
    filtered = {name:table[table.condition.isin(wanted)] for name,table in tables.items()}
    base = filtered[reference].groupby("condition").grammar.min().reindex(selected)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0,len(base),(bootstrap,len(base)))
    rows = []
    for name, table in filtered.items():
        best = table.groupby("condition").grammar.min().reindex(selected)
        delta = (best-base).to_numpy()
        lo,hi = np.quantile(delta[ids].mean(axis=1), [.025,.975])
        rows.append(dict(method=name, queries=len(best), draws=len(table),
            raw_error=float(table.grammar.mean()), best_error=float(best.mean()),
            exact_queries=int((best==0).sum()), feasible=float((table.violations==0).mean()),
            violations=float(table.violations.mean()), delta=float(delta.mean()),
            ci95_low=float(lo), ci95_high=float(hi)))
    return pd.DataFrame(rows)


def matched_total_summary(root):
    root=Path(root)
    original=root/"quality_generator_10k"
    folders=dict(baseline=original/"baseline",quality_clean=original/"quality_clean",
                 random_mixed=original/"quality_mixed",
                 local_mixed=root/"quality_generator_10k_local"/"quality_mixed")
    audit=json.loads((original/"split_audit_random.json").read_text())
    tables=[]
    for split in ("validation","test"):
        for strict in (False,True):
            excluded=[r["condition"] for r in audit["heldout" if split=="test" else split]["overlapping_conditions"]] if strict else []
            summary=paired_summary(folders,split,reference="quality_clean",excluded=excluded)
            tables.append(summary.assign(split=split,strict=strict))
    return pd.concat(tables,ignore_index=True)


def additive_summary(root):
    root=Path(root)/"quality_generator_additive_40k"
    folders={name:root/name for name in ("quality_clean","quality_mixed")}
    return pd.concat([
        paired_summary(folders,split,reference="quality_clean").assign(split=split,strict=True)
        for split in ("validation","test")
    ],ignore_index=True)


def quality_response(root, *, workers=8, device="mps", queries_per_region=12,
                     draws=3, levels=(.25,.5,.75,1.), seed=1853):
    """Intervene on every present quality coordinate at fixed base parameters.

    Identical condition/draw budgets and noise seeds are used in both arms.
    The positive-only support estimator from the clean arm is the common
    evaluator; generated graphs are not allowed to change it. Use the actual
    structural measurements, not the latent reverse map.
    """
    from joblib import Parallel, delayed, parallel_config
    from nodefield import NodeField
    from nodefield.domains.artificial.component_quality import ideal_parameter_quality
    from nodefield.domains.artificial.study import artificial_condition_error

    root=Path(root)/"quality_generator_additive_40k"
    out=root/"quality_response"
    out.mkdir(exist_ok=True)
    p=json.loads((root/"protocol.json").read_text())
    rng=np.random.default_rng(seed)
    q=[]
    region=[]
    for name, key in (("seen","train_classes"),("unseen","heldout_classes")):
        values=np.asarray(p["split"][key],dtype=np.float32)
        chosen=rng.choice(len(values),min(queries_per_region,len(values)),replace=False)
        q.extend(values[chosen])
        region.extend([name]*len(chosen))
    q=np.stack(q)
    ideal=np.stack([ideal_parameter_quality(v) for v in q])
    test_requests=np.concatenate([np.column_stack([q,ideal[:,5:]*level]) for level in levels])
    qids=np.tile(np.arange(len(q)),len(levels))
    requested_level=np.repeat(levels,len(q))
    common=NodeField.load(root/"quality_clean"/"model.pkl",device="cpu").domain_adapter.condition_provider
    # The two arms have the same training-only support, but score with one
    # frozen instance to rule out differences in support implementation/state.
    if hasattr(common.support,"workers"):
        common.support.workers=workers
    summaries=[]
    for name in ("quality_clean","quality_mixed"):
        path=out/f"{name}.csv"
        if path.exists():
            summaries.append(pd.read_csv(path))
            continue
        model=NodeField.load(root/name/"model.pkl",device=device)
        packets=[]
        targets=[]
        query=[]
        level_ids=[]
        draw_ids=[]
        # Propose each level separately with the same seed for each draw:
        # changed conditioning is the intervention, not a different seed.
        for d in range(draws):
            for start in range(0,len(test_requests),len(q)):
                stop=start+len(q)
                packets.extend(model.propose(test_requests[start:stop],seed=seed+d))
                targets.extend(test_requests[start:stop])
                query.extend(qids[start:stop])
                level_ids.extend(requested_level[start:stop])
                draw_ids.extend([d]*len(q))
        with parallel_config(backend="loky",inner_max_num_threads=1):
            decoded=Parallel(n_jobs=workers)(delayed(model.decoder)(packet) for packet in packets)
        ok=np.array([c is not None for c in decoded])
        if not ok.all():
            raise RuntimeError(f"{name} failed to decode {int((~ok).sum())} intervention requests")
        graphs=[c.graph for c in decoded]
        wanted=np.asarray(targets)
        observed=common.transform(graphs)
        actual_error=artificial_condition_error(wanted[:,:5],graphs)
        active=(ideal[np.asarray(query),5:]>0)
        score=(observed[:,5:]*active).sum(1)/np.maximum(1,active.sum(1))
        table=pd.DataFrame(dict(method=name,query=query,region=[region[i] for i in query],
            level=level_ids,draw=draw_ids,quality=score,grammar=actual_error))
        for j,key in enumerate(("cycle_length","path_length","branch_count","branch_length","cycle_count")):
            table[f"target_{key}"]=wanted[:,j]
            table[f"actual_{key}"]=observed[:,j]
            table[f"quality_{key}"]=observed[:,j+5]
            table[f"active_{key}"]=active[:,j]
        table.to_csv(path,index=False)
        with (out/f"{name}_graphs.pkl").open("wb") as stream:
            cloudpickle.dump(dict(graphs=graphs,requested=wanted,query=query,draw=draw_ids,level=level_ids),stream)
        print(name,table.groupby(["region","level"])[["quality","grammar"]].mean().to_string(),flush=True)
        summaries.append(table)
    result=pd.concat(summaries,ignore_index=True)
    result.to_csv(out/"responses.csv",index=False)
    return result


def quality_response_summary(table, *, seed=291, bootstrap=10000):
    """Paired query-bootstrap contrasts at the highest and lowest quality requests."""
    rng = np.random.default_rng(seed)
    rows = []
    for region, frame in table.groupby("region"):
        mean = frame.groupby(["method", "query", "level"])[["quality", "grammar"]].mean()
        levels = sorted(frame.level.unique())
        low, high = levels[0], levels[-1]
        for metric in ("quality", "grammar"):
            pivot = mean[metric].unstack("level")
            clean = pivot.loc["quality_clean"]
            mixed = pivot.loc["quality_mixed"]
            if not clean.index.equals(mixed.index) or clean.isna().any().any() or mixed.isna().any().any():
                raise ValueError("Quality interventions require matched complete queries")
            if len(levels) < 2:
                raise ValueError("Quality interventions need two or more levels")
            change_clean = clean[high] - clean[low]
            change_mixed = mixed[high] - mixed[low]
            contrasts = {
                "clean high-low": change_clean,
                "mixed high-low": change_mixed,
                "mixed-clean change": change_mixed - change_clean,
                "mixed-clean at high": mixed[high] - clean[high],
            }
            for contrast, values in contrasts.items():
                x = values.to_numpy()
                ids = rng.integers(0, len(x), (bootstrap, len(x)))
                lo, hi = np.quantile(x[ids].mean(axis=1), [.025, .975])
                rows.append(dict(region=region, metric=metric, contrast=contrast, queries=len(x),
                                 effect=float(x.mean()), ci95_low=float(lo), ci95_high=float(hi)))
    return pd.DataFrame(rows)
