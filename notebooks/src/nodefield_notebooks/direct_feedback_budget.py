"""Equal-score-budget comparison of discrete conditioning feedback.

This is a search diagnostic, not an improvement to the learned field. The
actual condition vector is given to the generator and its observable
descriptor is used to rank candidate graphs. A learned feasibility estimator,
not RDKit, guides structural search and final selection.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
from nodefield import NodeField
from nodefield.generation.feasibility_repair import FeasibilityRepair
from nodefield.training.feasibility_exploration import FeasibilityGuidance, guided_graph_search
from .abstract_anchor_refinement import _study_data


def budgeted_direct_feedback(arm, output, *, budget=9, weights=(.03,.1,.3),
                             seed=3971, device="cpu", workers=3, resume_validation=False,
                             include_efficient=False):
    arm,output=Path(arm),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    _,_,_,val,test=_study_data(arm,train_limit=1)
    model=NodeField.load(arm/"model.pkl",device=device)
    adapter=model.domain_adapter
    if not adapter.condition_provider.observed:
        raise ValueError("This direct-feedback diagnostic needs an observable descriptor")
    adapter.workers=workers
    support=model.ensure_feasibility()
    configs=[("raw",1,0.,0),("independent",budget,.03,0)]
    configs += [(f"{method}_{weight:g}",starts,weight,budget-starts)
                for method,starts in (("local",1),("hybrid",3)) for weight in weights]

    def eval_panel(refs,split,options,draw_seed):
        conditions=adapter.conditions(refs)
        q=np.repeat(conditions,budget,axis=0)
        start=perf_counter()
        proposals=model.propose(q,seed=draw_seed)
        prep_seconds=perf_counter()-start
        start=perf_counter()
        with FeasibilityRepair.resolve(model,0,None,draw_seed,workers=workers) as dec:
            candidates=dec.decode_many(proposals)
        decode_seconds=perf_counter()-start
        # All scores are observable. Timing for independent raw draws is
        # measured once on the whole panel, then amortized; local search
        # scoring/timing is measured separately per request.
        groups=[]
        for i,q in enumerate(conditions):
            candidates_i=[c for c in candidates[i*budget:(i+1)*budget] if c is not None]
            if not candidates_i:raise ValueError("Unexpected missing candidate")
            groups.append(candidates_i)
        def fidelity(q,cs):
            descriptions=adapter.descriptor([c.graph for c in cs])
            return np.linalg.norm(descriptions-q,axis=1)/max(np.linalg.norm(q),1e-12)
        rows=[]
        for name,starts,weight,edits in options:
            table=[]
            for i,(q,pool) in enumerate(zip(conditions,groups)):
                t=perf_counter()
                initial=pool[0]
                def match_inventory(graphs):
                    if not getattr(model.decoder,"enforce_edge_inventory",False):
                        return np.ones(len(graphs),bool)
                    expected=Counter(d["label"] for _,_,d in initial.graph.edges(data=True))
                    return np.array([Counter(d["label"] for _,_,d in g.edges(data=True))==expected for g in graphs])
                f=lambda cs:fidelity(q,cs)
                if edits:
                    _,best,_,archive,scored,attempts=guided_graph_search(model,q,pool[:starts],
                        guidance=FeasibilityGuidance(weight=weight,max_fidelity_degradation=0.),
                        budget=edits,seed=draw_seed+i,fidelity=f,candidate_filter=match_inventory,
                        stop_on_feasible=False)
                    picked=best.candidate;actual=float(best.fidelity);viols=float(best.violations)
                    measured=archive
                else:
                    subset=pool[:starts]
                    actuals=f(subset)
                    counts=support.number_of_violations([c.graph for c in subset])
                    feasible=support.predict([c.graph for c in subset])
                    good=np.flatnonzero(feasible&(actuals<=actuals[0]))
                    j=int(good[np.argmin(actuals[good])]) if len(good) else int(np.argmin(actuals+weight*counts/len(initial.graph)))
                    picked=subset[j];actual=float(actuals[j]);viols=float(counts[j]);measured=len(subset)
                    scored=attempts=0
                row=dict(query=i,relative_l2=actual,violations=viols,
                         feasible=bool(support.predict([picked.graph])[0]),
                         candidates=int(measured),edit_scored=int(scored),edit_attempts=int(attempts),
                         raw_draws=starts,search_seconds=perf_counter()-t)
                # RDKit is reporting only, evaluated on the final graph.
                row.update(adapter.evaluate(q,picked))
                table.append(row)
            table=pd.DataFrame(table)
            table.to_csv(output/f"{split}_{name}.csv",index=False)
            row=dict(arm=name,starts=starts,edits=edits,weight=weight,
                     **{k:float(table[k].mean()) for k in
                        ("relative_l2","violations","feasible","valid","candidates","edit_scored","edit_attempts","search_seconds")},
                     amortized_generation_seconds=(prep_seconds+decode_seconds)*starts/(budget*len(refs)))
            rows.append(row)
            pd.DataFrame(rows).to_csv(output/f"{split}.csv",index=False)
            print(split,row,flush=True)
        return pd.DataFrame(rows)
    saved=output/"validation.csv"
    if resume_validation and saved.exists() and set(pd.read_csv(saved).arm)=={c[0] for c in configs}:
        v=pd.read_csv(saved)
    else:
        v=eval_panel(val,"validation",configs,seed)
    baseline=v[v.arm=="independent"].iloc[0]
    eligible=v[v.feasible>=max(0,baseline.feasible-.025)]
    selected=eligible.sort_values(["relative_l2","violations"]).iloc[0].arm
    # Compare the development-selected recipe to both baselines. Optionally
    # preserve a separate faster local/hybrid Pareto candidate (same dev
    # support guard, chosen by fidelity); never select it on held-out data.
    efficient=eligible[(eligible.starts<budget)&(eligible.edits>0)]
    efficient_name=(efficient.sort_values(["relative_l2","violations"]).iloc[0].arm
                    if include_efficient and not efficient.empty else None)
    (output/"protocol.json").write_text(json.dumps(dict(source=str(arm.resolve()),budget=budget,
        validation_seed=seed,test_seed=seed+1,selected=selected,efficient=efficient_name,primary="relative_l2",
        support_margin=.025,options=configs),indent=2))
    return v,eval_panel(test,"test",[c for c in configs if c[0] in
                                   ("raw","independent",selected,efficient_name)],seed+1)
