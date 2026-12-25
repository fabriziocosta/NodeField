"""Paired cost/quality curves from completed oracle search trajectories."""
from __future__ import annotations
import numpy as np
import pandas as pd


def budget_prefixes(summary,rounds,candidates,*,samples=12,requested=(12,24,48,96,192,384,768,1536),
                    query_budgets=(12,24,48,96,192,384,768,1536),
                    time_budgets=(1,2,5,10,20,40,80,160),
                    patience=(4,8,16,32)):
    """Evaluate actual completed block prefixes, without hidden-threshold stopping.

    Requested-budget and patience prefixes use complete blocks. An exact
    oracle-query prefix conservatively charges the time/raw attempts of
    its containing block. A wall-time prefix uses only blocks completed
    by that time. Exhausted runs remain in the denominator at every cap.
    """
    rows=[]
    grouped_blocks={(t,s):g.sort_values("round") for (t,s),g in rounds.groupby(["trial","strategy"])}
    grouped_points={(t,s):g.sort_values("oracle_query") for (t,s),g in candidates.groupby(["trial","strategy"])}
    for r in summary.itertuples():
        blocks=grouped_blocks[(r.trial,r.strategy)]
        points=grouped_points.get((r.trial,r.strategy),pd.DataFrame(columns=["distance","smiles"]))
        calls=blocks.oracle_calls.to_numpy(dtype=int)
        wall=np.cumsum(blocks.seconds.to_numpy(dtype=float))
        raw=blocks.proposals.to_numpy(dtype=int)
        distances=points.distance.to_numpy(dtype=float)
        identities=points.smiles.to_numpy()
        encoded=(np.cumsum(blocks.encoded_candidates.fillna(0).to_numpy(dtype=int))
                 if "encoded_candidates" in blocks else np.zeros(len(blocks),dtype=int))
        def emit(kind,budget,block,n=None):
            queried=int(calls[block]) if block>=0 and n is None else int(n or 0)
            best=float(distances[:queried].min()) if queried else None
            goal=float(r.closest_removed)
            rows.append(dict(trial=r.trial,strategy=r.strategy,kind=kind,budget=budget,
                block=block+1,oracle_calls=queried,raw_proposals=int(raw[block]) if block>=0 else 0,
                descriptor_encodings=int(encoded[block]) if block>=0 else 0,
                seconds=float(wall[block]) if block>=0 else 0.,
                best_generated=best,closest_removed=goal,closest_available=r.closest_available,
                strict_win=bool(best is not None and best<goal-1e-9),
                beats_available=bool(best is not None and best<r.closest_available-1e-9),
                exact_recovery=bool(r.target_smiles in identities[:queried]),
                ratio=best/goal if best is not None and goal>1e-12 else np.nan))
        zero_blocks=np.flatnonzero(blocks.best_distance.to_numpy()<=1e-12)
        requested_slots=(blocks.requested_slots.fillna(blocks["round"]*samples).to_numpy()
                         if "requested_slots" in blocks else blocks["round"].to_numpy()*samples)
        for budget in requested:
            block=int(np.searchsorted(requested_slots,budget,side="right")-1)
            emit("requested",budget,block)
            # A known minimum of the nonnegative metric is a legal stop
            # signal even though the true molecular identity is hidden.
            stop=min(block,int(zero_blocks[0])) if len(zero_blocks) else block
            emit("zero_stop",budget,stop)
        for budget in query_budgets:
            n=min(int(budget),len(distances))
            block=(len(blocks)-1 if n<budget else int(np.searchsorted(calls,n,side="left"))) if len(blocks) else -1
            emit("oracle",budget,block,n)
        for budget in time_budgets:
            block=int(np.searchsorted(wall,budget,side="right")-1)
            emit("time",budget,block)
        for patience_blocks in patience:
            best=float(r.closest_available);stale=0;block=len(blocks)-1
            for i,value in enumerate(blocks.best_distance):
                if value<best-1e-9:
                    best=float(value);stale=0
                else:stale+=1
                if i+1>=4 and stale>=patience_blocks:
                    block=i;break
            emit("patience",patience_blocks,block)
    return pd.DataFrame(rows)


def summarize_prefixes(prefixes):
    return (prefixes.groupby(["strategy","kind","budget"],sort=False)
            .agg(needles=("trial","count"),wins=("strict_win","sum"),
                 exact=("exact_recovery","sum"),beat_available=("beats_available","sum"),
                 median_ratio=("ratio","median"),mean_calls=("oracle_calls","mean"),
                 mean_raw=("raw_proposals","mean"),mean_seconds=("seconds","mean"),
                 mean_encoded=("descriptor_encodings","mean"))
            .reset_index().assign(win_rate=lambda x:x.wins/x.needles))


def nondominated(table,*,costs=("mean_calls","mean_seconds"),benefit="win_rate"):
    """True Pareto test: maximize benefit, minimize every measured cost."""
    x=table[list(costs)].to_numpy(float)
    y=table[benefit].to_numpy(float)
    mask=np.ones(len(table),dtype=bool)
    for i in range(len(table)):
        better=(x<=x[i]+1e-12).all(axis=1)&(y>=y[i]-1e-12)
        strict=(x<x[i]-1e-12).any(axis=1)|(y>y[i]+1e-12)
        mask[i]=not np.any(better&strict)
    return table[mask].copy()


def first_crossing_table(summary,rounds,candidates):
    """Right-censored first strict win / exact molecule, for retrospective analysis."""
    rows=[]
    grouped_blocks={(t,s):g.sort_values("round") for (t,s),g in rounds.groupby(["trial","strategy"])}
    grouped_points={(t,s):g.sort_values("oracle_query") for (t,s),g in candidates.groupby(["trial","strategy"])}
    for r in summary.itertuples():
        b=grouped_blocks[(r.trial,r.strategy)]
        wall=np.cumsum(b.seconds.to_numpy())
        g=grouped_points.get((r.trial,r.strategy),pd.DataFrame(columns=["distance","smiles","round","oracle_query"]))
        crosses=g[g.distance<r.closest_removed-1e-9]
        exact=g[g.smiles==r.target_smiles]
        def event(rows):
            if rows.empty:return None,None
            one=rows.iloc[0]
            idx=np.searchsorted(b["round"].to_numpy(),one["round"])
            return int(one.oracle_query),float(wall[idx])
        wc,wt=event(crosses);ec,et=event(exact)
        rows.append(dict(trial=r.trial,strategy=r.strategy,win_calls=wc,win_seconds=wt,
            exact_calls=ec,exact_seconds=et,total_calls=r.oracle_calls,total_seconds=wall[-1]))
    return pd.DataFrame(rows)


def show_pareto_front(table,*,kind="requested"):
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    a=table[(table.kind==kind)&(table.mean_calls>0)&(table.mean_seconds>0)]
    fig,axes=plt.subplots(1,3,figsize=(15,5.2),layout="constrained")
    for ax,c,label in zip(axes,("mean_calls","mean_raw","mean_seconds"),
                         ("Mean oracle calls","Mean raw proposals","Mean search seconds")):
        for s,g in a.groupby("strategy",sort=False):
            g=g.sort_values(c)
            ax.plot(g[c],100*g.win_rate,marker="o",ms=4,label=s,alpha=.8)
        front=nondominated(a,costs=(c,)).drop_duplicates([c,"win_rate"]).sort_values(c)
        ax.step(front[c],100*front.win_rate,where="post",ls="--",color="black",lw=1.3,label="Pareto envelope",zorder=5)
        ax.set(xscale="log",xlabel=label,ylabel="Strict wins (%)",ylim=(-3,103))
        if len(front)<=12:
            for r in front.itertuples():
                ax.annotate(f"{r.wins}/{r.needles}",(getattr(r,c),100*r.win_rate),fontsize=7,xytext=(3,4),textcoords="offset points")
        from matplotlib.ticker import NullFormatter
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=8)
    return _figure_image(fig)


def show_budget_quality(table):
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    a=table[table.kind=="requested"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    for s,g in a.groupby("strategy",sort=False):
        axes[0].plot(g.budget,100*g.win_rate,marker="o",label=s)
        axes[1].plot(g.budget,g.median_ratio,marker="o",label=s)
    axes[0].set(ylabel="Strict wins (%)",ylim=(0,105))
    axes[1].set(ylabel="Median best distance / hidden nearest distance")
    axes[1].axhline(1,ls="--",color="tab:red")
    for ax in axes:
        ax.set(xscale="log",xlabel="Maximum requested oracle slots");ax.grid(alpha=.2)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=3,fontsize=8)
    return _figure_image(fig)


def show_oracle_cost_front(table,*,costs=(0.,.01,.1,1.)):
    """Illustrate different external-oracle costs, without assuming them."""
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    a=table[(table.kind=="requested")&(table.mean_calls>0)].copy()
    fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout="constrained")
    for ax,cost in zip(axes.flat,costs):
        a["total_seconds"]=a.mean_seconds+cost*a.mean_calls
        for s,g in a.groupby("strategy",sort=False):
            ax.plot(g.total_seconds,100*g.win_rate,marker="o",label=s)
        front=nondominated(a,costs=("total_seconds",)).drop_duplicates(["total_seconds","win_rate"]).sort_values("total_seconds")
        ax.step(front.total_seconds,100*front.win_rate,where="post",color="black",ls="--",label="front")
        ax.set(xscale="log",xlabel="Mean adjusted seconds",ylabel="Strict wins (%)",
               title=f"Additional oracle latency = {cost:g} s/query",ylim=(0,105))
        ax.grid(alpha=.2)
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=3,fontsize=8)
    return _figure_image(fig)


def show_pareto_trajectory(summary,rounds,trial):
    """One preselected case, cumulative best against query and time budgets."""
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    rows=summary[summary.trial==trial]
    goal=float(rows.closest_removed.iloc[0]);initial=float(rows.closest_available.iloc[0])
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout="constrained")
    for s in rows.strategy:
        g=rounds[(rounds.trial==trial)&(rounds.strategy==s)].sort_values("round")
        y=np.r_[initial,g.best_distance]
        for ax,x,label in zip(axes,(g.oracle_calls,g.proposals,g.seconds.cumsum()),
                              ("Actual oracle calls","Raw proposals","Search seconds")):
            ax.step(np.r_[0,x],y,where="post",label=s)
            ax.set(xlabel=label,ylabel="Best actual oracle distance")
    for ax in axes:
        ax.axhline(goal,color="tab:red",ls="--",label="Nearest removed")
        ax.axhline(initial,color="gray",ls=":",label="Nearest available");ax.grid(alpha=.2)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=3,fontsize=8)
    return _figure_image(fig)


def show_stopping_front(table):
    """Compare the Pareto envelope across oracle-independent stopping rules."""
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    a=table[table.kind.isin(["requested","zero_stop","patience"])&(table.mean_calls>0)&(table.mean_seconds>0)]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for ax,c,label in zip(axes,("mean_calls","mean_seconds"),("Mean oracle calls","Mean search seconds")):
        for kind,marker in (("requested","o"),("zero_stop","s"),("patience","^")):
            g=a[a.kind==kind]
            ax.scatter(g[c],100*g.win_rate,marker=marker,alpha=.28,s=22,label=kind)
        front=nondominated(a,costs=(c,)).drop_duplicates([c,"win_rate"]).sort_values(c)
        ax.step(front[c],100*front.win_rate,where="post",color="black",ls="--",label="Pareto envelope")
        ax.scatter(front[c],100*front.win_rate,color="black",s=20)
        ax.set(xscale="log",xlabel=label,ylabel="Strict wins (%)",ylim=(-3,103))
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    return _figure_image(fig)


def show_exact_front(table):
    """Exact molecular identity is a separate objective from strict wins."""
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    a=table[(table.kind=="requested")&(table.mean_calls>0)].copy()
    a["exact_rate"]=a.exact/a.needles
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    for ax,c,label in zip(axes,("mean_calls","mean_seconds"),("Mean oracle calls","Mean search seconds")):
        for s,g in a.groupby("strategy",sort=False):
            g=g.sort_values(c)
            ax.plot(g[c],100*g.exact_rate,marker="o",label=s)
        front=nondominated(a,costs=(c,),benefit="exact_rate").drop_duplicates([c,"exact_rate"]).sort_values(c)
        ax.step(front[c],100*front.exact_rate,where="post",color="black",ls="--",label="Exact Pareto envelope")
        ax.set(xscale="log",xlabel=label,ylabel="Exact molecular recoveries (%)")
        ax.grid(alpha=.2)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=3,fontsize=8)
    return _figure_image(fig)


def show_anytime_curves(table):
    """Wins by at-most actual oracle calls or by completed wall-clock blocks."""
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    for ax,kind,label in zip(axes,("oracle","time"),("Actual oracle-call cap","Search time cap (s)")):
        for s,g in table[table.kind==kind].groupby("strategy",sort=False):
            ax.plot(g.budget,100*g.win_rate,marker="o",label=s)
        ax.set(xscale="log",xlabel=label,ylabel="Strict wins (%)",ylim=(0,105));ax.grid(alpha=.2)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="outside lower center",ncol=3,fontsize=8)
    return _figure_image(fig)


def show_exact_hit(summary,candidates,*,trial=None,strategy=None):
    """Display an actual exact identity reported by the search, if one exists."""
    from rdkit import Chem
    from rdkit.Chem import Draw
    rows=summary[summary.exact_recovery]
    if trial is not None:rows=rows[rows.trial==trial]
    if strategy is not None:rows=rows[rows.strategy==strategy]
    if rows.empty:return None
    r=rows.sort_values(["trial","strategy"]).iloc[0]
    hits=candidates[(candidates.trial==r.trial)&(candidates.strategy==r.strategy)&(candidates.smiles==r.target_smiles)]
    chosen=hits.sort_values("oracle_query").iloc[0]
    mols=[Chem.MolFromSmiles(s) for s in (r.target_smiles,r.removed_smiles,r.available_smiles,chosen.smiles)]
    labels=["Hidden needle",f"Closest removed: {r.closest_removed:.4f}",
            f"Closest available: {r.closest_available:.4f}",f"Exact hit at query {chosen.oracle_query}"]
    return Draw.MolsToGridImage(mols,legends=labels,molsPerRow=4,subImgSize=(245,210))


def fixed_split_portfolio(prefixes,strategies,*,budgets=(192,384,768,1536,3072)):
    """Retrospective fixed equal-budget portfolio of independent trajectories.

    No per-needle hindsight routing: allocate equal requested slots to both
    policies before scoring. Count all queried molecules and summed wall
    time, including any cross-policy duplicates, conservatively. This is
    not a new search or a claim about a shared online cache.
    """
    if len(strategies)!=2 or strategies[0]==strategies[1]:
        raise ValueError("Choose two different measured strategies")
    rows=[]
    for budget in budgets:
        q=prefixes[(prefixes.kind=="requested")&(prefixes.budget==budget//2)]
        a=q[q.strategy==strategies[0]].set_index("trial")
        b=q[q.strategy==strategies[1]].set_index("trial")
        if not len(a) or not len(b):continue
        for t in a.index.intersection(b.index):
            x,y=a.loc[t],b.loc[t]
            if abs(x.closest_removed-y.closest_removed)>1e-10:
                raise ValueError("Portfolio members must share the hidden benchmark")
            bests=[v for v in (x.best_generated,y.best_generated) if pd.notna(v)]
            best=min(bests) if bests else np.nan
            rows.append(dict(trial=t,strategy="+".join(strategies),kind="portfolio",budget=budget,
                oracle_calls=x.oracle_calls+y.oracle_calls,raw_proposals=x.raw_proposals+y.raw_proposals,
                seconds=x.seconds+y.seconds,descriptor_encodings=x.descriptor_encodings+y.descriptor_encodings,
                strict_win=bool(x.strict_win or y.strict_win),exact_recovery=bool(x.exact_recovery or y.exact_recovery),
                beats_available=bool(x.beats_available or y.beats_available),ratio=best/x.closest_removed if x.closest_removed>1e-12 else np.nan))
    return pd.DataFrame(rows)
