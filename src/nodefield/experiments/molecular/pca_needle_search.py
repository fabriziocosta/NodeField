"""Optimize raw molecular conditioning with training-only PCA and scalar feedback."""
from __future__ import annotations
from dataclasses import dataclass, replace
import time
import numpy as np

from nodefield.domains.molecular.adapter import canonical_molecular_identity
from nodefield.domains.molecular.representation import exact_graph_counts
from nodefield.experiments.shared.continuous_search import PCAChart, CMAES, GaussianSearch
from .needle_search import (
    SearchSettings, SearchRound, SearchResult, ScoredMolecule, DescriptorOracle,
    _SeededDeduplicator, mean_condition, prepare_needle, search_needle, sample_local_neighbors,
)


def training_descriptors(model, provenance, *, max_training=None, batch_size=512):
    """Recreate the original training split, excluding validation and test scaffolds."""
    from nodefield.domains.molecular.study import molecular_corpus
    p = provenance
    count = p["train_count"] if max_training is None else min(p["train_count"], max_training)
    corpus = molecular_corpus(p["path"], train_count=count, heldout_count=p["heldout_count"],
        seed=p["seed"], min_size=p["min_size"], max_size=p["max_size"],
        validation_count=p.get("validation_count",0), validation_fraction=p.get("validation_fraction",.15))
    from itertools import islice
    cases = iter(corpus.train())
    rows = []
    while batch := list(islice(cases,batch_size)):
        rows.append(model.domain_adapter.conditions(batch))
    if not rows:
        raise ValueError("No training descriptors available")
    return np.concatenate(rows)


@dataclass(frozen=True)
class PCASearchSettings:
    dimensions: int = 16
    sigma: float = .25
    clip_counts: bool = True
    samples_per_point: int = 1
    fitness: str = "best"
    initial_covariance: str = "identity"
    covariance_shrinkage: float = .5

    def __post_init__(self):
        if self.dimensions < 1 or not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("PCA dimensions and search scale must be positive")
        if not isinstance(self.samples_per_point,(int,np.integer)) or self.samples_per_point < 1:
            raise ValueError("samples_per_point must be a positive integer")
        if self.fitness not in ("best","mean"):
            raise ValueError("Fitness must be best or mean actual oracle distance")
        if self.initial_covariance not in ("identity","visible") or not 0 < self.covariance_shrinkage <= 1:
            raise ValueError("Choose identity or visible covariance with positive shrinkage")


def molecular_conditions(chart, anchor, coordinates, *, clip_counts=True):
    """Inverse chart, repair raw count coordinates; do not fabricate graphs.

    Raw NSPPK hashed counts cannot be negative. Nonnegative clipping is a
    boundary repair, not a claim that the condition is graph-realizable.
    Training N bounds and maximum observed edge count restrict requests
    to the range the existing decoder learned. Other coordinates are not
    rounded or upper-clipped.
    """
    q = np.atleast_2d(chart.decode(anchor, coordinates))
    if clip_counts:
        q = np.maximum(q, np.minimum(chart.lower,0))
    n = np.clip(np.rint(q[:,0]), max(1,chart.lower[0]),chart.upper[0]).astype(int)
    e = np.clip(np.rint(q[:,1]/2),n-1,np.minimum(n*(n-1)//2,chart.upper[1]/2)).astype(int)
    q[:,0],q[:,1] = n,2*e
    q = q.astype(np.float32)
    exact_graph_counts(q)
    return q


def visible_covariance(chart,anchor,visible,dimensions,shrinkage=.5):
    """Warm covariance from visible seed descriptors; equal trace to identity.

    Local sample covariance is rank-deficient when the seed population is
    small. Shrink toward identity to retain exploration in every direction.
    """
    if not 0 < shrinkage <= 1:
        raise ValueError("Covariance shrinkage must be in (0, 1]")
    coords=chart.encode(anchor,np.stack([p.descriptor for p in visible]),dimensions)
    centered=coords-coords.mean(0)
    C=centered.T @ centered / max(1,len(coords)-1)
    scale=np.trace(C)/dimensions
    return (shrinkage*np.eye(dimensions)+(1-shrinkage)*C/scale
            if scale>1e-12 else np.eye(dimensions))


def pca_search_needle(model, available, oracle, settings:SearchSettings, chart:PCAChart,
                      pca:PCASearchSettings, *, strategy="cma", verbose=1):
    """One actual unique graph per sample slot; rank by scalar oracle only.

    Optional repeated slots share a proposed coordinate and aggregate actual
    oracle scores. Hybrid exploration also performs bounded local graph edits.

    The same candidate/attempt budgets apply to CMA-ES, greedy, random and
    the fixed-population control. No discarded proposals or virtual points
    are evaluated by the oracle. All strategies share the initial centroid,
    per-condition raw cap and seed schedule.
    """
    if strategy not in ("cma","cma_hybrid","greedy","random","mean_es","fixed_population"):
        raise ValueError("Unknown conditioning-space strategy")
    if pca.dimensions > len(chart.scale):
        raise ValueError("Requested more PCA directions than fitted")
    if settings.samples % pca.samples_per_point:
        raise ValueError("Total sample slots must be divisible by samples_per_point")
    population = settings.samples // pca.samples_per_point
    if population < 4 and strategy in ("cma","cma_hybrid","mean_es"):
        raise ValueError("Evolutionary search needs at least four distinct points")
    if settings.inventory_noise or settings.refinement_evals:
        raise ValueError("This controlled population search uses saved inventory and no extra refinement")
    initial = tuple(sorted(available,key=lambda p:p.distance))
    if len(initial)!=settings.k-settings.m or len({p.smiles for p in initial})!=len(initial):
        raise ValueError("Expected the distinct visible k-m neighbors")
    anchor = mean_condition(initial).astype(float)
    # A full residual-preserving chart through the centroid.
    if pca.initial_covariance!="identity" and strategy not in ("cma","cma_hybrid"):
        raise ValueError("Warm covariance is an optional CMA-ES initialization")
    covariance=(visible_covariance(chart,anchor,initial,pca.dimensions,pca.covariance_shrinkage)
                if pca.initial_covariance=="visible" else None)
    opt = (CMAES(pca.dimensions,population,pca.sigma,settings.seed,covariance=covariance)
           if strategy in ("cma","cma_hybrid") else GaussianSearch(pca.dimensions,population,
               pca.sigma,settings.seed,greedy=strategy=="greedy",rank_mean=strategy=="mean_es"))
    archive=list(initial)
    history=[]
    all_generated=[]
    total_calls=total_attempts=0
    from tqdm.auto import tqdm
    name = "fixed_population" if strategy=="fixed_population" else f"{strategy}_pca{pca.dimensions}_s{pca.sigma:g}"
    if pca.initial_covariance=="visible":
        name += "_visible"
    if pca.samples_per_point > 1:
        name += f"_r{pca.samples_per_point}_{pca.fitness}"
    if (settings.samples,settings.rounds)!=(12,8):
        name += f"_p{settings.samples}g{settings.rounds}"
    if settings.proposal_draws is not None:
        name += f"_draw{settings.proposal_draws}"
    for generation in tqdm(range(1,settings.rounds+1),desc=name,unit="generation",disable=not verbose):
        start=time.perf_counter()
        mean_before=opt.mean.copy()
        sigma_before=opt.sigma
        # Two genuine CMA generations first. Then exploit the best actual
        # graphs while they improve; a stalled local block resumes the
        # learned continuous search distribution rather than the old mean.
        if strategy=="cma_hybrid" and generation>2:
            previous=history[-1]
            previous_local=previous.sampling.get("local_block",False)
            earlier=history[-2].best.distance
            stalled=previous_local and previous.best.distance>=earlier-1e-9
            if not stalled:
                centre=molecular_conditions(chart,anchor,mean_before,clip_counts=pca.clip_counts)[0]
                feasibility=model.ensure_feasibility() if settings.use_feasibility else None
                local_parents=tuple(archive[:min(settings.elite_size,3)])
                graphs,attempts=sample_local_neighbors(
                    local_parents,{p.smiles for p in archive},
                    n_samples=settings.samples,max_attempts=settings.samples*settings.attempts_per_sample,
                    seed=(settings.seed+generation*104729+1)%(2**31-1),feasibility=feasibility)
                new=[]
                if graphs:
                    desc=model.domain_adapter.descriptor(graphs)
                    scores=np.asarray(oracle(desc))
                    if scores.shape!=(len(graphs),) or not np.isfinite(scores).all():
                        raise ValueError("Oracle must provide one finite scalar per actual graph")
                    seen={p.smiles for p in archive}
                    for g,d,score in zip(graphs,desc,scores):
                        key=canonical_molecular_identity(g)
                        if key in seen:raise RuntimeError("Duplicate local candidate")
                        seen.add(key)
                        new.append(ScoredMolecule(key,d.copy(),float(score),g,generation))
                archive.extend(new);archive.sort(key=lambda p:p.distance);all_generated.extend(new)
                total_calls+=len(new);total_attempts+=attempts
                history.append(SearchRound(generation,centre,tuple(p.smiles for p in local_parents),
                    tuple(new),archive[0],min(all_generated,key=lambda p:p.distance) if all_generated else None,
                    total_attempts,total_calls,time.perf_counter()-start,
                    dict(local_block=True,local_proposals=attempts,local_returned=len(new),neural_proposals=0,
                        pca_dimensions=pca.dimensions,sigma=sigma_before,sigma_after=opt.sigma,
                        updated=False,updates=opt.updates,mean_displacement=float(np.linalg.norm(opt.mean)),
                        covariance_condition=float(np.linalg.cond(opt.covariance))),None,None))
                continue
        points=opt.ask()
        if strategy=="fixed_population":
            points.fill(0)
        coords=np.repeat(points,pca.samples_per_point,axis=0)
        conditions=molecular_conditions(chart,anchor,coords,clip_counts=pca.clip_counts)
        centre=molecular_conditions(chart,anchor,mean_before,clip_counts=pca.clip_counts)[0]
        deduper=_SeededDeduplicator(model.domain_adapter.make_deduplicator,archive)
        sampled=model.generate_population_samples(conditions,
            max_attempts_per_condition=settings.attempts_per_sample,
            batch_size=settings.batch_size,proposal_draws=settings.proposal_draws,
            use_feasibility=settings.use_feasibility,deduplicator=deduper,
            seed=(settings.seed+generation*104729)%(2**31-1))
        valid=[(i,c.graph) for i,c in enumerate(sampled.candidates) if c is not None]
        scores=np.full(settings.samples,np.inf)
        new=[]
        realizations=[]
        realized_coords=[]
        if valid:
            desc=model.domain_adapter.descriptor([g for _,g in valid])
            distances=np.asarray(oracle(desc))
            if distances.shape!=(len(valid),) or not np.isfinite(distances).all():
                raise ValueError("Oracle must provide one finite scalar per actual graph")
            seen={p.smiles for p in archive}
            realized_coords=chart.encode(anchor,desc,pca.dimensions)
            for (i,g),d,score in zip(valid,desc,distances):
                key=canonical_molecular_identity(g)
                if key in seen:
                    raise RuntimeError("Duplicate population candidate")
                seen.add(key)
                scores[i]=score
                new.append(ScoredMolecule(key,d.copy(),float(score),g,generation))
                realizations.append(float(DescriptorOracle(conditions[i],settings.distance)([d])[0]))
        point_scores=np.full(population,np.inf)
        for j, group in enumerate(scores.reshape(population,pca.samples_per_point)):
            accepted=group[np.isfinite(group)]
            if len(accepted):
                point_scores[j]=float(accepted.min() if pca.fitness=="best" else accepted.mean())
        changed=opt.tell(point_scores)
        archive.extend(new)
        archive.sort(key=lambda p:p.distance)
        all_generated.extend(new)
        total_calls+=len(new)
        total_attempts+=int(sampled.attempts.sum())
        own_distance=DescriptorOracle(anchor,settings.distance)(conditions)
        proposed_valid=coords[[i for i,_ in valid]]
        alignment=None
        if valid:
            denom=np.linalg.norm(proposed_valid,axis=1)*np.linalg.norm(realized_coords,axis=1)
            positive=denom>1e-12
            if np.any(positive):
                alignment=float(np.mean(np.sum(proposed_valid[positive]*realized_coords[positive],axis=1)/denom[positive]))
        diagnostic=dict(sampled.statistics,neural_proposals=int(sampled.attempts.sum()),
            points=population,samples_per_point=pca.samples_per_point,
            mean_coordinate_alignment=alignment,
            pca_dimensions=pca.dimensions, sigma=sigma_before, sigma_after=opt.sigma,
            updated=changed,updates=opt.updates,mean_displacement=float(np.linalg.norm(opt.mean)),
            covariance_condition=float(np.linalg.cond(opt.covariance)),
            mean_step_distance=float(own_distance.mean()),
            condition_count=len({tuple(q) for q in conditions}),
            mean_nodes=float(conditions[:,0].mean()),mean_edges=float(conditions[:,1].mean()/2),
            mean_coordinates=mean_before.tolist(),mean_after_coordinates=opt.mean.tolist(),
            covariance_2d=opt.covariance[:2,:2].tolist(),
            coordinates=coords.tolist(),slot_scores=[float(x) if np.isfinite(x) else None for x in scores],
            point_scores=[float(x) if np.isfinite(x) else None for x in point_scores],
            realized_coordinates=np.asarray(realized_coords).tolist(),
            realized_slots=[i for i,_ in valid])
        history.append(SearchRound(generation,centre,tuple(p.smiles for p in initial),tuple(new),
            archive[0],min(all_generated,key=lambda p:p.distance) if all_generated else None,
            total_attempts,total_calls,time.perf_counter()-start,diagnostic,None,
            float(np.mean(realizations)) if realizations else None))
    return SearchResult(name,initial,tuple(history))


def pca_round_table(result):
    from .needle_search import round_table
    import pandas as pd
    table=round_table(result)
    fields=("pca_dimensions","points","samples_per_point","mean_coordinate_alignment","sigma","sigma_after","updated","updates","mean_displacement",
            "covariance_condition","mean_step_distance","condition_count","mean_nodes","mean_edges","simplex_radius","last_move")
    return pd.concat([table,pd.DataFrame([{k:r.sampling.get(k) for k in fields} for r in result.rounds])],axis=1)


def benchmark_pca_needles(model,pool,settings,chart,*,configurations,baselines=("fixed","local_only"),
                          num_needles=5,target_indices=None,verbose=1):
    """Paired panel: one predeclared target set and common maximum budgets."""
    from tqdm.auto import tqdm
    q=model.domain_adapter.conditions(pool)
    count=len({c.smiles for c in pool})
    indices=(np.random.default_rng(settings.seed).choice(count,num_needles,replace=False)
             if target_indices is None else list(target_indices))
    if not len(indices) or len(set(indices))!=len(indices):
        raise ValueError("Need distinct target indices")
    trials=[]
    for trial,i in enumerate(tqdm(indices,desc="Held-out needles",disable=not verbose)):
        cfg=replace(settings,seed=(settings.seed+trial*100003)%(2**31-1))
        problem=prepare_needle(model.domain_adapter,pool,cfg,target_index=int(i),descriptors=q)
        from .simplex_needle_search import simplex_search_needle
        results=[(simplex_search_needle(model,problem.available,problem.oracle,cfg,chart,p,verbose=verbose)
                  if s=="simplex" else pca_search_needle(model,problem.available,problem.oracle,cfg,chart,p,
                  strategy=s,verbose=verbose)) for s,p in configurations]
        results.extend(search_needle(model,problem.available,problem.oracle,cfg,strategy=s,verbose=verbose)
                       for s in baselines)
        trials.append((problem,tuple(results)))
    return trials


def show_pca_variance(chart):
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    fig,ax=plt.subplots(figsize=(7,3.5),layout="constrained")
    x=np.arange(1,len(chart.scale)+1)
    ax.plot(x,100*np.cumsum(chart.variance_ratio),color="tab:blue")
    for d in (8,16,32,64):
        if d<=len(x):
            v=100*chart.variance_ratio[:d].sum()
            ax.scatter(d,v,color="tab:orange")
            ax.annotate(f"{d}: {v:.1f}%",(d,v),xytext=(3,-13),textcoords="offset points")
    ax.set(xlabel="Retained PCA directions",ylabel="Training variance explained (%)",
           title=f"PCA fit on {chart.training_count:,} real training graphs",ylim=(0,100))
    ax.grid(alpha=.2)
    return _figure_image(fig)


def show_pca_dynamics(result, chart, *, target_descriptor=None):
    """Post-search visualization. Target is optional and never used in search."""
    import matplotlib.pyplot as plt
    from .needle_search import _figure_image
    rows=result.rounds
    if not rows or "coordinates" not in rows[0].sampling:
        raise ValueError("Expected a live PCA-search result")
    d=rows[0].sampling["pca_dimensions"]
    if d<2:
        raise ValueError("A two-dimensional view requires at least two PCA coordinates")
    anchor=mean_condition(result.initial)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    ax=axes[0]
    for row in rows:
        c=np.asarray(row.sampling["coordinates"])
        scores=np.array([np.nan if s is None else s for s in row.sampling["slot_scores"]])
        valid=np.isfinite(scores)
        ax.scatter(*c[~valid,:2].T,marker="x",color="grey",s=15,alpha=.35)
        ax.scatter(*c[valid,:2].T,c=np.full(valid.sum(),row.round),cmap="viridis",
                   vmin=1,vmax=len(rows),s=16,alpha=.55)
    centers=np.array([rows[0].sampling["mean_coordinates"]]+
                     [row.sampling["mean_after_coordinates"] for row in rows])
    ax.plot(*centers[:,:2].T,"o-",color="black",lw=1.5,ms=4,label="Optimizer mean")
    visible=chart.encode(anchor,np.stack([p.descriptor for p in result.initial]),d)
    ax.scatter(*visible[:,:2].T,marker="s",facecolors="none",edgecolors="tab:blue",label="Visible real molecules")
    if result.best_generated is not None:
        point=chart.encode(anchor,result.best_generated.descriptor,d)
        ax.scatter(*point[:2],marker="*",s=130,color="tab:green",label="Best actual generated")
    if target_descriptor is not None:
        point=chart.encode(anchor,target_descriptor,d)
        ax.scatter(*point[:2],marker="*",s=130,color="tab:red",label="Hidden needle (post hoc)")
    ax.set(xlabel="PC1 displacement (training SD)",ylabel="PC2 displacement (training SD)",
           title="Two-dimensional view of the search")
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axes[1]
    g=[r.round for r in rows]
    ax.plot(g,[r.sampling["sigma_after"] for r in rows],marker="o",label="Sampling scale σ")
    ax.plot(g,[r.sampling["mean_displacement"] for r in rows],marker="s",label="Mean displacement")
    ax.set(xlabel="Generation",ylabel="Whitened PCA units",title="Distribution adaptation")
    ax.grid(alpha=.2);ax.legend()
    return _figure_image(fig)


def recorded_budget_curves(summary, candidates, *, max_calls=None):
    """Cumulative strict-win rates at a common actual oracle-query prefix.

    Use the subset of needles for which *every* displayed arm reached each
    budget, so the numerator and denominator are matched across strategies.
    The common-support sample size is explicitly returned at every budget.
    """
    import pandas as pd
    strategies=summary.strategy.unique()
    counts=summary.pivot(index="trial",columns="strategy",values="oracle_calls")
    if counts.isna().any().any():
        raise ValueError("Budget curves require a fully paired panel")
    common=counts.min(axis=1)
    limit=int(common.max()) if max_calls is None else int(max_calls)
    by_trial=summary.set_index(["trial","strategy"])
    arrays={(t,s):g.sort_values("oracle_query").distance.to_numpy()
            for (t,s),g in candidates.groupby(["trial","strategy"])}
    out=[]
    for budget in range(1,limit+1):
        eligible=common[common>=budget].index
        if not len(eligible):
            break
        for strategy in strategies:
            ratios=[]; wins=0
            for trial in eligible:
                row=by_trial.loc[trial,strategy]
                best=float(np.min(arrays[trial,strategy][:budget]))
                wins+=best<row.closest_removed-1e-9
                if row.closest_removed>1e-12:
                    ratios.append(best/row.closest_removed)
            out.append(dict(strategy=strategy,oracle_budget=budget,needles=len(eligible),
                            strict_wins=wins,win_rate=wins/len(eligible),
                            median_distance_ratio=np.median(ratios) if ratios else np.nan))
    return pd.DataFrame(out)


def show_recorded_budget_curves(summary,candidates):
    from .needle_search import _figure_image
    import matplotlib.pyplot as plt
    curves=recorded_budget_curves(summary,candidates)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for strategy,g in curves.groupby("strategy",sort=False):
        axes[0].plot(g.oracle_budget,100*g.win_rate,label=strategy)
        axes[1].plot(g.oracle_budget,g.median_distance_ratio,label=strategy)
    if len(curves):
        a=axes[0].twinx()
        support=curves.groupby("oracle_budget").needles.first()
        a.plot(support.index,support.values,ls=":",color="grey",alpha=.7)
        a.set_ylabel("Common-support needles",color="grey")
    axes[0].set(xlabel="Unique oracle calls",ylabel="Strict wins (%)")
    axes[1].set(xlabel="Unique oracle calls",ylabel="Median best / removed distance")
    axes[1].axhline(1,ls="--",color="tab:red")
    for a in axes:
        a.grid(alpha=.2)
    if len(summary.strategy.unique())>5:
        handles,labels=axes[1].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=8)
    else:
        axes[1].legend(fontsize=8)
    return _figure_image(fig)


def pca_geometry_diagnostics(study,pool,settings,chart,*,dimensions=(8,16,32,64),
                             target_indices=None):
    """Post-hoc only: quantify the target displacement expressible by the chart.

    The target raw descriptor is accessed here exclusively for evaluation,
    never for initializing or updating an optimizer. The ideal unconstrained
    affine cosine/L2 point is a numerical reference, not a molecule.
    """
    import pandas as pd
    if settings.distance not in ("cosine","relative_l2"):
        raise ValueError("Expected a supported simulated descriptor metric")
    if len({c.smiles for c in pool})!=len(pool):
        raise ValueError("Geometry diagnostics require distinct held-out molecules")
    q=study.conditions(pool)
    indices=range(len(pool)) if target_indices is None else target_indices
    rows=[]
    for i in indices:
        problem=prepare_needle(study,pool,settings,target_index=int(i),descriptors=q)
        target=q[int(i)].astype(float)
        anchor=mean_condition(problem.available).astype(float)
        threshold=problem.removed[0].distance
        base=float(problem.oracle([anchor])[0])
        delta=target-anchor
        delta_norm=np.linalg.norm(delta)
        for d in dimensions:
            if not 1<=d<=len(chart.scale):
                raise ValueError("PCA geometry dimension exceeds fitted basis")
            basis=chart.components[:d]
            z=chart.encode(anchor,target,d)
            projected=chart.decode(anchor,z)
            leftover=np.linalg.norm(target-projected)
            repaired=molecular_conditions(chart,anchor,z)[0]
            # For cosine, write q=r+v with fixed r perpendicular to the
            # subspace. If r·t>0, the affine optimum is
            # r + ||r||²/(r·t) * proj_V(t). Otherwise the optimum is a
            # limiting direction at infinity, so report the supremum only.
            residual=anchor-(anchor@basis.T)@basis
            tparallel=(target@basis.T)@basis
            rr=float(residual@residual)
            rt=float(residual@target)
            if settings.distance=="relative_l2":
                ideal=projected
                ideal_distance=float(problem.oracle([ideal])[0])
            elif rr<=1e-12 or rt<=1e-12:
                ideal=None
                ideal_distance=float(np.clip(1-np.linalg.norm(tparallel)/np.linalg.norm(target),0,2))
            else:
                ideal=residual+(rr/rt)*tparallel
                ideal_distance=float(problem.oracle([ideal])[0])
            ideal_repaired=None if ideal is None else float(problem.oracle(
                molecular_conditions(chart,anchor,chart.encode(anchor,ideal,d)))[0])
            rows.append(dict(target_index=int(i),pool_count=problem.pool_count,dimensions=d,
                closest_removed=threshold,initial_virtual_distance=base,
                projected_virtual_distance=float(problem.oracle([projected])[0]),
                projected_repaired_distance=float(problem.oracle([repaired])[0]),
                ideal_affine_virtual_distance=ideal_distance,ideal_affine_repaired_distance=ideal_repaired,
                target_projection_sd_norm=float(np.linalg.norm(z)),
                target_displacement_energy_fraction=float(np.clip(1-(leftover/delta_norm)**2,0,1)) if delta_norm else 1.,
                initial_virtual_win=base<threshold-1e-9,
                projected_virtual_win=float(problem.oracle([projected])[0])<threshold-1e-9,
                ideal_virtual_win=ideal_distance<threshold-1e-9))
    return pd.DataFrame(rows)
