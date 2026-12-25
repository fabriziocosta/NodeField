"""Budgeted sequential simplex search using actual molecular oracle scores."""
from __future__ import annotations
import time
import numpy as np
from nodefield.experiments.shared.continuous_search import NelderMead
from nodefield.domains.molecular.adapter import canonical_molecular_identity
from .needle_search import (
    SearchRound,SearchResult,ScoredMolecule,DescriptorOracle,_SeededDeduplicator,
    mean_condition,
)
from .pca_needle_search import molecular_conditions


def simplex_search_needle(model,available,oracle,settings,chart,pca,*,verbose=1):
    """Regular-simplex moves in the same residual-preserving PCA chart.

    Initial and shrink vertices are evaluated as a batch. Reflection, expansion
    and contractions are true sequential queries. Report budget blocks (the
    same number of requested slots as a CMA generation), not simplex moves.
    """
    if pca.dimensions>len(chart.scale) or pca.samples_per_point!=1 or pca.initial_covariance!="identity":
        raise ValueError("Simplex requires the fitted PCA dimensions, isotropic initialization and one graph slot per point")
    if settings.inventory_noise or settings.refinement_evals:
        raise ValueError("Use saved inventory and no extra refinement")
    initial=tuple(sorted(available,key=lambda p:p.distance))
    if len(initial)!=settings.k-settings.m or len({p.smiles for p in initial})!=len(initial):
        raise ValueError("Expected distinct visible neighbors")
    anchor=mean_condition(initial).astype(float)
    optimizer=NelderMead(pca.dimensions,pca.sigma,settings.seed)
    name=f"simplex_pca{pca.dimensions}_s{pca.sigma:g}"
    if settings.proposal_draws is not None:
        name+=f"_draw{settings.proposal_draws}"
    archive=list(initial); all_generated=[]; history=[]
    attempted_slots=total_attempts=total_calls=0
    pending=None
    from tqdm.auto import tqdm
    for block in tqdm(range(1,settings.rounds+1),desc=name,unit="budget block",disable=not verbose):
        start=time.perf_counter()
        new=[]; realization=[]; stats=dict(neural_proposals=0,decoded=0,feasible=0,rejected_duplicates=0)
        mean_before=optimizer.mean.copy()
        centre=molecular_conditions(chart,anchor,mean_before,clip_counts=pca.clip_counts)[0]
        block_coords=[]; block_scores=[]; realized_coords=[]; realized_slots=[]
        for_block=settings.samples
        while for_block:
            if pending is None:
                points=optimizer.ask()
                pending=dict(points=points,offset=0,scores=np.full(len(points),np.inf))
            offset=pending["offset"]
            count=min(for_block,len(pending["points"])-offset)
            coords=pending["points"][offset:offset+count]
            conditions=molecular_conditions(chart,anchor,coords,clip_counts=pca.clip_counts)
            deduper=_SeededDeduplicator(model.domain_adapter.make_deduplicator,archive)
            sampled=model.generate_population_samples(conditions,
                max_attempts_per_condition=settings.attempts_per_sample,
                batch_size=settings.batch_size,proposal_draws=settings.proposal_draws,
                use_feasibility=settings.use_feasibility,deduplicator=deduper,
                seed=(settings.seed+104729*(attempted_slots+1))%(2**31-1))
            valid=[(i,c.graph) for i,c in enumerate(sampled.candidates) if c is not None]
            scores=np.full(count,np.inf)
            if valid:
                descriptors=model.domain_adapter.descriptor([g for _,g in valid])
                actual=np.asarray(oracle(descriptors))
                if actual.shape!=(len(valid),) or not np.isfinite(actual).all():
                    raise ValueError("Oracle must score actual unique graphs")
                seen={p.smiles for p in archive}
                for (i,g),d,score in zip(valid,descriptors,actual):
                    key=canonical_molecular_identity(g)
                    if key in seen:
                        raise RuntimeError("Duplicate simplex sample")
                    seen.add(key)
                    scores[i]=score
                    point=ScoredMolecule(key,d.copy(),float(score),g,block)
                    new.append(point);archive.append(point);all_generated.append(point)
                    realization.append(float(DescriptorOracle(conditions[i],settings.distance)([d])[0]))
                    realized_coords.append(chart.encode(anchor,d,pca.dimensions).tolist())
                    realized_slots.append(len(block_coords)+i)
            block_coords.extend(coords.tolist())
            block_scores.extend(float(s) if np.isfinite(s) else None for s in scores)
            pending["scores"][offset:offset+count]=scores
            pending["offset"]+=count
            if pending["offset"]==len(pending["points"]):
                optimizer.tell(pending["scores"])
                pending=None
            for_block-=count;attempted_slots+=count
            total_attempts+=int(sampled.attempts.sum());total_calls+=len(valid)
            stats["neural_proposals"]+=int(sampled.attempts.sum())
            stats["decoded"]+=sampled.decoded
            stats["feasible"]+=sampled.feasible
            stats["rejected_duplicates"]+=sampled.duplicates
        archive.sort(key=lambda p:p.distance)
        radius=float(np.sqrt(np.mean(np.sum((optimizer.vertices-optimizer.mean)**2,axis=1))))
        a=np.asarray(realized_coords)
        z=np.asarray(block_coords)[realized_slots]
        denom=np.linalg.norm(z,axis=1)*np.linalg.norm(a,axis=1) if len(realized_slots) else np.array([])
        good=denom>1e-12
        alignment=float(np.mean(np.sum(a[good]*z[good],axis=1)/denom[good])) if np.any(good) else None
        stats.update(points=settings.samples,samples_per_point=1,pca_dimensions=pca.dimensions,
            mean_coordinate_alignment=alignment,sigma=radius,sigma_after=radius,
            updated=bool(optimizer.moves),updates=optimizer.moves,
            mean_displacement=float(np.linalg.norm(optimizer.mean)),
            covariance_condition=None,mean_step_distance=None,condition_count=len(block_coords),
            mean_coordinates=mean_before.tolist(),mean_after_coordinates=optimizer.mean.tolist(),
            coordinates=block_coords,slot_scores=block_scores,point_scores=block_scores,
            realized_coordinates=realized_coords,realized_slots=realized_slots,
            simplex_radius=radius,last_move=optimizer.last_move)
        history.append(SearchRound(block,centre,tuple(p.smiles for p in initial),tuple(new),archive[0],
            min(all_generated,key=lambda p:p.distance) if all_generated else None,
            total_attempts,total_calls,time.perf_counter()-start,stats,None,
            float(np.mean(realization)) if realization else None))
    return SearchResult(name,initial,tuple(history))
