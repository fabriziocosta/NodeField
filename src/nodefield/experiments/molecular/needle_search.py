"""Held-out, oracle-guided inverse design with a deliberately removed neighborhood.

The target descriptor is confined to the simulated oracle and experiment setup.
Generation sees a centroid of observed candidates only, never the hidden query.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Sequence
import time

import numpy as np

from nodefield.domains.molecular.adapter import canonical_molecular_identity
from nodefield.domains.molecular.features import typed_graph
from nodefield.domains.molecular.representation import exact_graph_counts


@dataclass(frozen=True)
class SearchSettings:
    k: int = 20
    m: int = 5
    samples: int = 12
    rounds: int = 8
    elite_size: int = 5
    attempts_per_sample: int = 10
    use_feasibility: bool = True
    distance: str = "cosine"
    seed: int = 914
    batch_size: int = 64
    refinement_evals: int = 0
    proposal_draws: int | None = None
    inventory_noise: float = 0.
    refinement_strict: bool = False

    def __post_init__(self):
        if not 0 < self.m < self.k:
            raise ValueError("Require 0 < m < k")
        if min(self.samples, self.rounds, self.elite_size,
               self.attempts_per_sample, self.batch_size) < 1:
            raise ValueError("Search budgets and elite size must be positive")
        if not np.isfinite(self.inventory_noise) or self.inventory_noise<0:
            raise ValueError("Inventory noise must be finite and nonnegative")
        if self.proposal_draws is not None and self.proposal_draws<1:
            raise ValueError("Proposal draws must be positive")
        if self.refinement_evals < 0:
            raise ValueError("Refinement budget must be nonnegative")
        if self.elite_size > self.k - self.m:
            raise ValueError("Elite size cannot exceed the available neighbors")
        if self.distance not in ("cosine", "relative_l2"):
            raise ValueError("Choose cosine or relative_l2 oracle distance")


class DescriptorOracle:
    """A simulated scalar-distance oracle; callers cannot request the target vector."""

    def __init__(self, target, distance="cosine"):
        self._target = np.asarray(target, dtype=np.float64).copy()
        self._norm = float(np.linalg.norm(self._target))
        if self._target.ndim != 1 or not self._norm or not np.isfinite(self._target).all():
            raise ValueError("Expected a finite nonzero target descriptor")
        if distance not in ("cosine", "relative_l2"):
            raise ValueError("Unknown oracle distance")
        self.distance = distance

    def __call__(self, descriptors):
        x = np.atleast_2d(np.asarray(descriptors, dtype=np.float64))
        if x.shape[1] != len(self._target) or not np.isfinite(x).all():
            raise ValueError("Oracle descriptors must match the target")
        if self.distance == "relative_l2":
            return np.linalg.norm(x-self._target, axis=1)/self._norm
        norms = np.linalg.norm(x, axis=1)
        if np.any(norms == 0):
            raise ValueError("Cosine distance requires nonzero descriptors")
        return np.clip(1 - np.einsum("ij,j->i",x,self._target)/(norms*self._norm), 0., 2.)


@dataclass(frozen=True)
class ScoredMolecule:
    smiles: str
    descriptor: np.ndarray
    distance: float
    graph: object
    round: int = 0


@dataclass(frozen=True)
class NeedleProblem:
    target_smiles: str
    removed: tuple[ScoredMolecule, ...]
    available: tuple[ScoredMolecule, ...]
    oracle: DescriptorOracle
    pool_count: int
    target_index: int


def prepare_needle(study, pool, settings: SearchSettings, *, target_index=None, descriptors=None):
    """Pick a held-out needle; hide its closest m distinct non-self neighbors.

    The pool must contain only eligible held-out molecules. The oracle ranks
    this pool once to construct the benchmark; those costs are not counted as
    adaptive search queries. Removed molecules and their scores are held back.
    """
    # Cases from heldout_molecules already carry canonical non-isomeric SMILES.
    # Deduplicate the input anyway, preserving its original order.
    all_cases = list(pool)
    seen = set()
    original = []
    for i, case in enumerate(all_cases):
        if case.smiles not in seen:
            seen.add(case.smiles)
            original.append(i)
    cases = [all_cases[i] for i in original]
    if len(cases) < settings.k + 1:
        raise ValueError(f"Need at least {settings.k+1} distinct held-out molecules")
    if descriptors is None:
        q = study.conditions(cases)
    else:
        descriptors = np.asarray(descriptors)
        if descriptors.ndim != 2 or len(descriptors) != len(all_cases):
            raise ValueError("Precomputed descriptors must align with the held-out pool")
        q = descriptors[original]
    if target_index is None:
        target_index = int(np.random.default_rng(settings.seed).integers(len(cases)))
    if not 0 <= target_index < len(cases):
        raise ValueError("Target index outside distinct held-out pool")
    oracle = DescriptorOracle(q[target_index], settings.distance)
    d = oracle(q)
    order = sorted((i for i in range(len(cases)) if i != target_index), key=lambda i: (d[i], i))
    neighbors = tuple(ScoredMolecule(cases[i].smiles, q[i].copy(), float(d[i]),
                    typed_graph(cases[i].atoms, cases[i].adjacency)) for i in order[:settings.k])
    return NeedleProblem(cases[target_index].smiles, neighbors[:settings.m],
                         neighbors[settings.m:], oracle, len(cases), int(target_index))


def mean_condition(points: Sequence[ScoredMolecule], weights=None) -> np.ndarray:
    """Average raw NSPPK (optionally weighted); round only exact count coordinates.

    A mixed-size centroid can have fractional node/edge counts. Round N and E
    from the centroid itself and enforce connected simple-graph bounds. This
    is not a projection to an actual molecular descriptor; all other entries
    retain their corresponding means and the decoder must still realize a graph.
    """
    if not points:
        raise ValueError("Cannot form a centroid of an empty population")
    x = np.stack([p.descriptor for p in points]).astype(np.float64)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if (weights.shape != (len(points),) or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.any(weights)):
            raise ValueError("Invalid nonnegative centroid weights")
    q = np.average(x, axis=0, weights=weights)
    n = max(1, int(np.rint(q[0])))
    e = int(np.clip(np.rint(q[1]/2), n-1, n*(n-1)//2))
    q[0], q[1] = n, 2*e
    q = q.astype(np.float32)
    exact_graph_counts(q)
    return q


def cosine_centroid_weights(points: Sequence[ScoredMolecule]) -> np.ndarray:
    """Find a nonnegative descriptor mixture using only observed cosine scores.

    For normalized observed rows U and unknown unit target t, the oracle
    supplies s = U @ t = 1 - distance. The closest vector in the positive
    cone spanned by U minimizes a.T @ (U @ U.T) @ a - 2*s.T @ a subject
    to a >= 0. The omitted constant ||t||² has no effect. Convert the cone
    coefficients into convex weights of the *raw* descriptors. This minimizes
    a continuous proxy, not guaranteed distance after graph decoding.
    """
    from scipy.optimize import minimize

    x = np.stack([p.descriptor for p in points]).astype(np.float64)
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 0):
        raise ValueError("Cosine centroid requires nonzero descriptors")
    u = x / norms[:, None]
    gram = u @ u.T
    s = np.array([1-p.distance for p in points])
    def objective(a):
        ga = gram @ a
        return .5*float(a @ ga)-float(s @ a), ga-s
    initial = np.zeros(len(points))
    initial[np.argmax(s)] = max(0.,float(s.max()))
    fit = minimize(objective,initial,jac=True,bounds=[(0.,None)]*len(points),
                   method="L-BFGS-B",options={"ftol":1e-12,"gtol":1e-9,"maxiter":300})
    weights = np.maximum(fit.x,0.)/norms
    return weights / weights.sum() if np.any(weights) else np.full(len(points),1/len(points))


def cosine_centroid_proxy(points: Sequence[ScoredMolecule], weights=None) -> float:
    """Exact cosine distance of the *unrounded* descriptor mean from scalar scores.

    No oracle call on an unrealizable descriptor is made. For oracle cosine
    distances d_i, <x_i,t/||t||> = ||x_i||(1-d_i). Dot products are linear.
    Count rounding and subsequent graph synthesis can change this distance.
    """
    x=np.stack([p.descriptor for p in points]).astype(np.float64)
    w=np.ones(len(points))/len(points) if weights is None else np.asarray(weights,dtype=float)
    w=w/w.sum()
    mean=np.einsum("i,ij->j",w,x)
    dot=float(w @ (np.linalg.norm(x,axis=1)*np.array([1-p.distance for p in points])))
    return float(np.clip(1-dot/np.linalg.norm(mean),0.,2.))


class _SeededDeduplicator:
    """Adapt NodeField's request-local deduplication for a global scored archive."""

    def __init__(self, factory, prior):
        self.index = factory()
        self.prior_graphs = [p.graph for p in prior]
        self.index.fit(self.prior_graphs)

    def fit(self, graphs):
        # Use the public deduplicator contract instead of assuming its index
        # is a set of chemical identities. Exact typed isomorphism uses a
        # different index representation and must allocate unique keys.
        self.index.fit([*self.prior_graphs, *graphs])
        return self

    def filter(self, graphs):
        return self.index.filter(graphs)


@dataclass(frozen=True)
class SearchRound:
    round: int
    condition: np.ndarray
    parents: tuple[str, ...]
    generated: tuple[ScoredMolecule, ...]
    best: ScoredMolecule
    best_generated: ScoredMolecule | None
    proposals: int
    oracle_calls: int
    seconds: float
    sampling: dict
    centroid_proxy_distance: float | None = None
    mean_realization_distance: float | None = None


@dataclass(frozen=True)
class SearchResult:
    strategy: str
    initial: tuple[ScoredMolecule, ...]
    rounds: tuple[SearchRound, ...]

    @property
    def best_generated(self):
        return self.rounds[-1].best_generated if self.rounds else None


def _refine_samples(model, q, candidates, archive, settings):
    """Improve centroid realization before any hidden-target oracle query."""
    from nodefield.domains.molecular.adapter import molecule_from_graph
    from nodefield.domains.molecular.features import BONDS
    from nodefield.reconstruction.pipeline_feedback import DescriptorRefiner

    if not settings.refinement_evals or not candidates:
        return candidates,0,0
    feasibility=model.ensure_feasibility() if settings.use_feasibility else None
    def valid(graph):
        # Always enforce chemistry. Optionally require learned support at
        # every edit; the default validates the final edited proposal only.
        return molecule_from_graph(graph) is not None and (
            not settings.refinement_strict or feasibility is None
            or bool(feasibility.predict([graph])[0]))
    refiner=DescriptorRefiner(model.domain_adapter.descriptor,valid,
        tuple({"label":label} for label in BONDS.values()),settings.distance,
        settings.refinement_evals,settings.seed)
    occupied={p.smiles for p in archive}
    # Reserve every original candidate's key: refinement cannot steal another
    # candidate's identity or reduce the number of unique oracle queries.
    reserved={canonical_molecular_identity(c.graph) for c in candidates}
    refined=[refiner(q,c) for c in candidates]
    accepted=(np.ones(len(refined),dtype=bool) if feasibility is None or settings.refinement_strict
              else np.asarray(feasibility.predict([c.graph for c in refined]),dtype=bool))
    if accepted.shape != (len(refined),):
        raise ValueError("Feasibility estimator must return one decision per refined graph")
    results=[]
    evaluations=changed=0
    for c, edited, feasible in zip(candidates,refined,accepted):
        original=canonical_molecular_identity(c.graph)
        evaluations+=edited.diagnostics["descriptor_refinement_evaluations"]
        identity=canonical_molecular_identity(edited.graph)
        if feasible and identity!=original and identity not in (occupied|reserved):
            c=edited
            changed+=1
            occupied.add(identity)
        else:
            occupied.add(original)
        results.append(c)
    return results,evaluations,changed


def sample_local_neighbors(parents, occupied, *, n_samples, max_attempts,
                           seed, feasibility=None):
    """Generic typed-edge edits around actual elite graphs; no oracle calls.

    Interleave move streams from the closest few observed molecules. The
    domain chemistry/feasibility checks are the same as for generated graphs.
    All raw attempted edits, including rejected and duplicate ones, are counted.
    """
    from collections import deque
    from nodefield.domains.molecular.adapter import molecule_from_graph
    from nodefield.domains.molecular.features import BONDS
    from nodefield.reconstruction.graph_reencoding import GraphMatrixCodec
    from nodefield.reconstruction.reencoding import GraphConstraints, MoveContext, RewireMoves

    if n_samples<1 or max_attempts<1:
        return [],0
    rng=np.random.default_rng(seed)
    streams=deque()
    labels=tuple({"label":label} for label in BONDS.values())
    for parent in parents:
        codec=GraphMatrixCodec(parent.graph,extra_edge_attributes=labels)
        a=codec.adjacency
        constraints=GraphConstraints(a,preserve_edge_labels=False)
        moves=RewireMoves(targeting=False,relabel_values=tuple(range(1,len(codec.edge_attributes)+1)))
        stream=iter(moves(a,MoveContext(np.zeros(len(a)),rng,max_attempts)))
        streams.append((codec,a,constraints,stream))
    seen=set(occupied)
    accepted=[]
    attempts=0
    # Score valid unique proposals in small batches. Only accepted graphs go
    # to the external oracle; learned support remains an independent gate.
    pending=[]
    def flush():
        if pending:
            mask=np.ones(len(pending),dtype=bool) if feasibility is None else np.asarray(feasibility.predict(pending))
            if mask.shape!=(len(pending),) or mask.dtype!=np.bool_:
                raise ValueError("Feasibility must provide one Boolean per local graph")
            accepted.extend(g for g,keep in zip(pending,mask) if keep)
            pending.clear()
    while streams and attempts<max_attempts and len(accepted)<n_samples:
        codec,a,constraints,stream=streams.popleft()
        move=next(stream,None)
        if move is None:
            continue
        streams.append((codec,a,constraints,stream))
        attempts+=1
        proposal=move.apply(a)
        if constraints.rejection_reason(proposal) is not None:
            continue
        g=codec.decode(proposal)
        if molecule_from_graph(g) is None:
            continue
        identity=canonical_molecular_identity(g)
        if identity in seen:
            continue
        seen.add(identity)
        pending.append(g)
        if len(pending)>=max(1,min(8,n_samples-len(accepted))):
            flush()
    flush()
    return accepted[:n_samples],attempts


def search_needle(model, available, oracle: Callable, settings: SearchSettings, *,
                  strategy="adaptive", verbose=1) -> SearchResult:
    """Generate from a centroid; measure actual outputs via scalar oracle only.

    For adaptive search, retain the closest elite_size distinct candidates
    (including previous rounds) and average them for the next round. Fixed
    search repeatedly samples the original centroid with matching round caps.
    Cosine-weighted search uses the same elites but optimizes their mixture
    using already observed oracle scores; cosine-archive uses all observed
    molecules rather than only the elite. Best-anchor search resumes from
    only the best observed molecule after the first round. Anchor-mix stays
    mostly at that observed descriptor while mixing in 25% of the elite mean.
    Restart-mix alternates that exploitation with the initial full centroid.
    Hybrid spends half the later oracle budget on generic typed-edge edits of
    elite graphs, and half on the generator. Local-only is a mutation baseline
    with no neural generation. Hybrid-stall generates the initial mean, then
    exploits local moves until a round makes no progress, restarting broad
    neural sampling only on stagnation. Local-first uses that same restart
    policy but starts with an actual local edit round. All begin from exactly the same visible neighbors, with the same seed
    schedule and proposal ceilings. No target/removed molecules or benchmark
    score enter this function; no training or oracle-gradient access occurs.
    """
    if strategy not in ("adaptive", "fixed", "cosine_weighted", "cosine_archive", "best_anchor", "anchor_mix", "restart_mix", "hybrid", "hybrid_stall", "local_first", "local_only"):
        raise ValueError("Choose adaptive, fixed, cosine_weighted, cosine_archive, best_anchor, anchor_mix, restart_mix, hybrid, hybrid_stall, local_first or local_only")
    if strategy in ("cosine_weighted", "cosine_archive") and settings.distance != "cosine":
        raise ValueError("Cosine weighting requires the cosine-distance oracle")
    initial = tuple(sorted(available, key=lambda p:p.distance))
    if len(initial) != settings.k-settings.m:
        raise ValueError("Visible population must contain exactly k-m molecules")
    if len({p.smiles for p in initial}) != len(initial):
        raise ValueError("Visible population must be distinct")
    archive = list(initial)
    generated = []
    parents = initial
    history = []
    total_attempts = total_calls = 0
    from tqdm.auto import tqdm
    for round_index in tqdm(range(1,settings.rounds+1), desc=f"{strategy} search",
                            unit="round", disable=not verbose):
        weights = None
        if round_index > 1:
            if strategy in ("cosine_weighted", "cosine_archive"):
                weights = cosine_centroid_weights(parents)
            elif strategy == "anchor_mix" or (strategy == "restart_mix" and round_index % 2 == 0):
                # Stay close to an actually observed molecule, while keeping
                # a small convex step toward the other promising candidates.
                weights = np.full(len(parents), .25/len(parents))
                weights[0] += .75
        q = mean_condition(parents, weights)
        proxy = cosine_centroid_proxy(parents, weights) if settings.distance == "cosine" else None
        start = time.perf_counter()
        local_count = (settings.samples if strategy in ("local_only","local_first") else
                       settings.samples//2 if strategy == "hybrid" and round_index>1 else 0)
        if strategy in ("hybrid_stall","local_first") and round_index>1:
            # Start by exploiting the best actual observed graphs. A local
            # round without improvement triggers a broad neural restart.
            previous=history[-1]
            earlier_best=history[-2].best.distance if len(history)>1 else initial[0].distance
            stalled=previous.sampling.get("local_proposals",0)>0 and previous.best.distance>=earlier_best-1e-9
            local_count=0 if stalled else settings.samples
            if stalled:
                parents=initial
                q=mean_condition(parents)
                proxy=cosine_centroid_proxy(parents) if settings.distance=="cosine" else None
        neural_count = settings.samples-local_count
        round_seed=(settings.seed+round_index*104729)%(2**31-1)
        graphs=[]
        neural_attempts=refinement_evaluations=refinement_changed=0
        sampling={}
        if neural_count:
            deduper = _SeededDeduplicator(model.domain_adapter.make_deduplicator, archive)
            if settings.inventory_noise:
                from functools import partial
                original_planner=model.planner
                model.planner=partial(model.domain_adapter.plan,
                    inventory_noise=settings.inventory_noise,
                    rng=np.random.default_rng((round_seed+2)%(2**31-1)))
            try:
                result = model.generate_samples(q, n_samples=neural_count,
                    max_attempts=neural_count*settings.attempts_per_sample,
                    batch_size=settings.batch_size, use_feasibility=settings.use_feasibility,
                    proposal_draws=settings.proposal_draws, deduplicator=deduper, seed=round_seed, verbose=0)
            finally:
                if settings.inventory_noise:
                    model.planner=original_planner
            candidates, refinement_evaluations, refinement_changed = _refine_samples(
                model,q,result.candidates,archive,settings)
            graphs=[c.graph for c in candidates]
            sampling=result.statistics
            neural_attempts=result.attempts
        local_attempts=0
        local_graphs=[]
        if local_count:
            feasibility=model.ensure_feasibility() if settings.use_feasibility else None
            occupied={p.smiles for p in archive}|{canonical_molecular_identity(g) for g in graphs}
            local_graphs,local_attempts=sample_local_neighbors(
                archive[:min(settings.elite_size,3)],occupied,n_samples=local_count,
                max_attempts=local_count*settings.attempts_per_sample,
                seed=(round_seed+1)%(2**31-1),feasibility=feasibility)
            graphs.extend(local_graphs)
        new = []
        realization = None
        if graphs:
            descriptors = model.domain_adapter.descriptor(graphs)
            distances = np.asarray(oracle(descriptors))
            realization = float(DescriptorOracle(q, settings.distance)(descriptors).mean())
            if distances.shape != (len(graphs),) or not np.isfinite(distances).all():
                raise ValueError("Oracle must return one finite scalar per graph")
            new = [ScoredMolecule(canonical_molecular_identity(g), d.copy(), float(score), g,
                                  round_index) for g,d,score in zip(graphs, descriptors, distances)]
            # Defensive assertion: there is no duplicate oracle spending or
            # retention, but hidden removed molecules remain eligible discoveries.
            seen = {p.smiles for p in archive}
            if len({p.smiles for p in new}) != len(new) or any(p.smiles in seen for p in new):
                raise RuntimeError("Unexpected duplicate from seeded molecular deduplicator")
        archive.extend(new)
        generated.extend(new)
        archive.sort(key=lambda p:p.distance)
        best_generated = min(generated,key=lambda p:p.distance) if generated else None
        total_attempts += neural_attempts+local_attempts
        total_calls += len(new)
        history.append(SearchRound(round_index, q, tuple(p.smiles for p in parents),
                       tuple(new), archive[0], best_generated, total_attempts, total_calls,
                       time.perf_counter()-start,
                       dict(sampling, neural_proposals=neural_attempts, local_proposals=local_attempts,
                            local_returned=len(local_graphs), refinement_evaluations=refinement_evaluations,
                            refinement_changed=refinement_changed), proxy, realization))
        if strategy != "fixed":
            keep = (1 if strategy == "best_anchor" else len(archive)
                    if strategy == "cosine_archive" else settings.elite_size)
            # Periodically restart from the original population rather than
            # collapsing permanently to a local basin. The archive is retained.
            parents = initial if strategy == "restart_mix" and round_index % 2 == 0 else tuple(archive[:keep])
    return SearchResult(strategy,initial,tuple(history))


def summarize_search(problem: NeedleProblem, result: SearchResult) -> dict:
    """Reveal the withheld benchmark only after the search is recorded."""
    closest_removed = problem.removed[0].distance
    closest_available = min(p.distance for p in problem.available)
    best = result.best_generated
    distance = best.distance if best is not None else None
    beats_removed = distance is not None and distance < closest_removed - 1e-9
    ties_removed = distance is not None and abs(distance-closest_removed) <= 1e-9
    beats_available = distance is not None and distance < closest_available - 1e-9
    first = next((r.round for r in result.rounds if r.best_generated is not None and
                  r.best_generated.distance < closest_removed-1e-9),None)
    final = result.rounds[-1]
    return dict(strategy=result.strategy, pool_count=problem.pool_count,
                target_index=problem.target_index, target_smiles=problem.target_smiles,
                closest_removed=closest_removed, closest_available=closest_available,
                best_generated=distance, beats_removed=bool(beats_removed),
                ties_removed=bool(ties_removed), beats_available=bool(beats_available), crossing_round=first,
                exact_recovery=any(p.smiles==problem.target_smiles for r in result.rounds for p in r.generated),
                best_smiles=best.smiles if best is not None else None,
                oracle_calls=final.oracle_calls, proposals=final.proposals,
                refinement_evaluations=sum(r.sampling.get("refinement_evaluations",0) for r in result.rounds),
                refinement_changed=sum(r.sampling.get("refinement_changed",0) for r in result.rounds),
                local_proposals=sum(r.sampling.get("local_proposals",0) for r in result.rounds),
                local_returned=sum(r.sampling.get("local_returned",0) for r in result.rounds),
                seconds=sum(r.seconds for r in result.rounds))


def round_table(result: SearchResult):
    import pandas as pd
    return pd.DataFrame([dict(round=r.round, generated=len(r.generated),
        oracle_calls=r.oracle_calls, proposals=r.proposals,
        best_distance=r.best.distance,
        best_generated=r.best_generated.distance if r.best_generated is not None else np.nan,
        centroid_nodes=int(r.condition[0]), centroid_edges=int(r.condition[1]/2),
        centroid_proxy=r.centroid_proxy_distance,
        mean_realization_distance=r.mean_realization_distance,
        refinement_evaluations=r.sampling.get("refinement_evaluations",0),
        refinement_changed=r.sampling.get("refinement_changed",0),
        local_proposals=r.sampling.get("local_proposals",0),
        local_returned=r.sampling.get("local_returned",0),
        seconds=r.seconds) for r in result.rounds])


def plot_search(problem, results):
    """Cumulative best distance against both visible and hidden benchmarks."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2, figsize=(11,4), layout="constrained")
    for ax, x_attr, label in zip(axes,("oracle_calls","proposals"),("Unique oracle calls","Raw proposal attempts")):
        for result in results:
            start = min(p.distance for p in result.initial)
            ax.step([0,*[getattr(r,x_attr) for r in result.rounds]],
                [start,*[r.best.distance for r in result.rounds]], where="post",
                marker="o", label=result.strategy)
        ax.axhline(problem.available[0].distance,ls=":",color="gray",label="Nearest available")
        ax.axhline(problem.removed[0].distance,ls="--",color="tab:red",label="Nearest removed (goal)")
        ax.set(xlabel=label,ylabel=f"Oracle {problem.oracle.distance} distance")
        ax.grid(alpha=.2)
    if len(results)>5:
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=8)
    else:
        axes[0].legend()
    return fig


def _figure_image(fig):
    """Explicit PNG display also works when notebooks execute headlessly."""
    from io import BytesIO
    from IPython.display import Image
    import matplotlib.pyplot as plt
    buffer=BytesIO()
    fig.savefig(buffer,format="png",dpi=130,bbox_inches="tight")
    plt.close(fig)
    return Image(data=buffer.getvalue())


def show_search_plot(problem, results):
    return _figure_image(plot_search(problem, results))


def show_search_molecules(problem, results):
    from rdkit import Chem
    from rdkit.Chem import Draw
    mols = [Chem.MolFromSmiles(problem.target_smiles)]
    labels = ["Hidden needle"]
    for label, point in (("Closest removed",problem.removed[0]),("Closest available",problem.available[0])):
        mols.append(Chem.MolFromSmiles(point.smiles))
        labels.append(f"{label}: {point.distance:.4f}")
    for r in results:
        if (p:=r.best_generated) is not None:
            mols.append(Chem.MolFromSmiles(p.smiles))
            labels.append(f"{r.strategy}: {p.distance:.4f}")
    return Draw.MolsToGridImage(mols, legends=labels, molsPerRow=min(5,len(mols)),subImgSize=(245,210))


def benchmark_needles(model, pool, settings: SearchSettings, *, num_needles=1,
                      target_indices=None, fixed_baseline=True, extra_strategies=(), verbose=1):
    """Run a reproducible panel of random distinct needles, without cherry picking."""
    from dataclasses import replace
    from tqdm.auto import tqdm
    count = len({c.smiles for c in pool})
    if target_indices is None:
        if not 1 <= num_needles <= count:
            raise ValueError("Invalid number of distinct needle trials")
        indices = np.random.default_rng(settings.seed).choice(count,size=num_needles,replace=False)
    else:
        indices = list(target_indices)
        if not indices or len(set(indices))!=len(indices) or any(
                not isinstance(i,(int,np.integer)) or not 0<=i<count for i in indices):
            raise ValueError("Explicit target indices must be distinct and in the held-out pool")
    q = model.domain_adapter.conditions(pool)
    trials = []
    for trial, index in enumerate(tqdm(indices,desc="Held-out needles",unit="needle",disable=not verbose)):
        trial_settings=replace(settings,seed=(settings.seed+trial*100003)%(2**31-1))
        problem=prepare_needle(model.domain_adapter,pool,trial_settings,
                               target_index=int(index),descriptors=q)
        results=[search_needle(model,problem.available,problem.oracle,trial_settings,
                               strategy="adaptive",verbose=verbose)]
        if fixed_baseline:
            results.append(search_needle(model,problem.available,problem.oracle,trial_settings,
                                         strategy="fixed",verbose=verbose))
        for strategy in extra_strategies:
            results.append(search_needle(model,problem.available,problem.oracle,trial_settings,
                                         strategy=strategy,verbose=verbose))
        trials.append((problem,tuple(results)))
        if verbose:
            for result in results:
                summary = summarize_search(problem,result)
                tqdm.write(f"Needle {trial+1} {result.strategy}: best={summary['best_generated']} "
                           f"hidden NN={summary['closest_removed']:.5f}, "
                           f"success={summary['beats_removed']}, calls={summary['oracle_calls']}")
    return trials


def benchmark_table(trials):
    import pandas as pd
    return pd.DataFrame([dict(trial=i+1,**summarize_search(problem,result))
                         for i,(problem,results) in enumerate(trials) for result in results])


def matched_oracle_budget_table(trials):
    """Compare strategies at the smallest actual number of unique queries per trial."""
    import pandas as pd
    rows=[]
    for i,(problem,results) in enumerate(trials):
        budget=min(r.rounds[-1].oracle_calls for r in results)
        for r in results:
            points=[p for row in r.rounds for p in row.generated][:budget]
            best=min((p.distance for p in points),default=None)
            rows.append(dict(trial=i+1,strategy=r.strategy,oracle_budget=budget,
                best_generated=best,closest_removed=problem.removed[0].distance,
                beats_removed=best is not None and best < problem.removed[0].distance-1e-9))
    return pd.DataFrame(rows)


def centroid_diagnostics(study, pool, settings: SearchSettings, *, target_indices=None):
    """Separate continuous-descriptor potential from actual graph realizability.

    This report is computed *outside* search. Compare unrounded arithmetic
    and oracle-weighted means with the closest removed real molecule. The
    virtual means are not molecules and cannot count as a successful result.
    """
    import pandas as pd
    if settings.distance != "cosine":
        raise ValueError("Centroid proxy diagnostic is defined for cosine distance")
    by_id={}
    for case in pool:
        by_id.setdefault(case.smiles,case)
    cases=list(by_id.values())
    q=study.conditions(cases)
    if len(cases)<settings.k+1:
        raise ValueError("Insufficient distinct held-out cases")
    if target_indices is None:
        target_indices=range(len(cases))
    rows=[]
    for idx in target_indices:
        oracle=DescriptorOracle(q[idx],settings.distance)
        d=oracle(q)
        ordered=np.argsort(d,kind="stable")
        ordered=ordered[ordered!=idx][:settings.k]
        parents=[ScoredMolecule(cases[i].smiles,q[i],float(d[i]),None)
                 for i in ordered[settings.m:]]
        threshold=float(d[ordered[0]])
        arithmetic=cosine_centroid_proxy(parents)
        weights=cosine_centroid_weights(parents)
        weighted=cosine_centroid_proxy(parents,weights)
        arithmetic_rounded=float(oracle(mean_condition(parents))[0])
        weighted_rounded=float(oracle(mean_condition(parents,weights))[0])
        rows.append(dict(target_index=int(idx),closest_removed=threshold,
            closest_available=float(d[ordered[settings.m]]),
            arithmetic_proxy=arithmetic,weighted_proxy=weighted,
            arithmetic_rounded=arithmetic_rounded,weighted_rounded=weighted_rounded,
            arithmetic_beats_removed=arithmetic<threshold-1e-9,
            weighted_beats_removed=weighted<threshold-1e-9,
            arithmetic_rounded_beats_removed=arithmetic_rounded<threshold-1e-9,
            weighted_rounded_beats_removed=weighted_rounded<threshold-1e-9))
    return pd.DataFrame(rows)


def panel_summary(table):
    """Aggregate without omitting exhausted searches or zero-distance thresholds."""
    frame=table.copy()
    frame["later_crossing"]=frame.crossing_round.fillna(0)>1
    frame["no_generated"]=frame.best_generated.isna()
    frame["ratio"]=frame.best_generated/frame.closest_removed.where(frame.closest_removed>1e-12)
    queries=frame.groupby("strategy",sort=False)
    summary=queries.agg(
        needles=("trial","count"), strict_wins=("beats_removed","sum"),
        beat_available=("beats_available","sum"), wins_after_round1=("later_crossing","sum"),
        exact_recovery=("exact_recovery","sum"), no_generated=("no_generated","sum"),
        median_distance_ratio=("ratio","median"),
        mean_oracle_calls=("oracle_calls","mean"), mean_proposals=("proposals","mean"),
    )
    if "target_inventory_found" in frame:
        summary=summary.join(queries.agg(target_inventory_found=("target_inventory_found","sum"),
                                        mean_new_inventory_fraction=("new_inventory_fraction","mean"),
                                        mean_distinct_inventories=("distinct_generated_inventories","mean")))
    return summary


def show_panel(table):
    """Render strict success frequencies and per-needle distance ratios."""
    import matplotlib.pyplot as plt
    summary=panel_summary(table)
    fig,ax=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    labels=list(summary.index)
    x=np.arange(len(labels))
    wins=summary.strict_wins/summary.needles
    ax[0].bar(x,100*wins,color="tab:blue",alpha=.8)
    for i,(_,row) in enumerate(summary.iterrows()):
        ax[0].text(i,100*wins.iloc[i]+2,f"{int(row.strict_wins)}/{int(row.needles)}",ha="center")
    ax[0].set(xticks=x,xticklabels=labels,ylabel="Beat closest removed (%)",ylim=(0,110))
    for i,label in enumerate(labels):
        rows=table[table.strategy==label]
        ratio=(rows.best_generated/rows.closest_removed.where(rows.closest_removed>1e-12)).dropna().to_numpy()
        jitter=np.linspace(-.13,.13,len(ratio))
        ax[1].scatter(i+jitter,ratio,s=17,alpha=.65)
        if len(ratio):
            ax[1].plot([i-.19,i+.19],[np.median(ratio)]*2,color="black",lw=2)
    ax[1].axhline(1.,color="tab:red",ls="--",label="Nearest removed")
    ax[1].set(xticks=x,xticklabels=labels,ylabel="Best synthesized / nearest removed distance")
    ax[1].legend()
    for a in ax:
        a.tick_params(axis="x",labelrotation=35,labelsize=9)
        a.grid(axis="y",alpha=.15)
    return _figure_image(fig)


def show_recorded_trajectory(table, rounds, trial):
    """Plot a persisted benchmark trial without rerunning the generator."""
    import matplotlib.pyplot as plt
    rows=table[table.trial==trial]
    if rows.empty:
        raise ValueError("Unknown recorded trial")
    start=float(rows.closest_available.iloc[0]); goal=float(rows.closest_removed.iloc[0])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,col,label in zip(axes,("oracle_calls","proposals"),("Unique oracle calls","Raw proposal attempts")):
        for strategy in rows.strategy:
            r=rounds[(rounds.trial==trial)&(rounds.strategy==strategy)].sort_values("round")
            ax.step([0,*r[col]],[start,*r.best_distance],where="post",marker="o",label=strategy)
        ax.axhline(start,ls=":",color="gray",label="Nearest available")
        ax.axhline(goal,ls="--",color="tab:red",label="Nearest removed (goal)")
        ax.set(xlabel=label,ylabel="Oracle cosine distance")
        ax.grid(alpha=.2)
    if len(rows)>5:
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",ncol=3,fontsize=8)
    else:
        axes[0].legend()
    return _figure_image(fig)


def show_recorded_molecules(table, trial):
    """Reveal an archived case without requiring its original trained model."""
    from rdkit import Chem
    from rdkit.Chem import Draw
    rows=table[table.trial==trial]
    if rows.empty:
        raise ValueError("Unknown recorded trial")
    first=rows.iloc[0]
    mols=[Chem.MolFromSmiles(first.target_smiles),
          Chem.MolFromSmiles(first.removed_smiles),
          Chem.MolFromSmiles(first.available_smiles)]
    labels=["Hidden needle",f"Closest removed: {first.closest_removed:.4f}",
            f"Closest available: {first.closest_available:.4f}"]
    for row in rows.itertuples():
        if isinstance(row.best_smiles,str):
            mols.append(Chem.MolFromSmiles(row.best_smiles))
            labels.append(f"{row.strategy}: {row.best_generated:.4f}")
    return Draw.MolsToGridImage(mols,legends=labels,molsPerRow=min(4,len(mols)),subImgSize=(245,210))
