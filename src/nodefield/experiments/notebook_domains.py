"""Only data adapters and independent reporting for the shared notebooks."""
from __future__ import annotations

import numpy as np

from nodefield.domains.molecular.features import typed_graph
from nodefield.domains.molecular.study import _cases
from nodefield.domains.molecular.adapter import molecule_from_graph
from nodefield.domains.artificial.grammar import ArtificialCondition, ArtificialGrammar
from nodefield.domains.artificial.study import _examples


def molecular_graph(case):
    return typed_graph(case.atoms, case.adjacency)


def artificial_condition(graph):
    q = graph.graph["training_condition"]
    return np.asarray(q[:graph.graph.get("condition_width", len(q))], dtype=np.float32)


def molecular_measurements(study, q, candidate):
    """Chemical identity is evaluated only after generation."""
    from rdkit import Chem
    if candidate is None:
        return dict(valid=False, relative_l2=None, cosine=None, smiles=None)
    graph = candidate.graph
    actual = study.descriptor([graph])[0]
    mol = molecule_from_graph(graph)
    scale = max(np.linalg.norm(q), 1e-12)
    return dict(valid=mol is not None,
                relative_l2=float(np.linalg.norm(actual-q)/scale),
                cosine=float(actual@q/max(scale*np.linalg.norm(actual), 1e-12)),
                smiles=None if mol is None else Chem.MolToSmiles(mol,isomericSmiles=False))


def artificial_measurements(study, q, candidate):
    """Independent grammar evaluation, never a repair or training objective."""
    error = ArtificialGrammar(ArtificialCondition.from_vector(q)).error(
        None if candidate is None else candidate.graph)
    return dict(exact=error.valid, structural_error=error.total, error_vector=list(error.vector))


def molecular_training_source(provenance):
    return _cases(provenance["path"], provenance["train_count"], False, provenance["seed"],
        provenance["min_size"], provenance["max_size"],
        validation_fraction=provenance.get("validation_fraction",0.))


def artificial_training_source(provenance):
    classes = [ArtificialCondition.from_vector(q) for q in provenance["train_classes"]]
    count = provenance["train_count"]
    return _examples(classes, (count+len(classes)-1)//len(classes), provenance["seed"],
                     provenance.get("condition_width",4), limit=count)


def repair_nsppk_condition(q, min_nodes, max_nodes):
    """Optional domain-supplied repair for the count coordinates of NSPPK."""
    q = np.maximum(np.asarray(q, dtype=np.float32), 0.)
    if len(q) < 2 or not np.isfinite(q).all():
        return None
    n = int(np.clip(np.rint(q[0]), min_nodes, max_nodes))
    e = int(np.clip(np.rint(q[1]/2), n-1, n*(n-1)//2))
    q[0], q[1] = n, 2*e
    return q


def render_artificial_generation(model, reference, metrics, candidates, seed, *, n_cols):
    from nodefield.experiments.reporting import show_artificial
    return show_artificial(metrics, limit=len(candidates), n_cols=n_cols)


def render_molecular_generation(model, reference, metrics, candidates, seed, *, n_cols):
    """Measure chemistry and learned support independently of generation."""
    from nodefield.domains.molecular.study import reference_metrics
    from nodefield.experiments.reporting import show_conditioned_molecules, show_molecular
    if reference is None:
        return show_molecular(metrics, limit=len(candidates)) if candidates else None
    reference_metrics(reference, metrics, seed)
    print(f"Reference: {reference.smiles}")
    # The report is independent of whether the filter was selected.
    estimator = model.ensure_feasibility()
    graphs = [molecular_graph(reference), *(c.graph for c in candidates)]
    counts = estimator.number_of_violations(graphs)
    metrics["reference_violations"] = int(counts[0])
    for row, count in zip(metrics["rows"], counts[1:], strict=True):
        row["violations"] = int(count)
    metrics["rows"].sort(key=lambda row: row["relative_l2"] if row["relative_l2"] is not None else float("inf"))
    print(f'RDKit-valid reconstructions (report only): {sum(r["valid"] for r in metrics["rows"])}/{len(candidates)} returned')
    return show_conditioned_molecules(metrics, n_cols=n_cols)
