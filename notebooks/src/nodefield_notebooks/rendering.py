"""Notebook-only rendering and summaries."""
from nodefield.domains.molecular.study import molecular_graph

def render_artificial_generation(model, reference, metrics, candidates, seed, *, n_cols):
    from nodefield_notebooks.reporting import show_artificial
    return show_artificial(metrics, limit=len(candidates), n_cols=n_cols)

def render_molecular_generation(model, reference, metrics, candidates, seed, *, n_cols):
    """Measure chemistry and learned support independently of generation."""
    from nodefield_notebooks.molecular_data import reference_metrics
    from nodefield_notebooks.reporting import show_conditioned_molecules, show_molecular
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
