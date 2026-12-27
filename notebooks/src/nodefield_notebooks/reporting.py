"""Shared, notebook-friendly views of the canonical experiment records."""
import json
from pathlib import Path
import networkx as nx
import pandas as pd


def latest_run(root, name, *, field_model=None):
    """Prefer the latest registered run, optionally requiring a fitted field variant.

    Older research checkpoints can be selected without rewriting latest.json.
    Never silently use a different field when a variant is requested.
    """
    directory = Path(root) / name
    pointer = directory / "latest.json"
    if field_model is None:
        return directory / json.loads(pointer.read_text())["run"]

    def matches(run):
        if not (run / "model.pkl").is_file() or not (run / "manifest.json").is_file():
            return False
        meta = read_manifest(run)
        variant = meta.get("dataset", {}).get("field_model",
                    meta.get("config", {}).get("field_model", "regression"))
        return variant == field_model

    if pointer.is_file():
        run = directory / json.loads(pointer.read_text())["run"]
        if matches(run):
            return run
    manifests = sorted(directory.glob("*/manifest.json"),
                       key=lambda p: (p.stat().st_mtime_ns, p.parent.name), reverse=True)
    for manifest in manifests:
        if matches(manifest.parent):
            return manifest.parent
    raise FileNotFoundError(
        f"No saved {field_model!r} model for {name!r}. "
        "Run the corresponding training notebook or specify RUN_DIRECTORY."
    )


def read_evaluation(path):
    return json.loads((Path(path) / "evaluation.json").read_text())


def evaluation_table(metrics):
    frame = pd.DataFrame(metrics["rows"])
    return frame.drop(columns=["condition", "nodes", "edges"], errors="ignore")


def training_table(path):
    return pd.DataFrame(json.loads((Path(path) / "training.json").read_text()))


def evaluation_graph(row):
    if not row["decoded"]:
        return None
    graph = nx.Graph()
    graph.add_nodes_from((u, attrs) for u, attrs in row["nodes"])
    graph.add_edges_from((u, v, attrs) for u, v, attrs in row["edges"])
    return graph


def _render_artificial(graphs, titles, *, n_cols=4, show_label=True):
    """Shared rendering for real training graphs and decoded candidates."""
    import matplotlib.pyplot as plt
    from nodefield_notebooks.artificial_graphs import make_artificial_graph_plotter
    from io import BytesIO
    from IPython.display import Image

    if not graphs:
        return None
    plot = make_artificial_graph_plotter(node_alphabet_size=3)
    fig = plot(
        graphs, titles=titles, n_cols=max(1, min(n_cols, len(graphs))),
        layout="kamada_kawai", show_label=show_label,
    )
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return Image(data=stream.getvalue())


def show_artificial(metrics, limit=8, *, n_cols=4, show_label=True):
    """Render decoded graphs with the original cycle/path/star palette."""
    rows = metrics["rows"][:limit]
    graphs = [evaluation_graph(row) for row in rows]
    titles = []
    for row in rows:
        if "observed_condition" in row:
            qualities=row.get("component_quality",[])
            text=" / ".join(f"{x:.2f}" for x in qualities)
            titles.append(f'Grammar error={row["structural_error"]:.3g}\nC/P/B quality: {text}')
        else:
            titles.append(f'{row["condition"]}\nerror={row["structural_error"]}')
    return _render_artificial(graphs, titles, n_cols=n_cols, show_label=show_label)


def show_artificial_training(examples, limit=8, *, n_cols=4, show_label=True,
                             separate_degraded=False):
    """Preview actual training examples, optionally filling two separate groups.

    With separate_degraded, limit applies independently to pristine and
    degraded examples. Shape grades are measured before support fitting,
    so these are intrinsic C/P/B grades, not learned support predictions.
    """
    from itertools import islice
    from nodefield.domains.artificial.grammar import ArtificialCondition

    if separate_degraded:
        pristine, degraded = [], []
        for graph in examples:
            group = pristine if "training_condition" in graph.graph else degraded
            if len(group) < limit:
                group.append(graph)
            if len(pristine) == len(degraded) == limit:
                break
        graphs = pristine + degraded
    else:
        graphs = list(islice(examples, limit))
    titles = []
    for graph in graphs:
        if "training_condition" in graph.graph:
            c = ArtificialCondition.from_vector(graph.graph["training_condition"])
            titles.append(f"{'Pristine | ' if separate_degraded else ''}Cycles: {c.num_cycles} × {c.cycle_length} | Path: {c.path_length}\n"
                          f"Branches: {c.num_rays} × {c.ray_length}")
        else:
            from nodefield.domains.artificial.component_quality import observe_artificial_components
            q=observe_artificial_components(graph).vector()
            titles.append(f"Degraded C/P/B/L/N: {q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}/{q[3]:.1f}/{q[4]:.1f}\n"
                          f"Shape quality: {q[-3]:.2f}/{q[-2]:.2f}/{q[-1]:.2f}")
    return _render_artificial(graphs, titles, n_cols=n_cols, show_label=show_label)


def show_molecular_training(examples, limit=14, *, n_cols=7):
    """Render actual molecular training examples without fitting a model."""
    from itertools import islice
    from rdkit import Chem
    from rdkit.Chem import Draw

    cases = list(islice(examples, limit))
    if not cases:
        return None
    molecules = [Chem.MolFromSmiles(case.smiles) for case in cases]
    legends = [f"{len(case.atoms)} heavy atoms" for case in cases]
    return Draw.MolsToGridImage(molecules, molsPerRow=min(n_cols, len(molecules)),
                                legends=legends, subImgSize=(230, 175))


def _molecule_for_report(row):
    """Draw a raw typed graph even when RDKit reports it as chemically invalid."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    if row.get("smiles"):
        return Chem.MolFromSmiles(row["smiles"])
    if not row.get("nodes") or not row.get("edges"):
        return None
    bond_types = {"single": Chem.BondType.SINGLE, "double": Chem.BondType.DOUBLE,
                  "triple": Chem.BondType.TRIPLE, "aromatic": Chem.BondType.AROMATIC}
    try:
        molecule = Chem.RWMol()
        ids = {u: molecule.AddAtom(Chem.Atom(attrs["label"])) for u, attrs in row["nodes"]}
        for u, v, attrs in row["edges"]:
            molecule.AddBond(ids[u], ids[v], bond_types[attrs["label"]])
        result = molecule.GetMol()
        result.UpdatePropertyCache(strict=False)
        rdDepictor.Compute2DCoords(result)
        return result
    except (RuntimeError, ValueError, KeyError):
        return None


def show_molecular(metrics, limit=12):
    from rdkit.Chem import Draw
    rows = metrics["rows"][:limit]
    mols = [_molecule_for_report(r) for r in rows]
    labels = [
        (f'{r["query"]}: L2={r["relative_l2"]:.3f}' if r.get("relative_l2") is not None else str(r["query"]))
        + ("" if r["valid"] else " | RDKit invalid") for r in rows]
    return Draw.MolsToGridImage(mols, molsPerRow=min(4, len(rows)), legends=labels, subImgSize=(245, 190))


def read_manifest(path):
    return json.loads((Path(path) / "manifest.json").read_text())



def show_conditioned_molecules(metrics, *, n_cols=4):
    """Display the reference and all reconstructed molecules in a configurable grid."""
    if n_cols < 1:
        raise ValueError("n_cols must be positive")
    from rdkit import Chem
    from rdkit.Chem import Draw
    def legend(title, count):
        if count is None:
            return title
        status = "Feasible" if count == 0 else "Infeasible"
        unit = "violation" if count == 1 else "violations"
        return f"{title}\n{status} | {count} {unit}"

    molecules = [Chem.MolFromSmiles(metrics["reference_smiles"])]
    labels = [legend(f'Reference · {metrics["reference_nodes"]} nodes',
                     metrics.get("reference_violations"))]
    for row in metrics["rows"]:
        molecules.append(_molecule_for_report(row))
        distance = f'L2={row["relative_l2"]:.3f}' if row.get("relative_l2") is not None else "No graph"
        validity = "RDKit valid" if row["valid"] else "RDKit invalid"
        labels.append(legend(f"{distance} | {validity}", row.get("violations")))
    return Draw.MolsToGridImage(molecules, molsPerRow=min(n_cols, len(molecules)),
                               legends=labels, subImgSize=(260, 210))


def artificial_inventory_report(model, examples):
    """Evaluate request-plan counts against observed held-out graphs, not grammar."""
    import numpy as np
    graphs = list(examples)
    plan = model.planner(model.domain_adapter.conditions(graphs))
    n = np.asarray([len(g) for g in graphs])
    e = np.asarray([g.number_of_edges() for g in graphs])

    def summary(predicted, observed):
        error = np.abs(np.asarray(predicted) - observed)
        exact = error == 0 if error.ndim == 1 else np.all(error == 0, axis=1)
        return {"mae": float(error.mean()), "exact": float(exact.mean()), "count": len(error)}

    result = {"nodes": summary(plan.node_counts, n), "edges": summary(plan.edge_counts, e)}
    adapter = model.domain_adapter
    if plan.inventory is not None and plan.inventory.shape[1] == adapter.n_labels:
        actual = np.stack([np.bincount([d["label"] for _, d in g.nodes(data=True)],
                                      minlength=adapter.n_labels) for g in graphs])
        result["node_label_counts"] = summary(plan.inventory, actual)
        result["node_label_counts"]["enforced"] = bool(getattr(getattr(model, "decoder", adapter.decoder), "enforce_node_inventory", False))
    if getattr(plan, "edge_inventory", None) is not None:
        actual = np.stack([np.bincount([d["label"] for _, _, d in g.edges(data=True)],
                                      minlength=adapter.n_edge_types) for g in graphs])
        result["edge_label_counts"] = summary(plan.edge_inventory, actual)
        result["edge_label_counts"]["enforced"] = bool(getattr(getattr(model, "decoder", adapter.decoder), "enforce_edge_inventory", False))
    return result


try:
    from abstractgraph_graphicalizer.chem import draw_molecules
except ModuleNotFoundError:  # pragma: no cover - depends on optional chemistry extra
    draw_molecules = None


def show_molecules(graphs, n=12, title=None, legends=None, *, n_graphs_per_line=7, return_figure=False):
    graph_list = list(graphs)[:n]
    if title:
        print(title)
    if not graph_list:
        print("No graphs to display.")
        return None
    if draw_molecules is None:
        raise ModuleNotFoundError(
            "show_molecules requires the optional chemistry extra. "
            "Install the pinned research dependencies from requirements/research.txt."
        )
    figure = draw_molecules(graph_list, titles=legends, n_graphs_per_line=n_graphs_per_line)
    if return_figure:
        return figure
    return None
