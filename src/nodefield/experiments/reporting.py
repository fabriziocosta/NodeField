"""Shared, notebook-friendly views of the canonical experiment records."""
import json
from pathlib import Path
import networkx as nx
import pandas as pd


def latest_run(root, name):
    directory = Path(root) / name
    return directory / json.loads((directory / "latest.json").read_text())["run"]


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


def show_artificial(metrics, limit=8):
    import matplotlib.pyplot as plt
    rows = metrics["rows"][:limit]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.0*len(rows), 3), squeeze=False)
    for row, ax in zip(rows, axes[0]):
        g = evaluation_graph(row)
        ax.set_title(f'{row["condition"]}\nerror={row["structural_error"]}', fontsize=9)
        if g is not None:
            nx.draw(g, pos=nx.spring_layout(g, seed=17), ax=ax, node_size=110,
                    node_color=[d["label"] for _,d in g.nodes(data=True)], cmap="tab10",
                    vmin=0, vmax=9)
        ax.axis("off")
    plt.tight_layout()
    from io import BytesIO
    from IPython.display import Image
    stream = BytesIO()
    fig.savefig(stream, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return Image(data=stream.getvalue())


def show_molecular(metrics, limit=12):
    from rdkit import Chem
    from rdkit.Chem import Draw
    rows = metrics["rows"][:limit]
    mols = [Chem.MolFromSmiles(r["smiles"]) if r.get("smiles") else None for r in rows]
    labels = [f'{r["query"]}: L2={r["relative_l2"]:.3f}' if r["valid"] else "Invalid" for r in rows]
    return Draw.MolsToGridImage(mols, molsPerRow=min(4, len(rows)), legends=labels, subImgSize=(245, 190))


def read_manifest(path):
    return json.loads((Path(path) / "manifest.json").read_text())



def show_conditioned_molecules(metrics):
    """Display the reference and all reconstructed molecules side by side."""
    from rdkit import Chem
    from rdkit.Chem import Draw
    molecules = [Chem.MolFromSmiles(metrics["reference_smiles"])]
    labels = [f'Reference · {metrics["reference_nodes"]} nodes']
    for row in metrics["rows"]:
        molecules.append(Chem.MolFromSmiles(row["smiles"]) if row.get("smiles") else None)
        labels.append(f'Output {row["query"]+1} · L2={row["relative_l2"]:.3f}' if row["valid"] else
                      f'Output {row["query"]+1} · invalid')
    return Draw.MolsToGridImage(molecules, molsPerRow=min(4, len(molecules)),
                               legends=labels, subImgSize=(260, 210))
