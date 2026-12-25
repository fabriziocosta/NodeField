"""Render the shared public-pipeline regression and actual checkpoint samples."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
from rdkit.Chem import Draw
from nodefield.domains.molecular.adapter import molecule_from_graph
import numpy as np


def render_examples(result):
    a = result["artificial"]
    fig, axes = plt.subplots(1, len(a), figsize=(3 * len(a), 3))
    for k, (ax, c) in enumerate(zip(np.atleast_1d(axes), a)):
        if c is None:
            ax.set_title("No valid candidate")
            ax.axis("off")
            continue
        g = c.graph
        colors = [int(g.nodes[i]["label"]) for i in g]
        nx.draw_networkx(
            g,
            pos=nx.kamada_kawai_layout(g),
            ax=ax,
            node_color=colors,
            cmap="tab10",
            vmin=0,
            vmax=9,
            node_size=130,
            with_labels=False,
            width=1.5,
        )
        text = f"{len(g)} nodes, {g.number_of_edges()} edges"
        if "artificial_scores" in result:
            text += f"\nExact class: {result['artificial_scores'][k]['exact_class']}"
        ax.set_title(text)
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    molecules = []
    legends = []
    for c in result["molecular"]:
        if c is None:
            continue
        g = c.graph
        mol = molecule_from_graph(g)
        if mol is None:
            continue
        molecules.append(mol)
        legends.append(f"{len(g)} atoms, {g.number_of_edges()} bonds")
    return Draw.MolsToGridImage(molecules, molsPerRow=4, subImgSize=(240, 200), legends=legends)
