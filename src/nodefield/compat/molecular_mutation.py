"""Chemically validated, persistent molecular neighborhoods."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from rdkit import Chem

from nodefield.domains.molecular.adapter import molecule
from nodefield.domains.molecular.features import BONDS,ELEMENTS,typed_graph,MAX_VALENCE
from nodefield.reconstruction.neighborhood import TypedNeighborhood


def graph_arrays(graph):
    nodes=list(graph);positions={u:i for i,u in enumerate(nodes)}
    atoms=np.asarray([ELEMENTS.index(graph.nodes[u]["label"]) for u in nodes],dtype=int)
    bond_types={v:k for k,v in BONDS.items()}
    a=np.zeros((len(nodes),len(nodes)),dtype=np.int8)
    for u,v,data in graph.edges(data=True):
        i,j=positions[u],positions[v];a[i,j]=a[j,i]=bond_types[data["label"]]
    return atoms,a


@dataclass(frozen=True)
class MolecularMutationSettings:
    variable_edges: bool=False
    variable_nodes: bool=False
    min_nodes: int=10
    max_nodes: int=18
    node_move_fraction: float=.35

    def __post_init__(self):
        if not 1<=self.min_nodes<=self.max_nodes or not 0<=self.node_move_fraction<=1:
            raise ValueError("Invalid molecular mutation bounds or node move fraction")


class MolecularNeighborhood(TypedNeighborhood):
    """Persistent generic typed edits followed by exact chemical validation."""

    def __init__(self,graph,settings,rng):
        atoms,adjacency=graph_arrays(graph)
        super().__init__(atoms,adjacency,settings,rng,
            min_nodes=settings.min_nodes,max_nodes=settings.max_nodes,
            node_labels=range(len(ELEMENTS)),edge_labels=tuple(BONDS))
        self.atoms=self.labels

    @staticmethod
    def validated(state):
        atoms,a=state
        # The move generators only construct simple symmetric matrices.
        # RDKit sanitization and molecule() check actual chemistry/connectivity.
        if np.any(a.sum(1)>MAX_VALENCE[atoms]):return None
        mol=molecule(atoms,a)
        if mol is None:return None
        return Chem.MolToSmiles(mol,isomericSmiles=False),typed_graph(atoms,a)
