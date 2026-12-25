"""Chemically validated, persistent molecular neighborhoods."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from rdkit import Chem

from .adapter import molecule
from .features import BONDS,ELEMENTS,typed_graph,MAX_VALENCE
from nodefield.reconstruction.neighborhood import exhaustive_edge_moves,node_edit_states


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


class MolecularNeighborhood:
    """Stateful, no-replacement neighborhood; sanitize only once per valid edit.

    The node and edge mutation rules depend only on the parent graph and
    configured supported categories, never on the unknown target.
    """
    def __init__(self,graph,settings,rng):
        self.atoms,self.adjacency=graph_arrays(graph)
        self.settings=settings
        self.edge_stream=iter(exhaustive_edge_moves(self.adjacency,rng,labels=tuple(BONDS),
                                                   variable_edges=settings.variable_edges))
        self.node_stream=(iter(node_edit_states(self.atoms,self.adjacency,range(len(ELEMENTS)),rng,
            min_nodes=settings.min_nodes,max_nodes=settings.max_nodes,edge_labels=tuple(BONDS)))
            if settings.variable_nodes else iter(()))
        self.attempts=0
        self.exhausted=False
        self._done=[False,False]

    def next_state(self):
        if self.exhausted:return None
        # Fractional round-robin across edge and node edit streams.
        node_turn=int((self.attempts+1)*self.settings.node_move_fraction)>int(self.attempts*self.settings.node_move_fraction)
        order=(1,0) if node_turn else (0,1)
        for family in order:
            if self._done[family]:continue
            value=next(self.edge_stream if family==0 else self.node_stream,None)
            if value is None:
                self._done[family]=True
                continue
            self.attempts+=1
            return (self.atoms,value._apply_known(self.adjacency)) if family==0 else value
        self.exhausted=True
        return None

    @staticmethod
    def validated(state):
        atoms,a=state
        # The move generators only construct simple symmetric matrices.
        # RDKit sanitization and molecule() check actual chemistry/connectivity.
        if np.any(a.sum(1)>MAX_VALENCE[atoms]):return None
        mol=molecule(atoms,a)
        if mol is None:return None
        return Chem.MolToSmiles(mol,isomericSmiles=False),typed_graph(atoms,a)
