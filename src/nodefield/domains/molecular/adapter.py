"""Molecular graph conversion and independent chemical validation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from rdkit import Chem, rdBase
from nodefield.domains.molecular.features import BONDS, ELEMENTS, MAX_VALENCE

BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


@dataclass
class MoleculeCase:
    smiles: str
    atoms: np.ndarray
    adjacency: np.ndarray


def molecule(atoms, a, *, allow_aromatic=True):
    """Interpret a completed graph for data validation and reporting."""
    if a is None or np.any(a.sum(1) > MAX_VALENCE[atoms]):
        return None
    try:
        rw = Chem.RWMol()
        for t in atoms:
            rw.AddAtom(Chem.Atom(ELEMENTS[int(t)]))
        for i, j in zip(*np.where(np.triu(a, 1))):
            rw.AddBond(int(i), int(j), BOND_TYPES[int(a[i, j])])
        mol = rw.GetMol()
        with rdBase.BlockLogs():
            Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        if any(
            x.GetFormalCharge()
            or x.GetNumRadicalElectrons()
            or (x.GetIsAromatic() and not allow_aromatic)
            for x in mol.GetAtoms()
        ):
            return None
        return mol
    except (ValueError, RuntimeError, KeyError):
        return None


def molecule_from_graph(graph):
    """Interpret an atom/bond-labelled graph regardless of node identifiers."""
    nodes = list(graph)
    positions = {node: i for i, node in enumerate(nodes)}
    atoms = np.array([ELEMENTS.index(graph.nodes[node]["label"]) for node in nodes])
    types = {label: order for order, label in BONDS.items()}
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=int)
    for u, v, attributes in graph.edges(data=True):
        i, j = positions[u], positions[v]
        adjacency[i, j] = adjacency[j, i] = types[attributes["label"]]
    return molecule(atoms, adjacency)


def valid_molecular_graph(graph):
    """Independent chemistry check of a completed typed graph."""
    return molecule_from_graph(graph) is not None


def make_generic_molecular_decoder():
    """Shared unrestricted graph decoder; labels are the only domain input."""
    from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder
    return GenericTypedDecoder(
        enforce_node_inventory=True, enforce_edge_inventory=False,
        node_labels=tuple(ELEMENTS), edge_labels=tuple(BONDS.values()),
    )


def canonical_molecular_identity(graph):
    """Exact identity in this non-stereochemical molecular representation."""
    mol = molecule_from_graph(graph)
    if mol is None:
        raise ValueError("Cannot deduplicate an invalid molecular graph")
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def case_from_mol(mol, min_size=6, max_size=20, *, allow_aromatic=True):
    if (
        mol is None
        or not min_size <= mol.GetNumAtoms() <= max_size
        or len(Chem.GetMolFrags(mol)) != 1
    ):
        return None
    if any(
        x.GetSymbol() not in ELEMENTS
        or x.GetFormalCharge()
        or x.GetNumRadicalElectrons()
        or x.GetIsotope()
        for x in mol.GetAtoms()
    ):
        return None
    canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except (ValueError, RuntimeError):
        return None
    atoms = np.array([ELEMENTS.index(x.GetSymbol()) for x in mol.GetAtoms()], dtype=int)
    a = np.zeros((len(atoms), len(atoms)), np.int8)
    for bond in mol.GetBonds():
        order = int(bond.GetBondTypeAsDouble())
        if order not in BOND_TYPES:
            return None
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a[i, j] = a[j, i] = order
    rebuilt = molecule(atoms, a, allow_aromatic=allow_aromatic)
    if rebuilt is None or Chem.MolToSmiles(rebuilt, isomericSmiles=False) != canonical:
        return None
    return MoleculeCase(canonical, atoms, a)


def __getattr__(name):
    if name in ("MolecularRequestPlanner", "MolecularDecoder", "solve_typed_graph",
                "_incident_pair_indices", "_screen_typed_pairs"):
        from nodefield.compat import molecular_decoder
        return getattr(molecular_decoder, name)
    raise AttributeError(name)
