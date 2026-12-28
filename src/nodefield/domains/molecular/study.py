"""Runtime molecular observation and optimization callbacks."""
import numpy as np
import networkx as nx
from .adapter import molecule_from_graph
from .features import typed_graph


def molecular_graph(case):
    if isinstance(case, nx.Graph):
        return case
    return typed_graph(case.atoms, case.adjacency)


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


def repair_nsppk_condition(q, min_nodes, max_nodes):
    """Optional domain-supplied repair for the count coordinates of NSPPK."""
    q = np.maximum(np.asarray(q, dtype=np.float32), 0.)
    if len(q) < 2 or not np.isfinite(q).all():
        return None
    n = int(np.clip(np.rint(q[0]), min_nodes, max_nodes))
    e = int(np.clip(np.rint(q[1]/2), n-1, n*(n-1)//2))
    q[0], q[1] = n, 2*e
    return q
