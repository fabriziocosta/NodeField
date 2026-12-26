"""Molecular data and graph interpretation."""
from .adapter import MoleculeCase, case_from_mol, molecule_from_graph

__all__ = ["MoleculeCase", "case_from_mol", "molecule_from_graph"]


def __getattr__(name):
    if name in ("MolecularRequestPlanner", "MolecularDecoder"):
        from nodefield.compat import molecular_decoder
        return getattr(molecular_decoder, name)
    raise AttributeError(name)
