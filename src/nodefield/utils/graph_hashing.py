"""Topology-only graph hashing for scaffold splits and structural caches."""

import warnings

import networkx as nx


def topology_hash(graph):
    """Use the installed NetworkX hash without repeating its migration notice."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The hashes produced for graphs without node or edge attributes changed in v3\.5 due to a bugfix",
            category=UserWarning,
            module=r"networkx\.algorithms\.graph_hashing$",
        )
        return nx.weisfeiler_lehman_graph_hash(graph)
