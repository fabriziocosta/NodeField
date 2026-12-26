import networkx as nx
from nodefield.utils.visualization import show_molecules,infer_display_mode

def _labeled_graph(label):
    graph = nx.Graph()
    graph.add_node(0, label=label)
    return graph

def test_infer_display_mode_detects_molecule_metadata_and_labels():
    meta_graph = _labeled_graph("x")
    meta_graph.graph["smiles"] = "CCO"
    label_graph = _labeled_graph("C")
    plain_graph = _labeled_graph("custom")

    assert infer_display_mode([]) == "not_molecule"
    assert infer_display_mode([meta_graph]) == "molecule"
    assert infer_display_mode([label_graph]) == "molecule"
    assert infer_display_mode([plain_graph]) == "not_molecule"

def test_show_molecules_returns_none_for_empty_input(capsys):
    result = show_molecules([], title="Empty")

    assert result is None
    output = capsys.readouterr().out
    assert "Empty" in output
    assert "No graphs to display." in output
