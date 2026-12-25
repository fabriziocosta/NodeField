
import networkx as nx

from nodefield.utils.visualization import infer_display_mode, offset_neg_graphs, select_pos_neg, show_molecules
from nodefield.domains.artificial import ArtificialGraphDatasetConstructor


def _labeled_graph(label):
    graph = nx.Graph()
    graph.add_node(0, label=label)
    return graph


def test_offset_neg_graphs_only_offsets_negative_examples():
    pos_graph = _labeled_graph(1)
    neg_graph = _labeled_graph(2)

    out_graphs, out_targets = offset_neg_graphs([pos_graph, neg_graph], [1, 0], offset=10)

    assert out_targets == [1, 0]
    assert pos_graph.nodes[0]["label"] == 1
    assert neg_graph.nodes[0]["label"] == 2
    assert out_graphs[0].nodes[0]["label"] == 1
    assert out_graphs[1].nodes[0]["label"] == 12


def test_select_pos_neg_applies_cap_per_group():
    graphs = [_labeled_graph(idx) for idx in range(8)]
    targets = [1, 1, 1, 1, 0, 0, 0, 0]

    pos_graphs, neg_graphs = select_pos_neg(graphs, targets, n_lines=1, n_graphs_per_line=2)

    assert len(pos_graphs) == 2
    assert len(neg_graphs) == 2
    assert [graph.nodes[0]["label"] for graph in pos_graphs] == [0, 1]
    assert [graph.nodes[0]["label"] for graph in neg_graphs] == [4, 5]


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


def test_artificial_graph_dataset_constructor_uses_internal_deduper_when_abstractgraph_is_missing():
    graphs, targets = ArtificialGraphDatasetConstructor(
        graph_generator_target_type_pos="cycle",
        graph_generator_context_type_pos="cycle",
        graph_generator_target_type_neg="tree",
        graph_generator_context_type_neg="tree",
        target_size_pos=5,
        context_size_pos=5,
        n_link_edges_pos=1,
        alphabet_size_pos=3,
        target_size_neg=5,
        context_size_neg=5,
        n_link_edges_neg=1,
        alphabet_size_neg=3,
    ).sample(8)

    assert len(graphs) == len(targets)
    assert len(graphs) > 0
