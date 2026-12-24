"""The notebook report should reuse the original component palette and layout."""
import networkx as nx
from matplotlib import pyplot as plt
from nodefield.domains.artificial.datasets import artificial_node_label_colors
from nodefield.experiments.reporting import show_artificial


def test_show_artificial_uses_component_palette_and_kamada_kawai(monkeypatch):
    actual_layout = nx.kamada_kawai_layout
    actual_nodes = nx.draw_networkx_nodes
    layout_calls = []
    colors = []

    def record_layout(graph, *args, **kwargs):
        layout_calls.append(len(graph))
        return actual_layout(graph, *args, **kwargs)

    def record_nodes(graph, pos, *args, **kwargs):
        colors.extend(kwargs["node_color"])
        return actual_nodes(graph, pos, *args, **kwargs)

    monkeypatch.setattr(nx, "kamada_kawai_layout", record_layout)
    monkeypatch.setattr(nx, "draw_networkx_nodes", record_nodes)
    row = dict(decoded=True, condition=[3, 1, 2, 1], structural_error=0,
               nodes=[[0, {"label": 0}], [1, {"label": 4}], [2, {"label": 8}]],
               edges=[[0, 1, {"label": 0}], [1, 2, {"label": 1}]])
    missing = dict(decoded=False, condition=[3, 1, 2, 1], structural_error=1)
    before = set(plt.get_fignums())
    result = show_artificial({"rows": [row, missing]})
    assert layout_calls == [3]
    palette = artificial_node_label_colors(3)
    assert colors == [palette[i] for i in (0, 4, 8)]
    assert result.data.startswith(b"\x89PNG")
    assert set(plt.get_fignums()) == before
    assert show_artificial({"rows": []}) is None
