from nodefield_notebooks.reporting import show_molecules

def test_show_molecules_returns_none_for_empty_input(capsys):
    result = show_molecules([], title="Empty")

    assert result is None
    output = capsys.readouterr().out
    assert "Empty" in output
    assert "No graphs to display." in output
