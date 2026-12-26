import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import Bounds

from nodefield.utils.highs_output import HIGHS_DEBUG_LINE, filter_highs_output


def test_nested_highs_filter_preserves_real_messages_and_restores_stdout(capfd):
    with pytest.raises(RuntimeError):
        with filter_highs_output():
            os.write(1, HIGHS_DEBUG_LINE + b"\n")
            with filter_highs_output():
                os.write(1, b"actual solver diagnostic\n")
                os.write(1, HIGHS_DEBUG_LINE + b"\n")
            raise RuntimeError("solver failure")
    os.write(1, b"after solver\n")
    output = capfd.readouterr().out
    assert HIGHS_DEBUG_LINE.decode() not in output
    assert "actual solver diagnostic" in output
    assert "after solver" in output


def test_connected_solver_filters_native_noise(monkeypatch, capfd):
    from nodefield.reconstruction import connected_milp

    def native_solver(*args, **kwargs):
        os.write(1, HIGHS_DEBUG_LINE + b"\n")
        os.write(1, b"real solver message\n")
        return SimpleNamespace(x=np.ones(1))
    monkeypatch.setattr(connected_milp, "milp", native_solver)
    result = connected_milp.solve_connected_milp(
        i=np.array([0]), j=np.array([1]), n=2, variables=np.array([[0]]),
        edge_values=np.array([[1]]), cost=np.array([0.]), bounds=Bounds([0.], [1.]),
        integrality=np.array([1]), rows=[(np.array([0]), np.array([1.]), 1., 1.)],
        deadline=time.perf_counter()+5, max_iterations=1, relative_gap=.01)
    assert result.calls == 1 and result.adjacency[0, 1] == 1
    output = capfd.readouterr().out
    assert HIGHS_DEBUG_LINE.decode() not in output
    assert "real solver message" in output
