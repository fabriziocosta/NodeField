import cloudpickle
import networkx as nx
import numpy as np
import pandas as pd
import pytest

from nodefield_notebooks.quality_scaling import paired_summary


def _arm(path, conditions, errors):
    path.mkdir()
    graphs = [nx.path_graph(3) for _ in errors]
    query = np.repeat(np.arange(len(conditions)), 2)
    draw = np.tile([0,1], len(conditions))
    pd.DataFrame(dict(query=query, draw=draw, grammar=errors,
                      violations=[0]*len(errors))).to_csv(path/"test.csv",index=False)
    with (path/"test_graphs.pkl").open("wb") as stream:
        cloudpickle.dump(dict(query=query,draw=draw,graphs=graphs,
                             requested=np.repeat(conditions,2,axis=0)),stream)


def test_paired_summary_uses_conditions_not_query_indices(tmp_path):
    a=(3,1,2,1,1)
    b=(4,1,2,1,1)
    ref=tmp_path/"ref"
    new=tmp_path/"new"
    _arm(ref,[a,b],[4,2,3,1])
    _arm(new,[b,a],[0,1,5,4])
    result=paired_summary({"ref":ref,"new":new},"test",reference="ref",bootstrap=100)
    row=result.set_index("method").loc["new"]
    assert row.best_error==2
    assert row.delta==.5
    assert row.exact_queries==1
    strict=paired_summary({"ref":ref,"new":new},"test",reference="ref",excluded=[a],bootstrap=100)
    assert strict.set_index("method").loc["new","delta"]==-1
    assert strict.set_index("method").loc["new","queries"]==1


def test_paired_summary_rejects_unmatched_queries(tmp_path):
    ref=tmp_path/"ref"
    new=tmp_path/"new"
    _arm(ref,[(3,1,2,1,1)],[4,2])
    _arm(new,[(4,1,2,1,1)],[0,1])
    with pytest.raises(ValueError,match="identical requested"):
        paired_summary({"ref":ref,"new":new},"test",reference="ref")


def test_response_contrasts_pair_by_query():
    from nodefield_notebooks.quality_scaling import quality_response_summary

    rows = []
    for method, shift in (("quality_clean", 0.), ("quality_mixed", .1)):
        for query in (0, 1):
            for level in (.25, 1.):
                rows.append(dict(region="unseen", method=method, query=query, level=level,
                                 quality=level/2+shift, grammar=10-level-10*shift))
    result = quality_response_summary(pd.DataFrame(rows), bootstrap=20)
    q = result.query('metric == "quality"').set_index("contrast")
    assert q.loc["mixed-clean change", "effect"] == pytest.approx(0.)
    assert q.loc["mixed-clean at high", "effect"] == pytest.approx(.1)
