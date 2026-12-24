import numpy as np
from conditional_node_field_graph_generator.interpolation_utils import scaled_slerp
from conditional_node_field_graph_generator.experiments.molecular_arc_interpolation import progress,make_conditions,choose_arcs

def test_spherical_progress_and_unmodified_count_coordinates():
    q=np.array([[8.,16.,4.,8.,0.],[8.,16.,20.,0.,8.]])
    rows=make_conditions(q,[(0,1,True,float(q[0]@q[1]/np.linalg.norm(q[0])/np.linalg.norm(q[1])))],9)
    assert len(rows)==18
    for r in rows:
        assert (r['n'],r['e'])==(8,8)
        if r['mode']=='slerp':
            assert np.allclose(r['q'],scaled_slerp(*q,r['t']))
            t,off=progress(r['q'],*q)
            assert np.isclose(t,r['t'],atol=1e-7)
            assert off<1e-7
    mid=next(r for r in rows if r['mode']=='slerp' and r['step']==4)
    assert mid['integer_l2_lower_bound']>0
    assert not np.allclose(mid['q'][:2],[8,16])

def test_progress_detects_off_plane_and_overshoot():
    a=np.array([1.,0.,0.]);b=np.array([0.,1.,0.])
    t,off=progress(np.array([1.,1.,1.]),a,b)
    assert np.isclose(t,.5) and off>0
    t,_=progress(np.array([1.,-1.,0.]),a,b)
    assert t<0

def test_select_arcs_are_disjoint_and_count_stratified():
    q=np.array([[8,16,20,0,0],[8,16,0,20,0],[9,18,20,0,0],[10,20,0,0,20],
                [6,10,0,0,20],[6,10,20,0,0],[12,24,20,0,0],[18,34,0,20,0]],float)
    pairs=choose_arcs(q,2)
    ids=[i for r in pairs for i in r[:2]]
    assert len(ids)==len(set(ids))
    assert all(s==np.array_equal(q[i,:2],q[j,:2]) for i,j,s,c in pairs)
