import numpy as np
from conditional_node_field_graph_generator.experiments.molecular_joint_decoder import solve_joint_typed_graph
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule

def test_joint_decoder_assigns_labels_and_edges_under_exact_invariant():
    n=4;A=len(ELEMENTS)
    p=np.full((n,A),1e-6);p[:,ELEMENTS.index("C")]=.7;p[:,ELEMENTS.index("F")]=.3
    # Atom scores prefer F at a central node; joint validity constrains
    # F to a leaf if the graph contains the required cycle.
    p[1,ELEMENTS.index("F")]=.9;p[1,ELEMENTS.index("C")]=.1
    pairs=np.tile([.7,.29,.009,.001],(n*(n-1)//2,1))
    counts=np.zeros(A,int);counts[ELEMENTS.index("C")]=3;counts[ELEMENTS.index("F")]=1
    atoms,a=solve_joint_typed_graph(p,pairs,np.full(n,2.),4,counts,[4,0,0],hard_atom_inventory=True,time_limit=5.)
    assert a is not None and molecule(atoms,a) is not None
    assert np.count_nonzero(np.triu(a,1))==4
    np.testing.assert_array_equal(np.bincount(atoms,minlength=A),counts)
    assert np.count_nonzero(a[atoms==ELEMENTS.index("F")])==1
