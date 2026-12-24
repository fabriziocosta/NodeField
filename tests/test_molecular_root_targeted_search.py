import numpy as np
from nsppk import NSPPK
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import GRAPH_KERNEL,parse_case,typed_graph
from conditional_node_field_graph_generator.experiments.molecular_root_targeted_search import RootResidualObjective,root_targeted_refine

def test_root_residual_objective_matches_real_raw_descriptor():
    class Feasible:
        def violations(self,atoms,batch):return np.zeros(len(batch))
    target=parse_case("C1CCCCC1")
    initial=parse_case("CCC1CCC1")
    kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(target.atoms,target.adjacency)])
    q=kernel.transform([typed_graph(target.atoms,target.adjacency)]).toarray()[0]
    o=RootResidualObjective(initial.atoms,q,Feasible())
    x=o.evaluate([initial.adjacency])[0].original
    actual=kernel.transform([typed_graph(initial.atoms,initial.adjacency)]).toarray()[0]
    assert np.isclose(x.loss,2*np.linalg.norm(actual-q)**2/np.linalg.norm(q)**2)
    assert x.node_errors.shape[0]==len(initial.atoms) and np.all(x.node_errors>=0)
    b,e=root_targeted_refine(Feasible(),initial.atoms,initial.adjacency,q,64,17)
    y=o.evaluate([b])[0].original
    assert y.loss<=x.loss+1e-8
    assert np.count_nonzero(np.triu(b,1))==np.count_nonzero(np.triu(initial.adjacency,1))
