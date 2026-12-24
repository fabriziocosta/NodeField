from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import ConditionalJointSet
from conditional_node_field_graph_generator.experiments.molecular_size_scaling_pipeline import expand_checkpoint
from conditional_node_field_graph_generator.experiments.molecular_size_cohort import parse_large
from conditional_node_field_graph_generator.experiments.evaluate_molecular_joint_set import setup_cases
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import write_json_gz
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS


class CountOnlyKernel:
    def transform(self, graphs):
        return csr_matrix([[len(g), 2*g.number_of_edges()] + [0]*2046 for g in graphs],dtype=np.float32)


class CarbonInventory:
    def predict(self, q):
        z=np.zeros((len(q), 1+len(ELEMENTS)+3+1),dtype=np.float32)
        z[:,0]=q[:,0];z[:,1]=q[:,0];z[:,1+len(ELEMENTS)]=q[:,1]/2
        return z


def test_general_joint_evaluator_accepts_larger_realistic_population(tmp_path):
    smile='C'*25;assert len(parse_large(smile).atoms)==25
    cohort=tmp_path/'cohort.json.gz';write_json_gz(cohort,{'targets':[smile]})
    ev=SimpleNamespace(raw=SimpleNamespace(graph_kernel=CountOnlyKernel()))
    with pytest.raises(ValueError,match='capacity'):
        setup_cases(tmp_path,cohort,ev,CarbonInventory(),1,False,capacity=20)
    cases,_=setup_cases(tmp_path,cohort,ev,CarbonInventory(),1,False,capacity=38)
    assert cases[0]['n']==25 and cases[0]['e']==24
    assert cases[0]['counts'][0]==25 and cases[0]['bonds'][0]==24


def test_slot_expansion_preserves_old_condition_function(tmp_path):
    torch.manual_seed(914);m=ConditionalJointSet(q_dim=16,node_dim=12,local_dim=4,capacity=20,width=16,layers=1,heads=4).eval()
    src=tmp_path/'old.pt';dest=tmp_path/'new.pt';torch.save(dict(config=m.config,state=m.state_dict()),src)
    expand_checkpoint(src,dest,capacity=38)
    c=torch.load(dest,map_location='cpu',weights_only=True)
    assert c['config']['capacity']==38 and c['state']['slot'].shape==(38,16)
    assert c['max_old_output_error']<2e-5
