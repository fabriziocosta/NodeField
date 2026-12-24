from types import SimpleNamespace
import numpy as np
from conditional_node_field_graph_generator.experiments.molecular_packed_training_data import PackedTrainingWriter,PackedMolecularDataset,verify_dense
from conditional_node_field_graph_generator.experiments.molecular_joint_set_generator import fitted_inputs,crop_training_batch
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS
import torch

class Project:
    local_svd=SimpleNamespace(components_=np.zeros((4,1)))
    def graph_projection(self,q):return q[:,2:6].astype(np.float32)
class Inventory:
    def predict(self,q):
        y=np.zeros((len(q),1+len(ELEMENTS)+3+1),np.float32);y[:,0]=q[:,0];y[:,1]=q[:,0];y[:,1+len(ELEMENTS)]=q[:,1]/2;return y

def example():
    rng=np.random.default_rng(914);n=np.array([6,4,7,5],np.int16);cap=8;x=np.zeros((4,cap,8),np.float32);labels=np.zeros((4,cap),np.int16);adj=np.zeros((4,cap,cap),np.int8);q=np.zeros((4,16),np.float32)
    for i,k in enumerate(n):
        x[i,:k]=rng.normal(size=(k,8));q[i,0]=k;q[i,1]=2*(k-1);q[i,2:6]=x[i,:k,4:].sum(0);idx=np.arange(k-1);adj[i,idx,idx+1]=adj[i,idx+1,idx]=1
    return dict(x=x,q=q,labels=labels,adj=adj,n=n,signature='test',train_size=len(n))

def test_packed_writer_roundtrip_and_batch_equivalence(tmp_path):
    d=example();p=tmp_path/'packed';w=PackedTrainingWriter(p,4,8,8,16,'test')
    for sl in (slice(0,2),slice(2,4)):w.append(*(d[k][sl] for k in ('x','q','labels','adj','n')))
    m=w.finish();assert m['total_nodes']==sum(d['n']) and m['total_edges']==sum(d['n']-1)
    f=tmp_path/'dense.npz';np.savez(f,**d);assert all(verify_dense(p,f).values())
    store=PackedMolecularDataset(p);ev=SimpleNamespace(raw=SimpleNamespace(node_kernel=Project()),node_scaler=SimpleNamespace(mean_=np.zeros(8),scale_=np.ones(8)))
    ys=SimpleNamespace(data_min_=np.zeros(18),data_max_=np.ones(18));head=Inventory();store.prepare_conditions(ev,ys,head,chunk_size=2)
    dense={k:torch.as_tensor(v) for k,v in fitted_inputs(d,ev,None,ys,head).items()}
    for idx in (np.array([1,3,1]),np.array([0,1,2,3])):
        a=crop_training_batch(dense,idx,torch.device('cpu'));b=store.batch(idx,torch.device('cpu'))
        for k in a:assert torch.equal(a[k],b[k]),k
    assert store.inventory_targets().shape==(4,1+len(ELEMENTS)+3+1)


def test_packed_incomplete_manifest_not_readable(tmp_path):
    from pathlib import Path
    import pytest
    w=PackedTrainingWriter(tmp_path/'incomplete',4,8,8,16,'test');w.close()
    assert not (tmp_path/'incomplete'/'packed-manifest.json').exists()
    with pytest.raises(FileNotFoundError):PackedMolecularDataset(tmp_path/'incomplete')


def test_single_objective_generation_mode(monkeypatch):
    from conditional_node_field_graph_generator.experiments import run_molecular_nodefield_conditioning as m
    import pytest
    atoms=np.array([0,0]);a=np.array([[0,1],[1,0]])
    monkeypatch.setattr(m,'solve_typed_graph',lambda *args,**kw:(atoms,a))
    class Eval:
        def score(self,atoms,a,z,q,target,method,seconds,evaluated,request):return dict(method=method,evaluated=evaluated)
        def refine(self,atoms,a,z,q,method,budget,seed):return a,budget
    p=dict(atoms=atoms,z=np.zeros((2,3)),q=np.zeros(4),prob=np.ones((1,4))/4,degree=np.ones(2),edge_target=1,bonds=np.array([1,0,0]),required_edges=1,reconstruction_methods=('graph_raw_plus_feasibility',))
    result=m.evaluate_field_request(Eval(),p,None,{},64,914)
    assert [x['method'] for x in result]==['initial','graph_raw_plus_feasibility'] and result[1]['evaluated']==64
    p['reconstruction_methods']=('unknown',)
    with pytest.raises(ValueError,match='supported'):m.evaluate_field_request(Eval(),p,None,{},64,914)
