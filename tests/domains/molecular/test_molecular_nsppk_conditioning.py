"""The blind molecular request has no target graph or target inventory."""
from types import SimpleNamespace
import inspect

import numpy as np
import pytest
import torch
from rdkit import Chem

from conditional_node_field_graph_generator.domains.molecular_features import typed_graph, ELEMENTS
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import (
    parse_case, molecule, scaffold_group, RawFeatures, VectorOnlyGenerator, pair_features,
)
from conditional_node_field_graph_generator.conditional_mixture_proposal import NodeMixtureProposal


@pytest.mark.parametrize("smiles",["CCOC(=O)C","COc1ccccc1Cl","CCS(=O)(=O)C","Brc1ccccc1"])
def test_typed_molecule_roundtrip_for_common_organic_atoms(smiles):
    case=parse_case(smiles)
    assert case is not None
    reconstructed=molecule(case.atoms,case.adjacency)
    assert Chem.MolToSmiles(reconstructed,isomericSmiles=False)==case.smiles
    assert len(typed_graph(case.atoms,case.adjacency))==len(case.atoms)


def test_scaffold_group_excludes_related_cyclic_targets():
    a=parse_case("Cc1ccccc1")
    b=parse_case("Clc1ccccc1")
    c=parse_case("C1CCCCC1")
    assert scaffold_group(a)==scaffold_group(b)
    assert scaffold_group(a)!=scaffold_group(c)
    a=parse_case("CCCOCC")
    b=parse_case("CCCNCC")
    assert scaffold_group(a)==scaffold_group(b)  # acyclic topology group


def test_real_kernel_representation_is_order_invariant():
    a=parse_case("CCOC(=O)C")
    raw=RawFeatures(a,workers=1)
    g=typed_graph(a.atoms,a.adjacency)
    # Rename nodes without changing the graph. Graph NSPPK must be invariant.
    import networkx as nx
    h=nx.relabel_nodes(g,{v:100+10*v for v in g})
    z=raw.graph_kernel.transform([g,h]).toarray()
    assert z.shape==(2,2048)
    assert np.allclose(z[0],z[1])
    assert np.isfinite(z).all()


def test_generation_api_does_not_accept_true_size_or_target_graph():
    assert list(inspect.signature(VectorOnlyGenerator.propose).parameters)==["self","query_vectors","seed"]
    class Reps:
        @staticmethod
        def transform_q(q):
            return q,q[:3].astype(np.float32)
    class Size:
        classes_=np.array([6,9])
        def predict_proba(self,c):return np.tile([0.,1.],(len(c),1))
    class Proposal:
        def sample(self,condition,node_counts,generator=None):
            assert node_counts.tolist()==[9,9]  # learned class, not supplied as a target
            return NodeMixtureProposal(torch.zeros(2,9,4),torch.ones(2,9,dtype=torch.bool))
    gen=object.__new__(VectorOnlyGenerator)
    gen.r=Reps();gen.size=Size();gen.proposal=Proposal();gen.device="cpu"
    vectors=[np.arange(2048,dtype=float),np.arange(2048,dtype=float)]
    out=gen.propose(vectors,seed=2)
    assert len(out)==2
    assert all(z.shape==(9,4) for _,_,z in out)
    assert np.all(gen.last_size_mode==9)


def test_native_decoder_uses_predicted_atoms_and_chemistry_only():
    class Reps:
        @staticmethod
        def decode_atoms(z):return np.zeros(len(z),dtype=int)
        @staticmethod
        def expected_degree(z):return np.full(len(z),1.7)
    class Pair:
        classes_=np.array([0,1,2,3])
        def predict_proba(self,x):return np.tile([.3,.65,.04,.01],(len(x),1))
    class Edges:
        def predict(self,x):return np.array([5.])
    gen=object.__new__(VectorOnlyGenerator)
    gen.r=Reps();gen.pair=Pair();gen.edges=Edges()
    atoms,a=gen.decode(np.ones(2048),np.ones(3),np.zeros((6,4)),time_limit=8)
    assert (atoms==0).all()
    assert a is not None
    assert molecule(atoms,a) is not None


def test_pair_features_are_symmetric():
    z=np.arange(12,dtype=float).reshape(3,4)
    c=np.ones(2)
    assert np.allclose(pair_features(z,[0],[2],c),pair_features(z,[2],[0],c))


def test_typed_decoder_can_enforce_inferred_cycle_rank():
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph,molecule
    n=6;atoms=np.zeros(n,dtype=int)
    # Pair scores prefer a tree, but the inferred rank requires one cycle.
    i,j=np.triu_indices(n,1);p=np.tile([.94,.05,.009,.001],(len(i),1))
    p[j==i+1]=[.1,.88,.019,.001]
    _,a=solve_typed_graph(atoms,p,np.full(n,2),n-1,required_edge_count=n,time_limit=5.)
    assert a is not None and np.count_nonzero(np.triu(a,1))==n
    assert molecule(atoms,a) is not None


def test_typed_decoder_respects_possible_hard_neighbor_degree_profile():
    from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import solve_typed_graph,parse_case,molecule
    from conditional_node_field_graph_generator.experiments.molecular_root_dictionary import node_neighbor_inventory
    case=parse_case("CC1CCCCC1")
    n=len(case.atoms);edges=np.count_nonzero(np.triu(case.adjacency,1))
    deg=(case.adjacency>0).sum(1);neighbors=node_neighbor_inventory(case)
    p=np.tile([.70,.29,.009,.001],(n*(n-1)//2,1))
    atoms,a=solve_typed_graph(case.atoms,p,deg,edges,required_edge_count=edges,
        required_degrees=deg,neighbor_inventory=neighbors,time_limit=6.)
    assert a is not None and molecule(atoms,a) is not None
    np.testing.assert_array_equal((a>0).sum(1),deg)
    assert np.count_nonzero(np.triu(a,1))==edges
