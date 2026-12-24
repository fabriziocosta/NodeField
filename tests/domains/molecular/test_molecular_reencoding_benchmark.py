"""Optional RDKit tests for the typed-matrix experiment adapter."""
import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("torch")
from rdkit import Chem
from sklearn.preprocessing import StandardScaler

from conditional_node_field_graph_generator.experiments.run_molecular_reencoding import (
    MoleculeCase, MolecularEncoder, TypedInitializer, assignment_rmse,
    case_from_mol, condition_vector, molecule, optimize, raw_embeddings,
)


@pytest.fixture
def cases():
    return [
        case_from_mol(Chem.MolFromSmiles(s))
        for s in (
            "CCCCCC", "CC(C)CCC", "CCC(C)CC", "CCCCCO",
            "CC(C)CCO", "CC(=O)OCCC", "CCCCC#N", "CC1CCCC1",
        )
    ]


def test_neutral_bond_matrix_roundtrip(cases):
    for case in cases:
        assert case is not None
        a = case.adjacency
        mol = molecule(case.atoms, a)
        assert Chem.MolToSmiles(mol, isomericSmiles=False) == case.smiles
        assert condition_vector(case.atoms, a)[:4].sum() == len(case.atoms)
        assert condition_vector(case.atoms, a)[4:7].sum() == np.count_nonzero(np.triu(a))
    assert any(3 in case.adjacency for case in cases)
    assert any(2 in case.adjacency for case in cases)


def test_rejects_disconnected_invalid_valence_and_outside_domain(cases):
    case = cases[0]
    a = np.zeros_like(case.adjacency)
    assert molecule(case.atoms, a) is None
    a[0,1] = a[1,0] = 3
    a[0,2] = a[2,0] = 3
    assert molecule(case.atoms, a) is None
    assert case_from_mol(Chem.MolFromSmiles("c1ccccc1")) is None
    assert case_from_mol(Chem.MolFromSmiles("[NH3+]CCCCCC")) is None


def test_encoder_batch_and_equivariance(cases):
    case = cases[-2]
    a = case.adjacency
    p = np.random.default_rng(123).permutation(len(a))
    actual = raw_embeddings(case.atoms[p], a[np.ix_(p,p)])[0]
    expected = raw_embeddings(case.atoms, a)[0][p]
    np.testing.assert_array_equal(actual, expected)
    batch = raw_embeddings(case.atoms,np.stack([a,a]))
    np.testing.assert_array_equal(batch[0],batch[1])
    np.testing.assert_array_equal(batch[0],raw_embeddings(case.atoms,a)[0])
    encoder=MolecularEncoder(cases)
    np.testing.assert_allclose(encoder.encode(case.atoms[p], a[np.ix_(p,p)])[0],
                               encoder.encode(case.atoms,a)[0][p])


def test_initialization_uses_inventory_and_preserves_valence(cases):
    encoder=MolecularEncoder(cases)
    scaler=StandardScaler().fit(np.stack([case.condition for case in cases]))
    init=TypedInitializer(encoder,scaler,cases,13)
    target=cases[-2]
    z=encoder.encode(target.atoms,target.adjacency)[0][::-1]
    atoms,a=init.initial_graph(z,target.condition)
    assert a is not None and molecule(atoms,a) is not None
    np.testing.assert_array_equal(condition_vector(atoms,a)[:-1],target.condition[:-1])
    assert np.array_equal(a,a.T)


def test_typed_graph_search_moves_toward_condition(cases):
    # Initial hexane vs branched C6 isomer. Same explicit atom/bond inventory.
    initial,target=cases[0],cases[1]
    encoder=MolecularEncoder(cases)
    z=encoder.encode(target.atoms,target.adjacency)[0]
    before=assignment_rmse(encoder,initial.atoms,initial.adjacency,z)
    result=optimize(initial.atoms,initial.adjacency,z,target.condition,encoder,.2,220,19)
    b=result.adjacency
    assert molecule(initial.atoms,b) is not None
    np.testing.assert_array_equal(condition_vector(initial.atoms,b)[:-1],target.condition[:-1])
    assert condition_vector(initial.atoms,b)[-1] == target.condition[-1]
    assert assignment_rmse(encoder,initial.atoms,b,z) < before
    assert result.final_loss <= result.initial_loss
    assert result.evaluated <= 220


def test_aromatic_kekule_roundtrip_and_constraints():
    for smiles in ("COc1ccccc1","Cc1ccncc1","Cc1cc[nH]c1"):
        case=case_from_mol(Chem.MolFromSmiles(smiles),allow_aromatic=True)
        assert case is not None
        assert set(np.unique(case.adjacency))<={0,1,2,3}
        reconstructed=molecule(case.atoms,case.adjacency,allow_aromatic=True)
        assert reconstructed is not None
        assert Chem.MolToSmiles(reconstructed,isomericSmiles=False)==case.smiles
        assert any(atom.GetIsAromatic() for atom in reconstructed.GetAtoms())
        assert molecule(case.atoms,case.adjacency) is None


def test_public_networkx_adapter_with_heterogeneous_bonds(cases):
    import networkx as nx
    from conditional_node_field_graph_generator.experiments.run_molecular_reencoding import ELEMENTS
    from conditional_node_field_graph_generator.graph_reencoding import reencode_graph
    initial=case_from_mol(Chem.MolFromSmiles("CCCOC=O"))
    target=case_from_mol(Chem.MolFromSmiles("CCOC(C)=O"))
    assert initial is not None and target is not None
    np.testing.assert_array_equal(initial.condition[:-1],target.condition[:-1])
    encoder=MolecularEncoder([*cases,initial,target])
    graph=nx.Graph()
    for i,atom in enumerate(initial.atoms):
        graph.add_node(i,label=ELEMENTS[atom])
    names={1:"single",2:"double",3:"triple"}
    for i,j in zip(*np.where(np.triu(initial.adjacency,1))):
        order=int(initial.adjacency[i,j])
        graph.add_edge(int(i),int(j),label=names[order],bond_order=order)
    node_order=list(graph)
    def arrays(g):
        atoms=np.array([ELEMENTS.index(g.nodes[i]["label"]) for i in node_order])
        a=nx.to_numpy_array(g,nodelist=node_order,weight="bond_order",dtype=int)
        return atoms,a
    def encode(gs):
        return np.stack([encoder.encode(*arrays(g))[0] for g in gs])
    def validity(g):
        return molecule(*arrays(g)) is not None
    # Known atom inventory, without a target permutation of same-element nodes.
    order=np.empty(len(initial.atoms),dtype=int)
    for atom in set(initial.atoms.tolist()):
        order[initial.atoms==atom]=np.flatnonzero(target.atoms==atom)
    emb=encoder.encode(target.atoms,target.adjacency)[0][order]
    original=arrays(graph)[1]
    output,report=reencode_graph(graph,emb,encode,graph_validity=validity,
                  allow_node_reassignment=True,max_evaluations=400,seed=42)
    atoms,a=arrays(output)
    assert validity(output)
    assert all(data["label"]==names[data["bond_order"]] for _,_,data in output.edges(data=True))
    np.testing.assert_array_equal(condition_vector(atoms,a)[:-1],target.condition[:-1])
    np.testing.assert_array_equal(arrays(graph)[1],original)
    assert report.final_loss<report.initial_loss


def test_optional_real_nsppk_encoder_labels_equivariance_and_cache(cases):
    pytest.importorskip("nsppk")
    from conditional_node_field_graph_generator.experiments.run_molecular_reencoding import NSPPKMolecularEncoder
    from conditional_node_field_graph_generator.reencoding_cache import IsomorphicEncoderCache
    encoder=NSPPKMolecularEncoder(cases)
    case=cases[-3]  # heterogeneous single/double bond graph
    atoms,a=case.atoms,case.adjacency
    actual=encoder.encode(atoms,a)[0]
    assert actual.shape==(len(atoms),32)
    assert encoder.decode_features(actual).shape==(len(atoms),5)
    p=np.random.default_rng(15).permutation(len(atoms))
    np.testing.assert_allclose(encoder.encode(atoms[p],a[np.ix_(p,p)])[0],actual[p],atol=1e-5)
    modified=a.copy()
    i,j=np.argwhere(np.triu(modified,1)==2)[0]
    modified[i,j]=modified[j,i]=1
    assert not np.allclose(encoder.encode(atoms,modified)[0],actual)
    # Only exchange equal atom symbols. Exact typed-graph isomorphism allows
    # representative vectors to be permuted back to the new slot order.
    p=np.arange(len(atoms))
    same=np.flatnonzero(atoms==0)
    p[same]=same[::-1]
    candidate=a[np.ix_(p,p)]
    cache=IsomorphicEncoderCache(lambda batch:encoder.encode(atoms,batch),
                                node_groups=atoms,max_entries=8)
    values=cache(np.stack([a,candidate]))
    np.testing.assert_allclose(values,encoder.encode(atoms,np.stack([a,candidate])),atol=1e-5)
    info=cache.cache_info()
    assert info.encoded==1
    assert info.isomorphic_hits+info.exact_hits==1
