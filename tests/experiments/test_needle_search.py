import numpy as np
import pytest
from types import SimpleNamespace
from rdkit import Chem
from nodefield.domains.molecular.adapter import case_from_mol, canonical_molecular_identity
from nodefield.domains.molecular.features import typed_graph
from nodefield.domains.molecular.feasibility import make_molecular_deduplicator
from nodefield.study.needle import NeedleSettings, DescriptorOracle, prepare_needle


def settings(**kwargs):
    return NeedleSettings(**(dict(k=4, m=1, seed=7, distance="relative_l2") | kwargs))


def fixture():
    smiles = ["CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCCCCCC",
              "CCO","CCCO"]
    cases = [case_from_mol(Chem.MolFromSmiles(s),min_size=1) for s in smiles]
    graphs = [typed_graph(c.atoms,c.adjacency) for c in cases]
    assert all(c is not None for c in cases)
    # Keep valid NSPPK N/E prefixes, use a simple descriptor for test purposes.
    by_id = {c.smiles: np.array([len(c.atoms),np.count_nonzero(c.adjacency),v],np.float32)
             for c,v in zip(cases,[0,2,4,6,8,10,.2,.1])}
    domain = SimpleNamespace(
        conditions=lambda pool: np.stack([by_id[c.smiles] for c in pool]),
        descriptor=lambda gs: np.stack([by_id[canonical_molecular_identity(g)] for g in gs]),
        make_deduplicator=make_molecular_deduplicator)
    return cases,graphs,domain


def test_prepare_hides_nearest_m_and_excludes_needle_and_duplicate():
    cases,_,domain = fixture()
    pool=cases[:6]+[cases[0]]
    p=prepare_needle(domain,pool,settings(),target_index=0)
    assert p.pool_count == 6
    assert p.target_smiles == cases[0].smiles
    assert [x.smiles for x in p.removed] == [cases[1].smiles]
    assert [x.smiles for x in p.available] == [c.smiles for c in cases[2:5]]
    assert p.removed[0].distance < p.available[0].distance
    assert p.target_smiles not in {x.smiles for x in (*p.available,*p.removed)}


def test_oracle_distance_and_invalid_budgets():
    assert DescriptorOracle([1.,0.])([[1.,0.],[0.,1.]]).tolist() == [0.,1.]
    assert DescriptorOracle([1.,0.],"relative_l2")([[2.,0.]])[0]==1.
    with pytest.raises(ValueError,match="0 < m < k"):
        settings(m=4)
