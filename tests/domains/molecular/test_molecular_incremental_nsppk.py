"""Exact finite dependency bound for anchored molecular re-embedding."""
import numpy as np
from nsppk import NSPPK,NodeNSPPK
from scipy.sparse import vstack
from sklearn.decomposition import TruncatedSVD
from nodefield.domains.molecular.representation import CombinedRootNodeKernel, StructuralRootKernel
from nodefield.representation.nsppk_features import (
    fast_graph_transform,
    fast_root_rows,
    fast_selected_rows,
)
from nodefield.experiments.molecular.molecular_incremental_nsppk import (
    IncrementalMolecularReembedding,
    affected_root_indices,
)
from nodefield.domains.molecular.features import typed_graph


def anchor_graph(n=60):
    atoms=np.zeros(n,int);atoms[::11]=2;atoms[::13]=1
    a=np.zeros((n,n),np.int8)
    x=np.arange(n-1);a[x,x+1]=a[x+1,x]=1
    # Extra cycles plus long peripheral chains.
    a[12,17]=a[17,12]=1;a[34,39]=a[39,34]=1
    return atoms,a


def test_unaffected_rows_unchanged_and_selected_rows_order_exact():
    atoms,a=anchor_graph();b=a.copy();b[1,55]=b[55,1]=1  # new shortcut in union topology
    g0=typed_graph(atoms,a);g1=typed_graph(atoms,b)
    r0=fast_root_rows([g0])[0];r1=fast_root_rows([g1])[0]
    idx=affected_root_indices(a,b);unaffected=np.setdiff1d(np.arange(len(a)),idx)
    np.testing.assert_array_equal(r0[unaffected].toarray(),r1[unaffected].toarray())
    subset=np.array([55,1,27,0]);_,r=fast_selected_rows(g1,subset)
    np.testing.assert_array_equal(r.toarray(),r1[subset].toarray())
