"""Exact finite dependency bound for anchored molecular re-embedding."""
import numpy as np
from nsppk import NSPPK,NodeNSPPK
from scipy.sparse import vstack
from sklearn.decomposition import TruncatedSVD
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import CombinedRootNodeKernel,StructuralRootKernel
from conditional_node_field_graph_generator.nsppk_features import fast_graph_transform,fast_root_rows,fast_selected_rows
from conditional_node_field_graph_generator.experiments.molecular_incremental_nsppk import IncrementalMolecularReembedding,affected_root_indices
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import GRAPH_KERNEL,NODE_KERNEL


def anchor_graph(n=60):
    atoms=np.zeros(n,int);atoms[::11]=2;atoms[::13]=1
    a=np.zeros((n,n),np.int8)
    x=np.arange(n-1);a[x,x+1]=a[x+1,x]=1
    # Extra cycles plus long peripheral chains.
    a[12,17]=a[17,12]=1;a[34,39]=a[39,34]=1
    return atoms,a


def graph_kernels(atoms,adjacency):
    gs=[typed_graph(atoms,adjacency)]
    k=NSPPK(**GRAPH_KERNEL).fit(gs);local=NodeNSPPK(**NODE_KERNEL).fit(gs)
    root=StructuralRootKernel();ls=TruncatedSVD(n_components=4,random_state=1).fit(vstack(local.transform(gs)))
    rs=TruncatedSVD(n_components=1,random_state=1).fit(k.transform(gs))
    return k,CombinedRootNodeKernel(local,root,ls,rs)


def test_incremental_raw_and_projected_rows_exact_under_local_and_shortcut_edits():
    atoms,a=anchor_graph();gk,nk=graph_kernels(atoms,a)
    variants=[]
    for u,v,order in [(0,1,2),(12,17,0),(1,55,1),(40,41,0),(44,48,1),(23,24,3)]:
        b=a.copy();b[u,v]=b[v,u]=order;variants.append(b)
    variants.append(a.copy())
    for node in (None,nk):
        enc=IncrementalMolecularReembedding(atoms,a,gk,node)
        for b in variants:
            z,q=enc.encode_one(b);g=typed_graph(atoms,b)
            if node is None:q0=fast_graph_transform([g],gk)
            else:
                z0,q0=node.transform_with_graph([g]);np.testing.assert_array_equal(z.toarray(),z0[0].toarray())
            np.testing.assert_array_equal(q.toarray(),q0.toarray())
        assert enc.stats['partial_requests']>0
        assert enc.stats['anchor_hits']==1


def test_unaffected_rows_unchanged_and_selected_rows_order_exact():
    atoms,a=anchor_graph();b=a.copy();b[1,55]=b[55,1]=1  # new shortcut in union topology
    g0=typed_graph(atoms,a);g1=typed_graph(atoms,b)
    r0=fast_root_rows([g0])[0];r1=fast_root_rows([g1])[0]
    idx=affected_root_indices(a,b);unaffected=np.setdiff1d(np.arange(len(a)),idx)
    np.testing.assert_array_equal(r0[unaffected].toarray(),r1[unaffected].toarray())
    subset=np.array([55,1,27,0]);_,r=fast_selected_rows(g1,subset)
    np.testing.assert_array_equal(r.toarray(),r1[subset].toarray())


def test_nonstandard_graph_kernel_incremental_falls_back():
    atoms,a=anchor_graph(60);g=typed_graph(atoms,a)
    k=NSPPK(**{**GRAPH_KERNEL,'radius':1}).fit([g])
    enc=IncrementalMolecularReembedding(atoms,a,k)
    b=a.copy();b[1,2]=b[2,1]=2
    _,q=enc.encode_one(b)
    np.testing.assert_array_equal(q.toarray(),k.transform([typed_graph(atoms,b)]).toarray())
    assert not enc.supported and enc.stats['full_requests']==1
