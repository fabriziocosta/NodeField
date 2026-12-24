import numpy as np
import torch
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from conditional_node_field_graph_generator.experiments.molecular_pair_screening import LowRankPairRanker,candidate_mask,predict_screened,ranking_loss,valid_pairs
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead


def test_low_rank_affinity_is_symmetric_and_equivariant():
    torch.manual_seed(11);m=LowRankPairRanker(12,rank=4,hidden=16);h=torch.randn(2,7,12)
    s=m(h);perm=torch.tensor([1,3,5,0,6,4,2]);sp=m(h[:,perm])
    torch.testing.assert_close(s,s.transpose(-1,-2));torch.testing.assert_close(sp,s[:,perm][:,:,perm])


def test_topk_plus_tree_respects_arbitrary_mask_and_connectivity():
    torch.manual_seed(1);h=torch.randn(2,13,16);m=LowRankPairRanker(16,4,hidden=16);s=m(h).detach()
    mask=torch.tensor([[True,True,False,True,False,True,False,True,True,True,True,False,True],[True]*13])
    without=candidate_mask(s,mask,2,spanning=False);with_tree=candidate_mask(s,mask,2,spanning=True)
    assert torch.all(with_tree|~without);assert torch.all(~with_tree|valid_pairs(mask));assert torch.equal(with_tree,with_tree.transpose(-1,-2))
    for b in range(2):
        g=with_tree[b][mask[b]][:,mask[b]].numpy();assert connected_components(csr_matrix(g),directed=False)[0]==1
    assert torch.equal(candidate_mask(s,mask,20),valid_pairs(mask))


def test_screened_pair_scores_match_exact_scores_for_kept_edges():
    torch.manual_seed(7);decoder=TypedGraphHead(8,12,hidden_dim=16,layers=1,heads=4).eval();ranker=LowRankPairRanker(24,rank=5,hidden=16)
    x=torch.randn(2,12,8);q=torch.randn(2,12);mask=torch.arange(12)[None]<torch.tensor([8,12])[:,None]
    a,d,p=decoder.predict(x,q,mask);aa,dd,pp,keep,s=predict_screened(decoder,ranker,x,q,mask,3)
    torch.testing.assert_close(aa,a);torch.testing.assert_close(dd,d);torch.testing.assert_close(pp[keep],p[keep],atol=5e-7,rtol=1e-6)
    assert torch.all(pp[...,0][~keep]==1)
    assert torch.all(pp[...,1:][~keep]==0)
    full=predict_screened(decoder,ranker,x,q,mask,20)[2];torch.testing.assert_close(full,p,atol=5e-7,rtol=1e-6)


def test_row_ranking_loss_has_finite_gradients_for_masked_nodes():
    r=LowRankPairRanker(12,rank=4,hidden=16);h=torch.randn(2,9,12);s=r(h);mask=torch.arange(9)[None]<torch.tensor([4,9])[:,None]
    adj=torch.zeros(2,9,9);adj[:,0,1]=adj[:,1,0]=1
    l=ranking_loss(s,mask,adj,torch.randn_like(s));l.backward();assert torch.isfinite(l)
    assert all(torch.isfinite(p.grad).all() for p in r.parameters())


def test_packed_connect_only_screening_retains_topk_and_exact_pair_scores():
    from conditional_node_field_graph_generator.experiments.molecular_pair_screening import packed_candidates
    torch.manual_seed(29);decoder=TypedGraphHead(8,12,hidden_dim=16,layers=1,heads=4).eval();ranker=LowRankPairRanker(24,rank=5,hidden=16)
    x=torch.randn(2,15,8);q=torch.randn(2,12);mask=torch.arange(15)[None]<torch.tensor([8,15])[:,None]
    h=decoder.node_context(x,q,mask);s=ranker(h);keep,b,u,v=packed_candidates(s,mask,3)
    assert torch.equal(keep,candidate_mask(s,mask,3,spanning='connect'));assert keep.sum()==2*len(b)
    assert torch.all(keep[b,u,v]);assert torch.all(u<v);assert torch.all(~candidate_mask(s,mask,3,spanning=False)|keep)
    for i in range(2):assert connected_components(csr_matrix(keep[i][mask[i]][:,mask[i]].numpy()),directed=False)[0]==1
    ref=decoder.predict(x,q,mask)[2];p=predict_screened(decoder,ranker,x,q,mask,3,spanning='connect')[2]
    torch.testing.assert_close(p[keep],ref[keep],atol=5e-7,rtol=1e-6)
