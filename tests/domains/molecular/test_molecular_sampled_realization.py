import torch
from conditional_node_field_graph_generator.experiments.molecular_typed_graph_head import TypedGraphHead,typed_loss
from conditional_node_field_graph_generator.experiments.molecular_sampled_realization import sampled_pairs,typed_loss_sampled


def inputs(n=11,batch=3):
    torch.manual_seed(914);x=torch.randn(batch,n,12);q=torch.randn(batch,16);mask=torch.arange(n)[None]<torch.tensor([n,n-1,n-3])[:,None]
    atoms=torch.randint(0,9,(batch,n));adj=torch.zeros(batch,n,n,dtype=torch.long)
    for i,k in enumerate(mask.sum(1).tolist()):
        xj=torch.arange(k-1);adj[i,xj,xj+1]=adj[i,xj+1,xj]=1
        adj[i,0,k-1]=adj[i,k-1,0]=2
    return x,q,mask,atoms,adj


def test_sampled_loss_with_all_nonbonds_matches_exact_value_and_gradient():
    x,q,mask,labels,adj=inputs();m=TypedGraphHead(12,16,hidden_dim=16,layers=1,heads=4).eval()
    a=x.clone().requires_grad_();b=x.clone().requires_grad_();r=typed_loss(m,a,q,mask,labels,adj);s=typed_loss_sampled(m,b,q,mask,labels,adj,negatives_per_node=100)
    assert torch.allclose(r,s,atol=2e-6,rtol=2e-6),(r,s)
    r.backward();s.backward();assert torch.allclose(a.grad,b.grad,atol=2e-6,rtol=2e-6)


def test_sampled_edges_are_all_included_and_weight_sums_equal_population():
    x,q,mask,labels,adj=inputs(n=32)
    u,v,target,bonded,w,npairs,nbonds=sampled_pairs(mask,adj,negatives_per_node=2)
    assert bonded.sum()==nbonds
    assert torch.all(target[bonded]>0) and torch.all(w[bonded]==1)
    assert torch.allclose(w.sum(),npairs.float(),rtol=1e-6)
    for i in range(len(mask)):
        edges={(int(j),int(k)) for j,k in torch.nonzero(torch.triu(adj[i],1))}
        selected={(int(j),int(k)) for j,k in zip(u[i,bonded[i]],v[i,bonded[i]])}
        assert edges==selected
    assert w.numel()<int(npairs)


def test_sampled_partial_gradient_finite():
    x,q,mask,labels,adj=inputs(n=25);x.requires_grad_();m=TypedGraphHead(12,16,hidden_dim=16,layers=1,heads=4).eval();loss=typed_loss_sampled(m,x,q,mask,labels,adj,negatives_per_node=3);loss.backward();assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
