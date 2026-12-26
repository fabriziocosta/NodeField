import networkx as nx
import numpy as np
import torch

from nodefield.reconstruction.typed_graph_head import TypedGraphHead, capped_shortest_path_classes, typed_loss


def test_capped_shortest_paths_match_networkx_with_padding():
    graphs=[nx.path_graph(5),nx.cycle_graph(6)]
    adj=torch.zeros(2,7,7,dtype=torch.long)
    mask=torch.zeros(2,7,dtype=torch.bool)
    for i,g in enumerate(graphs):
        adj[i,:len(g),:len(g)]=torch.as_tensor(nx.to_numpy_array(g),dtype=torch.long)
        mask[i,:len(g)]=True
    observed=capped_shortest_path_classes(adj,mask,3)
    for i,g in enumerate(graphs):
        for a in g:
            for b in g:
                if a!=b:assert observed[i,a,b]==min(nx.shortest_path_length(g,a,b)-1,3)


def test_distance_loss_supervises_embeddings_without_changing_inference_shape():
    torch.manual_seed(3)
    model=TypedGraphHead(4,3,hidden_dim=8,layers=1,heads=2,n_labels=2,n_edge_types=1,
                        pair_distance_weight=.7,max_pair_distance=3)
    x=torch.randn(2,5,4,requires_grad=True);q=torch.randn(2,3)
    mask=torch.ones(2,5,dtype=torch.bool);labels=torch.zeros(2,5,dtype=torch.long)
    adj=torch.as_tensor(np.stack([nx.to_numpy_array(nx.path_graph(5))]*2),dtype=torch.long)
    loss=typed_loss(model,x,q,mask,labels,adj)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    assert model.distance_classifier.weight.grad.abs().sum()>0
    atom,degree,prob=model.predict(x.detach(),q,mask)
    assert atom.shape==(2,5,2) and degree.shape==(2,5) and prob.shape==(2,5,5,2)
    # The auxiliary loss uses the same unordered pair context and is permutation invariant.
    model.eval();perm=torch.tensor([4,2,0,3,1])
    a=typed_loss(model,x.detach(),q,mask,labels,adj)
    b=typed_loss(model,x.detach()[:,perm],q,mask[:,perm],labels[:,perm],adj[:,perm][:,:,perm])
    torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)


def test_distance_fusion_uses_distance_one_probability_without_changing_decoder_interface():
    torch.manual_seed(1)
    model=TypedGraphHead(4,3,hidden_dim=8,layers=1,heads=2,n_labels=2,n_edge_types=1,
                        pair_distance_weight=.5,max_pair_distance=3).eval()
    x=torch.randn(2,5,4);q=torch.randn(2,3);mask=torch.ones(2,5,dtype=torch.bool)
    with torch.no_grad():
        _,_,_,_,u,v,d=model.forward_upper(x,q,mask,return_distance=True)
        _,_,p=model.set_distance_fusion(1.).predict(x,q,mask)
        torch.testing.assert_close(1-p[:,u,v,0],d.softmax(-1)[...,0])
        torch.testing.assert_close(p[:,u,v],p[:,v,u])


def test_default_distance_objective_and_explicit_opt_out():
    from nodefield.training.prepare import ExperimentConfig
    from nodefield.reconstruction.typed_graph_head import typed_loss_dense

    config = ExperimentConfig("default")
    assert config.pair_distance_weight == .7 and config.max_pair_distance == 6
    model = TypedGraphHead(4, 3, hidden_dim=8, layers=1, heads=2,
                           n_edge_types=1).eval()
    assert model.pair_distance_weight == config.pair_distance_weight
    assert model.distance_classifier.out_features == 7
    assert getattr(model, "distance_fusion", 0.) == 0.
    x, q = torch.randn(2, 5, 4), torch.randn(2, 3)
    mask = torch.ones(2, 5, dtype=torch.bool)
    labels = torch.zeros(2, 5, dtype=torch.long)
    adj = torch.as_tensor(np.stack([nx.to_numpy_array(nx.path_graph(5))]*2), dtype=torch.long)
    torch.testing.assert_close(typed_loss(model, x, q, mask, labels, adj),
                               typed_loss_dense(model, x, q, mask, labels, adj))
    disabled = TypedGraphHead(4, 3, hidden_dim=8, layers=1, heads=2,
                              n_edge_types=1, pair_distance_weight=0.).eval()
    disabled.load_state_dict({k: v for k, v in model.state_dict().items()
                              if not k.startswith("distance_classifier.")})
    assert ExperimentConfig("ablation", pair_distance_weight=0.).pair_distance_weight == 0.
    assert not hasattr(disabled, "distance_classifier")
    assert typed_loss(model, x, q, mask, labels, adj) > typed_loss(disabled, x, q, mask, labels, adj)
    for default, without in zip(model.predict(x, q, mask), disabled.predict(x, q, mask)):
        torch.testing.assert_close(default, without)
