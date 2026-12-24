import itertools
import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from conditional_node_field_graph_generator.extensions.synthetic.grammar import ArtificialCondition, ArtificialGrammar
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import (
    conditions,project_labels,request_batch,training_graph,typed_graph)
from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_moves import GrammarDirectedMoves
from conditional_node_field_graph_generator.reencoding import MoveContext, reencode_adjacency


def test_condition_grid_holds_out_parameter_combinations_at_seen_sizes():
    cs,held=conditions("grid")
    assert held and len(cs)>len(held)
    assert all(any(d not in held and d.node_count==c.node_count and d.edge_count==c.edge_count
                   for d in cs) for c in held)
    batch=request_batch(cs)
    assert np.array_equal(batch.graph_embeddings,np.asarray([c.vector[:4] for c in cs]))


def test_projection_exact_count_and_probability_optimality():
    c=ArtificialCondition(3,1,2,1)
    rng=np.random.default_rng(5)
    p=rng.random((c.node_count,9));p/=p.sum(axis=1,keepdims=True)
    classes=rng.permutation(9)
    labels=project_labels(p,classes,c)
    assert tuple(np.bincount(labels//3,minlength=3))==c.component_counts
    # Brute force all allocations for this seven-node case.
    value=sum(np.log(p[i,np.flatnonzero(classes==label)[0]]) for i,label in enumerate(labels))
    slot_motifs=np.repeat(np.arange(3),c.component_counts)
    best=-np.inf
    for perm in set(itertools.permutations(slot_motifs)):
        score=sum(np.log(p[i,classes//3==m].max()) for i,m in enumerate(perm))
        best=max(best,score)
    assert np.isclose(value,best)


def test_directional_prior_is_independent_from_target_adjacency():
    c=ArtificialCondition(4,2,3,1)
    g=training_graph(c,np.random.default_rng(42)); labels=np.array(list(nx.get_node_attributes(g,"label").values()))
    a=nx.to_numpy_array(g,dtype=int,weight=None)
    checker=ArtificialGrammar(c);moves=GrammarDirectedMoves(labels,checker,typed_graph)
    assert checker(typed_graph(a,labels))==0 and moves.profile_error(a[None])[0]==0
    # Relocate an edge while keeping count and connectivity.
    broken=None
    for u,v in g.edges():
        for w,z in nx.non_edges(g):
            b=a.copy();b[u,v]=b[v,u]=0;b[w,z]=b[z,w]=1
            if nx.is_connected(nx.from_numpy_array(b)) and checker(typed_graph(b,labels))>0:
                broken=b;break
        if broken is not None:break
    assert broken is not None
    def encode(matrices):
        # Only a trivial local degree feature is used; grammar supplies
        # the independent target, not the original graph adjacency.
        return matrices.sum(axis=-1)[...,None].astype(float),np.asarray([[np.sqrt(checker(typed_graph(b,labels))/len(labels))] for b in matrices])
    r=reencode_adjacency(broken,a.sum(axis=-1)[...,None],encode,
        condition_target=[0.],condition_weight=1.,max_evaluations=128,
        reassignment_groups=labels.tolist(),allow_node_reassignment=True,moves=moves,seed=7)
    assert r.final_loss<=r.initial_loss
    assert checker(typed_graph(r.adjacency,labels))==0


def test_component_scaffold_does_not_need_reference_adjacency():
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import component_scaffold
    c=ArtificialCondition(5,2,3,2)
    labels=np.repeat([0,3,6],c.component_counts)
    rng=np.random.default_rng(33);p=rng.random((len(labels),len(labels)))
    g=component_scaffold(p,labels,c)
    assert nx.is_connected(g) and len(g)==c.node_count and g.number_of_edges()==c.edge_count
    for m in range(3):
        sub=g.subgraph([v for v,d in g.nodes(data=True) if d["label"]//3==m])
        assert nx.is_connected(sub) and sub.number_of_edges()==len(sub)-(m!=0)
    # Counts and component connectivity alone are not a complete grammar.
    assert ArtificialGrammar(c)(g)>=0


def test_motif_proposal_uses_requested_group_counts_and_preserves_mask():
    import torch
    from torch import nn
    from conditional_node_field_graph_generator.conditional_mixture_proposal import NodeMixtureProposal
    from conditional_node_field_graph_generator.extensions.demo.motif_mixture_proposal import MotifConditionalProposal
    class Dummy(nn.Module):
        embedding_dim=2
        condition_dim=9
        def sample(self,condition,node_counts,*,generator=None,independent=False):
            counts=torch.as_tensor(node_counts,device=condition.device)
            mask=torch.arange(int(counts.max()),device=condition.device)[None]<counts[:,None]
            motif=condition[:,-3:].argmax(-1).to(condition.dtype)
            values=motif[:,None,None].expand(len(counts),mask.shape[1],2).clone()
            return NodeMixtureProposal(values*mask[...,None],mask)
    proposal=MotifConditionalProposal(Dummy(),np.ones(6),np.zeros(6),torch.zeros(32,dtype=torch.uint8))
    cs=[ArtificialCondition(4,2,3,1),ArtificialCondition(5,1,2,2)]
    x=torch.tensor([list(c.vector[:4])+[c.node_count,c.edge_count] for c in cs],dtype=torch.float32)
    out=proposal.sample(x,[c.node_count for c in cs],capacity=16,generator=torch.Generator().manual_seed(1))
    for i,c in enumerate(cs):
        assert int(out.presence_mask[i].sum())==c.node_count
        m=out.embeddings[i,out.presence_mask[i],0].long()
        assert tuple(torch.bincount(m,minlength=3).tolist())==c.component_counts


def test_grammar_only_repair_is_exact_and_bounded():
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import component_scaffold
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_moves import repair_grammar_graph
    c=ArtificialCondition(5,2,3,1)
    labels=np.repeat([0,3,6],c.component_counts)
    p=np.random.default_rng(12).random((c.node_count,c.node_count))
    checker=ArtificialGrammar(c);g=component_scaffold(p,labels,c)
    out,report=repair_grammar_graph(g,checker,typed_graph,budget=128,seed=41)
    assert report.evaluated<=128 and checker(out)<=checker(g)
    assert checker(out)==0


def test_explicit_condition_batch_is_safe_to_parse():
    import pytest
    c=ArtificialCondition(5,2,3,1)
    batch=request_batch([c])
    assert ArtificialCondition.from_graph_conditioning(batch)==c
    batch.edge_counts[0]+=1
    with pytest.raises(ValueError):
        ArtificialCondition.from_graph_conditioning(batch)


def test_adaptive_gate_does_not_refine_exact_initializer():
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import choose_grammar_initializer
    c=ArtificialCondition(4,2,3,1);checker=ArtificialGrammar(c)
    exact=training_graph(c,np.random.default_rng(7));bad=exact.copy()
    bad.remove_edge(*next(iter(bad.edges())))
    assert choose_grammar_initializer(exact,bad,bad,checker)[0]=="initial"
    assert choose_grammar_initializer(bad,exact,bad,checker)[0]=="projected_initial"
    assert choose_grammar_initializer(bad,bad,exact,checker)[0]=="component_initial"
    assert choose_grammar_initializer(bad,bad,bad,checker)[0]=="projected_directed"


def test_equal_ray_repair_fixes_exact_topology_tie():
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_moves import balance_ray_lengths
    c=ArtificialCondition(4,2,3,2);checker=ArtificialGrammar(c)
    g=training_graph(c,np.random.default_rng(8))
    star={v for v,d in g.nodes(data=True) if d["label"]//3==2}
    sub=g.subgraph(star);hub=next(v for v in star if sub.degree(v)==3)
    ends=[v for v,d in sub.degree() if d==1]
    v,w=ends[:2];parent=next(iter(sub.neighbors(v)))
    attrs=g.edges[parent,v].copy();g.remove_edge(parent,v);g.add_edge(w,v,**attrs)
    e=checker.error(g)
    assert not e.valid and e.exact_topology==1 and e.total==1
    repaired,n=balance_ray_lengths(g,checker)
    assert n==1 and checker(repaired)==0
    assert nx.is_connected(repaired) and repaired.number_of_edges()==g.number_of_edges()


def test_wide_protocol_has_four_levels_and_balanced_heldout_design():
    from collections import Counter
    from itertools import combinations
    from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment import conditions
    classes, held = conditions("wide")
    training = [c for c in classes if c not in held]
    assert len(classes) == 64 and len(training) == 48 and len(held) == 16
    assert [set(c.vector[i] for c in classes) for i in range(4)] == [
        {3,4,5,6}, {1,2,3,4}, {2,3,4,5}, {1,2,3,4}]
    for i in range(4):
        assert set(Counter(c.vector[i] for c in classes).values()) == {16}
        assert set(Counter(c.vector[i] for c in held).values()) == {4}
        assert len({c.vector[i] for c in training}) == 4
    for i,j in combinations(range(4),2):
        pairs=Counter((c.vector[i],c.vector[j]) for c in classes)
        assert len(pairs)==16 and set(pairs.values())=={4}
    assert all(any((c.node_count,c.edge_count)==(d.node_count,d.edge_count)
                   for d in training) for c in held)
