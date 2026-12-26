"""Domain-neutral conditional graph head and typed realization objectives.

Legacy parameter names (atom, bond, etc.) persist for checkpoint/API
compatibility; the categories are arbitrary node and undirected edge types.
No chemistry, descriptor or grammar policy is assumed here.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_PAIR_DISTANCE_WEIGHT = .7
DEFAULT_MAX_PAIR_DISTANCE = 6


class TypedGraphHead(nn.Module):
    def __init__(self,node_dim,condition_dim,hidden_dim=96,layers=3,heads=4,max_degree=6,n_labels=1,n_edge_types=3,
                 pair_distance_weight=DEFAULT_PAIR_DISTANCE_WEIGHT,max_pair_distance=DEFAULT_MAX_PAIR_DISTANCE):
        super().__init__()
        import math
        if not math.isfinite(pair_distance_weight) or pair_distance_weight < 0:
            raise ValueError("Pair distance loss weight must be nonnegative and finite")
        if not isinstance(max_pair_distance,int) or max_pair_distance<1:
            raise ValueError("Max pair distance must be a positive integer")
        self.pair_distance_weight=float(pair_distance_weight)
        self.max_pair_distance=max_pair_distance
        self.node_dim=node_dim;self.condition_dim=condition_dim;self.max_degree=max_degree;self.n_labels=n_labels;self.n_edge_types=n_edge_types
        self.node=nn.Linear(node_dim,hidden_dim)
        self.condition=nn.Sequential(nn.Linear(condition_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim))
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,2*hidden_dim,dropout=.05,
                                         activation="gelu",batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        dim=hidden_dim+node_dim
        self.atom=nn.Sequential(nn.Linear(dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,n_labels))
        self.degree=nn.Sequential(nn.Linear(dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,max_degree+1))
        self.edge=nn.Sequential(nn.Linear(3*dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim),nn.GELU())
        self.edge_exist=nn.Linear(hidden_dim,1);self.edge_type=nn.Linear(hidden_dim,n_edge_types)
        if self.pair_distance_weight:
            self.distance_classifier=nn.Linear(hidden_dim,max_pair_distance+1)

    def node_context(self,x,q,mask):
        if x.ndim!=3 or x.shape[-1]!=self.node_dim or q.shape!=(len(x),self.condition_dim) or mask.shape!=x.shape[:2]:
            raise ValueError("Typed graph head input dimensions must align.")
        x=torch.where(mask[...,None],x,0.)
        h=self.transformer(self.node(x)+self.condition(q)[:,None],src_key_padding_mask=~mask)
        return torch.cat([h,x],-1)

    def pair_context(self,i,j):
        return self.edge(torch.cat([i+j,(i-j).abs(),i*j],-1))

    def forward(self,x,q,mask):
        """Dense API retained for existing inference clients."""
        h=self.node_context(x,q,mask)
        pair=self.pair_context(h[:,:,None,:],h[:,None,:,:])
        return self.atom(h),self.degree(h),self.edge_exist(pair).squeeze(-1),self.edge_type(pair)

    def forward_upper(self,x,q,mask,*,factor_sum=False,pair_chunk_size=None,return_distance=False):
        """Evaluate each undirected pair once; diagonal is never an edge.

        The optional factored first linear layer moves the symmetric sum
        term into an O(N) preprojection. For large graphs an optional pair
        chunk/checkpoint bounds retained pair-MLP activations during training.
        Neither option changes pair scores, learned parameters, or gradients
        (up to ordinary floating-point rounding).
        """
        if return_distance and not hasattr(self,"distance_classifier"):
            raise ValueError("Pair distance head is not enabled")
        h=self.node_context(x,q,mask)
        u,v=torch.triu_indices(h.shape[1],h.shape[1],1,device=h.device)
        def score(h,u,v):
            i,j=h.index_select(1,u),h.index_select(1,v)
            if factor_sum:
                first=self.edge[0];d=h.shape[-1]
                # W_s (h_i+h_j) = W_s h_i + W_s h_j; only the
                # absolute-difference and product terms need per-pair MLPs.
                linear=F.linear(h,first.weight[:,:d]);rest=F.linear(torch.cat([(i-j).abs(),i*j],-1),first.weight[:,d:],first.bias)
                pair=self.edge[3](self.edge[2](self.edge[1](linear.index_select(1,u)+linear.index_select(1,v)+rest)))
            else:pair=self.pair_context(i,j)
            outputs=(self.edge_exist(pair).squeeze(-1),self.edge_type(pair))
            return (*outputs,self.distance_classifier(pair)) if return_distance else outputs
        if pair_chunk_size and len(u)>pair_chunk_size:
            from torch.utils.checkpoint import checkpoint
            # Use non-reentrant checkpointing only during gradient learning;
            # for inference simple chunks avoid a huge temporary allocation.
            results=[]
            for start in range(0,len(u),pair_chunk_size):
                i,j=u[start:start+pair_chunk_size],v[start:start+pair_chunk_size]
                if torch.is_grad_enabled():results.append(checkpoint(score,h,i,j,use_reentrant=False,preserve_rng_state=False))
                else:results.append(score(h,i,j))
            outputs=tuple(torch.cat(t,dim=1) for t in zip(*results))
        else:outputs=score(h,u,v)
        exist,types=outputs[:2]
        result=(self.atom(h),self.degree(h),exist,types,u,v)
        return (*result,outputs[2]) if return_distance else result

    def set_distance_fusion(self,weight=0.):
        """Optionally blend edge logits with the distance-one classifier.

        No inference cost or behavior change at zero. The discrete decoder
        continues receiving the same typed edge probability contract.
        """
        if not 0<=weight<=1 or (weight and not hasattr(self,"distance_classifier")):
            raise ValueError("Distance fusion requires an enabled distance head and weight in [0,1]")
        self.distance_fusion=float(weight)
        return self

    @torch.no_grad()
    def predict(self,x,q,mask,*,use_upper=True,factor_sum=False,pair_chunk_size=None):
        """Dense symmetric probabilities, optionally computed once per pair.

        Public shapes, masking and edge-type probabilities are unchanged; the
        optimized route avoids duplicating the expensive feature MLP, and
        only scatters the final edge-category probabilities into a dense tensor.
        """
        self.eval()
        fusion=getattr(self,"distance_fusion",0.)
        if use_upper or fusion:
            if fusion:
                atom,degree,e,types,u,v,distances=self.forward_upper(x,q,mask,factor_sum=factor_sum,
                    pair_chunk_size=pair_chunk_size,return_distance=True)
                # log P(d=1)/(1-P(d=1)), without saturated probabilities.
                distance_logit=distances[...,0]-torch.logsumexp(distances[...,1:],dim=-1)
                e=(1-fusion)*e+fusion*distance_logit
            else:
                atom,degree,e,types,u,v=self.forward_upper(x,q,mask,factor_sum=factor_sum,pair_chunk_size=pair_chunk_size)
            valid=mask.index_select(1,u)&mask.index_select(1,v)
            p=e.sigmoid().masked_fill(~valid,0.)
            bt=types.softmax(-1);pair=torch.cat([(1-p)[...,None],p[...,None]*bt],-1)
            full=pair.new_zeros((x.shape[0],x.shape[1],x.shape[1],pair.shape[-1]));full[...,0]=1
            full[:,u,v]=pair;full[:,v,u]=pair
        else:
            atom,degree,e,types=self(x,q,mask)
            p=e.sigmoid();valid=mask[:,:,None]&mask[:,None,:]
            valid&=~torch.eye(x.shape[1],dtype=torch.bool,device=x.device)[None]
            p=p.masked_fill(~valid,0.)
            bt=types.softmax(-1);full=torch.cat([(1-p)[...,None],p[...,None]*bt],-1)
        d=degree.softmax(-1)
        expected=(d*torch.arange(d.shape[-1],device=d.device,dtype=d.dtype)).sum(-1)
        return atom.softmax(-1),expected,full

def typed_loss_dense(model,x,q,mask,atoms,adj,*,consistency_weight=.2):
    """Original loss, retained as a reference for equivalence and scaling tests."""
    h=model.node_context(x,q,mask)
    pair_features=model.pair_context(h[:,:,None,:],h[:,None,:,:])
    atom,degree,e,types=model.atom(h),model.degree(h),model.edge_exist(pair_features).squeeze(-1),model.edge_type(pair_features)
    pair=mask[:,:,None]&mask[:,None,:]&torch.triu(torch.ones_like(adj,dtype=torch.bool),1)
    bonded=pair&(adj>0)
    deg=(adj>0).sum(-1).clamp(max=model.max_degree)
    a=F.cross_entropy(atom[mask],atoms[mask])
    d=F.cross_entropy(degree[mask],deg[mask].long())
    existence=F.binary_cross_entropy_with_logits(e[pair],(adj[pair]>0).float())
    bond=F.cross_entropy(types[bonded],adj[bonded].long()-1) if bonded.any() else e.new_zeros(())
    valid=mask[:,:,None]&mask[:,None,:]&~torch.eye(x.shape[1],dtype=torch.bool,device=x.device)[None]
    p=e.sigmoid()*valid
    expected_degree=(degree.softmax(-1)*torch.arange(degree.shape[-1],device=x.device)).sum(-1)
    degree_agreement=F.smooth_l1_loss(p.sum(-1)[mask],expected_degree[mask])
    count_agreement=F.smooth_l1_loss(p.sum((1,2))/2/mask.sum(1),(adj>0).sum((1,2))/2/mask.sum(1))
    total=a+d+existence+bond+consistency_weight*(degree_agreement+count_agreement)
    distance_weight=getattr(model,"pair_distance_weight",0.)
    if distance_weight:
        # The dense reference evaluates the same active unordered pairs.
        distance_logits=model.distance_classifier(pair_features)
        target=capped_shortest_path_classes(adj,mask,model.max_pair_distance)
        if pair.any():
            total=total+distance_weight*F.cross_entropy(distance_logits[pair],target[pair])
    return total

@torch.no_grad()
def capped_shortest_path_classes(adj,mask,max_distance):
    """Classes 0..D-1 encode distances 1..D; class D is farther/disconnected.

    Compute bounded reachability in B*N*N tensors; no graph order assumptions.
    Padded and diagonal positions are ignored by the caller.
    """
    n=adj.shape[1]
    valid=mask[:,:,None]&mask[:,None,:]
    edge=(adj>0)&valid
    reach=torch.eye(n,device=adj.device,dtype=torch.bool)[None]&valid
    target=torch.full_like(adj,max_distance,dtype=torch.long)
    adjacency=edge.to(torch.float32)
    for distance in range(1,max_distance+1):
        extended=(reach.to(torch.float32)@adjacency)>0
        new=extended&~reach&valid
        target=torch.where(new,distance-1,target)
        reach=reach|extended
    return target


def typed_loss(model,x,q,mask,atoms,adj,*,consistency_weight=.2,factor_sum=False,pair_chunk_size=None):
    """Exact unordered-pair realization objective without doubled pair activations.

    Pair features are symmetric. The existence and bond losses use only one
    triangle; the degree consistency term sums each score at both endpoints.
    Masked reductions avoid dynamic compaction/synchronization on accelerators.
    """
    distance_weight=getattr(model,"pair_distance_weight",0.)
    if distance_weight:
        atom,degree,e,types,u,v,distance_logits=model.forward_upper(
            x,q,mask,factor_sum=factor_sum,pair_chunk_size=pair_chunk_size,return_distance=True)
    else:
        atom,degree,e,types,u,v=model.forward_upper(x,q,mask,factor_sum=factor_sum,pair_chunk_size=pair_chunk_size)
    active=mask.index_select(1,u)&mask.index_select(1,v)
    target=adj[:,u,v]
    bonded=active&(target>0)
    deg=(adj>0).sum(-1).clamp(max=model.max_degree)
    def mean_valid(loss,valid):
        return (loss*valid).sum()/valid.sum().clamp_min(1)
    a=mean_valid(F.cross_entropy(atom.transpose(1,2),torch.where(mask,atoms,0),reduction='none'),mask)
    d=mean_valid(F.cross_entropy(degree.transpose(1,2),deg.long(),reduction='none'),mask)
    existence=mean_valid(F.binary_cross_entropy_with_logits(e,(target>0).to(e.dtype),reduction='none'),active)
    bond=mean_valid(F.cross_entropy(types.transpose(1,2),torch.where(bonded,target-1,0).long(),reduction='none'),bonded)
    p=e.sigmoid()*active
    sums=p.new_zeros(x.shape[:2]).index_add(1,u,p).index_add(1,v,p)
    expected_degree=(degree.softmax(-1)*torch.arange(degree.shape[-1],device=x.device)).sum(-1)
    degree_agreement=mean_valid(F.smooth_l1_loss(sums,expected_degree,reduction='none'),mask)
    count_agreement=F.smooth_l1_loss(p.sum(1)/mask.sum(1),(adj>0).sum((1,2))/2/mask.sum(1))
    total=a+d+existence+bond+consistency_weight*(degree_agreement+count_agreement)
    if distance_weight:
        target_distance=capped_shortest_path_classes(adj,mask,model.max_pair_distance)[:,u,v]
        distance_loss=mean_valid(F.cross_entropy(distance_logits.transpose(1,2),target_distance,reduction='none'),active)
        total=total+distance_weight*distance_loss
    return total
