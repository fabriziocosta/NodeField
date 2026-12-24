"""Conditioned equivariant typed graph reconstruction from a set of node vectors.

A joint transformer sees every node vector and the original raw NSPPK vector.
Separate edge-existence and bond-type heads model topology and bond semantics
without conflating rare bonds with the much larger absent-pair class. Train
on clean node embeddings or proposal-aligned corruptions. All counts and
chemical constraints used at inference are inferred from the query.
"""
from __future__ import annotations
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import MaxAbsScaler
from scripts.molecular_nsppk_features import ELEMENTS

class TypedGraphHead(nn.Module):
    def __init__(self,node_dim,condition_dim,hidden_dim=96,layers=3,heads=4,max_degree=6,n_labels=len(ELEMENTS)):
        super().__init__()
        self.node_dim=node_dim;self.condition_dim=condition_dim;self.max_degree=max_degree;self.n_labels=n_labels
        self.node=nn.Linear(node_dim,hidden_dim)
        self.condition=nn.Sequential(nn.Linear(condition_dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim))
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,2*hidden_dim,dropout=.05,
                                         activation="gelu",batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        dim=hidden_dim+node_dim
        self.atom=nn.Sequential(nn.Linear(dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,n_labels))
        self.degree=nn.Sequential(nn.Linear(dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,max_degree+1))
        self.edge=nn.Sequential(nn.Linear(3*dim,hidden_dim),nn.GELU(),nn.Linear(hidden_dim,hidden_dim),nn.GELU())
        self.edge_exist=nn.Linear(hidden_dim,1);self.edge_type=nn.Linear(hidden_dim,3)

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

    def forward_upper(self,x,q,mask,*,factor_sum=False,pair_chunk_size=None):
        """Evaluate each undirected pair once; diagonal is never an edge.

        The optional factored first linear layer moves the symmetric sum
        term into an O(N) preprojection. For large graphs an optional pair
        chunk/checkpoint bounds retained pair-MLP activations during training.
        Neither option changes pair scores, learned parameters, or gradients
        (up to ordinary floating-point rounding).
        """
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
            return self.edge_exist(pair).squeeze(-1),self.edge_type(pair)
        if pair_chunk_size and len(u)>pair_chunk_size:
            from torch.utils.checkpoint import checkpoint
            # Use non-reentrant checkpointing only during gradient learning;
            # for inference simple chunks avoid a huge temporary allocation.
            results=[]
            for start in range(0,len(u),pair_chunk_size):
                i,j=u[start:start+pair_chunk_size],v[start:start+pair_chunk_size]
                if torch.is_grad_enabled():results.append(checkpoint(score,h,i,j,use_reentrant=False,preserve_rng_state=False))
                else:results.append(score(h,i,j))
            exist,types=(torch.cat(t,dim=1) for t in zip(*results))
        else:exist,types=score(h,u,v)
        return self.atom(h),self.degree(h),exist,types,u,v

    @torch.no_grad()
    def predict(self,x,q,mask,*,use_upper=True,factor_sum=False,pair_chunk_size=None):
        """Dense symmetric probabilities, optionally computed once per pair.

        Public shapes, masking and bond probabilities are unchanged; the
        optimized route avoids duplicating the expensive feature MLP, and
        only scatters the final four probabilities into a dense tensor.
        """
        self.eval()
        if use_upper:
            atom,degree,e,types,u,v=self.forward_upper(x,q,mask,factor_sum=factor_sum,pair_chunk_size=pair_chunk_size)
            valid=mask.index_select(1,u)&mask.index_select(1,v)
            p=e.sigmoid().masked_fill(~valid,0.)
            bt=types.softmax(-1);pair=torch.cat([(1-p)[...,None],p[...,None]*bt],-1)
            full=pair.new_zeros((x.shape[0],x.shape[1],x.shape[1],4));full[...,0]=1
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
    atom,degree,e,types=model(x,q,mask)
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
    return a+d+existence+bond+consistency_weight*(degree_agreement+count_agreement)

def typed_loss(model,x,q,mask,atoms,adj,*,consistency_weight=.2,factor_sum=False,pair_chunk_size=None):
    """Exact unordered-pair realization objective without doubled pair activations.

    Pair features are symmetric. The existence and bond losses use only one
    triangle; the degree consistency term sums each score at both endpoints.
    Masked reductions avoid dynamic compaction/synchronization on accelerators.
    """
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
    return a+d+existence+bond+consistency_weight*(degree_agreement+count_agreement)

def prepare_training(graph_generator,proposal,raw_features,cases,graphs,seed=914,
                     joint_score_model=None,refined_steps=(),additive_indices=None):
    f=graph_generator.conditional_node_generator_model
    raw,cond=graph_generator.encode(graphs);cap=f.model.number_of_rows_per_example
    n=np.asarray(cond.node_counts,int);x=f._build_padded_node_array(raw,cap)
    x,c=f._transform_data(x,f._compose_condition_array(cond));x=x.astype(np.float32);c=c.astype(np.float32)
    mask=np.arange(cap)[None]<n[:,None]
    q_raw=raw_features.graph_rows(cases)
    q_scale=MaxAbsScaler().fit(q_raw)
    q=q_scale.transform(q_raw).toarray().astype(np.float32)
    device=next(f.model.parameters()).device;rng=torch.Generator().manual_seed(seed)
    proposed=[];refined={s:[] for s in refined_steps}
    for start in range(0,len(x),128):
        sl=slice(start,start+128)
        cb=torch.as_tensor(c[sl],device=device)
        z=proposal.sample(cb,n[sl],capacity=cap,generator=rng)
        proposed.append(z.embeddings.detach().cpu().numpy())
        if refined_steps:
            opts={}
            if additive_indices is not None:
                ix=np.asarray(additive_indices,int)
                # Exact sum in training coordinates. This is the same
                # additive condition that will be derived from the original
                # graph descriptor at inference.
                goal=(x[sl][:,:,ix]*mask[sl][...,None]).sum(1)
                opts=dict(additive_feature_indices=ix,additive_sum_target=goal)
            for steps in refined_steps:
                generated=f.model.generate(cb,total_steps=steps,initial_embeddings=z.embeddings,
                    initial_node_mask=z.presence_mask,refinement_step_size=.01,
                    joint_score_model=joint_score_model,**opts)
                refined[steps].append(generated.detach().cpu().numpy())
    proposals=[np.concatenate(proposed)]+[np.concatenate(refined[s]) for s in refined_steps]
    aligned=[];all_labels=[];all_adj=[]
    for proposed in proposals:
        xa=np.zeros_like(x);labels=np.zeros(mask.shape,np.int64);adj=np.zeros((len(x),cap,cap),np.int64)
        for i,count in enumerate(n):
            cost=((proposed[i,:count,None]-x[i,None,:count])**2).mean(-1)
            row,col=linear_sum_assignment(cost);perm=col[np.argsort(row)]
            xa[i,:count]=x[i,perm];labels[i,:count]=cases[i].atoms[perm]
            adj[i,:count,:count]=cases[i].adjacency[np.ix_(perm,perm)]
        aligned.append(xa);all_labels.append(labels);all_adj.append(adj)
    k=len(proposals)
    return tuple(torch.as_tensor(t) for t in (np.concatenate(aligned),np.concatenate(proposals),
        np.tile(q,(k,1)),np.tile(mask,(k,1)),np.concatenate(all_labels),np.concatenate(all_adj))),q_scale

def fit_typed_decoder(training,*,device,steps=1500,batch_size=64,seed=914,proposal_fraction=.0,hidden_dim=96,layers=3):
    x,z,q,p,a,adj=training
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=TypedGraphHead(x.shape[-1],q.shape[-1],hidden_dim,layers).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015)
    rng=torch.Generator().manual_seed(seed+1);torch.manual_seed(seed+2)
    losses=[];model.train()
    for step in range(steps):
        ix=torch.randint(len(x),(batch_size,),generator=rng)
        clean=x[ix].to(device);proposal=z[ix].to(device);qb=q[ix].to(device)
        mask=p[ix].to(device);atoms=a[ix].to(device);edges=adj[ix].to(device)
        mix=(torch.rand((len(ix),1,1),generator=rng)<proposal_fraction).to(device)
        t=(.2+.8*torch.rand((len(ix),1,1),generator=rng)).to(device)
        noise=.035*torch.randn_like(clean)
        inp=torch.where(mix,clean+t*(proposal-clean)+noise,clean+noise)
        loss=typed_loss(model,inp,qb,mask,atoms,edges)
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step+1)%500==0:print(f"Typed decoder {proposal_fraction:.2f}: {step+1}/{steps}, loss {np.mean(losses[-100:]):.4f}",flush=True)
    return model.eval(),losses

def predict_typed(model,q_scale,batch,field,q_raw):
    """Run typed decoder on the exact same generated node set as another head."""
    mask=np.asarray(batch.node_presence_mask,bool)
    x=np.zeros((*mask.shape,model.node_dim),np.float32)
    for i,m in enumerate(mask):
        if m.any():x[i,m]=field.x_scaler.transform(np.asarray(batch.node_embeddings_list[i])).astype(np.float32)
    q=q_scale.transform(q_raw).astype(np.float32)
    device=next(model.parameters()).device
    # Each batch supplied here has a learned, positive population.
    if not mask.any(1).all():raise ValueError("Typed head requires a nonempty predicted population.")
    out=model.predict(torch.as_tensor(x,device=device),torch.as_tensor(q,device=device),torch.as_tensor(mask,device=device))
    return tuple(t.detach().cpu().numpy() for t in out)
