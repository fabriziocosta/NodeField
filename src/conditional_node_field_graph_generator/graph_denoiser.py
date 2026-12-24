"""Generic conditional graph denoising from actual re-embedded node vectors.

Current node and edge categories are opaque IDs. Typed message passing and
permutation-equivariant global attention predict a corrected graph. No
condition-specific topology or grammar rule is defined by this module.
"""
import torch
from torch import nn
from torch.nn import functional as F

class ConditionalGraphDenoiser(nn.Module):
    def __init__(self,node_dim,condition_dim,n_labels,n_edge_types,width=96,layers=3,heads=4,max_degree=12):
        super().__init__();self.config=dict(node_dim=node_dim,condition_dim=condition_dim,n_labels=n_labels,n_edge_types=n_edge_types,width=width,layers=layers,heads=heads,max_degree=max_degree)
        self.n_labels=n_labels;self.n_edge_types=n_edge_types;self.max_degree=max_degree
        self.register_buffer('x_mean',torch.zeros(node_dim));self.register_buffer('x_std',torch.ones(node_dim));self.register_buffer('q_mean',torch.zeros(condition_dim));self.register_buffer('q_std',torch.ones(condition_dim))
        self.label=nn.Embedding(n_labels,width//2);self.node=nn.Linear(node_dim+width//2+1,width);self.condition=nn.Sequential(nn.Linear(condition_dim,width),nn.GELU(),nn.Linear(width,width))
        self.messages=nn.ModuleList(nn.ModuleList(nn.Linear(width,width,bias=False) for _ in range(n_edge_types)) for _ in range(layers))
        self.norms=nn.ModuleList(nn.LayerNorm(width) for _ in range(layers));self.attentions=nn.ModuleList(nn.TransformerEncoderLayer(width,heads,2*width,dropout=.05,batch_first=True,norm_first=True,activation='gelu') for _ in range(layers))
        self.node_label=nn.Linear(width,n_labels);self.degree=nn.Linear(width,max_degree+1)
        self.pair=nn.Sequential(nn.Linear(3*width+n_edge_types+1,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,n_edge_types+1))
    def fit_normalizers(self,x,mask,q):
        with torch.no_grad():self.x_mean.copy_(x[mask].mean(0));self.x_std.copy_(x[mask].std(0,unbiased=False).clamp_min(.02));self.q_mean.copy_(q.mean(0));self.q_std.copy_(q.std(0,unbiased=False).clamp_min(.01))
        return self
    def forward(self,x,mask,q,labels,adj):
        degree=(adj>0).sum(-1,keepdim=True).to(x.dtype);m=mask[...,None]
        h=self.node(torch.cat((torch.where(m,(x-self.x_mean)/self.x_std,0.),self.label(labels),degree/self.max_degree),-1))+self.condition((q-self.q_mean)/self.q_std)[:,None]
        denom=degree.clamp_min(1)
        edge_masks=[(adj==k).to(h.dtype) for k in range(1,self.n_edge_types+1)]
        for messages,norm,attn in zip(self.messages,self.norms,self.attentions):
            agg=sum(torch.bmm(a,proj(h*m)) for a,proj in zip(edge_masks,messages))/denom;h=attn(norm(h+agg),src_key_padding_mask=~mask)
        u,v=torch.triu_indices(x.shape[1],x.shape[1],1,device=x.device);a,b=h[:,u],h[:,v];edge=self.pair(torch.cat((a+b,(a-b).abs(),a*b,F.one_hot(adj[:,u,v].long(),self.n_edge_types+1).to(h.dtype)),dim=-1))
        return self.node_label(h),self.degree(h),edge,u,v
    @torch.no_grad()
    def predict(self,x,mask,q,labels,adj):
        atoms,degree,edge,u,v=self(x,mask,q,labels,adj);proba=edge.softmax(-1);valid=mask[:,u]&mask[:,v];proba=torch.where(valid[...,None],proba,F.one_hot(torch.zeros_like(valid,dtype=torch.long),self.n_edge_types+1).to(proba.dtype));full=proba.new_zeros((len(x),x.shape[1],x.shape[1],self.n_edge_types+1));full[...,0]=1;full[:,u,v]=proba;full[:,v,u]=proba
        d=(degree.softmax(-1)*torch.arange(degree.shape[-1],device=x.device)).sum(-1)
        return atoms.softmax(-1),d,full

def denoising_loss(model,x,mask,q,labels,adj,target_labels,target_adj,*,edit_weight=1.):
    label,degree,edge,u,v=model(x,mask,q,labels,adj);valid=mask[:,u]&mask[:,v];target=target_adj[:,u,v].long();positive=valid&(target>0);negative=valid&~positive
    # Optional edit-aware weighting prevents sparse teacher corrections from
    # being drowned by the millions of unchanged absent pair targets. No
    # graph-specific condition or target structure is imposed at inference.
    if edit_weight<1:raise ValueError('edit_weight must be >=1')
    mean=lambda a,m:(a*m).sum()/m.sum().clamp_min(1)
    label_w=1+(edit_weight-1)*(labels!=target_labels).float()
    degree_w=1+(edit_weight-1)*((adj>0).sum(-1)!=(target_adj>0).sum(-1)).float()
    n=mean(F.cross_entropy(label.transpose(1,2),target_labels,reduction='none'),mask*label_w);d=mean(F.cross_entropy(degree.transpose(1,2),(target_adj>0).sum(-1).clamp_max(model.max_degree).long(),reduction='none'),mask*degree_w)
    existence=edge[...,1:].logsumexp(-1)-edge[...,0];loss=F.binary_cross_entropy_with_logits(existence,(target>0).float(),reduction='none');exist_w=1+(edit_weight-1)*((adj[:,u,v]>0)!=(target>0)).float();e=.5*(mean(loss,positive*exist_w)+mean(loss,negative*exist_w))
    type_w=1+(edit_weight-1)*(adj[:,u,v]!=target).float();t=mean(F.cross_entropy(edge[...,1:].transpose(1,2),(target-1).clamp_min(0),reduction='none'),positive*type_w)
    return n+d+e+t,dict(label=n,degree=d,existence=e,edge_type=t)
