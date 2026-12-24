"""Joint set generator with optional learned, arbitrary slot-type populations."""
from __future__ import annotations
import torch
from torch import nn
from nodefield.generation.joint_set import ConditionalJointSet

class InventoryConditionalJointSet(nn.Module):
    def __init__(self,capacity,q_scale,node_dim=32,width=96,layers=3,heads=4,dropout=.05,n_types=1):
        super().__init__()
        self.config=dict(capacity=int(capacity),q_scale=list(q_scale),node_dim=int(node_dim),width=int(width),
                         layers=int(layers),heads=int(heads),dropout=float(dropout),n_types=int(n_types))
        self.capacity=int(capacity);self.node_dim=int(node_dim);self.n_types=int(n_types)
        self.motif_slots=False  # no hand-coded motif prior
        self.learned_inventory_slots=True
        self.register_buffer('q_scale',torch.as_tensor(q_scale,dtype=torch.float32))
        self.set_model=ConditionalJointSet(len(q_scale),node_dim,capacity=capacity,width=width,layers=layers,
                                           heads=heads,dropout=dropout,n_types=n_types)
    def forward(self,q,n,e,counts,slots):
        q=q/self.q_scale
        z,m=self.set_model(q,None,n,e,counts,slots)
        return z,m,q.new_zeros((len(q),0))
