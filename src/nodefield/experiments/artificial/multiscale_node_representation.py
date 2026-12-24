"""Train-fitted multiscale node NSPPK representation used in both domains.

Local NodeNSPPK plus unweighted root-level NSPPK features. The latter can
support an additive sum goal in domains where such a goal is supplied, but
this representation does not itself impose a sum or any graph condition.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import vstack
from conditional_node_field_graph_generator.nsppk_features import fast_local_and_root_rows,fast_root_rows

def discrete_string_graph(g):
    if all(isinstance(d['label'],str) for _,d in g.nodes(data=True)) and all(isinstance(d['label'],str) for _,_,d in g.edges(data=True)):return g
    h=g.copy()
    for _,d in h.nodes(data=True):d['label']=str(d['label'])
    for _,_,d in h.edges(data=True):d['label']=str(d['label'])
    return h

class MultiscaleNodeRepresentation:
    def __init__(self,local,root_svd,root_scaler):
        self.local=local;self.root_svd=root_svd;self.root_scaler=root_scaler

    def encode(self,graphs):
        graphs=[discrete_string_graph(g) for g in graphs]
        l,r=fast_local_and_root_rows(graphs,pair_batch=True)
        ls=self.local['scaler'].transform(self.local['svd'].transform(vstack(l))).astype(np.float32)
        rs=self.root_scaler.transform(self.root_svd.transform(vstack(r))).astype(np.float32)
        result=np.concatenate([ls,rs],axis=-1);ends=np.cumsum([len(g) for g in graphs])
        return np.split(result,ends[:-1])
