"""Root-residual targeted graph re-encoding for NSPPK inversion.

The exact root decomposition of the graph descriptor enables a new move
priority: nodes contributing overrepresented coordinates have large
residual responsibility. The search edits their incident edges first,
while retaining uniform exploration, exact edge count, chemistry validity
and the same graph-level NSPPK/feasibility objective. A second matched
objective also uses square-root count distance to downweight common bins.
"""
from __future__ import annotations
import numpy as np
from conditional_node_field_graph_generator.reencoding import (
    GraphConstraints,GraphReencoder,RewireMoves,SearchConfig,ScoredState,ObjectiveEvaluation)
from conditional_node_field_graph_generator.domains.molecular_additive_nsppk import StructuralRootKernel
from conditional_node_field_graph_generator.domains.molecular_features import typed_graph
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule,GRAPH_WEIGHT,FEASIBILITY_WEIGHT

class RootResidualObjective:
    def __init__(self,atoms,q,gen,*,sqrt_weight=0.,targeting=True,node_prior=None,node_weight=0.):
        self.atoms=np.asarray(atoms,int);self.q=np.asarray(q,float).ravel();self.gen=gen
        if not np.isfinite(self.q).all() or np.any(self.q<0):raise ValueError("Expected nonnegative finite raw NSPPK count vector.")
        self.norm2=float(np.square(self.q).sum());self.sqrt=np.sqrt(self.q)
        self.sqrt_norm2=float(np.square(self.sqrt).sum())
        if self.norm2<=0 or sqrt_weight<0 or node_weight<0:raise ValueError("Invalid graph objective.")
        self.root_kernel=StructuralRootKernel()
        self.sqrt_weight=float(sqrt_weight);self.targeting=bool(targeting);self.node_prior=node_prior;self.node_weight=float(node_weight)
    def evaluate(self,matrices):
        gs=[typed_graph(self.atoms,a) for a in matrices];roots=self.root_kernel.transform(gs)
        v=np.stack([np.asarray(r.sum(0)).ravel() for r in roots])
        delta=v-self.q[None,:]
        graph=.5*GRAPH_WEIGHT*(delta*delta).sum(1)/self.norm2
        sqrt_delta=np.sqrt(np.maximum(v,0))-self.sqrt[None,:]
        sqrt_term=self.sqrt_weight*(sqrt_delta*sqrt_delta).sum(1)/self.sqrt_norm2
        feas=FEASIBILITY_WEIGHT*np.asarray(self.gen.violations(self.atoms,matrices))/len(self.atoms)
        node_term=np.zeros(len(matrices));node_local=None
        if self.node_weight and self.node_prior is not None:
            # Same node-coordinate system as the fitted original decoder.
            values=self.gen.r.encode_batch(self.atoms,matrices,graph=False)[0]
            from scipy.optimize import linear_sum_assignment
            node_local=[]
            for i,x in enumerate(values):
                cost=((x[:,None]-self.node_prior[None,:])**2).mean(-1)
                cost[self.atoms[:,None]!=self.atoms[None,:]]=1e9
                a,b=linear_sum_assignment(cost);errors=np.zeros(len(self.atoms));errors[a]=cost[a,b]
                node_local.append(errors);node_term[i]=self.node_weight*errors.mean()
        out=[]
        for k,a in enumerate(matrices):
            # Positive responsibility for overrepresented raw NSPPK bins.
            # This is a *move priority*, not an extra term in the objective.
            local=np.asarray(roots[k]@np.maximum(delta[k],0.)).ravel()/self.norm2
            if not self.targeting:local=np.zeros_like(local)
            if node_local is not None:
                local=local/max(float(local.max()),1e-12)+node_local[k]/max(float(node_local[k].max()),1e-12)
            parts=dict(graph=float(graph[k]),sqrt=float(sqrt_term[k]),feasibility=float(feas[k]),node=float(node_term[k]))
            out.append(ObjectiveEvaluation(ScoredState(np.array(a,copy=True),sum(parts.values()),local,parts)))
        return out

def root_targeted_refine(gen,atoms,a,q,budget,seed,*,sqrt_weight=0.,targeting=True,node_prior=None,node_weight=0.):
    objective=RootResidualObjective(atoms,q,gen,sqrt_weight=sqrt_weight,targeting=targeting,node_prior=node_prior,node_weight=node_weight)
    constraints=GraphConstraints(a,preserve_edge_labels=False,enforce_connectivity=True,
                                 validity=lambda x:molecule(atoms,x) is not None)
    moves=RewireMoves(targeting=targeting,exploration_fraction=.30,relabel_values=(1,2,3))
    config=SearchConfig(max_evaluations=budget,max_iterations=30,beam_width=2,batch_size=32,neighbors_per_state=32,seed=seed)
    result=GraphReencoder(objective,moves=moves,config=config).search(a,constraints=constraints)
    return result.adjacency,result.evaluated
