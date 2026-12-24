"""Joint atom-label and typed-adjacency decoding with exact graph invariants.

Instead of committing to separate node label assignments before deciding
edges, optimize them together in one integer linear program. This lets
valence, connectivity and predicted topology resolve conflicts in node
labels. Atom/bond inventories may be soft or hard; the raw NSPPK node and
edge counts are always exact. A domain validator rejects unrealizable
chemistry without access to the original target graph.
"""
from __future__ import annotations
import time,warnings
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from conditional_node_field_graph_generator.domains.molecular_features import ELEMENTS,MAX_VALENCE
from conditional_node_field_graph_generator.experiments.run_molecular_nsppk_conditioning import molecule

def solve_joint_typed_graph(atom_prob,pair_prob,degree_target,edge_count,atom_prior,bond_prior,
                            *,hard_atom_inventory=False,time_limit=8.,atom_weight=1.,edge_weight=1.,
                            degree_weight=.75,atom_prior_weight=1.5,bond_prior_weight=.75):
    p=np.asarray(atom_prob,float);n,A=p.shape
    if A!=len(ELEMENTS) or n<2 or not np.isfinite(p).all():raise ValueError("Invalid atom probabilities.")
    u,v=np.triu_indices(n,1);m=len(u);pedge=np.asarray(pair_prob,float)
    if pedge.shape!=(m,4) or not np.isfinite(pedge).all():raise ValueError("Invalid typed pair probabilities.")
    E=int(edge_count)
    if E!=edge_count or not n-1<=E<=m:raise ValueError("Invalid exact edge count.")
    inventory=np.asarray(atom_prior,float);bond=np.asarray(bond_prior,float)
    if inventory.shape!=(A,) or bond.shape!=(3,) or np.any(inventory<0) or np.any(bond<0):
        raise ValueError("Invalid atom/bond priors.")
    if hard_atom_inventory and (not np.allclose(inventory,np.rint(inventory)) or inventory.sum()!=n):
        raise ValueError("Hard atom inventory must be integer and sum to node count.")
    deg=np.asarray(degree_target,float)
    if deg.shape!=(n,) or not np.isfinite(deg).all():raise ValueError("Invalid degree prior.")
    X=np.arange(n*A).reshape(n,A);Y=np.arange(n*A,n*A+3*m).reshape(m,3)
    d0=n*A+3*m;a0=d0+n;b0=a0+A;dim=b0+3
    c=np.r_[-atom_weight*np.log(np.maximum(p,1e-8)).ravel(),
            -edge_weight*(np.log(np.maximum(pedge[:,1:],1e-8))-np.log(np.maximum(pedge[:,:1],1e-8))).ravel(),
            np.full(n,degree_weight),np.full(A,atom_prior_weight),np.full(3,bond_prior_weight)]
    constraints=[]
    def add(ids,values,low,high):constraints.append((np.asarray(ids,int),np.asarray(values,float),low,high))
    def abs_slack(ids,target,slack):
        add(np.r_[ids,slack],np.r_[np.ones(len(ids)),-1.],-np.inf,target)
        add(np.r_[ids,slack],np.r_[np.ones(len(ids)),1.],target,np.inf)
    for i in range(n):
        add(X[i],np.ones(A),1,1)
        incident=Y[(u==i)|(v==i)].ravel()
        # A chosen node label determines its allowed total bond order.
        add(np.r_[incident,X[i]],np.r_[np.tile([1,2,3],len(incident)//3),-MAX_VALENCE],-np.inf,0)
        add(incident,np.ones(len(incident)),1,np.inf)
        abs_slack(incident,float(np.clip(deg[i],1,MAX_VALENCE.max())),d0+i)
    for row in Y:add(row,np.ones(3),0,1)
    add(Y.ravel(),np.ones(3*m),E,E)
    for a in range(A):
        if hard_atom_inventory:add(X[:,a],np.ones(n),inventory[a],inventory[a])
        else:abs_slack(X[:,a],inventory[a],a0+a)
    for b in range(3):abs_slack(Y[:,b],bond[b],b0+b)
    start=time.perf_counter()
    for _ in range(20):
        left=time_limit-(time.perf_counter()-start)
        if left<=0:break
        rr=[];cc=[];vv=[];lo=[];hi=[]
        for row,(idx,val,lower,upper) in enumerate(constraints):
            rr.extend([row]*len(idx));cc.extend(idx);vv.extend(val);lo.append(lower);hi.append(upper)
        mat=coo_matrix((vv,(rr,cc)),shape=(len(constraints),dim)).tocsr()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected*")
            res=milp(c,integrality=np.r_[np.ones(d0),np.zeros(dim-d0)],
                bounds=Bounds(np.zeros(dim),np.r_[np.ones(d0),np.full(dim-d0,max(n*n,25))]),
                constraints=LinearConstraint(mat,lo,hi),options={"time_limit":left,"mip_rel_gap":.025,"threads":1})
        if res.x is None:break
        binary=res.x[:d0]
        if np.max(np.abs(binary-np.rint(binary)))>1e-5:break
        x=np.rint(binary[:n*A]).reshape(n,A);y=np.rint(binary[n*A:]).reshape(m,3)
        if not np.all(x.sum(1)==1):break
        atoms=x.argmax(1).astype(int);adj=np.zeros((n,n),np.int8)
        adj[u,v]=(y@np.array([1,2,3])).astype(np.int8);adj[v,u]=adj[u,v]
        components,ids=connected_components(adj>0,directed=False)
        if components>1:
            for k in range(components):
                cut=Y[(ids[u]==k)^(ids[v]==k)].ravel()
                add(cut,np.ones(len(cut)),1,np.inf)
            continue
        if np.count_nonzero(np.triu(adj,1))!=E:break
        if molecule(atoms,adj) is not None:return atoms,adj
        chosen=np.r_[X[x.astype(bool)],Y[y.astype(bool)]]
        add(chosen,np.ones(len(chosen)),0,len(chosen)-1)
    return p.argmax(1).astype(int),None
