"""Vector-only molecular generation with scaffold-held-out learning curves.

The generative request is a graph-level NSPPK vector, never a molecule, size,
atom inventory, bond inventory, node embeddings, scaffold, or branch count.
Known-node-embedding inversion is a separately labelled diagnostic.
"""
from __future__ import annotations

import argparse
from copy import copy
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message=r"(divide by zero|overflow|invalid value) encountered in matmul")

import numpy as np
import pandas as pd
import torch
import networkx as nx
from joblib import Parallel, delayed, parallel_config
from scipy.sparse import vstack,lil_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import Bounds,LinearConstraint,milp,linear_sum_assignment
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler,normalize
from threadpoolctl import threadpool_limits
from rdkit import Chem,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from scripts.run_molecular_reencoding import FP,fingerprint_similarity
from scripts.molecular_nsppk_features import typed_graph,encode_chunk,ELEMENTS,MAX_VALENCE
from conditional_node_field_graph_generator.conditional_mixture_proposal import (
    ConditionalMixtureProposal,fit_mixture_proposal)
from conditional_node_field_graph_generator.reencoding import reencode_adjacency

DEFAULT_SOURCE=Path("notebooks/datasets/zinc/zinc_250k-max-nodes-20.csv")
DEFAULT_OUT=Path(".artifacts/molecular_nsppk_conditioning")
GRAPH_KERNEL=dict(radius=2,distance=4,connector=1,nbits=11,dense=False,parallel=False)
NODE_KERNEL=dict(radius=1,distance=2,connector=0,nbits=10,dense=False,parallel=False)
GRAPH_WEIGHT=4.0
FEASIBILITY_WEIGHT=.25



BOND_TYPES={1:Chem.BondType.SINGLE,2:Chem.BondType.DOUBLE,3:Chem.BondType.TRIPLE}


@dataclass
class MoleculeCase:
    smiles:str
    atoms:np.ndarray
    adjacency:np.ndarray


def molecule(atoms,a,*,allow_aromatic=True):
    """Hard universal domain constraints; no target-specific inventory."""
    if a is None or np.any(a.sum(1)>MAX_VALENCE[atoms]):return None
    try:
        rw=Chem.RWMol()
        for t in atoms:rw.AddAtom(Chem.Atom(ELEMENTS[int(t)]))
        for i,j in zip(*np.where(np.triu(a,1))):rw.AddBond(int(i),int(j),BOND_TYPES[int(a[i,j])])
        mol=rw.GetMol()
        with rdBase.BlockLogs():Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol))!=1:return None
        if any(x.GetFormalCharge() or x.GetNumRadicalElectrons() or
               (x.GetIsAromatic() and not allow_aromatic) for x in mol.GetAtoms()):return None
        return mol
    except (ValueError,RuntimeError,KeyError):return None


def case_from_mol(mol,min_size=6,max_size=20,*,allow_aromatic=True):
    if mol is None or not min_size<=mol.GetNumAtoms()<=max_size or len(Chem.GetMolFrags(mol))!=1:return None
    if any(x.GetSymbol() not in ELEMENTS or x.GetFormalCharge() or x.GetNumRadicalElectrons() or x.GetIsotope()
           for x in mol.GetAtoms()):return None
    canonical=Chem.MolToSmiles(mol,isomericSmiles=False)
    mol=Chem.MolFromSmiles(canonical)
    if mol is None:return None
    try:Chem.Kekulize(mol,clearAromaticFlags=True)
    except (ValueError,RuntimeError):return None
    atoms=np.array([ELEMENTS.index(x.GetSymbol()) for x in mol.GetAtoms()],dtype=int)
    a=np.zeros((len(atoms),len(atoms)),np.int8)
    for bond in mol.GetBonds():
        order=int(bond.GetBondTypeAsDouble())
        if order not in BOND_TYPES:return None
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();a[i,j]=a[j,i]=order
    rebuilt=molecule(atoms,a,allow_aromatic=allow_aromatic)
    if rebuilt is None or Chem.MolToSmiles(rebuilt,isomericSmiles=False)!=canonical:return None
    return MoleculeCase(canonical,atoms,a)


def write_json_gz(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)


def read_json_gz(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def parse_case(smiles):
    with rdBase.BlockLogs():
        mol=Chem.MolFromSmiles(str(smiles).strip())
        return case_from_mol(mol,min_size=6,max_size=20,allow_aromatic=True)


def scaffold_group(case):
    """Typed Bemis-Murcko scaffold; acyclic molecules grouped by WL topology."""
    mol=Chem.MolFromSmiles(case.smiles)
    s=MurckoScaffold.MurckoScaffoldSmiles(mol=mol,includeChirality=False)
    if s:return "murcko:"+s
    # Acyclic molecules have the empty Murcko scaffold. Keep entire untyped
    # connectivity families together instead of putting all trees in one split.
    return "acyclic:"+nx.weisfeiler_lehman_graph_hash(nx.from_numpy_array(case.adjacency>0))


def prepare_cohort(source,path,*,cohort_size,seed,targets,workers):
    source=Path(source)
    if not source.is_file():raise FileNotFoundError(source)
    smiles=pd.read_csv(source,usecols=["smiles"]).smiles.dropna().astype(str).tolist()
    rng=np.random.default_rng(seed);order=rng.permutation(len(smiles))
    cases={}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for begin in range(0,len(order),512):
            batch=[smiles[i] for i in order[begin:begin+512]]
            for case in executor.map(parse_case,batch):
                if case is not None:cases.setdefault(case.smiles,case)
                if len(cases)>=cohort_size:break
            if len(cases)>=cohort_size:break
            if begin and begin%4096==0:
                print(f"cohort scanned {begin:,}; eligible unique {len(cases):,}",flush=True)
    values=list(cases.values())
    groups=defaultdict(list)
    for c,g in zip(values,executor_map(scaffold_group,values,workers)):
        groups[g].append(c.smiles)
    keys=list(groups);rng.shuffle(keys)
    # Reserve complete groups while keeping a sizeable training pool.
    goal=round(.20*len(values));test_groups=set();n=0
    for key in keys:
        length=len(groups[key])
        if n<goal and length<=goal-n+max(1,goal//20):
            test_groups.add(key);n+=length
        if n>=goal:break
    train=[s for k,ss in groups.items() if k not in test_groups for s in ss]
    test=[s for k,ss in groups.items() if k in test_groups for s in ss]
    rng.shuffle(train);rng.shuffle(test)
    if len(test)<targets:raise ValueError("Insufficient held-out molecules")
    # Stable, balanced target sizes across bins, independent of fitted scores.
    bins=[[] for _ in range(4)]
    for s in test:
        c=cases[s];bins[min(3,(len(c.atoms)-6)//4)].append(s)
    queries=[]
    while len(queries)<targets:
        for b in bins:
            if b and len(queries)<targets:queries.append(b.pop())
        if not any(bins) and len(queries)<targets:raise RuntimeError("Too few targets")
    manifest=dict(seed=seed,source=source.name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        requested_cohort=cohort_size,available=len(values),train=train,heldout=test,targets=queries,
        train_group_count=len(groups)-len(test_groups),test_group_count=len(test_groups),
        grouping="typed Murcko scaffold; acyclic connectivity WL group",
        domain="neutral C/N/O/F/P/S/Cl/Br/I, 6–20 heavy atoms, canonical nonstereo Kekule typed graphs",
        target_groups=[scaffold_group(cases[s]) for s in queries])
    assert not set(train)&set(test)
    write_json_gz(path,manifest)
    print(f"cohort {len(values):,}, train {len(train):,}, held out {len(test):,}, fixed queries {len(queries)}",flush=True)
    return manifest


def executor_map(fun,values,workers):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fun,values))


class RawFeatures:
    """Process-level parallelism across molecules, no nested NSPPK pools."""
    def __init__(self,train_example,workers):
        from nsppk import NSPPK,NodeNSPPK
        self.graph_kernel=NSPPK(**GRAPH_KERNEL).fit([typed_graph(train_example.atoms,train_example.adjacency)])
        self.node_kernel=NodeNSPPK(**NODE_KERNEL).fit([typed_graph(train_example.atoms,train_example.adjacency)])
        self.cache={};self.workers=workers

    def ensure(self,cases):
        pending=[c for c in cases if c.smiles not in self.cache]
        if not pending:return
        started=time.perf_counter()
        chunks=[pending[i:i+64] for i in range(0,len(pending),64)]
        args=[[(c.atoms,c.adjacency) for c in chunk] for chunk in chunks]
        with parallel_config(backend="loky",inner_max_num_threads=1):
            results=Parallel(n_jobs=min(self.workers,len(chunks)),batch_size=1)(
                delayed(encode_chunk)(part,self.graph_kernel,self.node_kernel) for part in args)
        for chunk,(grows,nrows) in zip(chunks,results):
            for i,c in enumerate(chunk):self.cache[c.smiles]=(grows[i],nrows[i])
        print(f"NSPPK encoded {len(pending):,} molecules in {time.perf_counter()-started:.1f}s; cache {len(self.cache):,}",flush=True)

    def graph_rows(self,cases):return vstack([self.cache[c.smiles][0] for c in cases]).tocsr()
    def node_rows(self,cases):return [self.cache[c.smiles][1] for c in cases]

    def raw_for_adjs(self,atoms,batch):
        graphs=[typed_graph(atoms,a) for a in batch]
        return self.graph_kernel.transform(graphs),self.node_kernel.transform(graphs)


class FittedRepresentations:
    def __init__(self,raw,train,seed,workers):
        self.raw=raw
        self.graph_svd=TruncatedSVD(n_components=64,random_state=seed)
        self.node_svd=TruncatedSVD(n_components=32,random_state=seed)
        graph_raw=normalize(raw.graph_rows(train)).astype(np.float32)
        self.q_train=graph_raw
        c=self.graph_svd.fit_transform(graph_raw).astype(np.float32)
        self.c_scaler=StandardScaler().fit(c)
        self.c_scaler.scale_=np.maximum(self.c_scaler.scale_,.015)
        self.c_train=self.c_scaler.transform(c).astype(np.float32)
        node=vstack(raw.node_rows(train)).tocsr().astype(np.float32)
        features=self.node_svd.fit_transform(node).astype(np.float32)
        self.node_scaler=StandardScaler().fit(features)
        self.node_scaler.scale_=np.maximum(self.node_scaler.scale_,.05)
        z=self.node_scaler.transform(features).astype(np.float32)
        offsets=np.r_[0,np.cumsum([len(c.atoms) for c in train])]
        self.train_embeddings=[z[i:j] for i,j in zip(offsets[:-1],offsets[1:])]
        rng=np.random.default_rng(seed)
        # Noisy examples teach label/degree decoding to cope with generated embeddings.
        x=np.concatenate([z,z+rng.normal(0,.12,z.shape).astype(np.float32)])
        atom=np.concatenate([c.atoms for c in train])
        deg=np.concatenate([(c.adjacency>0).sum(-1) for c in train])
        params=dict(n_estimators=48,min_samples_leaf=4,max_depth=20,max_features=.7,n_jobs=workers,random_state=seed)
        print("  fitted graph and node SVD; fitting atom and degree predictors",flush=True)
        self.atom=ExtraTreesClassifier(**params).fit(x,np.tile(atom,2))
        self.degree=ExtraTreesClassifier(**params).fit(x,np.tile(deg,2))

    def transform_q(self,q):
        q=np.asarray(q,dtype=np.float32)
        if q.ndim!=1 or len(q)!=2**GRAPH_KERNEL["nbits"] or not np.isfinite(q).all() or not np.linalg.norm(q):
            raise ValueError("Expected one finite nonzero graph NSPPK vector")
        q=q/np.linalg.norm(q)
        return q,self.c_scaler.transform(self.graph_svd.transform(q[None]))[0].astype(np.float32)

    def encode_case(self,case):
        rows=self.raw.node_rows([case])[0]
        return self.node_scaler.transform(self.node_svd.transform(rows)).astype(np.float32)

    def encode_batch(self,atoms,batch,*,graph=True):
        graphs=[typed_graph(atoms,a) for a in batch]
        nr=self.raw.node_kernel.transform(graphs)
        z=self.node_scaler.transform(self.node_svd.transform(vstack(nr))).astype(np.float32)
        z=z.reshape(len(batch),len(atoms),-1)
        q=normalize(self.raw.graph_kernel.transform(graphs)).toarray().astype(np.float32) if graph else None
        return z,q

    def decode_atoms(self,z):
        p=self.atom.predict_proba(z)
        return self.atom.classes_[np.argmax(p,axis=1)].astype(int)

    def expected_degree(self,z):
        return self.degree.predict_proba(z)@self.degree.classes_


def pair_features(z,i,j,c):
    x,y=z[i],z[j]
    return np.concatenate((x+y,np.abs(x-y),x*y,np.broadcast_to(c,(len(i),len(c)))),axis=1).astype(np.float32)


def _incident_pair_indices(i,j,n):
    """Group pair ids by endpoint without repeatedly scanning all O(N^2) pairs."""
    m=len(i);nodes=np.r_[i,j];pairs=np.tile(np.arange(m,dtype=np.int64),2)
    order=np.argsort(nodes,kind="stable")
    offsets=np.r_[0,np.cumsum(np.bincount(nodes,minlength=n))]
    return [np.sort(pairs[order[offsets[k]:offsets[k+1]]]) for k in range(n)]


def _screen_typed_pairs(i,j,odds,atoms,candidate_limit):
    """A probability-ranked O(N k) candidate graph plus a spanning tree.

    This is an optional approximate restriction, not an equivalence claim.
    Rank only by inferred bond logits and known atom valences. A union of
    top-k incident pairs is supplemented by a maximum-score spanning tree
    to avoid disconnected candidate graphs. The selected *solution* must
    still pass exact connectivity and chemistry.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    n=len(atoms);allowed=np.arange(1,4)[None]<=np.minimum(MAX_VALENCE[atoms[i]],MAX_VALENCE[atoms[j]])[:,None]
    score=np.max(np.where(allowed,odds,-np.inf),axis=1)
    keep=np.zeros(len(i),dtype=bool)
    for neighbours in _incident_pair_indices(i,j,n):
        # Stable pair order on equal logits for deterministic replay.
        best=neighbours[np.argsort(-score[neighbours],kind="stable")[:candidate_limit]]
        keep[best]=True
    # Positive distances avoid scipy's zero-as-absent convention, and using
    # an upper-triangular matrix is sufficient for an undirected MST.
    cost=np.max(score)-score+1.
    tree=minimum_spanning_tree(coo_matrix((cost,(i,j)),shape=(n,n)).tocsr()).tocoo()
    u=np.minimum(tree.row,tree.col);v=np.maximum(tree.row,tree.col)
    tri_index=u*(2*n-u-1)//2+v-u-1
    keep[tri_index]=True
    return keep


def solve_typed_graph(atoms,prob,degree_target,edge_target,*,time_limit=3.,bond_count_prior=None,
                      required_edge_count=None,required_degrees=None,neighbor_inventory=None,neighbor_inventory_weight=.5,
                      candidate_limit=None,candidate_mask=None,diagnostics=None):
    """Typed chemically constrained graph from learned pair probabilities.

    No target graph information; edge and optional bond inventory priors are soft
    unless explicitly constrained by a separately inferred edge count. The default
    includes every pair, and the sparse assembly changes no feasible solution.
    Optional candidate_limit restricts the candidate graph to top-k incident pairs
    plus an MST. This is an approximate search and falls back to the full graph
    within the reserved time when no valid restricted incumbent is found. An
    externally produced boolean candidate_mask (unordered-pair order) instead
    forbids all omitted pairs, with no fallback because their probabilities
    may not have been computed. The caller can recompute dense logits on
    failure. Optional diagnostics records solver calls and fallback usage.
    """
    from scipy.sparse import coo_matrix,vstack
    atoms=np.asarray(atoms,int);n=len(atoms)
    if n<2:return atoms,None
    i,j=np.triu_indices(n,1);all_m=len(i)
    prob=np.asarray(prob,float)
    if prob.shape!=(all_m,4) or not np.isfinite(prob).all():
        raise ValueError("Expected finite nonbond/single/double/triple pair probabilities")
    odds=np.log(np.maximum(prob[:,1:],1e-6))-np.log(np.maximum(prob[:,:1],1e-6))
    original_prob=prob
    if required_edge_count is not None:
        if (not np.isfinite(required_edge_count) or int(required_edge_count)!=required_edge_count
                or not n-1<=required_edge_count<=all_m):
            raise ValueError("Required edge count must be an integer compatible with connectivity and graph size.")
    if candidate_mask is not None and candidate_limit is not None:
        raise ValueError("Choose either candidate_limit or an explicit candidate_mask, not both.")
    deadline=time.perf_counter()+time_limit
    restricted=False
    external_mask=candidate_mask is not None
    if external_mask:
        keep=np.asarray(candidate_mask)
        if keep.shape!=(all_m,) or keep.dtype.kind!="b":
            raise ValueError("candidate_mask must be a boolean vector in upper-triangular pair order")
        if diagnostics is not None:
            diagnostics.update(total_pairs=all_m,candidate_pairs=int(keep.sum()),restricted=not bool(keep.all()),
                               fallback_used=False,milp_calls=0,valid=False)
        if keep.sum()<max(n-1,required_edge_count or n-1):return atoms,None
        if not keep.all():
            i,j,odds=i[keep],j[keep],odds[keep]
            restricted=True
            candidate=coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)).tocsr()
            if connected_components(candidate,directed=False)[0]>1:return atoms,None
    if candidate_limit is not None:
        if not isinstance(candidate_limit,(int,np.integer)) or candidate_limit<1:
            raise ValueError("candidate_limit must be a positive integer")
        if candidate_limit<n-1:
            keep=_screen_typed_pairs(i,j,odds,atoms,int(candidate_limit))
            if keep.sum()>=max(n-1,required_edge_count or n-1) and not keep.all():
                i,j,odds=i[keep],j[keep],odds[keep]
                restricted=True
    solve_deadline=(time.perf_counter()+max(0.,deadline-time.perf_counter())*.65
                    if restricted and not external_mask else deadline)
    m=len(i);ids=np.arange(m*3).reshape(m,3)
    if diagnostics is not None:
        diagnostics.update(total_pairs=all_m,candidate_pairs=m,restricted=restricted,
                           fallback_used=False,milp_calls=0,valid=False)
    d=np.clip(np.asarray(degree_target,float),1,MAX_VALENCE[atoms])
    original_edge_target=edge_target
    edge_target=max(n-1,float(edge_target))
    extra=3 if bond_count_prior is not None else 0
    if extra:
        bond_count_prior=np.asarray(bond_count_prior,float)
        if bond_count_prior.shape!=(3,) or np.any(bond_count_prior<0):
            raise ValueError("Expected three nonnegative predicted bond counts")
        edge_target=.5*edge_target+.5*float(bond_count_prior.sum())
    incidence=_incident_pair_indices(i,j,n)
    stub_specs=[]
    if neighbor_inventory is not None:
        demands=np.asarray(neighbor_inventory,float)
        if demands.shape!=(n,len(ELEMENTS),3) or not np.isfinite(demands).all() or np.any(demands<0):
            raise ValueError("Expected nonnegative typed neighbor-inventory predictions.")
        if not np.isfinite(neighbor_inventory_weight) or neighbor_inventory_weight<0:
            raise ValueError("Neighbor inventory weight must be finite and nonnegative.")
        for node,near in enumerate(incidence):
            others=np.where(i[near]==node,j[near],i[near])
            for t in np.unique(atoms):
                use=near[atoms[others]==t]
                if len(use):
                    for b in range(3):stub_specs.append((ids[use,b],demands[node,t,b]))
                elif restricted and np.any((np.arange(n)!=node)&(atoms==t)):
                    # The unrestricted problem contains a soft penalty even
                    # when all pairs of that type have been screened away.
                    for b in range(3):stub_specs.append((np.empty(0,int),demands[node,t,b]))
    if required_degrees is not None:
        required_degrees=np.asarray(required_degrees)
        if (required_degrees.shape!=(n,) or not np.isfinite(required_degrees).all()
                or not np.equal(required_degrees,np.rint(required_degrees)).all()
                or np.any(required_degrees<1) or np.any(required_degrees>MAX_VALENCE[atoms])
                or (required_edge_count is not None and required_degrees.sum()!=2*required_edge_count)):
            raise ValueError("Required degrees must be valid integer degrees consistent with exact edge count.")
    cost=np.r_[-odds.ravel(),np.full(n,.75),2.,np.full(extra,.75),np.full(len(stub_specs),neighbor_inventory_weight)]
    edge_slack=m*3+n
    size=edge_slack+1+extra+len(stub_specs);constraints=[]
    def add(indices,values,lo,hi):constraints.append((np.asarray(indices,int),np.asarray(values,float),lo,hi))
    # Assemble the ubiquitous pair-exclusivity block in one vectorized step,
    # rather than thousands of Python triplet containers.
    pair_matrix=coo_matrix((np.ones(m*3),(np.repeat(np.arange(m),3),ids.ravel())),shape=(m,size)).tocsr()
    for node,near in enumerate(incidence):
        incident=ids[near].ravel()
        add(incident,np.tile([1,2,3],len(incident)//3),1,MAX_VALENCE[atoms[node]])
        add(np.r_[incident,m*3+node],np.r_[np.ones(len(incident)),-1.],-np.inf,d[node])
        add(np.r_[incident,m*3+node],np.r_[np.ones(len(incident)),1.],d[node],np.inf)
        if required_degrees is not None:
            add(incident,np.ones(len(incident)),required_degrees[node],required_degrees[node])
    add(np.r_[ids.ravel(),edge_slack],np.r_[np.ones(m*3),-1.],-np.inf,edge_target)
    add(np.r_[ids.ravel(),edge_slack],np.r_[np.ones(m*3),1.],edge_target,np.inf)
    if required_edge_count is not None:
        if (not np.isfinite(required_edge_count) or int(required_edge_count)!=required_edge_count
                or not n-1<=required_edge_count<=all_m):
            raise ValueError("Required edge count must be an integer compatible with connectivity and graph size.")
        add(ids.ravel(),np.ones(m*3),int(required_edge_count),int(required_edge_count))
    if extra:
        for k in range(3):
            slack=edge_slack+1+k
            add(np.r_[ids[:,k],slack],np.r_[np.ones(m),-1.],-np.inf,bond_count_prior[k])
            add(np.r_[ids[:,k],slack],np.r_[np.ones(m),1.],bond_count_prior[k],np.inf)
    for k,(neighbor_ids,target) in enumerate(stub_specs):
        slack=edge_slack+1+extra+k
        add(np.r_[neighbor_ids,slack],np.r_[np.ones(len(neighbor_ids)),-1.],-np.inf,target)
        add(np.r_[neighbor_ids,slack],np.r_[np.ones(len(neighbor_ids)),1.],target,np.inf)
    def stack_rows(rows):
        lengths=np.array([len(x[0]) for x in rows],int)
        rr=np.repeat(np.arange(len(rows)),lengths)
        cc=np.concatenate([x[0] for x in rows])
        vv=np.concatenate([x[1] for x in rows])
        return (coo_matrix((vv,(rr,cc)),shape=(len(rows),size)).tocsr(),
                np.asarray([x[2] for x in rows]),np.asarray([x[3] for x in rows]))
    block,lo,hi=stack_rows(constraints)
    mat=vstack([pair_matrix,block],format='csr');lo=np.r_[np.zeros(m),lo];hi=np.r_[np.ones(m),hi]
    constraints.clear()
    # Safe implied variable bounds remove impossible bond orders up front.
    # Each required-degree neighbor consumes at least one unit of valence.
    limit=MAX_VALENCE[atoms]
    if required_degrees is not None:limit=limit-required_degrees+1
    allowed=(np.arange(1,4)[None]<=np.minimum(limit[i],limit[j])[:,None])
    bounds=Bounds(np.zeros(size),np.r_[allowed.ravel().astype(float),np.full(n+1+extra+len(stub_specs),max(n*n,25))])
    integrality=np.r_[np.ones(m*3),np.zeros(n+1+extra+len(stub_specs))]
    for _ in range(15):
        remaining=solve_deadline-time.perf_counter()
        if remaining<=0:break
        # Existing rows are immutable. Connectivity/no-good cuts are appended,
        # not reconstructed in Python after every integer solve.
        if constraints:
            b,bl,bh=stack_rows(constraints);mat=vstack([mat,b],format='csr')
            lo=np.r_[lo,bl];hi=np.r_[hi,bh];constraints.clear()
        if diagnostics is not None:diagnostics["milp_calls"]+=1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="Unrecognized options detected*")
            result=milp(cost,integrality=integrality,bounds=bounds,
                constraints=LinearConstraint(mat,lo,hi),
                options={"time_limit":remaining,"mip_rel_gap":.025,"threads":1})
        if result.x is None:break
        x=result.x[:m*3].reshape(m,3)
        if np.max(np.abs(x-np.rint(x)))>1e-5:break
        a=np.zeros((n,n),np.int8);a[i,j]=(np.rint(x)@np.array([1,2,3])).astype(np.int8);a[j,i]=a[i,j]
        count,labels=connected_components(a>0,directed=False)
        if count>1:
            for component in range(count):
                cut=ids[(labels[i]==component)^(labels[j]==component)].ravel()
                add(cut,np.ones(len(cut)),1,np.inf)
            continue
        if molecule(atoms,a,allow_aromatic=True) is not None:
            if diagnostics is not None:diagnostics["valid"]=True
            return atoms,a
        chosen=ids[np.rint(x).astype(bool)]
        if not len(chosen):break
        add(chosen,np.ones(len(chosen)),0,len(chosen)-1)
    if restricted and not external_mask:
        # Failure of the restricted search is not a claim of infeasibility.
        remaining=deadline-time.perf_counter()
        if remaining>0:
            fallback_info={} if diagnostics is not None else None
            result=solve_typed_graph(atoms,original_prob,degree_target,original_edge_target,time_limit=remaining,
                bond_count_prior=bond_count_prior,required_edge_count=required_edge_count,
                required_degrees=required_degrees,neighbor_inventory=neighbor_inventory,
                neighbor_inventory_weight=neighbor_inventory_weight,candidate_limit=None,diagnostics=fallback_info)
            if diagnostics is not None:
                diagnostics["fallback_used"]=True;diagnostics["fallback"]=fallback_info
                diagnostics["valid"]=result[1] is not None
                diagnostics["milp_calls"]+=fallback_info.get("milp_calls",0)
            return result
    return atoms,None


class VectorOnlyGenerator:
    """All generation/decoding APIs accept only NSPPK-vector-derived inputs."""
    def __init__(self,train,reps,seed,workers,steps,*,device="mps"):
        self.r=reps;self.train=train;self.workers=workers;self.seed=seed
        self.size=ExtraTreesClassifier(n_estimators=64,max_depth=18,min_samples_leaf=2,class_weight="balanced",n_jobs=workers,random_state=seed)
        self.size.fit(reps.c_train,[len(x.atoms) for x in train])
        sizes=np.array([len(x.atoms) for x in train])
        self.edges=ExtraTreesRegressor(n_estimators=64,max_depth=18,min_samples_leaf=3,n_jobs=workers,random_state=seed+1)
        self.edges.fit(np.c_[reps.c_train,sizes],[(x.adjacency>0).sum()//2 for x in train])
        rng=np.random.default_rng(seed+2)
        dims=len(reps.train_embeddings[0][0]);cdim=reps.c_train.shape[-1];cap=max(sizes)
        z=np.zeros((len(train),cap,dims),np.float32);p=np.zeros((len(train),cap),bool)
        feats=[];labels=[]
        # Bound pair-training memory while letting every training molecule contribute.
        max_pairs=max(12,min(96,400000//len(train)))
        for i,(case,emb,c) in enumerate(zip(train,reps.train_embeddings,reps.c_train)):
            n=len(emb); z[i,:n]=emb;p[i,:n]=True
            u,v=np.triu_indices(n,1)
            selected=rng.choice(len(u),min(len(u),max_pairs),replace=False)
            u,v=u[selected],v[selected]
            # Use independent mild noise on the training pair features.
            noisy=emb+rng.normal(0,.08,emb.shape).astype(np.float32)
            feats.append(pair_features(noisy,u,v,c));labels.append(case.adjacency[u,v])
        self.pair=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=4,max_depth=20,max_features=.7,
            n_jobs=workers,random_state=seed+3).fit(np.concatenate(feats),np.concatenate(labels))
        del feats,labels
        print("  fitted size, edge-count and typed pair predictors; fitting conditional mixture",flush=True)
        self.device=device
        torch.manual_seed(seed+4)
        model=ConditionalMixtureProposal(dims,cdim,components=64,hidden_dim=64,layers=2,heads=4,min_scale=.055)
        model=model.to(device)
        self.proposal=model
        self.losses=fit_mixture_proposal(model,torch.from_numpy(z).to(device),
            torch.from_numpy(reps.c_train).to(device),torch.from_numpy(p).to(device),
            steps=steps,batch_size=64,learning_rate=.002,seed=seed+4)
        self.train_smiles={x.smiles for x in train}
        self.feasibility=None

    def fit_feasibility(self):
        from conditional_node_field_graph_generator.extensions.demo.pipeline import build_graph_generator
        gen=build_graph_generator(maximum_epochs=1,feasibility_parallel=True,
             feasibility_n_jobs=self.workers,feasibility_backend="loky",decoder_n_jobs=1,verbose=0)
        if gen.feasibility_estimator is None:raise RuntimeError("Existing feasibility stack is unavailable")
        graphs=[typed_graph(c.atoms,c.adjacency) for c in self.train]
        with parallel_config(backend="loky",inner_max_num_threads=1):
            gen.feasibility_estimator.fit(graphs)
        gen.feasibility_estimator.set_parallel(False)
        # Each outer request is already a parallel worker. Permanently set
        # the child estimators to serial/threading to prevent fork from a
        # live thread and races in the stack's temporary serial context.
        for estimator in gen.feasibility_estimator.feasibility_estimators:
            if hasattr(estimator,"n_jobs"):estimator.n_jobs=1
            if hasattr(estimator,"backend"):estimator.backend="threading"
        self.feasibility=gen.feasibility_estimator

    def propose(self,query_vectors,seed):
        """The only input is the list of graph-level NSPPK vectors."""
        pairs=[self.r.transform_q(q) for q in query_vectors]
        c=np.stack([x[1] for x in pairs])
        rng=np.random.default_rng(seed)
        probabilities=self.size.predict_proba(c)
        ns=np.array([rng.choice(self.size.classes_,p=p) for p in probabilities],dtype=int)
        self.last_size_mean=probabilities@self.size.classes_
        self.last_size_mode=self.size.classes_[np.argmax(probabilities,axis=1)]
        cs=torch.as_tensor(c,device=self.device)
        embeddings=self.proposal.sample(cs,torch.as_tensor(ns,device=self.device),
            generator=torch.Generator().manual_seed(seed))
        # sample returns padded tensor; the predicted mask, not target size, truncates it
        emb=embeddings.embeddings.detach().cpu().numpy()
        return [(pairs[i][0],c[i],emb[i,:n]) for i,n in enumerate(ns)]

    def decode(self,q,c,z,*,time_limit=3.0,atom_override=None,bond_count_prior=None):
        """Predict typed graph; optional priors must be learned from the request.

        atom_override is an inferred label assignment, not target atoms.
        bond_count_prior is a soft predicted inventory, never a hard constraint.
        """
        from scipy.sparse import coo_matrix
        atoms=self.r.decode_atoms(z) if atom_override is None else np.asarray(atom_override,int)
        n=len(atoms)
        if n!=len(z):raise ValueError("Atom assignment must match proposed node slots")
        i,j=np.triu_indices(n,1);m=len(i);ids=np.arange(m*3).reshape(m,3)
        pred=self.pair.predict_proba(pair_features(z,i,j,c))
        prob=np.full((m,4),1e-6);prob[:,self.pair.classes_.astype(int)]=pred
        return solve_typed_graph(atoms,prob,self.r.expected_degree(z),
            self.edges.predict(np.r_[c,n][None])[0],time_limit=time_limit,
            bond_count_prior=bond_count_prior)

    def evaluation_methods(self):
        methods=["node_reembedding","graph_conditioned"]
        if self.feasibility is not None:methods+=["graph_plus_feasibility"]
        return methods

    def score(self,atoms,a,z,q,target,method,elapsed,evaluated,request):
        return score_candidate(self,atoms,a,z,q,target,method,elapsed,evaluated,request)

    def violations(self,atoms,batch):
        if self.feasibility is None:return np.zeros(len(batch))
        from scripts.molecular_fast_feasibility import molecular_violations
        return molecular_violations(self.feasibility,[typed_graph(atoms,a) for a in batch])

    def refine(self,atoms,a,z,q,method,budget,seed):
        """Same immutable/predicted atoms, initial edge count and validity in all arms."""
        def valid(x):return molecule(atoms,x,allow_aromatic=True) is not None
        def node(x):return self.r.encode_batch(atoms,x,graph=False)[0]
        kwargs={}
        if method in ("graph_conditioned","graph_plus_feasibility"):
            def both(batch):
                node_z,graph_q=self.r.encode_batch(atoms,batch,graph=True)
                if method=="graph_plus_feasibility":
                    graph_q=np.c_[graph_q,np.sqrt(self.violations(atoms,batch)/len(atoms))]
                return node_z,graph_q
            target_q=q
            weights=np.full(len(q),GRAPH_WEIGHT*.5)
            if method=="graph_plus_feasibility":
                target_q=np.r_[q,0.]
                weights=np.r_[weights,FEASIBILITY_WEIGHT]
            # EmbeddingObjective normalizes dimension weights: compensate so
            # the graph contribution equals GRAPH_WEIGHT*(1-cosine), plus feasibility penalty.
            kwargs.update(condition_target=target_q,condition_weight=float(weights.sum()),
                          condition_feature_weights=weights)
            encode=both
        else:encode=node
        rep=reencode_adjacency(a,z,encode,validity=valid,allow_node_reassignment=True,
            reassignment_groups=atoms,preserve_edge_labels=False,edge_label_values=[1,2,3],
            max_evaluations=budget,max_iterations=20,beam_width=2,batch_size=32,
            neighbors_per_state=32,seed=seed,**kwargs)
        return rep.adjacency,rep.evaluated


def score_candidate(gen,atoms,a,z,q,target,method,elapsed,evaluated,request):
    valid=a is not None and molecule(atoms,a,allow_aromatic=True) is not None
    rec=dict(request,method=method,valid=bool(valid),seconds=float(elapsed),evaluated=int(evaluated),
             realized_n=None,realized_edges=None,graph_cosine=None,graph_l2=None,node_rmse=None,violations=None,
             smiles=None,novel=None,exact_identity=None,morgan_similarity=None,atoms=None,adjacency=None)
    if not valid:return rec
    mol=molecule(atoms,a,allow_aromatic=True)
    s=Chem.MolToSmiles(mol,isomericSmiles=False)
    zz,qq=gen.r.encode_batch(atoms,[a])
    rmse=None
    if z is not None:
        cost=((zz[0][:,None]-z[None,:])**2).mean(-1)
        cost[atoms[:,None]!=atoms[None,:]]=1e9
        i,j=linear_sum_assignment(cost);rmse=float(np.sqrt(cost[i,j].mean()))
    cosine=float(np.clip(np.sum(qq[0]*q,dtype=np.float64),-1,1))
    rec.update(realized_n=len(atoms),realized_edges=int(np.count_nonzero(np.triu(a,1))),
        graph_cosine=cosine,graph_l2=math.sqrt(max(0.,2.-2.*cosine)),node_rmse=rmse,
        violations=int(gen.violations(atoms,[a])[0]) if gen.feasibility is not None else None,
        smiles=s,novel=bool(s not in gen.train_smiles),exact_identity=bool(s==target.smiles),
        morgan_similarity=fingerprint_similarity(mol,Chem.MolFromSmiles(target.smiles)),
        atoms=atoms.tolist(),adjacency=a.tolist())
    return rec


def evaluate_one(gen,proposal,target,request,budget,seed):
    """Evaluation receives the hidden target only after constructing each candidate."""
    q,c,z=proposal
    started=time.perf_counter()
    atoms,a=gen.decode(q,c,z)
    records=[gen.score(atoms,a,z,q,target,"native",time.perf_counter()-started,0,request)]
    methods=gen.evaluation_methods()
    for method in methods:
        now=time.perf_counter()
        if a is None:refined,evaluated=None,0
        else:refined,evaluated=gen.refine(atoms,a,z,q,method,budget,seed)
        records.append(gen.score(atoms,refined,z,q,target,method,time.perf_counter()-now,evaluated,request))
    return records


def evaluate_size(train,targets,raw,output,*,size,seed,workers,steps,budget,draws,diagnostics,device,feasibility=True,evaluation_backend="process",conditioning_mode="direction"):
    t=time.perf_counter();raw.ensure(train+targets)
    if conditioning_mode=="raw":
        from scripts.molecular_nsppk_raw_condition import RawAugmentedRepresentations,RawAugmentedGenerator
        rep_cls,gen_cls=RawAugmentedRepresentations,RawAugmentedGenerator
    else:rep_cls,gen_cls=FittedRepresentations,VectorOnlyGenerator
    reps=rep_cls(raw,train,seed,workers)
    print(f"train={size}: encoders fitted {time.perf_counter()-t:.1f}s",flush=True)
    t=time.perf_counter()
    gen=gen_cls(train,reps,seed,workers,steps,device=device)
    print(f"train={size}: proposal/pair/size fitted {time.perf_counter()-t:.1f}s",flush=True)
    feasibility_status="disabled"
    if feasibility:
        now=time.perf_counter()
        gen.fit_feasibility()
        feasibility_status="existing train-only stack"
        print(f"train={size}: feasibility fit {time.perf_counter()-now:.1f}s",flush=True)
    target_raw=raw.graph_rows(targets).toarray().astype(np.float32)
    qs=target_raw if conditioning_mode=="raw" else normalize(target_raw)
    inputs=[q for q in qs for _ in range(draws)]
    proposals=gen.propose(inputs,seed+100)
    tasks=[]
    for k,p in enumerate(proposals):
        i=k//draws
        tasks.append((p,targets[i],dict(train_size=size,target_id=i,draw=k%draws,task="generated",
             target_smiles=targets[i].smiles,target_n=len(targets[i].atoms),predicted_n=len(p[2]),
             predicted_size_mean=float(gen.last_size_mean[k]),predicted_size_mode=int(gen.last_size_mode[k]))))
    # True known-node embeddings are strictly a diagnostic and bypass the proposal.
    for i,target in enumerate(targets[:diagnostics]):
        q,c=reps.transform_q(qs[i]);z=reps.encode_case(target)
        for task,zz in (("oracle_clean",z),("oracle_noisy",z+np.random.default_rng(seed+i).normal(0,.12,z.shape).astype(np.float32))):
            tasks.append(((q,c,zz),target,dict(train_size=size,target_id=i,draw=0,task=task,
                target_smiles=target.smiles,target_n=len(target.atoms),predicted_n=len(zz))))
    # Read-only baseline: best training descriptor, not used to decode generated proposals.
    rows=[]
    for i,(target,q) in enumerate(zip(targets,qs)):
        best=int(np.argmax(reps.q_train@(q/np.linalg.norm(q))));c=train[best]
        rows.append(gen.score(c.atoms,c.adjacency,None,q,target,"nearest_training",0,0,
                         dict(train_size=size,target_id=i,draw=0,task="retrieval",
                              target_smiles=target.smiles,target_n=len(target.atoms),predicted_n=len(c.atoms))))
    now=time.perf_counter()
    # Pair predictions are read-only. Avoid nested forest thread pools while
    # using all available workers across independent MILP/search requests.
    for est in (reps.atom,reps.degree,gen.pair):est.n_jobs=1
    if evaluation_backend=="process":
        from joblib.externals import cloudpickle
        from scripts.molecular_nsppk_worker import initialize_model,evaluate_request
        light=copy(gen);light.r=copy(gen.r);light.r.raw=copy(gen.r.raw)
        # Only pass fitted CPU decoding and scoring objects. Large raw caches
        # and the MPS proposal are neither needed nor duplicated in workers.
        light.r.raw.cache={}
        light.r.q_train=light.r.c_train=light.r.train_embeddings=None
        light.proposal=light.train=light.size=None
        snapshot=Path(output)/f".evaluation-{size}.pkl"
        with snapshot.open("wb") as f:cloudpickle.dump(light,f)
        snapshot_bytes=snapshot.stat().st_size
        try:
            import psutil
            available=psutil.virtual_memory().available
            per_worker=450*1024**2+2*snapshot_bytes
            eval_workers=max(1,min(workers,len(tasks),int(max(1,available-2*1024**3)//per_worker)))
        except ImportError:eval_workers=min(workers,len(tasks),8)
        print(f"train={size}: {eval_workers} independent request processes, evaluation state {snapshot_bytes/1e6:.1f} MB",flush=True)
        try:
            with parallel_config(backend="loky",inner_max_num_threads=1):
                if eval_workers==1:
                    stream=(evaluate_one(gen,p,target,request,budget,seed*10000+k)
                            for k,(p,target,request) in enumerate(tasks))
                else:
                    stream=Parallel(n_jobs=eval_workers,batch_size=1,return_as="generator_unordered",
                        initializer=initialize_model,initargs=(str(snapshot.resolve()),))(
                        delayed(evaluate_request)(p,target,request,budget,seed*10000+k)
                        for k,(p,target,request) in enumerate(tasks))
                for done,result in enumerate(stream,1):
                    rows.extend(result)
                    if done%4==0 or done==len(tasks):
                        print(f"train={size}: {done}/{len(tasks)} requests evaluated in {time.perf_counter()-now:.1f}s",flush=True)
        finally:
            snapshot.unlink(missing_ok=True)
    else:
        eval_workers=workers
        with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=workers) as ex:
            futures=[ex.submit(evaluate_one,gen,p,target,request,budget,seed*10000+k)
                     for k,(p,target,request) in enumerate(tasks)]
            from concurrent.futures import as_completed
            for done,f in enumerate(as_completed(futures),1):
                rows.extend(f.result())
                if done%4==0 or done==len(futures):
                    print(f"train={size}: {done}/{len(futures)} requests evaluated in {time.perf_counter()-now:.1f}s",flush=True)
    rows.sort(key=lambda x:(x["task"],x["target_id"],x["draw"],x["method"]))
    meta=dict(train_size=size,seed=seed,conditioning_mode=conditioning_mode,methods=["native",*gen.evaluation_methods()],graph_kernel=GRAPH_KERNEL,node_kernel=NODE_KERNEL,
              targets=[c.smiles for c in targets],draws=draws,diagnostics=diagnostics,budget=budget,
              steps=steps,workers=workers,evaluation_workers=eval_workers,evaluation_backend=evaluation_backend,device=device,feasibility=feasibility_status,
              graph_weight=GRAPH_WEIGHT,feasibility_weight=FEASIBILITY_WEIGHT,
              proposal_nll_first=float(gen.losses[0]),proposal_nll_last=float(gen.losses[-1]),
              expected_rows=len(rows),retrieval_rows=len(targets),generation_request_count=len(proposals))
    write_json_gz(Path(output)/f"train-{size}.json.gz",dict(metadata=meta,rows=rows))
    print(f"COMPLETE train={size}: {len(rows)} measured outputs",flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    p.add_argument("--output",type=Path,default=DEFAULT_OUT)
    p.add_argument("--cohort-size",type=int,default=22000)
    p.add_argument("--train-sizes",type=int,nargs="+",default=[1000,4000,16000])
    p.add_argument("--targets",type=int,default=16);p.add_argument("--draws",type=int,default=3)
    p.add_argument("--diagnostics",type=int,default=6);p.add_argument("--budget",type=int,default=64)
    p.add_argument("--seed",type=int,default=914)
    p.add_argument("--workers",type=int,default=os.cpu_count() or 1)
    p.add_argument("--steps",type=int,default=None)
    p.add_argument("--device",choices=["mps","cpu"],default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--no-feasibility",action="store_true")
    p.add_argument("--evaluation-backend",choices=["process","thread"],default="process")
    p.add_argument("--conditioning-mode",choices=["direction","raw"],default="direction")
    p.add_argument("--prepare-only",action="store_true")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.workers)
    manifest_path=a.output/"cohort.json.gz"
    if manifest_path.exists():manifest=read_json_gz(manifest_path)
    else:manifest=prepare_cohort(a.source,manifest_path,cohort_size=a.cohort_size,seed=a.seed,targets=a.targets,workers=a.workers)
    if a.prepare_only:return
    # Fixed held-out targets and nested train order; no target data in fitting.
    if len(manifest["targets"])!=a.targets:raise ValueError("Target count differs from saved cohort")
    if max(a.train_sizes)>len(manifest["train"]):raise ValueError(f"Requested {max(a.train_sizes)} but only {len(manifest['train'])} training molecules")
    targets=executor_map(parse_case,manifest["targets"],a.workers)
    all_train=executor_map(parse_case,manifest["train"][:max(a.train_sizes)],a.workers)
    assert all(c is not None for c in all_train+targets)
    train_groups=set(executor_map(scaffold_group,all_train,a.workers))
    target_groups=set(executor_map(scaffold_group,targets,a.workers))
    assert not train_groups & target_groups, "Scaffold leakage from training to targets"
    print(f"verified disjoint scaffold groups: {len(train_groups)} training, {len(target_groups)} query",flush=True)
    raw=RawFeatures(all_train[0],a.workers)
    for size in sorted(set(a.train_sizes)):
        if (a.output/f"train-{size}.json.gz").exists():
            print(f"Skipping completed size {size}",flush=True);continue
        steps=a.steps if a.steps is not None else max(400,math.ceil(size/64)*20)
        evaluate_size(all_train[:size],targets,raw,a.output,size=size,seed=a.seed,workers=a.workers,
                      steps=steps,budget=a.budget,draws=a.draws,diagnostics=a.diagnostics,
                      device=a.device,feasibility=not a.no_feasibility,evaluation_backend=a.evaluation_backend,conditioning_mode=a.conditioning_mode)
        if a.device=="mps":torch.mps.empty_cache()


if __name__=="__main__":main()
